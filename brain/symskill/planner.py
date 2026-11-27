"""Fast A* Symbolic Planner (FF Delete-Relaxation Heuristic) & Continuous Execution Monitor.

Implements SymSkill Sec. V-E + Appendix I with real-time upgrades for a 56-object tabletop scene:
- **Neighborhood Grounding**: Extracts only task-relevant objects (goal objects, held object,
  supporting/blocking objects within local spatial neighborhood) so grounding & planning run
  in < 10 ms even when 56 bodies are present on the poker mat.
- **Fast-Forward (FF) Delete-Relaxation Heuristic**: Computes relaxed planning graph (RPG) layers
  ignoring delete effects to guide A* search directly to multi-step solutions (4–8+ steps,
  including clearing obstacles/blockers before placing!).
- **Strict Validation**: Enforces typed parameter matching, precondition satisfaction,
  reachability within the UR12e 1.25m workspace envelope, and `avoid_objects` exclusion.
- **Continuous `ExecutionMonitor`**: Monitors `maintain` predicates every tick, post-effect
  satisfaction at skill convergence, and timeouts; returns structured `RecoveryAction`:
    * `NONE` (continue executing active DS skill)
    * `ADVANCE` (skill succeeded, move to next plan step)
    * `GOAL_REACHED` (all goal atoms satisfied)
    * `RESAMPLE_PREV_SKILL` (maintain predicate broke, e.g. dropped grasp -> replan & resample prev)
    * `RESAMPLE_CURR_SKILL` (skill converged/timed out without achieving effects -> resample curr)
    * `REPLAN_SYMBOLIC` (external world shift invalidates current plan -> immediate replan)
    * `FAILED` (unreachable goal or max replans exceeded)
"""
from __future__ import annotations

import copy
import heapq
import itertools
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from brain.symskill.co_invention import SymbolicOperator, SymSkillLibrary
from brain.symskill.lpv_ds import SE3LPVDSPolicy
from brain.symskill.predicates import (
    MAT_SURFACE_Z,
    Atom,
    PredicateEvaluator,
    SceneObjectView,
    compute_seating_precision,
    normalize_scene_objects,
    size_compatible,
    type_matches,
)
from brain.types import (
    FIXTURE_SLOTS,
    Obstacle3D,
    PlanStatus,
    PoseSE3,
    SceneBelief,
    SymbolicGoal,
    TwistCommand,
    compute_competition_score,
)

UR12E_BASE_XY = (-0.58, 0.0)
UR12E_MAX_REACH_M = 1.24


# ---------------------------------------------------------------------------
# Grounded Action & Plan Result
# ---------------------------------------------------------------------------

@dataclass
class GroundedAction:
    """An operator instantiated with concrete scene object IDs."""

    operator: SymbolicOperator
    binding: dict[str, str]
    pre: frozenset[Atom]
    add: frozenset[Atom]
    delete: frozenset[Atom]
    maintain: frozenset[Atom]
    # Per-action skill reference; cloned lazily on plan return or attractor resampling
    # so grounding 50+ candidate actions takes <0.2 ms instead of deep-copying numpy arrays!
    skill: SE3LPVDSPolicy = field(init=False)
    _skill_cloned: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.skill = self.operator.skill

    def ensure_private_skill(self) -> SE3LPVDSPolicy:
        if not self._skill_cloned:
            # Shallow clone preserves read-only DS matrices while giving private attractor overrides
            cloned = copy.copy(self.operator.skill)
            cloned._attractor_pos_override = None
            cloned._attractor_quat_override = None
            self.skill = cloned
            self._skill_cloned = True
        return self.skill

    @property
    def signature(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.binding.items())
        return f"{self.operator.name}({args})"

    @property
    def ref_object_name(self) -> str:
        if self.operator.ref_var == "mat":
            return "mat"
        return self.binding.get(self.operator.ref_var, "mat")

    @property
    def target_object_name(self) -> str | None:
        if self.operator.target_var is None:
            return None
        return self.binding.get(self.operator.target_var)

    def applicable(self, state: frozenset[Atom]) -> bool:
        return self.pre.issubset(state)

    def apply(self, state: frozenset[Atom]) -> frozenset[Atom]:
        return (state - self.delete) | self.add

    def get_ref_pose(self, scene_belief: SceneBelief | dict[str, Any]) -> PoseSE3:
        objs, _, _ = normalize_scene_objects(scene_belief)
        rname = self.ref_object_name
        if rname in objs:
            o = objs[rname]
            return PoseSE3(pos=o.pos, quat_xyzw=o.quat_xyzw)
        return PoseSE3(pos=np.array([0.0, 0.0, MAT_SURFACE_Z]), quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]))

    def evaluate_skill(
        self,
        scene_belief: SceneBelief,
        use_modulation: bool = True,
    ) -> TwistCommand:
        """Evaluate this action's SE(3) LPV-DS skill -> `brain.types.TwistCommand`."""
        ref_pose = self.get_ref_pose(scene_belief)
        objs, _, _ = normalize_scene_objects(scene_belief)
        tgt_name = self.target_object_name
        tgt_type = objs[tgt_name].obj_type if tgt_name and tgt_name in objs else None

        # Exclude target object (being grasped/held), fixture/slot, and mat from obstacle modulation
        excluded_names = {n for n in (tgt_name, self.ref_object_name, "mat") if n}
        if self.ref_object_name in FIXTURE_SLOTS:
            excluded_names.add("fixture_plate")
        obstacles: list[Obstacle3D] = []
        raw_obs = getattr(scene_belief, "obstacles", []) if not isinstance(scene_belief, dict) else scene_belief.get("obstacles", [])
        for obs in raw_obs:
            oname = obs.get("name", "") if isinstance(obs, dict) else getattr(obs, "name", "")
            is_excl = (obs.get("excluded", False) if isinstance(obs, dict) else getattr(obs, "excluded", False)) or (oname in excluded_names)
            if not is_excl:
                obstacles.append(obs)

        ee_pose = scene_belief["ee_pose"] if isinstance(scene_belief, dict) else scene_belief.ee_pose
        v_w, w_w, g_norm = self.skill.evaluate_world(
            ee_pose=ee_pose,
            ref_pose=ref_pose,
            obstacles=obstacles,
            use_modulation=use_modulation,
            obj_type_hint=tgt_type,
            obj_name_hint=tgt_name or "",
        )
        att_rel_p, att_rel_q = self.skill.active_attractor
        att_world = ref_pose.compose(PoseSE3(pos=att_rel_p, quat_xyzw=att_rel_q))

        # Trigger @control's spiral-search + compliant vertical seating when approaching a hole or hex pocket
        precision_seating = False
        seating_target: PoseSE3 | None = None
        stiffness_scale = 1.0
        if self.operator.op_kind == "precision_seat":
            ee_p = ee_pose.pos if isinstance(ee_pose, PoseSE3) else np.asarray(ee_pose[0], dtype=np.float64)
            xy_err = math.hypot(float(ee_p[0] - att_world.pos[0]), float(ee_p[1] - att_world.pos[1]))
            dz = float(ee_p[2] - att_world.pos[2])
            if xy_err <= 0.035 and -0.015 <= dz <= 0.065:
                precision_seating = True
                seating_target = att_world
                stiffness_scale = 0.65

        return TwistCommand(
            linear_vel=v_w,
            angular_vel=w_w,
            gripper_norm=g_norm,
            active_skill=self.signature,
            ds_attractor=att_world,
            stiffness_scale=stiffness_scale,
            precision_seating=precision_seating,
            seating_target_pose=seating_target,
        )

    def is_converged(
        self,
        scene_belief: SceneBelief | dict[str, Any],
        v_world: np.ndarray | None = None,
    ) -> bool:
        ee_pose = scene_belief["ee_pose"] if isinstance(scene_belief, dict) else scene_belief.ee_pose
        ref_pose = self.get_ref_pose(scene_belief)
        return self.skill.is_converged(ee_pose, ref_pose, v_world=v_world)

    def resample_attractor(
        self,
        evaluator: PredicateEvaluator,
        rng: np.random.Generator | None = None,
        scale: float = 0.65,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resample this skill's attractor from its learned SE(3) effect predicate (SymSkill Sec. V-E)."""
        self.ensure_private_skill()
        pred_name = self.operator.effect_predicate_name
        gen = rng if rng is not None else np.random.default_rng()
        if pred_name and pred_name in evaluator.learned_predicates:
            pred = evaluator.learned_predicates[pred_name]
            sample_p, sample_q = pred.sample_relative_pose(rng=gen, scale=scale)
            # For Motion skills, predicate is o_ref -> o_int while skill attractor is o_ref -> ee:
            # apply the sampled offset relative to predicate mean onto the skill's nominal attractor
            if self.operator.op_kind == "premotion":
                self.skill.set_attractor_transform(new_rel_pos=sample_p, new_rel_quat=sample_q)
                return sample_p, sample_q
            delta_p = sample_p - pred.mu_pos
            self.skill.set_attractor_transform(delta_pos=delta_p)
            return self.skill.active_attractor

        # Fallback Gaussian perturbation around nominal attractor if no effect predicate registered
        delta_p = gen.normal(0.0, np.array([0.008, 0.008, 0.004]))
        self.skill.set_attractor_transform(delta_pos=delta_p)
        return self.skill.active_attractor


@dataclass
class PlanResult:
    success: bool
    actions: list[GroundedAction]
    planning_time_ms: float
    nodes_expanded: int
    relevant_objects: list[str]
    initial_state: frozenset[Atom] = field(default_factory=frozenset)
    message: str = ""


# ---------------------------------------------------------------------------
# Fast-Forward (FF) Delete-Relaxation Heuristic + A* Symbolic Planner
# ---------------------------------------------------------------------------

def _is_reachable_ur12e(obj: SceneObjectView) -> bool:
    if obj.obj_type in ("mat", "table"):
        return True
    dx = float(obj.pos[0]) - UR12E_BASE_XY[0]
    dy = float(obj.pos[1]) - UR12E_BASE_XY[1]
    dz = float(obj.pos[2])
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    return dist <= UR12E_MAX_REACH_M and dz >= -0.04


def _select_relevant_neighborhood(
    objs: dict[str, SceneObjectView],
    goal_atoms: Sequence[Atom],
    avoid_objects: Sequence[str],
    ee_pos: np.ndarray,
    gripper_norm: float,
    neighborhood_radius_m: float = 0.075,
) -> list[str]:
    """Select task-relevant object neighborhood for <10 ms grounding in 56-object scenes."""
    avoid_set = set(avoid_objects)
    relevant: set[str] = {"mat"}
    seed_objs: set[str] = set()

    for atom in goal_atoms:
        for tok in atom[1:]:
            if tok in objs:
                relevant.add(tok)
                seed_objs.add(tok)

    if "fixture_plate" in objs and any(
        ("fixture" in str(a) or any(tok in FIXTURE_SLOTS for tok in a[1:])) for a in goal_atoms
    ):
        relevant.add("fixture_plate")

    # Include currently held object (if any) so planner knows to put it down before picking another
    if gripper_norm > 0.25:
        for name, o in objs.items():
            if o.obj_type in ("mat", "table", "aruco", "fixture"):
                continue
            if float(np.linalg.norm(ee_pos - o.pos)) <= 0.055:
                relevant.add(name)
                seed_objs.add(name)

    # Include any object resting directly on top of / blocking a seed object
    for sname in list(seed_objs):
        so = objs[sname]
        for name, o in objs.items():
            if name in relevant or name in avoid_set or o.obj_type in ("mat", "table", "aruco"):
                continue
            xy_dist = math.hypot(float(o.pos[0] - so.pos[0]), float(o.pos[1] - so.pos[1]))
            # Only pull in objects overlapping the seed's footprint from above (true blocker/stack)
            rad_sum = 0.5 * max(float(so.bbox_extents[0]), float(so.bbox_extents[1])) + 0.5 * max(float(o.bbox_extents[0]), float(o.bbox_extents[1]))
            if xy_dist <= rad_sum + 0.008 and float(o.pos[2]) > float(so.pos[2]) + 0.0005:
                relevant.add(name)

    return sorted(relevant)


def _ff_delete_relaxation_heuristic_bits(
    state_mask: int,
    goal_mask: int,
    act_pre: list[int],
    act_add: list[int],
    act_cost: list[float],
    goal_bits: list[int],
    act_pre_bits: list[list[int]],
) -> float:
    """Bitmask Fast-Forward (Hoffmann & Nebel) delete-relaxation heuristic h_FF(s).

    Uses Python arbitrary-precision int bitmasks so RPG layer expansion and backward
    relaxed-plan extraction execute in microseconds (< 2 ms total for 8-step plans!).
    """
    if (state_mask & goal_mask) == goal_mask:
        return 0.0

    facts = state_mask
    # Map bit -> (layer_idx, achieving_action_idx) for newly achieved facts
    achiever_layer: dict[int, int] = {}
    achiever_act: dict[int, int] = {}
    layer_idx = 0
    n_acts = len(act_pre)

    while (facts & goal_mask) != goal_mask:
        layer_idx += 1
        added_mask = 0
        for i in range(n_acts):
            if (facts & act_pre[i]) == act_pre[i]:
                fresh = act_add[i] & ~facts & ~added_mask
                if fresh:
                    added_mask |= fresh
                    # Record achieving action for each newly set bit
                    m = fresh
                    while m:
                        lsb = m & -m
                        achiever_layer[lsb] = layer_idx
                        achiever_act[lsb] = i
                        m ^= lsb
        if added_mask == 0:
            return float("inf")
        facts |= added_mask

    # Backward relaxed plan extraction from goal bits
    goals_by_layer: dict[int, list[int]] = {}
    for b in goal_bits:
        if not (state_mask & b):
            lvl = achiever_layer[b]
            goals_by_layer.setdefault(lvl, []).append(b)

    used_acts: set[int] = set()
    marked_mask = state_mask
    total_cost = 0.0

    for lvl in range(layer_idx, 0, -1):
        pending = goals_by_layer.get(lvl)
        if not pending:
            continue
        for g_bit in pending:
            if marked_mask & g_bit:
                continue
            a_idx = achiever_act.get(g_bit)
            if a_idx is None:
                continue
            if a_idx not in used_acts:
                used_acts.add(a_idx)
                total_cost += act_cost[a_idx]
                for p_bit in act_pre_bits[a_idx]:
                    if not (marked_mask & p_bit):
                        p_lvl = achiever_layer.get(p_bit, 0)
                        if p_lvl > 0:
                            goals_by_layer.setdefault(p_lvl, []).append(p_bit)
                marked_mask |= act_add[a_idx]

    return total_cost


def _ff_delete_relaxation_heuristic(
    state: frozenset[Atom],
    goal: frozenset[Atom],
    actions: Sequence[GroundedAction],
) -> float:
    """Convenience wrapper kept for backward compatibility."""
    if goal.issubset(state):
        return 0.0
    all_atoms: set[Atom] = set(state) | set(goal)
    for a in actions:
        all_atoms |= a.pre | a.add
    atom_to_bit = {atom: (1 << idx) for idx, atom in enumerate(all_atoms)}
    s_mask = sum(atom_to_bit[a] for a in state)
    g_mask = sum(atom_to_bit[a] for a in goal)
    act_pre = [sum(atom_to_bit[p] for p in a.pre) for a in actions]
    act_add = [sum(atom_to_bit[p] for p in a.add) for a in actions]
    act_cost = [a.operator.cost for a in actions]
    g_bits = [atom_to_bit[g] for g in goal]
    pre_bits = [[atom_to_bit[p] for p in a.pre] for a in actions]
    return _ff_delete_relaxation_heuristic_bits(s_mask, g_mask, act_pre, act_add, act_cost, g_bits, pre_bits)


class SymbolicPlanner:
    """Fast deterministic A* symbolic planner with FF delete-relaxation heuristic."""

    def __init__(
        self,
        library: SymSkillLibrary,
        evaluator: PredicateEvaluator | None = None,
        heuristic_weight: float = 1.0,
        max_expansions: int = 4000,
    ) -> None:
        self.library = library
        self.evaluator = evaluator or library.make_evaluator()
        self.heuristic_weight = heuristic_weight
        self.max_expansions = max_expansions

    def _ground_operators(
        self,
        objs: dict[str, SceneObjectView],
        relevant_names: Sequence[str],
        avoid_objects: Sequence[str],
        goal_atoms: frozenset[Atom] = frozenset(),
    ) -> list[GroundedAction]:
        avoid_set = set(avoid_objects)
        rel_objs = [objs[n] for n in relevant_names if n in objs]
        grounded: list[GroundedAction] = []

        # Detect concentric washer-before-bolt dependencies on the same hole slot
        washers_by_hole: dict[str, list[str]] = {}
        for ga in goal_atoms:
            if len(ga) == 3 and ga[0] == "SeatedInHole" and ga[1] in objs and objs[ga[1]].obj_type == "washer":
                washers_by_hole.setdefault(ga[2], []).append(ga[1])

        for op in self.library.operators:
            param_domains: list[list[str]] = []
            feasible = True
            for var_name, req_type in op.params:
                cands: list[str] = []
                for o in rel_objs:
                    if not type_matches(o.obj_type, req_type):
                        continue
                    # Never manipulate an object marked avoid_objects
                    if var_name == op.target_var and o.name in avoid_set:
                        continue
                    if not _is_reachable_ur12e(o):
                        continue
                    cands.append(o.name)
                if not cands:
                    feasible = False
                    break
                param_domains.append(cands)
            if not feasible:
                continue

            var_names = [v for v, _ in op.params]
            for combo in itertools.product(*param_domains):
                # Disallow binding distinct variables to the exact same physical object
                if len(set(combo)) < len(combo):
                    continue
                binding = dict(zip(var_names, combo))
                # Enforce exact metric size-class compatibility for hole / hex_pocket slots
                ref_name = binding.get(op.ref_var, "")
                tgt_name = binding.get(op.target_var, "") if op.target_var else ""
                if ref_name in FIXTURE_SLOTS and tgt_name and not size_compatible(tgt_name, ref_name):
                    continue

                pre, add, delete, maintain = op.ground(binding)
                # Dependency-aware ordering: seat concentric washer BEFORE bolt in the same hole!
                if op.name == "Seat_bolt_in_hole" and ref_name in washers_by_hole:
                    extra_pre = {("SeatedInHole", w, ref_name) for w in washers_by_hole[ref_name]}
                    pre = pre | extra_pre
                grounded.append(
                    GroundedAction(
                        operator=op,
                        binding=binding,
                        pre=pre,
                        add=add,
                        delete=delete,
                        maintain=maintain,
                    )
                )
        return grounded

    @staticmethod
    def _optimize_plan_order(
        plan_actions: list[GroundedAction],
        init_state: frozenset[Atom],
        goal_atoms: frozenset[Atom],
        objs: dict[str, SceneObjectView],
        ee_start_pos: np.ndarray,
    ) -> list[GroundedAction]:
        """Reorder independent Pick->Place/Seat blocks to minimize total 3D arm travel distance.

        Maximizes competition `log2(60 / time)` score while preserving all hard preconditions
        and dependencies (e.g., washer-before-bolt, obstacle-clearing-first) via exact forward
        symbolic verification. Also spreads multi-item `Place_in_tray` attractors across distinct
        tray sub-slots so fasteners never pile on top of each other.
        """
        if len(plan_actions) <= 2:
            return plan_actions

        # Partition plan into coherent manipulation units: [Pick(o), Motion/Seat(o, ref)] or standalone ops
        blocks: list[list[GroundedAction]] = []
        i = 0
        while i < len(plan_actions):
            act = plan_actions[i]
            if (
                act.operator.op_kind == "premotion"
                and i + 1 < len(plan_actions)
                and plan_actions[i + 1].operator.op_kind in ("motion", "precision_seat")
                and plan_actions[i + 1].target_object_name == act.target_object_name
            ):
                blocks.append([act, plan_actions[i + 1]])
                i += 2
            else:
                blocks.append([act])
                i += 1

        def _block_endpoints(blk: list[GroundedAction]) -> tuple[np.ndarray, np.ndarray]:
            first_t = blk[0].target_object_name or blk[0].ref_object_name
            last_r = blk[-1].ref_object_name
            p_in = objs[first_t].pos if first_t in objs else ee_start_pos
            p_out = objs[last_r].pos if last_r in objs else p_in
            return p_in, p_out

        def _tour_distance(ordered_blocks: Sequence[list[GroundedAction]]) -> float:
            cur = ee_start_pos
            dist = 0.0
            for blk in ordered_blocks:
                p_in, p_out = _block_endpoints(blk)
                dist += float(np.linalg.norm(p_in - cur)) + float(np.linalg.norm(p_out - p_in))
                cur = p_out
            return dist

        def _is_valid_order(ordered_blocks: Sequence[list[GroundedAction]]) -> bool:
            sim_s = init_state
            for blk in ordered_blocks:
                for act in blk:
                    if not act.applicable(sim_s):
                        return False
                    sim_s = act.apply(sim_s)
            return goal_atoms.issubset(sim_s)

        best_blocks = blocks
        best_dist = _tour_distance(blocks)

        if 2 <= len(blocks) <= 6:
            # Exact TSP over <= 6 independent task blocks (< 0.3 ms!)
            for perm in itertools.permutations(blocks):
                d = _tour_distance(perm)
                if d + 1e-6 < best_dist and _is_valid_order(perm):
                    best_dist = d
                    best_blocks = list(perm)
        elif len(blocks) > 6:
            # Fast nearest-neighbor greedy ordering for > 6 blocks
            remaining = list(blocks)
            ordered: list[list[GroundedAction]] = []
            sim_s = init_state
            cur = ee_start_pos
            while remaining:
                feasible_idx = []
                for idx, blk in enumerate(remaining):
                    ts = sim_s
                    ok = True
                    for act in blk:
                        if not act.applicable(ts):
                            ok = False
                            break
                        ts = act.apply(ts)
                    if ok:
                        feasible_idx.append((idx, ts))
                if not feasible_idx:
                    ordered = blocks
                    break
                best_i, next_s = min(
                    feasible_idx,
                    key=lambda pair: float(np.linalg.norm(_block_endpoints(remaining[pair[0]])[0] - cur)),
                )
                chosen = remaining.pop(best_i)
                ordered.append(chosen)
                sim_s = next_s
                cur = _block_endpoints(chosen)[1]
            if _is_valid_order(ordered) and _tour_distance(ordered) < best_dist:
                best_blocks = ordered

        reordered = [act for blk in best_blocks for act in blk]

        # Spread multiple Place_in_tray actions across non-overlapping tray sub-slots
        tray_offsets = [
            (-0.014, -0.020),
            (0.014, 0.018),
            (-0.014, 0.020),
            (0.014, -0.020),
            (0.000, 0.000),
            (0.000, -0.028),
        ]
        tray_idx = 0
        for act in reordered:
            act.ensure_private_skill()
            if act.operator.name == "Place_in_tray" or act.ref_object_name == "tray":
                ox, oy = tray_offsets[tray_idx % len(tray_offsets)]
                nom_p, nom_q = act.skill.nominal_attractor
                act.skill.set_attractor_transform(
                    new_rel_pos=np.array([ox, oy, float(nom_p[2])], dtype=np.float64),
                    new_rel_quat=nom_q,
                )
                tray_idx += 1
        return reordered

    def plan(
        self,
        scene_belief: SceneBelief | dict[str, Any],
        goal: SymbolicGoal | Sequence[Atom],
        avoid_objects: Sequence[str] = (),
        relevant_objects_override: Sequence[str] | None = None,
    ) -> PlanResult:
        t0 = time.perf_counter()

        if isinstance(goal, SymbolicGoal):
            goal_atoms = frozenset(tuple(a) for a in goal.target_atoms)
            avoid = list(avoid_objects) + list(goal.avoid_objects)
        else:
            goal_atoms = frozenset(tuple(a) for a in goal)
            avoid = list(avoid_objects)

        objs, (ee_p, _), g_norm = normalize_scene_objects(scene_belief)

        # Strict validation: reject goals referencing nonexistent objects or unreachable targets
        for atom in goal_atoms:
            for tok in atom[1:]:
                if tok in ("ee", "mat"):
                    continue
                if tok not in objs:
                    return PlanResult(
                        success=False,
                        actions=[],
                        planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                        nodes_expanded=0,
                        relevant_objects=[],
                        message=f"Goal references unknown object '{tok}'",
                    )
                if not _is_reachable_ur12e(objs[tok]):
                    return PlanResult(
                        success=False,
                        actions=[],
                        planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                        nodes_expanded=0,
                        relevant_objects=[],
                        message=f"Goal object '{tok}' is outside UR12e reachability envelope",
                    )

        if relevant_objects_override is not None:
            rel_names = sorted(set(relevant_objects_override) | {"mat"})
        else:
            rel_names = _select_relevant_neighborhood(objs, list(goal_atoms), avoid, ee_p, g_norm)

        need_learned = any(a[0] in self.evaluator.learned_predicates for a in goal_atoms) or any(
            p[0] in self.evaluator.learned_predicates for op in self.library.operators for p in op.pre
        )
        init_state = self.evaluator.abstract_state(
            scene_belief, relevant_objects=rel_names, include_learned=need_learned
        )
        if goal_atoms.issubset(init_state):
            return PlanResult(
                success=True,
                actions=[],
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                nodes_expanded=0,
                relevant_objects=rel_names,
                initial_state=init_state,
                message="Goal already satisfied",
            )

        grounded_actions = self._ground_operators(objs, rel_names, avoid, goal_atoms=goal_atoms)
        if not grounded_actions:
            return PlanResult(
                success=False,
                actions=[],
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                nodes_expanded=0,
                relevant_objects=rel_names,
                initial_state=init_state,
                message="No valid grounded actions for task neighborhood",
            )

        # Compile all atoms and grounded actions into C-speed Python int bitmasks
        all_atoms: set[Atom] = set(init_state) | set(goal_atoms)
        for act in grounded_actions:
            all_atoms |= act.pre | act.add | act.delete
        atom_to_bit = {atom: (1 << idx) for idx, atom in enumerate(all_atoms)}

        init_mask = 0
        for a in init_state:
            init_mask |= atom_to_bit[a]
        goal_mask = 0
        goal_bits: list[int] = []
        for a in goal_atoms:
            b = atom_to_bit[a]
            goal_mask |= b
            goal_bits.append(b)

        act_pre: list[int] = []
        act_add: list[int] = []
        act_del: list[int] = []
        act_cost: list[float] = []
        act_pre_bits: list[list[int]] = []
        for act in grounded_actions:
            pm, am, dm = 0, 0, 0
            pbits: list[int] = []
            for p_atom in act.pre:
                b = atom_to_bit[p_atom]
                pm |= b
                pbits.append(b)
            for a_atom in act.add:
                am |= atom_to_bit[a_atom]
            for d_atom in act.delete:
                dm |= atom_to_bit[d_atom]
            act_pre.append(pm)
            act_add.append(am)
            act_del.append(dm)
            act_cost.append(act.operator.cost)
            act_pre_bits.append(pbits)

        h0 = _ff_delete_relaxation_heuristic_bits(
            init_mask, goal_mask, act_pre, act_add, act_cost, goal_bits, act_pre_bits
        )
        if math.isinf(h0):
            return PlanResult(
                success=False,
                actions=[],
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                nodes_expanded=0,
                relevant_objects=rel_names,
                initial_state=init_state,
                message="Goal unreachable under delete-relaxation",
            )

        # Bitmask A* search with FF delete-relaxation heuristic
        n_acts = len(grounded_actions)
        counter = itertools.count()
        open_heap: list[tuple[float, float, int, int]] = [
            (self.heuristic_weight * h0, 0.0, next(counter), init_mask)
        ]
        best_g: dict[int, float] = {init_mask: 0.0}
        came_from: dict[int, tuple[int, int]] = {}
        nodes_expanded = 0

        while open_heap and nodes_expanded < self.max_expansions:
            _, g_curr, _, s_mask = heapq.heappop(open_heap)
            if g_curr > best_g.get(s_mask, float("inf")) + 1e-9:
                continue

            if (s_mask & goal_mask) == goal_mask:
                plan_actions: list[GroundedAction] = []
                cur = s_mask
                while cur in came_from:
                    prev_m, a_idx = came_from[cur]
                    plan_actions.append(grounded_actions[a_idx])
                    cur = prev_m
                plan_actions.reverse()
                # Optimize independent Pick->Seat/Place order to minimize total EE travel distance
                plan_actions = self._optimize_plan_order(plan_actions, init_state, goal_atoms, objs, ee_p)
                # Final strict forward simulation verification (zero false positives!)
                sim_s = init_state
                for act in plan_actions:
                    if not act.applicable(sim_s):
                        raise RuntimeError(f"Internal planner verification failed on {act.signature}")
                    sim_s = act.apply(sim_s)
                    act.ensure_private_skill()
                assert goal_atoms.issubset(sim_s)

                return PlanResult(
                    success=True,
                    actions=plan_actions,
                    planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                    nodes_expanded=nodes_expanded,
                    relevant_objects=rel_names,
                    initial_state=init_state,
                    message=f"Found {len(plan_actions)}-step plan",
                )

            nodes_expanded += 1
            for i in range(n_acts):
                if (s_mask & act_pre[i]) != act_pre[i]:
                    continue
                next_mask = (s_mask & ~act_del[i]) | act_add[i]
                if next_mask == s_mask:
                    continue
                tentative_g = g_curr + act_cost[i]
                if tentative_g < best_g.get(next_mask, float("inf")):
                    h_val = _ff_delete_relaxation_heuristic_bits(
                        next_mask, goal_mask, act_pre, act_add, act_cost, goal_bits, act_pre_bits
                    )
                    if math.isinf(h_val):
                        continue
                    best_g[next_mask] = tentative_g
                    came_from[next_mask] = (s_mask, i)
                    heapq.heappush(
                        open_heap,
                        (tentative_g + self.heuristic_weight * h_val, tentative_g, next(counter), next_mask),
                    )

        return PlanResult(
            success=False,
            actions=[],
            planning_time_ms=(time.perf_counter() - t0) * 1000.0,
            nodes_expanded=nodes_expanded,
            relevant_objects=rel_names,
            initial_state=init_state,
            message=f"A* search exhausted ({nodes_expanded} expansions)",
        )


# ---------------------------------------------------------------------------
# Continuous Online Execution Monitor & Real-Time Recovery (SymSkill Alg. 1)
# ---------------------------------------------------------------------------

class RecoveryAction(StrEnum):
    NONE = "NONE"
    ADVANCE = "ADVANCE"
    GOAL_REACHED = "GOAL_REACHED"
    REPLAN_SYMBOLIC = "REPLAN_SYMBOLIC"
    RESAMPLE_PREV_SKILL = "RESAMPLE_PREV_SKILL"
    RESAMPLE_CURR_SKILL = "RESAMPLE_CURR_SKILL"
    FAILED = "FAILED"


@dataclass
class MonitorDecision:
    recovery: RecoveryAction
    active_action: GroundedAction | None
    step_idx: int
    total_steps: int
    replan_count: int
    reason: str = ""
    violated_atoms: list[Atom] = field(default_factory=list)
    resampled_attractor: tuple[np.ndarray, np.ndarray] | None = None
    replan_ms: float = 0.0


class ExecutionMonitor:
    """Real-time continuous monitor implementing SymSkill Algorithm 1 (Appendix I).

    Tracks active plan execution, checks `maintain` predicates every tick, checks effect
    satisfaction upon skill convergence, handles timeouts, and performs instant `<10 ms`
    symbolic replanning + Gaussian attractor resampling (`f' = T_sample f`) on failure.
    """

    def __init__(
        self,
        planner: SymbolicPlanner,
        skill_timeout_s: float = 12.0,
        max_replans: int = 20,
        maintain_grace_s: float = 0.35,
        rng_seed: int = 0,
    ) -> None:
        self.planner = planner
        self.evaluator = planner.evaluator
        self.skill_timeout_s = skill_timeout_s
        self.max_replans = max_replans
        self.maintain_grace_s = maintain_grace_s
        self.rng = np.random.default_rng(rng_seed)

        self.goal: SymbolicGoal | None = None
        self.goal_atoms: frozenset[Atom] = frozenset()
        self.plan_actions: list[GroundedAction] = []
        self.current_idx: int = 0
        self.replan_count: int = 0
        self.fail_memory: dict[str, int] = {}
        self.step_start_time: float = 0.0
        self.goal_start_time: float = 0.0
        self.last_plan_ms: float = 0.0
        self.last_precision: float = 0.0
        self.last_score: float = 0.0
        self.state_label: str = "IDLE"
        self.last_message: str = ""

    @property
    def active_action(self) -> GroundedAction | None:
        if 0 <= self.current_idx < len(self.plan_actions):
            return self.plan_actions[self.current_idx]
        return None

    def set_goal(
        self,
        goal: SymbolicGoal | Sequence[Atom],
        scene_belief: SceneBelief | dict[str, Any],
        now: float | None = None,
    ) -> PlanResult:
        """Install a new symbolic goal and compute the initial A* plan."""
        if isinstance(goal, SymbolicGoal):
            self.goal = goal
            self.goal_atoms = frozenset(tuple(a) for a in goal.target_atoms)
        else:
            atoms_list = [tuple(a) for a in goal]
            self.goal = SymbolicGoal(raw_text=" ".join(str(a) for a in atoms_list), target_atoms=atoms_list)
            self.goal_atoms = frozenset(atoms_list)

        self.replan_count = 0
        self.fail_memory.clear()
        self.current_idx = 0
        self.step_start_time = time.perf_counter() if now is None else float(now)
        self.goal_start_time = self.step_start_time
        self.last_precision = 0.0
        self.last_score = 0.0

        res = self.planner.plan(scene_belief, self.goal)
        self.last_plan_ms = res.planning_time_ms
        if res.success:
            self.plan_actions = res.actions
            self.state_label = "SUCCEEDED" if not res.actions else "EXECUTING"
            self.last_message = res.message
        else:
            self.plan_actions = []
            self.state_label = "FAILED"
            self.last_message = res.message
        return res

    def _trigger_replan(
        self,
        scene_belief: SceneBelief | dict[str, Any],
        recovery: RecoveryAction,
        failed_sig: str | None,
        violated: list[Atom],
        reason: str,
        now: float,
    ) -> MonitorDecision:
        if failed_sig is not None:
            self.fail_memory[failed_sig] = self.fail_memory.get(failed_sig, 0) + 1
        self.replan_count += 1

        if self.replan_count > self.max_replans or self.goal is None:
            self.state_label = "FAILED"
            self.last_message = f"Exceeded max replans ({self.max_replans}): {reason}"
            return MonitorDecision(
                recovery=RecoveryAction.FAILED,
                active_action=None,
                step_idx=self.current_idx,
                total_steps=len(self.plan_actions),
                replan_count=self.replan_count,
                reason=self.last_message,
                violated_atoms=violated,
            )

        res = self.planner.plan(scene_belief, self.goal)
        self.last_plan_ms = res.planning_time_ms
        if not res.success:
            self.plan_actions = []
            self.state_label = "FAILED"
            self.last_message = f"Replan failed: {res.message}"
            return MonitorDecision(
                recovery=RecoveryAction.FAILED,
                active_action=None,
                step_idx=0,
                total_steps=0,
                replan_count=self.replan_count,
                reason=self.last_message,
                violated_atoms=violated,
                replan_ms=res.planning_time_ms,
            )

        self.plan_actions = res.actions
        self.current_idx = 0
        self.step_start_time = now

        if not self.plan_actions:
            self.state_label = "SUCCEEDED"
            self.last_message = "Goal satisfied after replan"
            return MonitorDecision(
                recovery=RecoveryAction.GOAL_REACHED,
                active_action=None,
                step_idx=0,
                total_steps=0,
                replan_count=self.replan_count,
                reason=self.last_message,
                replan_ms=res.planning_time_ms,
            )

        # SymSkill Algorithm 1 Line 8-9: if the newly active action is in fail_memory,
        # resample its attractor from its effect distribution!
        new_act = self.plan_actions[0]
        resampled: tuple[np.ndarray, np.ndarray] | None = None
        if new_act.signature in self.fail_memory or recovery in (
            RecoveryAction.RESAMPLE_CURR_SKILL,
            RecoveryAction.RESAMPLE_PREV_SKILL,
        ):
            fail_n = self.fail_memory.get(new_act.signature, 1)
            scale = min(1.2, 0.55 + 0.15 * fail_n)
            resampled = new_act.resample_attractor(self.evaluator, rng=self.rng, scale=scale)

        self.state_label = "RECOVERING"
        self.last_message = f"{recovery.value}: {reason} -> replanned {len(self.plan_actions)} steps"
        return MonitorDecision(
            recovery=recovery,
            active_action=new_act,
            step_idx=0,
            total_steps=len(self.plan_actions),
            replan_count=self.replan_count,
            reason=self.last_message,
            violated_atoms=violated,
            resampled_attractor=resampled,
            replan_ms=res.planning_time_ms,
        )

    def update(
        self,
        scene_belief: SceneBelief | dict[str, Any],
        current_vel: np.ndarray | None = None,
        now: float | None = None,
    ) -> MonitorDecision:
        """Evaluate monitor once per tick (20-30 Hz) without blocking control."""
        t_now = time.perf_counter() if now is None else float(now)

        if self.goal is None:
            return MonitorDecision(
                recovery=RecoveryAction.NONE,
                active_action=None,
                step_idx=0,
                total_steps=0,
                replan_count=self.replan_count,
                reason="No active goal",
            )

        # 1. Check if full goal is already satisfied
        if self.goal_atoms and all(self.evaluator.check_atom(g, scene_belief) for g in self.goal_atoms):
            self.state_label = "SUCCEEDED"
            self.last_message = "Goal achieved"
            return MonitorDecision(
                recovery=RecoveryAction.GOAL_REACHED,
                active_action=None,
                step_idx=len(self.plan_actions),
                total_steps=len(self.plan_actions),
                replan_count=self.replan_count,
                reason="All goal atoms satisfied",
            )

        act = self.active_action
        if act is None:
            return self._trigger_replan(
                scene_belief,
                RecoveryAction.REPLAN_SYMBOLIC,
                failed_sig=None,
                violated=[],
                reason="Plan exhausted before goal satisfied",
                now=t_now,
            )

        elapsed = t_now - self.step_start_time
        converged = act.is_converged(scene_belief, v_world=current_vel)

        # 2. Check post-effect satisfaction first if converged (or if effects already achieved!)
        missing_add = [a for a in act.add if not self.evaluator.check_atom(a, scene_belief)]
        remaining_del = [a for a in act.delete if self.evaluator.check_atom(a, scene_belief)]
        effects_satisfied = (len(missing_add) == 0) and (len(remaining_del) == 0)

        if converged or (effects_satisfied and elapsed >= 0.15):
            if effects_satisfied:
                self.current_idx += 1
                self.step_start_time = t_now
                next_act = self.active_action
                resampled = None
                if next_act is not None and next_act.signature in self.fail_memory:
                    resampled = next_act.resample_attractor(self.evaluator, rng=self.rng)
                if next_act is None:
                    # Check if overall goal is now satisfied
                    if all(self.evaluator.check_atom(g, scene_belief) for g in self.goal_atoms):
                        self.state_label = "SUCCEEDED"
                        self.last_message = "Plan completed and goal satisfied"
                        return MonitorDecision(
                            recovery=RecoveryAction.GOAL_REACHED,
                            active_action=None,
                            step_idx=self.current_idx,
                            total_steps=len(self.plan_actions),
                            replan_count=self.replan_count,
                            reason=self.last_message,
                        )
                    return self._trigger_replan(
                        scene_belief,
                        RecoveryAction.REPLAN_SYMBOLIC,
                        failed_sig=act.signature,
                        violated=[g for g in self.goal_atoms if not self.evaluator.check_atom(g, scene_belief)],
                        reason="Final step finished but goal atoms unmet",
                        now=t_now,
                    )
                self.state_label = "EXECUTING"
                self.last_message = f"Advanced to {next_act.signature}"
                return MonitorDecision(
                    recovery=RecoveryAction.ADVANCE,
                    active_action=next_act,
                    step_idx=self.current_idx,
                    total_steps=len(self.plan_actions),
                    replan_count=self.replan_count,
                    reason=self.last_message,
                    resampled_attractor=resampled,
                )

            # Converged without achieving expected effects -> SymSkill Alg. 1 Line 17-19
            if converged:
                return self._trigger_replan(
                    scene_belief,
                    RecoveryAction.RESAMPLE_CURR_SKILL,
                    failed_sig=act.signature,
                    violated=missing_add + remaining_del,
                    reason=f"Skill {act.signature} converged without satisfying effects",
                    now=t_now,
                )

        # 3. Monitor maintain predicates throughout execution (SymSkill Alg. 1 Line 13 & 25)
        # Apply a brief grace period at step start for gripper state transition settling
        if elapsed >= self.maintain_grace_s:
            # Skip maintain check right at the release zone of a Place skill when gripper is intentionally opening
            ee_pose = scene_belief["ee_pose"] if isinstance(scene_belief, dict) else scene_belief.ee_pose
            ref_pose = act.get_ref_pose(scene_belief)
            ee_rel = ee_pose.relative_to(ref_pose) if isinstance(ee_pose, PoseSE3) else None
            att_p, _ = act.skill.active_attractor
            near_release = (
                act.operator.op_kind in ("motion", "precision_seat")
                and ee_rel is not None
                and float(np.linalg.norm(ee_rel.pos - att_p)) < 0.032
            )
            near_grasp = (
                act.operator.op_kind == "premotion"
                and ee_rel is not None
                and float(np.linalg.norm(ee_rel.pos - att_p)) < 0.032
            )
            if not near_release and not near_grasp:
                violated_mnt = [a for a in act.maintain if not self.evaluator.check_atom(a, scene_belief)]
                if violated_mnt:
                    prev_sig = self.plan_actions[self.current_idx - 1].signature if self.current_idx > 0 else act.signature
                    return self._trigger_replan(
                        scene_belief,
                        RecoveryAction.RESAMPLE_PREV_SKILL,
                        failed_sig=prev_sig,
                        violated=violated_mnt,
                        reason=f"Maintain predicate violated during {act.signature}: {violated_mnt}",
                        now=t_now,
                    )

        # 4. Timeout check
        if elapsed > self.skill_timeout_s:
            return self._trigger_replan(
                scene_belief,
                RecoveryAction.RESAMPLE_CURR_SKILL,
                failed_sig=act.signature,
                violated=missing_add,
                reason=f"Skill {act.signature} timed out after {elapsed:.1f}s",
                now=t_now,
            )

        self.state_label = "EXECUTING"
        return MonitorDecision(
            recovery=RecoveryAction.NONE,
            active_action=act,
            step_idx=self.current_idx,
            total_steps=len(self.plan_actions),
            replan_count=self.replan_count,
            reason=f"Executing {act.signature}",
        )

    def to_plan_status(
        self,
        vlm_backend: str = "",
        scene_belief: SceneBelief | dict[str, Any] | None = None,
        now: float | None = None,
    ) -> PlanStatus:
        act = self.active_action
        t_now = time.perf_counter() if now is None else float(now)
        elapsed_s = max(0.0, t_now - self.goal_start_time) if self.goal is not None else 0.0
        prec = self.last_precision
        score = self.last_score
        if scene_belief is not None and self.goal is not None:
            prec = compute_seating_precision(scene_belief, self.goal, evaluator=self.evaluator)
            finished = self.state_label == "SUCCEEDED"
            score = compute_competition_score(
                finished=finished,
                precision=prec,
                elapsed_s=elapsed_s,
                partial_progress=prec,
            )
            self.last_precision = prec
            self.last_score = score
        return PlanStatus(
            goal_text=self.goal.raw_text if self.goal else "",
            goal_atoms=self.goal.format_atoms() if self.goal else [],
            plan_steps=[a.signature for a in self.plan_actions],
            current_step_idx=self.current_idx,
            active_skill=act.signature if act else ("DONE" if self.state_label == "SUCCEEDED" else "IDLE"),
            replan_count=self.replan_count,
            state=self.state_label,
            plan_ms=self.last_plan_ms,
            vlm_backend=vlm_backend,
            message=self.last_message,
            elapsed_s=elapsed_s,
            precision=prec,
            competition_score=score,
        )
