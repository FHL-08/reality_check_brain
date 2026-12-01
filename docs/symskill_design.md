# SymSkill on the UR12e fastener cell — design, provenance and results

Track C (skill learning). Genuine symbol-and-skill co-invention after SymSkill (arXiv:2510.01661):
predicates and operators are invented from demonstrations, every skill is a Lyapunov-certified SE(3)
LPV-DS, and one planner/executor loop replans from the belief. Numbers in this document are measured;
the commands that produced them are listed at the end.

## 1. What is learned, what is given

| Given (physical data or method) | Learned from demonstrations |
|---|---|
| Part and fixture meshes, kit manifest, cell survey (`cell.json`) | Gripper free/blocked model, settle time, per-recording noise floors (segmentation) |
| Mesh symmetry groups, *measured* from the meshes (`symmetry.py`) | Relation predicates `R<k>(?o, ?r)` (relative-pose clusters) |
| UR12e kinematics (URDF/DH), the engine's published robot limits | Grasp-mode predicates `H<k>(?o)` and the hand-free predicate `F0()` |
| Task goal (part → seat / on / pose) from the task spec | Operators: parameters, typed classes, pre/add/delete (consensus) |
| Numerical constants of the method (below) | One SE(3) LPV-DS per operator (GMM gating, P, A_k, B_k), its time scale, end-pose covariance, retreat skill, gripper commands, world approach axis |

Constants of the method (not task tuning; each is a statistical or numerical convention):
`CHI2_GATE = 0.99` (predicate membership quantile), `BIC_MAX_K = 16` (mixture search bound),
`MIN_SUPPORT = 3` (a predicate needs 3 observations), `CONSENSUS = 0.5` (strict majority),
`EPS = 1e-3` (strictness of the Lyapunov LMIs), `CONVERGED_POS/ANG = 2 mm / 0.02 rad` (servo resolution
floor of skill convergence), 3-sigma/MAD noise floors in segmentation. Robot limits used by the
resolved-rate layer (0.04 rad/step, 0.4 m/s flange, safety planes, J1/J3) are the engine's published
limits with a margin.

No predicate, operator, seat or object role is named anywhere in `brain/symskill`. Names are automatic
(`R17`, `H3`, `place122`); a VLM may label them afterwards but never drives semantics.

## 2. Ground truth — exactly where

* Offline demo generation (`teacher.py`) reads simulator state as labels: part/fixture poses, seat targets
  (`env.seated_pose`), compiled collision geometry and contacts in a scratch `MjData` (collision oracle),
  and the engine's success/protective-stop verdict. Every motion goes through `env.step`; nothing is
  teleported, welded or attached. Teacher phase labels are stored in `meta` for evaluation only.
* Runtime (`scene.py`, `executor.py`): the only simulator access is `scene.sim_scene`, the **perception
  stand-in**: true part/fixture poses with zero covariance, emitted as the scene-contract fields of Track A
  (`SceneObject{id,type_id,pose,pose_covariance,class_distribution,symmetry_modes}`, `TablePlane`). Swapping
  in Track A's `ViabilityScene` needs no code change.
* Goal: the task spec's goal, mapped onto invented atoms by seating the goal parts in a separate nominal goal
  scene (`executor.goal_atoms`) and classifying with the learning code. This is the task definition, not
  the live state.

## 3. Mapping to the paper

| SymSkill | Here |
|---|---|
| Segmentation at gripper events | `segmentation.GripperModel/segment` (GMM on stationary residual open−cmd, BIC, per-recording noise floors; blocking only above the free mean) + TCP-height apex split of retreat/approach (`learn.episode_events`) |
| Reference object | the supporting surface of the manipulated part at each boundary (nearest supporting surface among every tracked object and the table plane: `segmentation.support_poses`) — the paper's spatial-proximity reference |
| Predicate invention | relative poses at boundaries → symmetry-canonical features (`invention.rel_feature`) → full-covariance GMM, BIC (`invention.mixture_clusters`), pooled within-cluster variance floor |
| Operators | pick (approach start → part in transit) and place (in transit → released and settled) instances, grouped by their lifted effects; pre = atoms in > 50 % of instances (`learn.induce_operators`) |
| Skills | `lpv_ds.SE3LPVDS`: BIC-GMM gating, P from the P-QLF program, A_k/B_k by SDP under A_kᵀP+PA_k ≼ −εI, B_k+B_kᵀ ≼ −εI; certificate recomputed by `lpv_ds.certify` |
| Planning | `planner.plan`: A* with the FF delete-relaxation heuristic over grounded invented operators |
| Execution + replanning | `executor.Executor.run`: perceive → abstract state → plan → first operator's skills → perceive → replan (no recovery modes) |

Skill frames (`skills.py`, identical in learning and execution): approach = TCP in the canonical frame of the
part to grasp; lift/retreat = TCP displacement from the grasp/release pose; transport = the held part in the
reference object's frame (or a table-plane frame anchored under the part). Clearance is whatever the
demonstrations did; the resolved-rate layer only enforces the robot's limits and hands a blocked skill back
to the planner (the certified V must decrease; if it does not over one gripper-settle window, the skill
returns and the loop replans).

## 4. Rate independence and the sim interface

The skills are rate-independent. Each skill is a continuous-time SE(3) vector field
(`lpv_ds.SE3LPVDS`): it is fitted from timestamped demonstrations (velocities from timestamps, so
20 Hz real data and any other sampling fit the same way; `tests/symskill/test_lpv_ds.py::
test_fit_is_rate_independent`), certified in continuous time (A_kᵀP+PA_k ≼ −εI, B_k+B_kᵀ ≼ −εI), and
its learned time scale comes from adaptive ODE rollouts. No skill, executor or teacher code
contains a control period or a per-step limit. Audit (2026-12-01, `grep` over `brain/symskill`
for periods, step clamps and sample counts outside `sim_interface.py`/`isaac_cell.py`): two
couplings were left in the teacher and are fixed: the recorded episode's rate was the literal
`fps=20.0` (now `1 / sim.PERIOD`, stored as `meta.sample_period_s`), and "the gripper has stopped
moving" was a per-sample threshold (5e-4 between consecutive samples, i.e. a 25x looser criterion
at 500 Hz) and is now a rate on the interface clock (`GRIP_STILL_RATE = 0.01 /s`, identical at
20 Hz). `tests/symskill/test_teacher.py::test_gripper_settle_wait_is_rate_independent` runs the
same first-order gripper at 20 Hz and 500 Hz; with the per-sample threshold re-injected it fails
(the 500 Hz wait ends 1.02 s early). Remaining rate-like constants are geometric resolutions of
the teacher's planner (`CART_STEP` 2 mm, `RRT_STEP` 0.2 rad, `EDGE_RES`), not control periods.

`brain/symskill/sim_interface.py` is the only module that knows a simulator's rate and per-step
limits. `ServoAdapter.advance` integrates the field exactly over the adapter's own period
(`SE3LPVDS.flow`, LSODA), maps the integrated controlled-frame pose to a TCP target and moves the
joints there by one damped-least-squares step, clamped by the simulator's per-step joint limit and
2/3 of the robot's flange-speed stop, and admitted only inside the safety box and J1/J3 ranges
(URDF link chain). `ServoAdapter.play` samples the teacher's timed joint trajectories
(`teacher.time_parameterize`: seconds, rad/s, m/s) at the adapter period and dilates time where
the per-step clamp would cut the path. `EngineAdapter` drives the a4979fc engine at its 20 Hz;
`isaac_cell.IsaacAdapter` drives the Isaac twin with the twin's own period and clamp. Track B's
2 ms UR servo driver replaces the adapter by implementing the same interface (`advance`, `play`,
`hold`, `q`, `gripper`, `time`, `scene`); nothing above it changes. All execution results below
were produced through these adapters.

## 5. Results

All numbers below are measured on library `out/symskill_library/library.pkl` (relearned 2026-11-30
22:30 from the cached extraction; its invention report is identical to the 22:13 build) and the
executor at commit 9620443 or later. MuJoCo = a4979fc engine with protective stops enforced
(`RC_SAFETY_STOP=enforce`); a protective stop is a failure. Object poses at runtime come from the
**sim perception stand-in** (`scene.sim_scene`: true poses, zero covariance, scene-contract fields),
not from real perception.

### 5.1 C1 demonstrations

| | |
|---|---|
| teacher jobs (primitive × part × posture × fixture pose × seed) | 1918 |
| engine-verified, stop-free, kept | **1668** (87 %) |
| protective stops (discarded) | 20 |
| real teleop episodes imported (same `Episode` format) | 90 (22,410 frames, 20 Hz) |

Per primitive (ok / n): bolt lying→tray 449/450, bolt standing→tray 126/126, bolt leaning→tray
124/124, bolt lying→bore 136/165, bolt standing→bore 7/11, bolt leaning→bore 24/24, bolt
lying→bore over washer 18/38, bolt lying→tray standing 14/27, nut lying→pocket 176/177, nut
on-edge→pocket 9/23, nut lying→tray 280/307, nut on-edge→tray 132/133, washer lying→bore 198/278,
washer lying→onto standing bolt 33/80, washer lying→tray 60/60. Per part the generator is weakest on
washer_m20 (1/120) and nut_m12 (12/40): the dominant teacher failure is "part not in hand after
lift" (pad friction on thin parts), then "released but not seated". Full table:
`out/symskill_stats/sim_demos_summary.json`.

### 5.2 C2 invented vocabulary

1668 sim + 90 real episodes → 2048 gripper events (segmentation vs the teacher's own phase labels:
grasp median error 0 frames / p95 0, release median −1 / p95 1; 2 missed, 44 extra events) →
3975 operator instances →

| | total | sim-only | real-only | real + sim |
|---|---|---|---|---|
| relation predicates `R<k>(?o, ?r)` | 68 | 54 | 9 | 5 |
| grasp-mode predicates `H<k>(?o)` | 23 | | | |
| operators (96 pick, 140 place), each with a certified LPV-DS | 236 (+4 unfit: < 3 trajectories) | 194 | 35 | 7 |

Every fitted skill passes the recomputed certificate (max eig of A_kᵀP+PA_k and B_k+B_kᵀ < 0,
P ≻ 0). Examples (all names automatic; means are the symmetry-canonical relative position in m):

| predicate | symmetry | reference | classes | n | sources |
|---|---|---|---|---|---|
| R15 | C6+flip | table | nut_m30 | 440 | sim |
| R47 | SO2 | table | bolt_m16x50 | 351 | sim |
| R30 | SO2 | fixture | bolt_m16x50, m24x70, m30x100 | 170 | sim |
| R58 | SO2+flip | fixture | washer_m33 | 161 | sim |
| R0 | C6+flip | fixture | nut_m24, m30, m36 | 153 | sim 151, real 2 |

| operator | pre | add | del | n | sources |
|---|---|---|---|---|---|
| pick0(?o:bolt_m30x100, ?r:table) | F0(), R46(?o,?r) | H12(?o) | F0(), R46(?o,?r) | 172 | sim |
| pick1(?o:bolt_m16x50/m30x100, ?r:table) | F0(), R46(?o,?r) | H14(?o) | F0(), R46(?o,?r) | 162 | sim 155, real 7 |
| place96(?o:bolt_*, ?r:fixture) | H15(?o) | F0(), R30(?o,?r) | H15(?o) | 97 | sim |
| pick5(?o:washer_m33, ?r:table) | F0(), R62(?o,?r) | H17(?o) | F0(), R62(?o,?r) | 81 | sim 78, real 3 |

Real data supports 42 operators: 7 shared with sim (pick1, pick4, pick5, pick7, pick40, pick45,
place123: picks of bolts, nuts and the M33 washer from the table and a bolt place) and 35 real-only
(mostly nut_m30/nut_m24/bolt_m16x50 picks and places with 1–21 instances). The fixture-seat
relations (bolt in bore R30, washer over bore R58, nut in pocket except R0's 2 real instances)
are sim-only. Real object tracks are **proprioceptive estimates with covariance**
(`real_tracks.py`: class from the holding opening, pose = TCP ∘ most frequent grasp mode, fixture
at the survey pose), because Track A's multi-camera perception does not yet run on the real
recordings. Their covariance is carried into the relation records; its effect is visible: real
instances mostly form their own clusters (real-only predicates/operators) instead of joining the
sim clusters.

Observation: table relations are per size (R15 nut_m30, R16 nut_m24, …) — the canonical relative
pose includes the part's height, so "lying on the table" does not generalise across sizes; fixture
relations do merge sizes (R30, R0).

### 5.3 C3 task execution in MuJoCo (planner + learned skills through `EngineAdapter`)

Splits: `task_split.py` over the allowed specs (engine tasks + cleaned suite; train = 48 specs —
engine bolt_to_tray, tier_s1–s9, a1–a4, jm_01–04, b1, b2, c3, c4 — on which the teacher generated
demos with seeds ≥ 0; held-out = the other 127, never used for demos). Evaluation seeds 1000–1002.
Rate-independent skills executed through the 20 Hz `EngineAdapter`. Numbers are from the run of
2026-12-01 (`eval_{heldout,train}_v2.jsonl`, local, `scripts/symskill_eval_scenarios.py --split`)
with the deterministic planner (§5.5 item 2).

| split | runs | **task success** | protective stops | goal not expressible in the vocabulary | crashes |
|---|---|---|---|---|---|
| held-out | 381 | **35 (9.2 %)**; 21/127 tasks ≥ 1 seed | 33 | 38 | 0 |
| train | 144 | **24 (16.7 %)**; 16/48 tasks ≥ 1 seed | 6 | 12 | 0 |

Failure modes (held-out): "no plan from the current belief" 163, budget 150, protective stop 33.
Skill outcomes (held-out, all attempts incl. replans): pick approach converged 276 / did not
converge 2077 / grasp pose unreachable 77; place transport converged 69 / did not 157 / release
pose unreachable 26. Add effects observed after a converged skill: pick 122/276, place 40/69.
By operator support (held-out attempts / skill converged / effects observed): real+sim 348/66/32,
sim-only 2063/246/138, **real-only 271/33/0** (train: 191/43/0) — real-only skills never produce
their effect in sim.

The previous measurement of the same library on Modal (planner with process-dependent tie-breaking,
2026-12-01 03:40, `eval_{heldout,train}.jsonl`) gave 34/381 and 24/144; the 101-scenario subset of
§5.4 gave 10 then and 9 now. The difference is which of several equal-cost plans was executed.

### 5.4 Isaac PhysX cross-validation

ISAAC_PLACEHOLDER

### 5.5 Diagnosed problems

Fixed in this round (each with a test that fails when the defect is re-injected):

1. **Executor spin (fixed, 9620443).** An action that fails before moving the robot ("grasp/release
   pose unreachable") left the belief unchanged, so the planner returned it again at the same sim
   instant forever (Modal jobs ran to the 3600 s timeout). The outcome is now part of the belief: a
   grounded action that could not start is excluded from planning until the abstract state changes.
   Test + injected defect: `tests/symskill/test_executor_loop.py`.
2. **Planner results depended on the process (fixed, 063e439).** The FF heuristic iterated the goal
   and each precondition as Python sets, whose order follows string hashing (`PYTHONHASHSEED`
   differs per process), so equal-cost plans were broken differently run to run (nc_b5 seed 1000:
   pick25→place130 in 3 of 4 hash seeds, pick65→place97 in the fourth). Relaxed-plan extraction now
   runs in sorted order. Test + injected defect: `tests/symskill/test_planner.py::
   test_plan_is_independent_of_string_hashing` (8 hash seeds, 1 plan; unsorted: 2 plans).
3. **Teacher rate couplings (fixed, 78d551b)**: §4.
4. **Isaac twin without the robot's gravity compensation (fixed)**: §5.4.

Open:

5. **Pick approaches stall against the table** (the dominant failure in both simulators). Traced on
   jm_07_short_bolt_stand_tray seed 1001 (pick10, bolt_m16x50 lying): V falls 0.38 → 0.004 in 12 s,
   then the finger rests on the table (MuJoCo contact `world | left_follower`) 7.3 cm / 0.21 rad from
   the attractor while the field still commands 4 cm/s; no limit rejection. The learned field
   converges along a path that descends before it is over the grasp; demonstrations come down from
   above. With the hand-coded clearance envelope removed (owner rule), nothing in the field or the
   servo encodes "stay above the table until over the part". pick10's demonstrated end-pose spread
   is 10 cm / 1.87 rad: one attractor averages grasps along the shaft, so the attractor is not a
   tight grasp pose. Fix directions: clearance as a learned constraint (from the demonstrated
   height-vs-progress envelope) in Track B's controller constraint set; split operators by grasp
   position along SO2 axes (or make the attractor conditional on the start), rather than one mean.
6. **Operators with almost no support are planned like any other.** Real-only operators never
   produce their effect in sim (0 effects in 271 held-out attempts), and sim operators invented
   from 1–2 instances (pick87, pick73) are planned dozens of times and never converge. The planner
   treats all operators as equal-cost; operator support (n, sources, end-pose spread) should enter
   the cost or the belief.
7. **Goals the vocabulary cannot express, or expresses too coarsely.** 38 held-out / 12 train runs
   have goals no invented relation describes (e.g. bolt standing on the table, small washer on
   bolt): no demonstrations of those end relations. Conversely, in 4 of the 101 cross-validation
   scenarios (hv_14_washer_on_m24_bolt, nc_b6_middle_bolt_tray, w_24_w16_on_m16_bolt,
   w_49_near_robot_bolt_tray) the goal atoms already hold in the start state in both simulators
   while the engine's checker says the task is not done: the invented relation is wider than the
   task's goal region.
8. **Execution depends on the servo's actuation.** The skills are kinematic fields; the adapter
   re-anchors the servo target at the measured joint position every period, so any steady tracking
   error (sag, an unmodelled payload) becomes drift. §5.4 shows this with gravity; Track B's 500 Hz
   driver must hold the commanded pose (gravity and payload compensation) for the skills to apply.
9. Real perception: proprioceptive tracks only; Track A perception on the real videos is needed
   before real data can join the sim clusters.
10. The vocabulary contains one spurious grasp mode, H0 on the fixture (3 instances, used by no
    operator): a grasp event where the nearest tracked object was the fixture.

## 6. Reproduce

```sh
cd <worktree>
# C1 demonstrations (Modal CPU fan-out), pull, summarise
uv run --with modal python -m modal run scripts/modal_symskill_demos.py --seeds 0-39
uv run --with modal python -m modal volume get symskill-data sim out/symskill_episodes/ --force
python3 scripts/symskill_demo_stats.py
# real episodes: import, proprioceptive tracks
PYTHONPATH=. uv run python scripts/symskill_import_real.py
PYTHONPATH=. uv run python scripts/symskill_real_tracks.py
# C2 co-invention (sim + real)
PYTHONPATH=. uv run python scripts/symskill_learn.py --workers 4   # --reuse-extract skips extraction
# C3 MuJoCo evaluation: Modal (resumable), or locally in 2 shards
bash scripts/symskill_eval_until_done.sh heldout 1000-1002 381
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --split heldout --out out/symskill_stats/rerun/heldout_0.jsonl --shard 0/2
# Isaac cross-validation scenarios (engine resets of the held-out specs, seed 1000)
uv run --with modal python -m modal run scripts/modal_symskill_eval.py --split heldout --seeds 1000 --scenarios
# MuJoCo side of the same scenarios, and the actuation counterfactuals
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --out out/symskill_stats/mujoco_paired.jsonl
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --isaac-actuation --out out/symskill_stats/mujoco_isaac_actuation.jsonl
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --isaac-actuation --keep-gravcomp --out out/symskill_stats/mujoco_isaac_gains_gravcomp.jsonl
# Isaac: Modal GPU, or locally with Isaac Sim 6.2 pip in its own venv (one headless instance)
uv run --with modal python -m modal run scripts/modal_symskill_isaac.py::main
uv venv --python 3.12 ~/isaacsim62/venv && uv pip install --python ~/isaacsim62/venv/bin/python \
    'isaacsim[all,extscache]==6.2.0.0' --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
uv run --with modal python -m modal volume get rcb-assets robot/ur_description assets/robot/
uv run --with modal python -m modal volume get rcb-assets robot/ros2_robotiq_gripper assets/robot/
uv run --with modal python scripts/modal_symskill_isaac.py --python ~/isaacsim62/venv/bin/python --out out/symskill_stats/isaac_eval_local.jsonl
uv run --with modal python scripts/modal_symskill_isaac.py --python ~/isaacsim62/venv/bin/python --diag gp_10_nut_m24_tray_m36_pocket,nc_b5_smallest_bolt_tray
# pairing and tables
python3 scripts/symskill_eval_summary.py out/symskill_stats/mujoco_paired.jsonl --isaac out/symskill_stats/isaac_eval_local.jsonl --markdown
# tests
PYTHONPATH=. uv run python -m pytest -q tests/symskill
```
