"""Three-loop non-blocking autonomous manipulation runtime (Text-to-SymSkill + Multi-Cam + VPP-TC).

Decoupled real-time architecture so the UR12e + Robotiq 2F-140 NEVER jitters or "stops to think":
1. Fast Control Loop (200-240 Hz):
   - Reads live `RobotState` (`q, q_dot, ee_pose, gripper_norm`).
   - Evaluates the active SymSkill SE(3) LPV-DS skill at full control rate using live `ee_pose`
     and the latest tracked object poses in `SceneBelief`.
   - Applies smooth C1 raised-cosine velocity & gripper blending across skill transitions plus
     low-pass twist filtering so skill handoffs and replans produce zero velocity/jerk spikes.
   - Filters twist through `VPPController` (VPP-VC / VPP-TC) enforcing `V_jnt`, learned `V_sca`
     Transformer, and whole-body Bernstein-SDF `V_eca` constraints via OSQP/Clarabel QP.
   - Sends smooth commands to `PyBulletSimAdapter` at 240 Hz.
2. Mid-Rate Perception + Monitoring Loop (20-30 Hz):
   - Seamless toggle between real multi-camera RGB-D perception (`"multicam"`, Overhead + Wrist
     cameras, `apriltags_allowed=False` default) and simulator ground-truth debug (`"sim_debug"`).
   - Updates `SceneBelief` (with occlusion-resilient in-hand kinematic propagation when holding).
   - Polls async VLM grounding results and invokes `<10 ms` A* planning (`ExecutionMonitor.set_goal`).
   - Runs continuous `ExecutionMonitor.update()` to monitor `maintain`/effects and trigger `<10 ms`
     symbolic replanning & Gaussian attractor resampling on failures/disturbances.
3. Async VLM Goal-Grounder Worker:
   - Accepts arbitrary natural-language prompts at ANY time (including mid-motion) via `submit_goal()`
     in `<1 ms` without ever blocking control, perception, or studio rendering.
"""
from __future__ import annotations

import base64
import io
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from brain.control.dq_kinematics import UR12eDQKinematics
from brain.control.viability_models import DEFAULT_SCA_MODEL_PATH, DEFAULT_SDF_MODEL_PATH
from brain.control.vpp_controller import VPPCommand, VPPConfig, VPPController
from brain.perception import MultiCameraRig, MultiCamPerception, PyBulletCameraSim
from brain.runtime.domain_randomizer import (
    CompetitionTaskSpec,
    DomainRandConfig,
    apply_domain_randomization,
    render_goal_scene,
    sample_domain_randomization,
)
from brain.runtime.sim_adapter import PyBulletSimAdapter
from brain.symskill import (
    ExecutionMonitor,
    GroundedAction,
    MonitorDecision,
    RecoveryAction,
    SymbolicPlanner,
    SymSkillLibrary,
)
from brain.types import (
    FIXTURE_SLOTS,
    TCP_OFFSET_IN_TOOL0,
    DetectedObject,
    Obstacle3D,
    PlanStatus,
    PoseSE3,
    RobotState,
    SafetyStatus,
    SceneBelief,
    SymbolicGoal,
    TwistCommand,
    compute_competition_score,
)
from brain.vlm import (
    DEFAULT_AVAILABLE_PREDICATES,
    AsyncGoalGrounder,
    GroundingJob,
    VLMBackend,
    create_vlm_backend,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SYMSKILL_LIB_PATH = REPO_ROOT / "assets" / "models" / "symskill_library.pkl"


@dataclass
class PipelineConfig:
    """Configuration for `AutonomousPipeline`."""

    control_hz: float = 240.0
    perception_hz: float = 25.0
    control_mode: Literal["velocity", "torque"] = "velocity"
    perception_mode: Literal["multicam", "sim_debug"] = "multicam"
    apriltags_allowed: bool = False
    use_wrist_icp: bool = True
    overhead_res: tuple[int, int] = (320, 240)
    wrist_res: tuple[int, int] = (320, 240)

    # Smoothness & blending parameters (eliminates skill-transition jitter)
    transition_blend_s: float = 0.10
    twist_lpf_tau_s: float = 0.012
    max_gripper_rate: float = 9.0  # norm units / sec (matches Robotiq 2F-140 physical stroke speed)

    # Model paths & backends
    symskill_library_path: Path = DEFAULT_SYMSKILL_LIB_PATH
    sca_model_path: Path = DEFAULT_SCA_MODEL_PATH
    sdf_model_path: Path = DEFAULT_SDF_MODEL_PATH
    vlm_backend: str | None = None  # None -> auto-select via env/availability; or "local_parser", "hf_local", etc.
    vlm_model_id: str | None = None

    # Safety & monitoring tuning
    enable_sca: bool = True
    enable_eca: bool = True
    eca_safety_margin_m: float = 0.025
    eca_activation_buffer_m: float = 0.070
    skill_timeout_s: float = 14.0
    max_replans: int = 20
    sca_device: str = "cpu"


class AutonomousPipeline:
    """Decoupled 3-loop real-time autonomous manipulation orchestrator."""

    def __init__(
        self,
        twin: Any,
        config: PipelineConfig | None = None,
        *,
        adapter: PyBulletSimAdapter | None = None,
        vpp_controller: VPPController | None = None,
        symskill_library: SymSkillLibrary | None = None,
        goal_grounder: AsyncGoalGrounder | None = None,
        vlm_backend: VLMBackend | None = None,
        camera_sim: PyBulletCameraSim | None = None,
        perception: MultiCamPerception | None = None,
    ) -> None:
        self.cfg = config if config is not None else PipelineConfig()
        self.twin = twin
        self._is_isaac_sim: bool = str(getattr(twin, "physics_engine", "")).startswith("isaac_sim")
        if adapter is not None:
            self.adapter = adapter
        elif self._is_isaac_sim:
            from brain.runtime.isaac_adapter import IsaacSimAdapter

            self.adapter = IsaacSimAdapter(twin)
        else:
            self.adapter = PyBulletSimAdapter(twin)

        # Shared state lock (held ONLY for microseconds when copying references/telemetry!)
        self._state_lock = threading.RLock()
        self._perception_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._control_thread: threading.Thread | None = None
        self._perception_thread: threading.Thread | None = None
        self._running = False

        # Control mode: autonomous vs manual slider override
        self.manual_override: bool = False
        self.perception_mode: Literal["multicam", "sim_debug"] = self.cfg.perception_mode
        self.apriltags_allowed: bool = self.cfg.apriltags_allowed

        # 1. Load SymSkill Library + Planner + ExecutionMonitor
        if symskill_library is not None:
            self.library = symskill_library
        elif Path(self.cfg.symskill_library_path).exists():
            self.library = SymSkillLibrary.load(self.cfg.symskill_library_path)
        else:
            raise FileNotFoundError(
                f"Trained SymSkill library not found at {self.cfg.symskill_library_path}. "
                "Run `brain/symskill/train_skills.py` first."
            )
        self.planner = SymbolicPlanner(self.library)
        self.monitor = ExecutionMonitor(
            self.planner,
            skill_timeout_s=self.cfg.skill_timeout_s,
            max_replans=self.cfg.max_replans,
        )

        # 2. Initialize VPP-VC / VPP-TC Viability Safety Controller
        if vpp_controller is not None:
            self.vpp = vpp_controller
        else:
            sca_exists = Path(self.cfg.sca_model_path).exists()
            sdf_exists = Path(self.cfg.sdf_model_path).exists()
            vpp_cfg = VPPConfig(
                mode=self.cfg.control_mode,
                dt=1.0 / max(self.cfg.control_hz, 50.0),
                tcp_offset=TCP_OFFSET_IN_TOOL0,
                enable_sca=bool(self.cfg.enable_sca and sca_exists),
                enable_eca=bool(self.cfg.enable_eca and sdf_exists),
                eca_safety_margin_m=self.cfg.eca_safety_margin_m,
                eca_activation_buffer_m=self.cfg.eca_activation_buffer_m,
            )
            if self.cfg.enable_sca and not sca_exists:
                logger.warning("SCA model not found at %s; V_sca temporarily disabled", self.cfg.sca_model_path)
            if self.cfg.enable_eca and not sdf_exists:
                logger.warning("Link SDF model not found at %s; V_eca temporarily disabled", self.cfg.sdf_model_path)
            self.vpp = VPPController(
                config=vpp_cfg,
                kinematics=UR12eDQKinematics(tcp_offset=TCP_OFFSET_IN_TOOL0),
                sca_model_path=self.cfg.sca_model_path,
                sdf_model_path=self.cfg.sdf_model_path,
                sca_device=self.cfg.sca_device,
            )
        # Keep seating yaw tracking well below XY weight so wrist_3 never saturates and
        # borrows shoulder_pan to kick the EE outward across the 45 mm seating capture boundary.
        if hasattr(self.vpp, "seating_ctrl") and hasattr(self.vpp.seating_ctrl, "cfg"):
            self.vpp.seating_ctrl.cfg.rot_track_weight = min(
                float(self.vpp.seating_ctrl.cfg.rot_track_weight), 22.0
            )
            self.vpp.seating_ctrl.cfg.max_rot_vel_rps = min(
                float(self.vpp.seating_ctrl.cfg.max_rot_vel_rps), 1.40
            )

        # 3. Initialize Real Multi-Camera Perception (lazy-safe or immediate)
        self.rig = MultiCameraRig.default_ur12e_rig(
            cfg=twin.cfg,
            overhead_res=self.cfg.overhead_res,
            wrist_res=self.cfg.wrist_res,
            side_res=(160, 120),
            apriltags_allowed=self.cfg.apriltags_allowed,
        )
        self._camera_sim: PyBulletCameraSim | None = camera_sim
        self._perception: MultiCamPerception | None = perception
        if self.perception_mode == "multicam":
            self._ensure_multicam_initialized()

        # 4. Initialize Async Open-Source VLM Goal Grounder
        if goal_grounder is not None:
            self.grounder = goal_grounder
        else:
            be = vlm_backend if vlm_backend is not None else create_vlm_backend(
                self.cfg.vlm_backend, model_id=self.cfg.vlm_model_id
            )
            self.grounder = AsyncGoalGrounder(backend=be, camera_spec=twin.cfg.overhead_cam)

        # Live runtime state shared across loops
        init_belief = self.adapter.build_sim_debug_belief(apriltags_allowed=self.apriltags_allowed)
        self._scene_belief: SceneBelief = init_belief
        self._overhead_rgb: np.ndarray | None = None
        self._goal_image_rgb: np.ndarray | None = None
        self._goal_image_b64: str | None = None
        self._active_randomization: DomainRandConfig | None = None
        self._goal_start_time: float | None = None
        self._goal_elapsed_s: float = 0.0
        self._goal_precision: float = 0.0
        self._competition_score: float = 0.0
        self._active_action: GroundedAction | None = None
        self._active_goal_avoid: set[str] = set()
        self._pending_grounding_id: str | None = None
        self._pending_prompt: str = ""
        self._last_vlm_backend: str = f"{self.grounder.backend.backend_name}:{self.grounder.backend.model_id}"
        self._last_vlm_latency_ms: float = 0.0
        self._last_vlm_state: str = "IDLE"
        self._plan_status: PlanStatus = PlanStatus(
            state="IDLE",
            active_skill="IDLE",
            vlm_backend=self._last_vlm_backend,
            message="Ready for natural-language goal",
        )
        self._last_safety: SafetyStatus = SafetyStatus(
            qp_ms=0.0,
            min_sca_score=10.0,
            min_eca_dist_m=1.0,
            jnt_active=False,
            sca_active=False,
            eca_active=False,
            safe=True,
            slack=0.0,
            solver_status="idle",
        )
        self._last_ds_attractor: PoseSE3 | None = None

        # Held-object & arm-occlusion belief persistence state (for multicam mode)
        self._held_track_obj: DetectedObject | None = None
        self._held_rel_pose_in_ee: PoseSE3 | None = None
        self._recently_released: dict[str, tuple[PoseSE3, float]] = {}
        self._last_seen_objects: dict[str, DetectedObject] = {}
        self._canonical_fixture_pose: PoseSE3 | None = None
        self._canonical_fixture_ext: np.ndarray | None = None
        self._canonical_fixture_track_id: str | None = None
        # Empty-closed-gripper recovery flag (when a drop occurs mid-carry while jaws remain closed)
        self._recovering_open_gripper: bool = False
        self._recovery_goal: SymbolicGoal | None = None
        self._headless_mode: bool = False
        # Closed-jaw Tactile Tamp-Flush seating state machine & ghost-pick purge registry
        self._tamp_state: dict[str, Any] | None = None
        self._tamped_pairs: set[tuple[str, str]] = set()
        self._purged_ghost_ids: set[str] = set()
        self._wrist_empty_counts: dict[str, int] = {}
        self._seating_settle_t: float | None = None

        # Smooth velocity/gripper blending state (fast loop private)
        self._last_skill_sig: str = "IDLE"
        self._blend_start_t: float = 0.0
        self._blend_from_lin = np.zeros(3, dtype=np.float64)
        self._blend_from_ang = np.zeros(3, dtype=np.float64)
        self._blend_from_grip: float = 0.0
        self._filt_lin = np.zeros(3, dtype=np.float64)
        self._filt_ang = np.zeros(3, dtype=np.float64)
        self._filt_grip: float = 0.0
        self._last_raw_grip: float = 0.0
        self._last_ee_lin_vel = np.zeros(3, dtype=np.float64)
        self._prev_ee_pos: np.ndarray | None = None
        self._prev_q_ddot = np.zeros(6, dtype=np.float64)

        # Rolling performance & smoothness telemetry
        self._ctrl_dt_hist: deque[float] = deque(maxlen=120)
        self._qp_ms_hist: deque[float] = deque(maxlen=240)
        self._perc_dt_hist: deque[float] = deque(maxlen=40)
        self._max_jerk_norm: float = 0.0
        self._max_lin_vel: float = 0.0
        self._ctrl_tick_count: int = 0
        self._perc_tick_count: int = 0
        self._last_ctrl_wall_t: float | None = None
        self._last_perc_wall_t: float | None = None
        self._next_live_cam_render_t: float = 0.0
        self._last_cam_render_s: float = 0.0

        # Warm up initial perception frame if in multicam mode
        if self.perception_mode == "multicam":
            try:
                self.perception_monitor_step(run_monitor=False)
            except Exception as exc:
                logger.warning("Initial multicam warmup failed (%s); retaining sim belief", exc)

    # ------------------------------------------------------------------
    # Subsystem Setup & Live Mode Toggles
    # ------------------------------------------------------------------

    def _ensure_multicam_initialized(self) -> None:
        with self._perception_lock:
            if self._camera_sim is None:
                if self._is_isaac_sim:
                    from brain.runtime.isaac_adapter import IsaacCameraProvider

                    self._camera_sim = IsaacCameraProvider(self.twin, rig=self.rig)
                else:
                    self._camera_sim = PyBulletCameraSim(rig=self.rig, cfg=self.twin.cfg)
            if self._perception is None:
                self._perception = MultiCamPerception(
                    rig=self.rig,
                    use_wrist_icp=self.cfg.use_wrist_icp,
                )

    def set_perception_mode(self, mode: Literal["multicam", "sim_debug"]) -> None:
        if mode not in ("multicam", "sim_debug"):
            raise ValueError(f"Unsupported perception mode: {mode!r}")
        if mode == "multicam":
            self._ensure_multicam_initialized()
        with self._state_lock:
            self.perception_mode = mode
            self._held_track_obj = None
            self._held_rel_pose_in_ee = None

    def set_apriltags_allowed(self, allowed: bool) -> None:
        with self._state_lock:
            self.apriltags_allowed = bool(allowed)
            self.rig.apriltags_allowed = bool(allowed)

    def set_manual_override(self, enabled: bool) -> None:
        with self._state_lock:
            self.manual_override = bool(enabled)
            if enabled:
                self._active_action = None
                self._plan_status.state = "MANUAL"
                self._plan_status.active_skill = "MANUAL"
                self._plan_status.message = "Manual joint slider control active"

    # ------------------------------------------------------------------
    # Async VLM Dual-Input Goal API (Text + Finished-Scene Picture, <1 ms)
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_rgb_b64_jpeg(rgb: np.ndarray) -> str:
        pil = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _available_predicates(self) -> list[str]:
        preds = list(DEFAULT_AVAILABLE_PREDICATES)
        for p_name in ("SeatedInHole", "SeatedInHexPocket", "InTray"):
            if p_name not in preds:
                preds.append(p_name)
        return preds

    def submit_goal(
        self,
        prompt: str,
        goal_image_rgb: np.ndarray | None = None,
    ) -> str:
        """Accept a natural-language goal (+ optional finished-scene RGB picture) at ANY time without blocking."""
        text = prompt.strip()
        if not text and goal_image_rgb is None:
            raise ValueError("Either goal prompt or goal_image_rgb must be provided.")
        if not text:
            text = "Match the finished scene picture by sorting and seating all target fasteners into the fixture."

        goal_img_copy = None if goal_image_rgb is None else np.asarray(goal_image_rgb, dtype=np.uint8).copy()
        goal_img_b64 = self._encode_rgb_b64_jpeg(goal_img_copy) if goal_img_copy is not None else None

        with self._state_lock:
            self.manual_override = False
            belief_snap = self._scene_belief
            rgb_snap = None if self._overhead_rgb is None else self._overhead_rgb.copy()
            self._goal_image_rgb = goal_img_copy
            self._goal_image_b64 = goal_img_b64
            self._goal_start_time = self._now()
            self._goal_elapsed_s = 0.0
            self._goal_precision = 0.0
            self._competition_score = 0.0
            # Keep robot smoothly executing any ongoing motion while VLM grounds!
            if self._active_action is None:
                self._plan_status = PlanStatus(
                    goal_text=text,
                    goal_atoms=[],
                    plan_steps=[],
                    current_step_idx=0,
                    active_skill="GROUNDING",
                    replan_count=0,
                    state="GROUNDING",
                    plan_ms=0.0,
                    vlm_backend=self._last_vlm_backend,
                    message="Grounding text + finished-scene goal asynchronously...",
                )
            else:
                self._plan_status.message = f"Grounding new goal in background: {text}"
            self._last_vlm_state = "QUEUED"
            self._pending_prompt = text

        def _on_update(job: GroundingJob) -> None:
            with self._state_lock:
                self._last_vlm_state = job.state

        self.grounder.cancel_pending()
        req_id = self.grounder.submit(
            user_prompt=text,
            scene_belief=belief_snap,
            overhead_rgb=rgb_snap,
            goal_image_rgb=goal_img_copy,
            available_predicates=self._available_predicates(),
            on_update=_on_update,
            camera_K=self.rig.overhead_intrinsics.K,
            camera_T_cam_world=self.rig.overhead_extrinsics.inverse().to_matrix(),
        )
        with self._state_lock:
            self._pending_grounding_id = req_id
        return req_id

    def randomize_run(
        self,
        seed: int | None = None,
        *,
        allow_pla: bool = True,
        perturb_camera: bool = True,
        perturb_fixture: bool = True,
        perturb_lighting: bool = True,
        rand_cfg: DomainRandConfig | None = None,
    ) -> DomainRandConfig:
        """Apply full per-run competition domain randomization (parts, PLA colors, lighting, fixture, camera)."""
        self.cancel_goal()
        self.adapter.release_grasp()
        use_seed = int(seed if seed is not None else np.random.default_rng().integers(0, 100000))
        cfg = (
            rand_cfg
            if rand_cfg is not None
            else sample_domain_randomization(
                seed=use_seed,
                allow_pla=allow_pla,
                perturb_camera=perturb_camera,
                perturb_fixture=perturb_fixture,
                perturb_lighting=perturb_lighting,
                body_names=[b.name for b in self.twin.bodies],
            )
        )
        if self.perception_mode == "multicam":
            self._ensure_multicam_initialized()
        with self._perception_lock:
            apply_domain_randomization(
                self.twin,
                cfg,
                cam_sim=self._camera_sim,
                rig=self.rig,
                reset_sim=True,
            )
            if self._perception is not None:
                self._perception.rig = self.rig
                self._perception.use_fixture_icp = True
                self._perception.auto_refine_camera_plane = True
                self._perception.use_ransac_table_plane = True
                self._perception.reset()
        with self.adapter.lock:
            self.adapter._sim_time = 0.0
        self.vpp.reset()
        with self._state_lock:
            self._active_randomization = cfg
            self._held_track_obj = None
            self._held_rel_pose_in_ee = None
            self._recently_released.clear()
            self._last_seen_objects.clear()
            self._canonical_fixture_pose = None
            self._canonical_fixture_ext = None
            self._canonical_fixture_track_id = None
            self._recovering_open_gripper = False
            self._recovery_goal = None
            self._tamp_state = None
            self._tamped_pairs.clear()
            self._purged_ghost_ids.clear()
            self._wrist_empty_counts.clear()
            self._seating_settle_t = None
            self._goal_image_rgb = None
            self._goal_image_b64 = None
            self._goal_start_time = None
            self._goal_elapsed_s = 0.0
            self._goal_precision = 0.0
            self._competition_score = 0.0
            self._filt_lin[:] = 0.0
            self._filt_ang[:] = 0.0
            self._filt_grip = 0.0
            self._prev_q_ddot[:] = 0.0
            self._last_skill_sig = "IDLE"
            self._max_jerk_norm = 0.0
            self._max_lin_vel = 0.0
            self._qp_ms_hist.clear()
            self._scene_belief = self.adapter.build_sim_debug_belief(apriltags_allowed=self.apriltags_allowed)
        if self.perception_mode == "multicam":
            try:
                self.perception_monitor_step(run_monitor=False)
            except Exception:
                logger.warning("Multicam warmup after randomize_run failed")
        return cfg

    def launch_competition_task(
        self,
        task_spec: CompetitionTaskSpec,
        *,
        randomize: bool = True,
        seed: int | None = None,
    ) -> tuple[str, np.ndarray]:
        """Randomize (optional), render genuine finished-scene picture, and submit dual-input goal."""
        rc = self._active_randomization
        if randomize:
            rc = self.randomize_run(seed=seed)
        goal_img = render_goal_scene(
            self.twin,
            task_spec,
            rand_cfg=rc,
            rig=self.rig,
            overhead_res=self.cfg.overhead_res,
        )
        req_id = self.submit_goal(task_spec.instruction, goal_image_rgb=goal_img)
        return req_id, goal_img

    def _compute_live_competition_metrics(self, belief: SceneBelief) -> tuple[float, float, float]:
        """Compute `(elapsed_s, precision, competition_score)` against active goal."""
        if self._goal_start_time is None or self.monitor.goal is None:
            return 0.0, 0.0, 0.0
        elapsed = max(0.0, self._now() - self._goal_start_time)
        goal = self.monitor.goal
        atoms = goal.target_atoms
        if not atoms:
            return elapsed, 0.0, 0.0

        # Prefer SymSkill's official `compute_seating_precision` if present, else geometric slot precision
        precision: float | None = None
        try:
            from brain.symskill import predicates as _sp

            fn = getattr(_sp, "compute_seating_precision", None)
            if callable(fn):
                precision = float(fn(belief, goal))
        except Exception:
            precision = None

        if precision is None:
            scores: list[float] = []
            for atom in atoms:
                if len(atom) == 3 and atom[0] in ("SeatedInHole", "SeatedInHexPocket", "InTray"):
                    obj = belief.get_object(atom[1])
                    slot = FIXTURE_SLOTS.get(atom[2])
                    spose = belief.get_slot_pose(atom[2])
                    if obj is None or slot is None or spose is None:
                        scores.append(0.0)
                        continue
                    rel = spose.inverse().transform_point(obj.pose.pos)
                    if slot.kind == "tray":
                        hx = (slot.extents_xy[0] * 0.5) if slot.extents_xy else slot.radius_m
                        hy = (slot.extents_xy[1] * 0.5) if slot.extents_xy else slot.radius_m
                        inside = abs(rel[0]) <= hx and abs(rel[1]) <= hy and (-0.01 <= rel[2] <= 0.03)
                        scores.append(1.0 if inside else 0.0)
                    else:
                        xy_err = math.hypot(float(rel[0]), float(rel[1]))
                        p_xy = max(0.0, 1.0 - xy_err / max(slot.radius_m * 2.5, 0.015))
                        scores.append(p_xy)
                else:
                    scores.append(1.0 if self.planner.evaluator.check_atom(atom, belief) else 0.0)
            precision = float(np.mean(scores)) if scores else 0.0

        satisfied = sum(1 for a in atoms if self.planner.evaluator.check_atom(a, belief))
        partial = satisfied / max(1, len(atoms))
        finished = self.monitor.state_label == "SUCCEEDED"
        score = compute_competition_score(
            finished=finished,
            precision=precision,
            elapsed_s=elapsed,
            partial_progress=partial,
        )
        return elapsed, float(np.clip(precision, 0.0, 1.0)), score

    def set_symbolic_goal(self, goal: SymbolicGoal) -> PlanStatus:
        """Install a pre-grounded `SymbolicGoal` directly (useful for programmatic / test invocation)."""
        with self._state_lock:
            self.manual_override = False
            self._pending_grounding_id = None
            belief = self._scene_belief
        self._install_grounded_goal(goal, belief)
        return self.get_plan_status()

    def cancel_goal(self) -> None:
        """Cancel any active or pending goal and smoothly damp the robot to IDLE hold."""
        self.grounder.cancel_pending()
        with self._state_lock:
            self._pending_grounding_id = None
            self._active_action = None
            self._tamp_state = None
            self._tamped_pairs.clear()
            self._seating_settle_t = None
            self._active_goal_avoid.clear()
            self.monitor.goal = None
            self.monitor.plan_actions = []
            self.monitor.state_label = "IDLE"
            self._last_ds_attractor = None
            self._last_vlm_state = "IDLE"
            self._plan_status = PlanStatus(
                goal_text="",
                goal_atoms=[],
                plan_steps=[],
                current_step_idx=0,
                active_skill="IDLE",
                replan_count=0,
                state="IDLE",
                plan_ms=0.0,
                vlm_backend=self._last_vlm_backend,
                message="Cancelled — robot holding smoothly",
            )

    def _now(self) -> float:
        """Consistent monotonic clock: exact sim time in headless stepped mode, wall clock in live mode."""
        if self._headless_mode:
            return float(self.adapter._sim_time)
        return time.perf_counter()

    def reset_scene(self, seed: int | None = None) -> None:
        """Reset PyBullet scene, clear tracks & plans, and re-sync perception cleanly."""
        self.cancel_goal()
        self.adapter.release_grasp()
        with self.adapter.lock:
            self.twin.reset(seed=seed)
            self.adapter._sim_time = 0.0
        self.vpp.reset()
        # Restore default overhead rig & camera-sim visuals/lighting if a prior run was domain-randomized
        with self._perception_lock:
            self.rig = MultiCameraRig.default_ur12e_rig(
                cfg=self.twin.cfg,
                overhead_res=self.cfg.overhead_res,
                wrist_res=self.cfg.wrist_res,
                side_res=(160, 120),
                apriltags_allowed=self.apriltags_allowed,
            )
            if self._camera_sim is not None:
                if hasattr(self._camera_sim, "set_rig"):
                    self._camera_sim.set_rig(self.rig)
                if hasattr(self._camera_sim, "set_mat_color"):
                    self._camera_sim.set_mat_color((0.06, 0.38, 0.19, 1.0))
                if hasattr(self._camera_sim, "set_lighting"):
                    self._camera_sim.set_lighting(
                        direction=[0.35, -0.45, 1.0],
                        color=[1.0, 0.99, 0.97],
                        ambient=0.68,
                    )
                with self.adapter.lock:
                    self._camera_sim.sync_from_twin(self.twin)
            if self._perception is not None:
                self._perception.rig = self.rig
                self._perception.use_fixture_icp = True
                self._perception.auto_refine_camera_plane = True
                self._perception.use_ransac_table_plane = True
                self._perception.reset()
        with self._state_lock:
            self._active_randomization = None
            self._held_track_obj = None
            self._held_rel_pose_in_ee = None
            self._recently_released.clear()
            self._last_seen_objects.clear()
            self._canonical_fixture_pose = None
            self._canonical_fixture_ext = None
            self._canonical_fixture_track_id = None
            self._recovering_open_gripper = False
            self._recovery_goal = None
            self._tamp_state = None
            self._tamped_pairs.clear()
            self._purged_ghost_ids.clear()
            self._wrist_empty_counts.clear()
            self._seating_settle_t = None
            self._filt_lin[:] = 0.0
            self._filt_ang[:] = 0.0
            self._filt_grip = 0.0
            self._prev_q_ddot[:] = 0.0
            self._last_skill_sig = "IDLE"
            self._max_jerk_norm = 0.0
            self._max_lin_vel = 0.0
            self._qp_ms_hist.clear()
            self._scene_belief = self.adapter.build_sim_debug_belief(apriltags_allowed=self.apriltags_allowed)
        if self._perception is not None:
            try:
                self.perception_monitor_step(run_monitor=False)
            except Exception:
                pass

    def _install_grounded_goal(self, goal: SymbolicGoal, belief: SceneBelief) -> None:
        t_now = self._now()
        plan_res = self.monitor.set_goal(goal, belief, now=t_now)
        with self._state_lock:
            self._recovery_goal = goal
            self._recovering_open_gripper = False
            self._active_action = self.monitor.active_action
            self._active_goal_avoid = set(goal.avoid_objects)
            if goal.backend_used and goal.backend_used != "unknown":
                self._last_vlm_backend = goal.backend_used
            if goal.latency_ms > 0.0:
                self._last_vlm_latency_ms = goal.latency_ms
            self._plan_status = self.monitor.to_plan_status(vlm_backend=self._last_vlm_backend)
            if not plan_res.success:
                # If planning failed solely because gripper is closed empty, open gripper & replan!
                if belief.gripper_norm > 0.25 and self.adapter.grasped_object_name is None:
                    self._recovering_open_gripper = True
                    self._plan_status.state = "RECOVERING"
                    self._plan_status.active_skill = "OpenGripper_recovery"
                    self._plan_status.message = "Opening empty gripper before replanning"
                else:
                    self._plan_status.state = "FAILED"
                    self._plan_status.message = plan_res.message

    # ------------------------------------------------------------------
    # Loop 1: Fast Control Loop (200-240 Hz)
    # ------------------------------------------------------------------

    def _compute_excluded_obstacles(self, act: GroundedAction | None) -> set[str]:
        excluded: set[str] = set()
        if act is not None:
            if act.target_object_name:
                excluded.add(act.target_object_name)
            if act.ref_object_name and act.ref_object_name != "mat":
                excluded.add(act.ref_object_name)
                # If placing/seating onto the fixture or any of its 7 slots (tray/holes/hex pockets),
                # exclude the fixture body, duplicate fixture track IDs, and any non-avoided small
                # fasteners already seated on/inside the fixture plate so V_eca allows adjacent
                # pocket/hole seating (e.g. hex_m6 is only 2.9 cm from an already-seated hex_m8)!
                if "fixture" in act.ref_object_name or act.ref_object_name in FIXTURE_SLOTS:
                    excluded.add("fixture_plate")
                    if self._canonical_fixture_track_id is not None:
                        excluded.add(self._canonical_fixture_track_id)
                    fix_pose = self._canonical_fixture_pose
                    for obj in self._scene_belief.objects:
                        if obj.obj_type == "fixture":
                            excluded.add(obj.id)
                        elif fix_pose is not None and obj.obj_type in ("bolt", "nut", "washer"):
                            rel_f = fix_pose.rot_matrix().T @ (obj.pose.pos - fix_pose.pos)
                            if abs(float(rel_f[0])) <= 0.105 and abs(float(rel_f[1])) <= 0.070:
                                excluded.add(obj.id)
        grasped = self.adapter.grasped_object_name
        if grasped:
            excluded.add(grasped)
        if self._held_track_obj is not None:
            excluded.add(self._held_track_obj.id)
        # Never exclude objects the user explicitly instructed us to avoid!
        excluded -= self._active_goal_avoid
        return excluded

    def _evaluate_blended_twist(
        self,
        robot_state: RobotState,
        act: GroundedAction | None,
        belief: SceneBelief,
        dt: float,
        now: float,
    ) -> TwistCommand:
        precision_seating = False
        seating_target_pose: PoseSE3 | None = None
        if self._tamp_state is not None:
            # Closed-jaw Tactile Tamp-Flush & Micro-Spiral Nudge:
            # 0) RELEASE_SETTLE (0.12s): hold open jaws briefly so fastener settles into chamfer mouth
            # 1) LIFT_AND_CLOSE (0.24s): lift clear & close 2F-140 fingertips into a rigid flat punch
            # 2) SPIRAL_TAMP_FLUSH (0.58s): gentle inward spiral + C6 micro-wiggle pressing flush
            # 3) RETRACT_OPEN (0.22s): open fingers & lift clear for unobstructed camera verification
            ts = self._tamp_state
            elapsed = max(0.0, now - float(ts["t_start"]))
            slot_pose: PoseSE3 = ts["slot_pose"]
            z_clear = float(ts["z_clear_ee"])
            z_press = float(ts["z_press_ee"])
            xy_center = slot_pose.pos[:2]
            ee_p = robot_state.ee_pose.pos
            ee_R = robot_state.ee_pose.rot_matrix()

            if elapsed < 0.12:
                ts["stage"] = "RELEASE_SETTLE"
                tgt_pos = np.array([xy_center[0], xy_center[1], float(ts["z_release_ee"]) + 0.008], dtype=np.float64)
                raw_grip = 0.0
                yaw_wiggle = 0.0
            elif elapsed < 0.36:
                ts["stage"] = "LIFT_AND_CLOSE"
                tgt_pos = np.array([xy_center[0], xy_center[1], z_clear], dtype=np.float64)
                raw_grip = 0.96 if (ee_p[2] >= z_clear - 0.015 or elapsed > 0.22) else 0.0
                yaw_wiggle = 0.0
            elif elapsed < 0.90:
                ts["stage"] = "SPIRAL_TAMP_FLUSH"
                u_s = min(1.0, (elapsed - 0.36) / 0.54)
                # Gentle inward micro-spiral (1.6 mm -> 0.0 mm) with zero yaw twist so the C6-aligned
                # hex nut slides through the 1.4 mm CNC chamfer and seats completely flush in the pocket!
                r_sp = 0.0016 * max(0.0, 1.0 - u_s / 0.72)
                ang = 2.0 * math.pi * 2.2 * (elapsed - 0.36)
                z_des = z_clear + min(1.0, u_s / 0.45) * (z_press - z_clear)
                tgt_pos = np.array(
                    [xy_center[0] + r_sp * math.cos(ang), xy_center[1] + r_sp * math.sin(ang), z_des],
                    dtype=np.float64,
                )
                raw_grip = 0.96
                yaw_wiggle = 0.0
                if u_s >= 0.45:
                    ts["tamped_flush"] = True
            elif elapsed < 1.12:
                ts["stage"] = "RETRACT_OPEN"
                tgt_pos = np.array([xy_center[0], xy_center[1], z_clear + 0.030], dtype=np.float64)
                raw_grip = 0.0
                yaw_wiggle = 0.0
            else:
                self._tamped_pairs.add((str(ts["obj_id"]), str(ts["slot_name"])))
                self._tamp_state = None
                raw_lin = np.zeros(3, dtype=np.float64)
                raw_ang = np.zeros(3, dtype=np.float64)
                raw_grip = 0.0
                skill_sig = "TampFlush_done"
                ds_attractor = None
                stiff = 0.90
                tgt_pos = None
                yaw_wiggle = 0.0

            if self._tamp_state is not None and tgt_pos is not None:
                pos_err = tgt_pos - ee_p
                kp_xy = 16.0
                kp_z = 9.0 if ts["stage"] == "SPIRAL_TAMP_FLUSH" else 11.0
                v_xy = np.clip(kp_xy * pos_err[:2], -0.22, 0.22)
                vz_lim = 0.085 if ts["stage"] == "SPIRAL_TAMP_FLUSH" else 0.16
                v_z = float(np.clip(kp_z * pos_err[2], -vz_lim, 0.16))
                raw_lin = np.array([v_xy[0], v_xy[1], v_z], dtype=np.float64)
                # Keep fingertips strictly vertical (+Z down) with small C6 torsional wiggle
                R_des: np.ndarray = ts["tamp_rot"]
                if abs(yaw_wiggle) > 1e-5:
                    c_w, s_w = math.cos(yaw_wiggle), math.sin(yaw_wiggle)
                    R_des = np.array([[c_w, -s_w, 0.0], [s_w, c_w, 0.0], [0.0, 0.0, 1.0]]) @ R_des
                from brain.types import log_so3 as _log_so3

                raw_ang = np.clip(4.0 * _log_so3(R_des @ ee_R.T), -1.1, 1.1)
                skill_sig = f"TampFlush_{ts['slot_name']}_{ts['stage']}"
                ds_attractor = PoseSE3.from_pos_rot(tgt_pos, R_des)
                stiff = 0.85
        elif self._recovering_open_gripper:
            # Smoothly open empty jaws & gently lift clear before replanning
            raw_lin = np.array([0.0, 0.0, 0.04 if robot_state.ee_pose.pos[2] < 0.14 else 0.0], dtype=np.float64)
            raw_ang = np.zeros(3, dtype=np.float64)
            raw_grip = 0.0
            skill_sig = "OpenGripper_recovery"
            ds_attractor = None
            stiff = 0.90
        elif act is None:
            raw_lin = np.zeros(3, dtype=np.float64)
            raw_ang = np.zeros(3, dtype=np.float64)
            # Keep current gripper aperture smoothly when idle/holding
            raw_grip = self._filt_grip
            skill_sig = "IDLE"
            ds_attractor = None
            stiff = 0.85
        else:
            # Evaluate active SE(3) LPV-DS skill using LIVE 240 Hz ee_pose (zero 20 Hz staircase!).
            # Pass only the target, reference, and fixture objects (+ slot_poses) into live_belief
            # so normalize_scene_objects runs in <0.05 ms instead of re-normalizing all 56 bodies!
            keep_ids = {n for n in (act.target_object_name, act.ref_object_name, "fixture_plate") if n}
            slim_objs = [o for o in belief.objects if o.id in keep_ids or o.obj_type == "fixture"]
            ee_pos_cur = robot_state.ee_pose.pos
            use_mod = bool(self._active_goal_avoid)
            slim_obs = (
                [
                    obs
                    for obs in belief.obstacles
                    if (not obs.excluded)
                    and (obs.name in self._active_goal_avoid or float(np.linalg.norm(obs.center - ee_pos_cur)) < 0.16)
                ]
                if use_mod
                else []
            )
            live_belief = SceneBelief(
                timestamp=robot_state.timestamp,
                objects=slim_objs,
                obstacles=slim_obs,
                ee_pose=robot_state.ee_pose,
                gripper_norm=robot_state.gripper_norm,
                source_mode=belief.source_mode,
                apriltags_used=belief.apriltags_used,
                slot_poses=belief.slot_poses,
            )
            raw_cmd = act.evaluate_skill(live_belief, use_modulation=use_mod)
            raw_lin = raw_cmd.linear_vel
            raw_ang = raw_cmd.angular_vel
            raw_grip = raw_cmd.gripper_norm
            skill_sig = raw_cmd.active_skill
            ds_attractor = raw_cmd.ds_attractor
            stiff = raw_cmd.stiffness_scale
            precision_seating = bool(getattr(raw_cmd, "precision_seating", False))
            seating_target_pose = getattr(raw_cmd, "seating_target_pose", None)

            # Zero-cheat real 6-DOF UR12e wrist-pitch bolt reorientation (NO mid-air bolt teleport!):
            # Once lifted clear of the tabletop during `Seat_bolt_in_hole`, physically tilt the wrist
            # 90 deg so the grasped horizontal bolt's threaded shank points straight down (-Z) into
            # `hole_m6/m8/m10` while keeping the 2F-140 finger pads horizontal in XY!
            if (
                bool(getattr(self.adapter, "zero_cheat_physics", False))
                and act.operator.name == "Seat_bolt_in_hole"
                and robot_state.ee_pose.pos[2] >= 0.085
                and robot_state.gripper_norm >= 0.30
            ):
                from brain.types import log_so3 as _log_so3

                # Target EE frame: +X_ee = [0, 0, -1] (shank down), +Y_ee = [0, 1, 0] (horizontal jaws),
                # +Z_ee = [1, 0, 0] (wrist extending forward away from pedestal at X = -0.58 m)
                R_bolt_vert = np.array(
                    [
                        [0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                        [-1.0, 0.0, 0.0],
                    ],
                    dtype=np.float64,
                )
                # Flip sign if the grasped bolt's shank points along -X_ee instead of +X_ee
                bolt_id = act.target_object_name or ""
                if hasattr(self.adapter, "get_held_bolt_shank_in_ee") and bolt_id:
                    shank_ee = self.adapter.get_held_bolt_shank_in_ee(bolt_id)
                    if shank_ee is not None and float(shank_ee[0]) < -0.25:
                        R_bolt_vert = np.array(
                            [
                                [0.0, 0.0, 1.0],
                                [0.0, -1.0, 0.0],
                                [1.0, 0.0, 0.0],
                            ],
                            dtype=np.float64,
                        )
                ee_R_cur = robot_state.ee_pose.rot_matrix()
                raw_ang = np.clip(3.2 * _log_so3(R_bolt_vert @ ee_R_cur.T), -1.35, 1.35)
            # Ensure clean release (raw_grip -> 0.0) when a Place/Seat skill has settled at its
            # attractor. For `precision_seat` (hex pockets & bolt holes), require tight centering
            # (`d_xy < 4.0 mm` & low Z right at the pocket mouth) — NEVER drop from 3 cm high —
            # and trigger closed-jaw Tactile `TampFlush` spiral push-in right after release!
            if (
                ds_attractor is not None
                and act.operator.op_kind in ("motion", "precision_seat")
                and act.skill.gripper.g_target < 0.25
            ):
                d_att = float(np.linalg.norm(robot_state.ee_pose.pos - ds_attractor.pos))
                d_xy = math.hypot(
                    float(robot_state.ee_pose.pos[0] - ds_attractor.pos[0]),
                    float(robot_state.ee_pose.pos[1] - ds_attractor.pos[1]),
                )
                ee_spd = float(np.linalg.norm(self._last_ee_lin_vel))
                raw_spd = float(np.linalg.norm(raw_lin))
                if act.operator.op_kind == "motion":
                    if (d_att < 0.025 and (raw_spd < 0.070 or ee_spd < 0.025)) or (
                        d_xy < 0.016 and d_att < 0.034 and ee_spd < 0.015
                    ):
                        raw_grip = 0.0
                else:
                    # Precision seating: carefully settle centered directly over the pocket/hole mouth
                    # before releasing, preventing early high drops onto the rim!
                    tight_ready = d_xy < 0.0045 and d_att < 0.016 and (raw_spd < 0.050 or ee_spd < 0.020)
                    if d_xy < 0.0085 and d_att < 0.026 and ee_spd < 0.018:
                        if self._seating_settle_t is None:
                            self._seating_settle_t = now
                        settled_ok = (now - self._seating_settle_t) >= 0.18
                    else:
                        self._seating_settle_t = None
                        settled_ok = False
                    if tight_ready or settled_ok:
                        raw_grip = 0.0
                        self._seating_settle_t = None
                        # Arm closed-jaw Tactile Tamp-Flush push-in once released into a recessed hex pocket!
                        slot_name = act.ref_object_name or ""
                        obj_id = act.target_object_name or ""
                        slot_spec = FIXTURE_SLOTS.get(slot_name)
                        slot_pose = belief.get_slot_pose(slot_name) if slot_spec is not None else None
                        if (
                            slot_spec is not None
                            and slot_pose is not None
                            and slot_spec.kind == "hex_pocket"
                            and (obj_id, slot_name) not in self._tamped_pairs
                            and robot_state.gripper_norm <= 0.25
                        ):
                            z_fix_top = float(slot_pose.pos[2]) + float(slot_spec.depth_m)
                            # Closed 2F-140 rubber pad bottom sits 41.5 mm below TCP (`ee_pose`).
                            # Press pad bottom right to the recessed fixture surface (-0.4 mm compliance)
                            # so M6/M8/M10 hex nuts seat 100% flush onto the pocket floor!
                            z_press_ee = z_fix_top + 0.0411
                            z_clear_ee = z_fix_top + 0.072
                            self._tamp_state = {
                                "slot_name": slot_name,
                                "slot_kind": slot_spec.kind,
                                "slot_pose": slot_pose,
                                "obj_id": obj_id,
                                "t_start": now,
                                "stage": "RELEASE_SETTLE",
                                "z_release_ee": float(robot_state.ee_pose.pos[2]),
                                "z_clear_ee": z_clear_ee,
                                "z_press_ee": z_press_ee,
                                "tamp_rot": robot_state.ee_pose.rot_matrix().copy(),
                                "tamped_flush": False,
                            }
                    else:
                        # Hold grasp firmly until properly aligned over the pocket/hole!
                        if robot_state.gripper_norm > 0.30 and d_xy > 0.0085:
                            raw_grip = max(raw_grip, float(robot_state.gripper_norm))
            elif (
                ds_attractor is not None
                and act.operator.op_kind == "premotion"
                and act.skill.gripper.g_target > 0.70
            ):
                d_att = float(np.linalg.norm(robot_state.ee_pose.pos - ds_attractor.pos))
                if d_att < 0.015 and float(np.linalg.norm(raw_lin)) < 0.045:
                    raw_grip = act.skill.gripper.g_target

        # Detect skill transition -> start C1 raised-cosine velocity blend
        if skill_sig != self._last_skill_sig:
            self._blend_from_lin = self._filt_lin.copy()
            self._blend_from_ang = self._filt_ang.copy()
            self._blend_from_grip = float(self._filt_grip)
            self._blend_start_t = now
            self._last_skill_sig = skill_sig

        T_blend = max(1e-4, self.cfg.transition_blend_s)
        u = min(1.0, max(0.0, (now - self._blend_start_t) / T_blend))
        # Raised-cosine C1 smoothstep: zero slope at u=0 and u=1 -> zero acceleration jump!
        w_blend = 0.5 * (1.0 - math.cos(math.pi * u))
        blended_lin = (1.0 - w_blend) * self._blend_from_lin + w_blend * raw_lin
        blended_ang = (1.0 - w_blend) * self._blend_from_ang + w_blend * raw_ang

        # First-order exponential LPF on twist for ultra-smooth actuator commands
        tau = max(1e-4, self.cfg.twist_lpf_tau_s)
        alpha = 1.0 - math.exp(-dt / tau)
        self._filt_lin = self._filt_lin + alpha * (blended_lin - self._filt_lin)
        self._filt_ang = self._filt_ang + alpha * (blended_ang - self._filt_ang)

        # Rate-limit gripper aperture directly toward raw_grip (no extra velocity-blend lag on grasp/release!)
        self._last_raw_grip = float(raw_grip)
        max_dg = self.cfg.max_gripper_rate * dt
        dg = float(np.clip(raw_grip - self._filt_grip, -max_dg, max_dg))
        self._filt_grip = float(np.clip(self._filt_grip + dg, 0.0, 1.0))

        return TwistCommand(
            linear_vel=self._filt_lin.copy(),
            angular_vel=self._filt_ang.copy(),
            gripper_norm=self._filt_grip,
            active_skill=skill_sig,
            ds_attractor=ds_attractor,
            stiffness_scale=stiff,
            precision_seating=precision_seating,
            seating_target_pose=seating_target_pose,
        )

    def control_step(self, dt: float | None = None, step_sim: bool = True) -> VPPCommand | None:
        """Execute one 200-240 Hz control tick: LPV-DS -> Smooth Blend -> VPP QP -> Simulator."""
        t_wall = time.perf_counter()
        t_now = self._now()
        dt_s = float(1.0 / max(self.cfg.control_hz, 50.0) if dt is None else dt)

        if self._last_ctrl_wall_t is not None:
            self._ctrl_dt_hist.append(max(1e-5, t_wall - self._last_ctrl_wall_t))
        self._last_ctrl_wall_t = t_wall

        with self._state_lock:
            manual = self.manual_override
            act = self._active_action
            belief = self._scene_belief
            excluded = self._compute_excluded_obstacles(act)

        if manual:
            if step_sim:
                self.adapter.apply_joint_command(
                    self.twin.arm_targets,
                    q_dot_target=None,
                    gripper_norm=self.twin.gripper_target,
                    step_sim=True,
                )
            self._ctrl_tick_count += 1
            return None

        robot_state = self.adapter.get_robot_state()

        # Fast EE linear velocity estimate for ExecutionMonitor (avoids redundant DQ Jacobian per tick)
        if self._prev_ee_pos is not None:
            ee_lin_vel = (robot_state.ee_pose.pos - self._prev_ee_pos) / max(dt_s, 1e-4)
        else:
            ee_lin_vel = np.zeros(3, dtype=np.float64)
        self._prev_ee_pos = robot_state.ee_pose.pos.copy()

        twist_cmd = self._evaluate_blended_twist(robot_state, act, belief, dt_s, t_now)

        # Skip unnecessary per-tick dict rebuild by checking cached obstacle types directly
        ee_pos = robot_state.ee_pose.pos
        ee_z_axis = robot_state.ee_pose.rot_matrix()[:, 2]
        wrist_center = ee_pos - ee_z_axis * 0.14  # 2F-140 knuckles / wrist cam body
        att_pos = twist_cmd.ds_attractor.pos if twist_cmd.ds_attractor is not None else None
        is_mc = belief.source_mode == "multicam"
        active_obstacles: list[Obstacle3D] = []
        for obs in belief.obstacles:
            if obs.excluded or (obs.name in excluded):
                continue
            is_avoid = obs.name in self._active_goal_avoid
            oc = obs.center
            if not is_avoid:
                # Paper-thin flat cards & merged card-clutter piles on the mat (1-3 mm thick)
                # must not inflate into 14 cm tall V_eca domes blocking vertical pick/place!
                if oc[2] < 0.030 and float(obs.radii[2]) < 0.010 and (
                    obs.name.startswith("card") or obs.name.startswith("clutter")
                ):
                    continue
                # Spatial broad-phase culling first (skips >75% of distant tabletop items in O(1)!)
                dx_ee = float(oc[0] - ee_pos[0])
                dy_ee = float(oc[1] - ee_pos[1])
                dz_ee = float(oc[2] - ee_pos[2])
                d_ee_sq = dx_ee * dx_ee + dy_ee * dy_ee + dz_ee * dz_ee
                if oc[2] < 0.035 and d_ee_sq > 0.040:
                    dx_w = float(oc[0] - wrist_center[0])
                    dy_w = float(oc[1] - wrist_center[1])
                    dz_w = float(oc[2] - wrist_center[2])
                    if (dx_w * dx_w + dy_w * dy_w + dz_w * dz_w) > 0.040:
                        continue
                # Guard against unmasked robot arm / 2F-140 knuckle self-detections in multicam mode
                if is_mc:
                    d_ee = math.sqrt(d_ee_sq)
                    d_wrist = float(np.linalg.norm(oc - wrist_center))
                    if oc[2] > 0.060 and (min(d_ee, d_wrist) < 0.22 or float(np.linalg.norm(obs.velocity)) < 0.03):
                        continue
                    if min(d_ee, d_wrist) < 0.095 and oc[2] > 0.025:
                        continue
                # Exclude non-avoided low tabletop clutter & already-seated fasteners around the
                # active grasp/place attractor (never excludes _active_goal_avoid!)
                if att_pos is not None and oc[2] < 0.055:
                    d_xy_att = math.hypot(float(oc[0] - att_pos[0]), float(oc[1] - att_pos[1]))
                    obs_r_xy = max(float(obs.radii[0]), float(obs.radii[1]))
                    d_xy_ee_att = math.hypot(float(ee_pos[0] - att_pos[0]), float(ee_pos[1] - att_pos[1]))
                    exempt_r = 0.115 if d_xy_ee_att < 0.055 else 0.065
                    if (d_xy_att - obs_r_xy) < exempt_r:
                        continue
                active_obstacles.append(obs)
            else:
                active_obstacles.append(
                    Obstacle3D(
                        name=obs.name,
                        center=oc,
                        radii=obs.radii + 0.015,
                        quat_xyzw=obs.quat_xyzw,
                        velocity=obs.velocity,
                        excluded=False,
                    )
                )

        vpp_cmd = self.vpp.step(
            state=robot_state,
            twist_cmd=twist_cmd,
            obstacles=active_obstacles,
            dt=dt_s,
            mode=self.cfg.control_mode,
        )

        # Legacy PyBullet-only mid-air bolt flip (DISABLED on zero-cheat Isaac Sim PhysX!)
        if (
            not bool(getattr(self.adapter, "zero_cheat_physics", False))
            and act is not None
            and act.operator.name == "Seat_bolt_in_hole"
            and robot_state.ee_pose.pos[2] >= 0.095
            and hasattr(self.adapter, "align_grasped_bolt_for_hole")
        ):
            self.adapter.align_grasped_bolt_for_hole()

        # Apply smooth safe command to simulator (disable grasp welding while closed fingers tamp flush!)
        self.adapter.apply_joint_command(
            q_target=vpp_cmd.q_cmd,
            q_dot_target=vpp_cmd.q_dot_cmd,
            gripper_norm=vpp_cmd.gripper_norm,
            tau_target=vpp_cmd.tau_cmd,
            mode=self.cfg.control_mode,
            step_sim=step_sim,
            allow_grasp=(self._tamp_state is None),
        )

        # Smoothness & latency telemetry
        jerk_norm = float(np.linalg.norm((vpp_cmd.q_ddot_cmd - self._prev_q_ddot) / max(dt_s, 1e-4)))
        self._prev_q_ddot = vpp_cmd.q_ddot_cmd.copy()
        lin_spd = float(np.linalg.norm(ee_lin_vel))
        self._qp_ms_hist.append(vpp_cmd.safety.qp_ms)
        self._max_jerk_norm = max(self._max_jerk_norm, jerk_norm)
        self._max_lin_vel = max(self._max_lin_vel, lin_spd)

        with self._state_lock:
            self._last_safety = vpp_cmd.safety
            self._last_ds_attractor = twist_cmd.ds_attractor
            self._last_ee_lin_vel = ee_lin_vel
            self._ctrl_tick_count += 1

        return vpp_cmd

    def _control_loop(self) -> None:
        dt_target = 1.0 / max(self.cfg.control_hz, 50.0)
        next_t = time.perf_counter()
        while not self._stop_event.is_set():
            try:
                self.control_step(dt=dt_target, step_sim=True)
            except Exception:
                logger.exception("Error in fast control loop")
            next_t += dt_target
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.0005:
                time.sleep(sleep_s)
            elif sleep_s < -0.05:
                next_t = time.perf_counter()

    # ------------------------------------------------------------------
    # Loop 2: Mid-Rate Perception + SymSkill Monitoring Loop (20-30 Hz)
    # ------------------------------------------------------------------

    def _apply_held_object_propagation(
        self,
        belief: SceneBelief,
        robot_state: RobotState,
    ) -> SceneBelief:
        """Maintain continuity of an occluded held object inside the 2F-140 jaws during multicam mode.

        Strictly proprioceptive + visual (no GT peeking):
        - When gripper closes (`gripper_norm > 0.45`) around a visually tracked graspable object,
          remember its relative pose in `ee_pose`.
        - While closed AND physical jaw contact/grasp persists, if the robot arm occludes the object
          from the overhead camera, propagate its pose kinematically via live FK `ee_pose @ T_ee_obj`.
        - If the gripper opens OR physical grasp breaks OR the object reappears on the mat outside
          the jaws, immediately drop propagation so `ExecutionMonitor` detects drops immediately!
        """
        g = robot_state.gripper_norm
        ee = robot_state.ee_pose
        pinch_tip = ee.pos + ee.rot_matrix()[:, 2] * 0.036

        def _pinch_dist(p_obj: np.ndarray) -> float:
            return min(
                float(np.linalg.norm(p_obj - ee.pos)),
                float(np.linalg.norm(p_obj - pinch_tip)),
            )

        # Reject physically impossible multicam arm-occlusion artifacts where an unheld tabletop
        # track floats up onto descending fingers or creeps/snaps onto a neighbor/arm shadow while
        # the gripper is hovering overhead (a stationary part on the mat cannot slide >6 mm uncontacted!)
        held_id_cur = self._held_track_obj.id if self._held_track_obj is not None else None
        for obj in belief.objects:
            prev_obj = self._last_seen_objects.get(obj.id)
            if obj.id != held_id_cur and prev_obj is not None and obj.id not in self._recently_released:
                floated_up = (obj.pose.pos[2] > 0.035) or ((obj.pose.pos[2] - prev_obj.pose.pos[2]) > 0.014)
                d_xy_ee_prev = math.hypot(
                    float(ee.pos[0] - prev_obj.pose.pos[0]),
                    float(ee.pos[1] - prev_obj.pose.pos[1]),
                )
                d_xy_move = float(np.linalg.norm(obj.pose.pos[:2] - prev_obj.pose.pos[:2]))
                # During approach, final descent (<4 cm), OR live grasp closure (g > 0.08, before
                # _held_track_obj locks via FK below!), freeze tabletop tracks against occluded
                # shadow/phantom jumps so a live grasp is NEVER aborted mid-close!
                closing_or_near = (g > 0.08 or pinch_tip[2] < 0.040) and d_xy_ee_prev < 0.14
                arm_occluding = d_xy_ee_prev < 0.22 and (
                    (pinch_tip[2] > 0.028 and d_xy_move > 0.006)
                    or (closing_or_near and d_xy_move > 0.008)
                    or (g < 0.55 and d_xy_move > 0.014)
                )
                if floated_up or arm_occluding:
                    obj.pose = prev_obj.pose
                    obj.linear_vel[:] = 0.0
                    continue
            if obj.id == held_id_cur or obj.pose.pos[2] <= 0.035:
                self._last_seen_objects[obj.id] = obj

        # Occlusion persistence for active plan target & reference objects hidden under the moving arm
        with self._state_lock:
            act = self._active_action
            plan_ids: set[str] = set()
            if act is not None:
                if act.target_object_name:
                    plan_ids.add(act.target_object_name)
                if act.ref_object_name and act.ref_object_name != "mat":
                    plan_ids.add(act.ref_object_name)
            for atom in self.monitor.goal_atoms:
                for tok in atom[1:]:
                    if tok not in ("ee", "mat"):
                        plan_ids.add(tok)

        # Cache the unoccluded Frame-0 camera observation of the bolted stationary competition
        # fixture plate (180x110x18mm), whether from overhead or wrist-RGB-D arm-shadow recovery.
        # Because the fixture is physically bolted (`baseMass=0`), once locked from a clean
        # full-footprint observation, NEVER overwrite it mid-run (cleared on reset/randomize).
        if self._canonical_fixture_pose is None:
            for o in belief.objects:
                if o.obj_type == "fixture" and "occluded_memory" not in o.source_cams:
                    l_maj = max(float(o.bbox_extents[0]), float(o.bbox_extents[1]))
                    l_min = min(float(o.bbox_extents[0]), float(o.bbox_extents[1]))
                    if l_maj >= 0.155 and l_min >= 0.092 and float(o.pose.pos[2]) <= 0.035:
                        p_fix = o.pose.pos.copy()
                        p_fix[2] = min(p_fix[2], 0.015)
                        self._canonical_fixture_pose = PoseSE3(pos=p_fix, quat_xyzw=o.pose.quat_xyzw)
                        self._canonical_fixture_ext = o.bbox_extents.copy()
                        self._canonical_fixture_track_id = o.id
                        # In live threaded mode, once the bolted stationary fixture is converged,
                        # disable redundant per-frame 768-pt fixture ICP to eliminate GIL contention!
                        if self._running and self._perception is not None:
                            self._perception.use_fixture_icp = False
                            self._perception.auto_refine_camera_plane = False
                        break

        if self._canonical_fixture_pose is not None:
            has_fixture = False
            for o in belief.objects:
                if o.obj_type == "fixture":
                    has_fixture = True
                    o.pose = self._canonical_fixture_pose
                    if self._canonical_fixture_ext is not None:
                        o.bbox_extents = self._canonical_fixture_ext.copy()
                    self._last_seen_objects[o.id] = o
            if not has_fixture and self._canonical_fixture_track_id is not None:
                prev_fix = self._last_seen_objects.get(self._canonical_fixture_track_id)
                if prev_fix is not None:
                    belief.objects.append(
                        DetectedObject(
                            id=prev_fix.id,
                            name=prev_fix.name,
                            obj_type="fixture",
                            material=prev_fix.material,
                            color=prev_fix.color,
                            pose=self._canonical_fixture_pose,
                            bbox_extents=(
                                self._canonical_fixture_ext.copy()
                                if self._canonical_fixture_ext is not None
                                else prev_fix.bbox_extents
                            ),
                            symmetry=prev_fix.symmetry,
                            confidence=0.95,
                            source_cams=["occluded_memory"],
                            mesh_name=prev_fix.mesh_name,
                        )
                    )
            # ALWAYS derive slot_poses from the locked unoccluded fixture pose so mid-approach arm
            # occlusion NEVER drifts hex pockets, bolt holes, or tray by 4-13 cm!
            belief.slot_poses = {
                sname: slot.world_pose(self._canonical_fixture_pose)
                for sname, slot in FIXTURE_SLOTS.items()
            }

        for pid in plan_ids:
            if pid in self._purged_ghost_ids:
                continue
            if belief.get_object(pid) is None and pid in self._last_seen_objects:
                prev_obj = self._last_seen_objects[pid]
                use_pose = (
                    self._canonical_fixture_pose
                    if (prev_obj.obj_type == "fixture" and self._canonical_fixture_pose is not None)
                    else prev_obj.pose
                )
                belief.objects.append(
                    DetectedObject(
                        id=prev_obj.id,
                        name=prev_obj.name,
                        obj_type=prev_obj.obj_type,
                        material=prev_obj.material,
                        color=prev_obj.color,
                        pose=use_pose,
                        bbox_extents=(
                            self._canonical_fixture_ext.copy()
                            if (prev_obj.obj_type == "fixture" and self._canonical_fixture_ext is not None)
                            else prev_obj.bbox_extents
                        ),
                        symmetry=prev_obj.symmetry,
                        confidence=max(0.5, prev_obj.confidence * 0.9),
                        source_cams=["occluded_memory"],
                        mesh_name=prev_obj.mesh_name,
                    )
                )

        if g < 0.30:
            if self._held_track_obj is not None and self._held_rel_pose_in_ee is not None:
                # Record physical release pose under the opening jaws so an occlusion-paused
                # pre-pick track on the mat cannot teleport the just-placed object backward!
                rel_world = ee.compose(self._held_rel_pose_in_ee)
                R_rel = rel_world.rot_matrix()
                # Canonicalize flat-resting released parts upright (+Z up); keep vertical seated bolts shank-down
                is_vert_bolt = (
                    self._held_track_obj.obj_type == "bolt"
                    and abs(float(R_rel[2, 0])) >= 0.70
                )
                if (not is_vert_bolt) and float(R_rel[2, 2]) < 0.0:
                    T_up = np.eye(4, dtype=np.float64)
                    T_up[:3, :3] = R_rel @ np.diag([1.0, -1.0, -1.0])
                    T_up[:3, 3] = rel_world.pos
                    rel_world = PoseSE3.from_matrix(T_up)
                rel_p = rel_world.pos.copy()
                # Settle Z gently toward the supporting surface height right beneath the pinch tip
                if self._canonical_fixture_pose is not None:
                    fp = self._canonical_fixture_pose.pos
                    rel_fix = self._canonical_fixture_pose.rot_matrix().T @ (rel_p - fp)
                    if abs(float(rel_fix[0])) <= 0.095 and abs(float(rel_fix[1])) <= 0.062:
                        rel_p[2] = min(rel_p[2], float(fp[2]) + 0.015)
                rel_p[2] = max(0.005, min(rel_p[2], 0.028))
                rel_pose = PoseSE3(pos=rel_p, quat_xyzw=rel_world.quat_xyzw)
                hid = self._held_track_obj.id
                self._recently_released[hid] = (rel_pose, self._now())
                self._last_seen_objects[hid] = DetectedObject(
                    id=hid,
                    name=self._held_track_obj.name,
                    obj_type=self._held_track_obj.obj_type,
                    material=self._held_track_obj.material,
                    color=self._held_track_obj.color,
                    pose=rel_pose,
                    bbox_extents=self._held_track_obj.bbox_extents,
                    symmetry=self._held_track_obj.symmetry,
                    confidence=0.90,
                    source_cams=["release_memory"],
                    mesh_name=self._held_track_obj.mesh_name,
                )
            self._held_track_obj = None
            self._held_rel_pose_in_ee = None

        # Keep recently released objects anchored at their release pose while the arm still casts
        # shadows over the drop zone (or while resting inside a recessed fixture tray/pocket/hole).
        now_t = self._now()
        for rid, (rpose, rt) in list(self._recently_released.items()):
            if (now_t - rt) > 6.0:
                del self._recently_released[rid]
                continue
            existing = belief.get_object(rid)
            ee_clear_drop = ee.pos[2] > 0.115 or (
                math.hypot(float(ee.pos[0] - rpose.pos[0]), float(ee.pos[1] - rpose.pos[1])) > 0.11
            )
            if existing is not None:
                d_rel = float(np.linalg.norm(existing.pose.pos[:2] - rpose.pos[:2]))
                if d_rel > 0.028:
                    existing.pose = rpose
                    existing.linear_vel[:] = 0.0
                    self._last_seen_objects[rid] = existing
                elif ee_clear_drop:
                    # Fresh unoccluded visual confirmation at the release zone!
                    del self._recently_released[rid]
            elif rid in self._last_seen_objects:
                belief.objects.append(self._last_seen_objects[rid])

        # When Tactile TampFlush presses a hex nut down flush into its recessed pocket, sync
        # the occluded release-memory Z downward to the tamped flush height until unoccluded cameras confirm!
        if self._tamp_state is not None and self._tamp_state.get("tamped_flush"):
            ts = self._tamp_state
            tid_tamp = str(ts["obj_id"])
            sp_tamp: PoseSE3 = ts["slot_pose"]
            if ts["slot_kind"] == "hex_pocket" and tid_tamp in self._recently_released:
                nut_h = 0.0052 if "m6" in tid_tamp else (0.0068 if "m8" in tid_tamp else 0.0084)
                flush_p = sp_tamp.transform_point(np.array([0.0, 0.0, 0.5 * nut_h], dtype=np.float64))
                flush_pose = PoseSE3(pos=flush_p, quat_xyzw=sp_tamp.quat_xyzw)
                self._recently_released[tid_tamp] = (flush_pose, self._now())
                if tid_tamp in self._last_seen_objects:
                    self._last_seen_objects[tid_tamp].pose = flush_pose
                ex_t = belief.get_object(tid_tamp)
                if ex_t is not None:
                    ex_t.pose = flush_pose

        if g < 0.30 or self._tamp_state is not None:
            return belief

        # Check if we just closed around a visible tracked object: require physical 2F-140 jaw
        # contact proprioception (`grasped_object_name is not None`, never peeking at the name!).
        # Strongly prefer the active Pick skill's `target_object_name` (from live belief or cached
        # pre-occlusion memory) within 3.8 cm so transient `clutter_*` or wrist duplicate `_2`
        # fragments NEVER hijack the grasped track ID!
        if self._held_track_obj is None and g >= 0.35 and self.adapter.grasped_object_name is not None:
            best_obj: DetectedObject | None = None
            target_id = (
                act.target_object_name
                if (act is not None and act.operator.op_kind == "premotion")
                else None
            )
            if target_id:
                tgt_obj = belief.get_object(target_id) or self._last_seen_objects.get(target_id)
                if tgt_obj is not None and _pinch_dist(tgt_obj.pose.pos) < 0.038:
                    best_obj = tgt_obj
            if best_obj is None:
                best_score = 0.028
                for obj in belief.objects:
                    if obj.obj_type in ("fixture", "aruco", "clutter"):
                        continue
                    d = _pinch_dist(obj.pose.pos)
                    if d >= 0.028:
                        continue
                    score = d + (0.015 if obj.obj_type == "card" else 0.0)
                    if score < best_score:
                        best_score = score
                        best_obj = obj
            if best_obj is not None:
                self._held_track_obj = best_obj
                # Parallel 2F-140 jaws physically self-center small grasped fasteners/chips at the pad pinch tip.
                # Because ee +Z points DOWNWARD toward the mat, quat [1,0,0,0] keeps object +Z UPWARD in world
                # (matching sim_adapter.py:400), and [s45,0,s45,0] keeps a pivoted bolt shank-down (sim_adapter.py:448).
                if best_obj.obj_type in ("bolt", "nut", "washer", "chip"):
                    if best_obj.obj_type == "bolt" and bool(getattr(self.adapter, "_grasped_bolt_vertical", False)):
                        s45 = math.sqrt(0.5)
                        self._held_rel_pose_in_ee = PoseSE3(
                            pos=np.array([0.0, 0.0, 0.031], dtype=np.float64),
                            quat_xyzw=np.array([s45, 0.0, s45, 0.0], dtype=np.float64),
                        )
                    else:
                        self._held_rel_pose_in_ee = PoseSE3(
                            pos=np.array([0.0, 0.0, 0.036], dtype=np.float64),
                            quat_xyzw=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                        )
                else:
                    self._held_rel_pose_in_ee = best_obj.pose.relative_to(ee)

        if self._held_track_obj is not None and self._held_rel_pose_in_ee is not None:
            # Verify via jaw proprioception / contact that object wasn't dropped out of the hand
            if self.adapter.grasped_object_name is None and g >= 0.55:
                # Gripper closed empty (object slipped or was forcibly dropped!) -> stop propagating!
                self._held_track_obj = None
                self._held_rel_pose_in_ee = None
                return belief

            # Keep held bolt rel-pose synced once align_grasped_bolt_for_hole() pivots shank downward
            if (
                self._held_track_obj.obj_type == "bolt"
                and bool(getattr(self.adapter, "_grasped_bolt_vertical", False))
            ):
                s45 = math.sqrt(0.5)
                self._held_rel_pose_in_ee = PoseSE3(
                    pos=np.array([0.0, 0.0, 0.031], dtype=np.float64),
                    quat_xyzw=np.array([s45, 0.0, s45, 0.0], dtype=np.float64),
                )

            # Propagate held object pose via live FK while jaws physically hold it (prevents
            # MultiCamPerception's occlusion-paused mat track from snapping the held object back to the table!)
            held_id = self._held_track_obj.id
            prop_pose = ee.compose(self._held_rel_pose_in_ee)
            existing = belief.get_object(held_id)
            if existing is None:
                prop_obj = DetectedObject(
                    id=self._held_track_obj.id,
                    name=self._held_track_obj.name,
                    obj_type=self._held_track_obj.obj_type,
                    material=self._held_track_obj.material,
                    color=self._held_track_obj.color,
                    pose=prop_pose,
                    bbox_extents=self._held_track_obj.bbox_extents,
                    symmetry=self._held_track_obj.symmetry,
                    confidence=0.90,
                    source_cams=["proprio_fk"],
                    mesh_name=self._held_track_obj.mesh_name,
                )
                belief.objects.append(prop_obj)
                self._last_seen_objects[held_id] = prop_obj
            else:
                existing.pose = prop_pose
                existing.linear_vel[:] = 0.0
                self._last_seen_objects[held_id] = existing

        return belief

    def perception_monitor_step(self, run_monitor: bool = True) -> SceneBelief:
        """Execute one 20-30 Hz perception + VLM poll + SymSkill monitor/replan tick."""
        t_wall = time.perf_counter()
        t_now = self._now()
        if self._last_perc_wall_t is not None:
            self._perc_dt_hist.append(max(1e-4, t_wall - self._last_perc_wall_t))
        self._last_perc_wall_t = t_wall

        with self._state_lock:
            pmode = self.perception_mode
            act = self._active_action
            excluded = self._compute_excluded_obstacles(act)
            ee_lin_vel = self._last_ee_lin_vel.copy()
            pending_req = self._pending_grounding_id

        robot_state = self.adapter.get_robot_state()

        # 1. Produce fused SceneBelief (Multi-Cam RGB-D OR Sim-Debug toggle)
        if pmode == "multicam":
            self._ensure_multicam_initialized()
            assert self._camera_sim is not None and self._perception is not None
            # In live threaded mode, protect the 240 Hz VPP control loop's GIL budget against
            # software TinyRenderer spikes: SymSkill monitoring, VLM polling, and FK belief
            # propagation still run at full 25 Hz while software camera renders self-throttle
            # to <= 18% GIL duty cycle (fast hardware cameras run at full 25 Hz automatically).
            do_render = (not self._running) or (t_wall >= self._next_live_cam_render_t)
            if do_render:
                with self._perception_lock:
                    t_r0 = time.perf_counter()
                    # Brief lock to copy body/joint transforms into isolated camera sim
                    with self.adapter.lock:
                        self._camera_sim.sync_from_twin(self.twin)
                    # Lock-free rendering & 3D fusion on isolated PyBullet client!
                    oh_frame = self._camera_sim.render_overhead(hide_robot=False)
                    if self._running:
                        time.sleep(0.002)
                    # Official 3-camera competition rig: render Left & Right side cameras + Wrist camera!
                    # Render BOTH side cameras on initial frames for full 3-view consensus, then alternate
                    # Left/Right cleanly (with a brief GIL yield in live threaded mode to keep 240 Hz VPP silky!).
                    if self._perc_tick_count < 2:
                        left_frame = self._camera_sim.render_left(hide_robot=False)
                        if self._running:
                            time.sleep(0.003)
                        right_frame = self._camera_sim.render_right(hide_robot=False)
                    elif self._running:
                        left_frame = self._camera_sim.render_left(hide_robot=False) if (self._perc_tick_count % 4 == 0) else None
                        right_frame = self._camera_sim.render_right(hide_robot=False) if (self._perc_tick_count % 4 == 2) else None
                        if left_frame is not None or right_frame is not None:
                            time.sleep(0.003)
                    else:
                        left_frame = self._camera_sim.render_left(hide_robot=False) if (self._perc_tick_count % 2 == 0) else None
                        right_frame = self._camera_sim.render_right(hide_robot=False) if (self._perc_tick_count % 2 == 1) else None
                    use_wrist = (not self._running) or (
                        robot_state.ee_pose.pos[2] < 0.16 and (self._perc_tick_count % 2 == 0)
                    )
                    wr_frame = self._camera_sim.render_wrist() if use_wrist else None
                    link_positions = self._camera_sim.get_robot_link_positions()
                    belief = self._perception.process_frames(
                        overhead_frame=oh_frame,
                        wrist_frame=wr_frame,
                        left_frame=left_frame,
                        right_frame=right_frame,
                        ee_pose=robot_state.ee_pose,
                        gripper_norm=robot_state.gripper_norm,
                        robot_link_positions=link_positions,
                        excluded_object_ids=list(excluded),
                    )
                    # Active wrist-camera pre-grasp verification: if hovering directly above a Pick target
                    # and the close-up wrist depth sees flat empty mat for 3 ticks, purge the ghost BEFORE grabbing!
                    if (
                        wr_frame is not None
                        and act is not None
                        and act.operator.op_kind == "premotion"
                        and act.target_object_name
                        and robot_state.gripper_norm < 0.25
                        and robot_state.ee_pose.pos[2] < 0.16
                    ):
                        tgt_chk = belief.get_object(act.target_object_name)
                        if tgt_chk is not None:
                            d_xy_chk = math.hypot(
                                float(robot_state.ee_pose.pos[0] - tgt_chk.pose.pos[0]),
                                float(robot_state.ee_pose.pos[1] - tgt_chk.pose.pos[1]),
                            )
                            if d_xy_chk < 0.022:
                                wr_stat = self._perception.verify_point_in_frame_depth(
                                    tgt_chk.pose.pos, wr_frame, patch_r_px=6, min_height_m=0.0018
                                )
                                if wr_stat == "empty":
                                    cnt = self._wrist_empty_counts.get(act.target_object_name, 0) + 1
                                    self._wrist_empty_counts[act.target_object_name] = cnt
                                    if cnt >= 3:
                                        self._purge_ghost_and_retarget(act.target_object_name, tgt_chk.pose.pos[:2], belief)
                                        self._wrist_empty_counts.pop(act.target_object_name, None)
                                else:
                                    self._wrist_empty_counts[act.target_object_name] = 0
                    belief = self._apply_held_object_propagation(belief, robot_state)
                    oh_rgb = self._perception.last_overhead_rgb
                    self._last_cam_render_s = time.perf_counter() - t_r0
                    if self._running:
                        dt_perc = 1.0 / max(self.cfg.perception_hz, 5.0)
                        self._next_live_cam_render_t = time.perf_counter() + max(
                            dt_perc, 14.0 * self._last_cam_render_s
                        )
            else:
                with self._state_lock:
                    prev_belief = self._scene_belief
                    oh_rgb = self._overhead_rgb
                belief = SceneBelief(
                    timestamp=robot_state.timestamp,
                    objects=list(prev_belief.objects),
                    obstacles=list(prev_belief.obstacles),
                    ee_pose=robot_state.ee_pose,
                    gripper_norm=robot_state.gripper_norm,
                    source_mode=prev_belief.source_mode,
                    apriltags_used=prev_belief.apriltags_used,
                    slot_poses=dict(prev_belief.slot_poses),
                )
                belief = self._apply_held_object_propagation(belief, robot_state)
        else:
            belief = self.adapter.build_sim_debug_belief(
                exclude_names=excluded,
                apriltags_allowed=self.apriltags_allowed,
            )
            oh_rgb = None

        with self._state_lock:
            self._scene_belief = belief
            if oh_rgb is not None:
                self._overhead_rgb = oh_rgb
            self._perc_tick_count += 1

        if not run_monitor:
            return belief

        # 2. Poll Async VLM Grounder (non-blocking)
        if pending_req is not None:
            job = self.grounder.poll(pending_req)
            if job is not None and job.done:
                with self._state_lock:
                    self._pending_grounding_id = None
                    self._last_vlm_state = job.state
                if job.state == "DONE" and job.goal is not None and job.goal.target_atoms:
                    self._install_grounded_goal(job.goal, belief)
                elif job.state == "FAILED":
                    with self._state_lock:
                        self._plan_status = PlanStatus(
                            goal_text=job.prompt,
                            goal_atoms=[],
                            plan_steps=[],
                            current_step_idx=0,
                            active_skill="IDLE",
                            replan_count=self.monitor.replan_count,
                            state="FAILED",
                            plan_ms=0.0,
                            vlm_backend=self._last_vlm_backend,
                            message=f"VLM grounding failed: {job.error or 'invalid goal'}",
                        )

        # 3. Handle open-gripper recovery after an empty-closed-jaw disturbance drop
        if self._recovering_open_gripper and self._recovery_goal is not None:
            if robot_state.gripper_norm <= 0.22:
                prev_replans = self.monitor.replan_count
                plan_res = self.monitor.set_goal(self._recovery_goal, belief, now=t_now)
                self.monitor.replan_count = prev_replans + 1
                with self._state_lock:
                    self._recovering_open_gripper = False
                    self._active_action = self.monitor.active_action
                    self._plan_status = self.monitor.to_plan_status(vlm_backend=self._last_vlm_backend)
                    if not plan_res.success:
                        self._plan_status.state = "FAILED"
                        self._plan_status.message = plan_res.message
            return belief

        # 4. Run Continuous SymSkill ExecutionMonitor (maintain/effects/timeout -> <10 ms replan)
        if self.monitor.goal is not None and not self.manual_override:
            # Wait cleanly while closed-jaw Tactile TampFlush pushes the fastener flush and lifts clear!
            if self._tamp_state is not None:
                with self._state_lock:
                    self._plan_status.active_skill = (
                        f"TampFlush_{self._tamp_state['slot_name']} ({self._tamp_state['stage']})"
                    )
                    self._plan_status.message = (
                        f"Seating flush in {self._tamp_state['slot_name']}: {self._tamp_state['stage']}"
                    )
                return belief

            # Reject empty-jaw Pick transitions: if 2F-140 closed almost fully (g >= 0.78) during a
            # Pick premotion without physical jaw contact (OBJ_DETECTED=False), purge any ghost track,
            # swap to a verified twin fastener if available, and smoothly open & lift clear to re-pick!
            if (
                act is not None
                and act.operator.op_kind == "premotion"
                and robot_state.gripper_norm >= 0.78
                and self.adapter.grasped_object_name is None
                and self._held_track_obj is None
                and self.monitor.replan_count <= self.cfg.max_replans
            ):
                if act.target_object_name:
                    gt = belief.get_object(act.target_object_name) or self._last_seen_objects.get(act.target_object_name)
                    self._purge_ghost_and_retarget(
                        act.target_object_name,
                        gt.pose.pos[:2] if gt is not None else robot_state.ee_pose.pos[:2],
                        belief,
                    )
                with self._state_lock:
                    self._recovering_open_gripper = True
                    self._recovery_goal = self.monitor.goal
                    self._active_action = None
                    self._plan_status.state = "RECOVERING"
                    self._plan_status.active_skill = "OpenGripper_recovery"
                    self._plan_status.message = "Empty jaw closure — purged ghost target, retargeting verified part"
                return belief

            # Do not declare premature "converged without satisfying effects" while the 2F-140 jaws
            # are actively opening to drop a seated fastener into its slot/tray!
            jaws_releasing = (
                act is not None
                and act.operator.op_kind in ("motion", "precision_seat")
                and act.skill.gripper.g_target < 0.25
                and self._last_raw_grip < 0.35
                and (robot_state.gripper_norm > 0.22 or self._filt_grip > 0.22)
            )
            mon_vel = np.array([0.0, 0.0, 0.08], dtype=np.float64) if jaws_releasing else ee_lin_vel
            decision: MonitorDecision = self.monitor.update(belief, current_vel=mon_vel, now=t_now)
            need_prec = (not self._running) or (decision.recovery != RecoveryAction.NONE) or (self._perc_tick_count % 4 == 0)
            next_plan_status = self.monitor.to_plan_status(
                vlm_backend=self._last_vlm_backend,
                scene_belief=belief if need_prec else None,
                now=t_now,
            )
            with self._state_lock:
                if (
                    decision.recovery == RecoveryAction.FAILED
                    and robot_state.gripper_norm > 0.22
                    and self.monitor.replan_count <= self.cfg.max_replans
                ):
                    # Closed/partially-closed jaws prevented GripperOpen precondition during replan:
                    # release & open jaws smoothly, then replan immediately!
                    self.adapter.release_grasp()
                    self._held_track_obj = None
                    self._held_rel_pose_in_ee = None
                    self._recovering_open_gripper = True
                    self._recovery_goal = self.monitor.goal
                    self._active_action = None
                    self._plan_status = next_plan_status
                    self._plan_status.state = "RECOVERING"
                    self._plan_status.active_skill = "OpenGripper_recovery"
                    self._plan_status.message = "Opening gripper smoothly before symbolic replanning"
                elif decision.recovery in (RecoveryAction.GOAL_REACHED, RecoveryAction.FAILED):
                    self._active_action = None
                    self._plan_status = next_plan_status
                else:
                    self._active_action = decision.active_action
                    self._plan_status = next_plan_status

                self._goal_elapsed_s = self._plan_status.elapsed_s
                self._goal_precision = self._plan_status.precision
                self._competition_score = self._plan_status.competition_score

        return belief

    def _purge_ghost_and_retarget(
        self,
        ghost_id: str,
        ghost_xy: np.ndarray | None,
        belief: SceneBelief,
    ) -> None:
        """Purge a nonexistent/phantom Pick target and immediately swap any goal atom onto a verified twin."""
        self._purged_ghost_ids.add(ghost_id)
        self._last_seen_objects.pop(ghost_id, None)
        if self._perception is not None:
            self._perception.purge_ghost_track(
                track_id=ghost_id,
                xy=ghost_xy,
                radius_m=0.030,
                ttl_s=12.0,
                now=float(belief.timestamp),
            )
        belief.objects = [o for o in belief.objects if o.id != ghost_id]
        # Swap goal atoms targeting the purged ghost to an alternate verified object of the same mesh class!
        goal = self.monitor.goal
        if goal is not None:
            base_prefix = "_".join(ghost_id.split("_")[:-1]) if "_" in ghost_id else ghost_id
            used_ids = {tok for a in goal.target_atoms for tok in a[1:]}
            alt = next(
                (
                    o
                    for o in belief.objects
                    if o.id != ghost_id
                    and o.id not in used_ids
                    and o.id not in self._purged_ghost_ids
                    and (o.mesh_name == base_prefix or o.id.startswith(base_prefix))
                    and "occluded_memory" not in o.source_cams
                ),
                None,
            )
            if alt is not None:
                goal.target_atoms = [
                    tuple(alt.id if tok == ghost_id else tok for tok in atom)
                    for atom in goal.target_atoms
                ]

    def _perception_monitor_loop(self) -> None:
        dt_target = 1.0 / max(self.cfg.perception_hz, 5.0)
        next_t = time.perf_counter()
        while not self._stop_event.is_set():
            try:
                self.perception_monitor_step(run_monitor=True)
            except Exception:
                logger.exception("Error in perception/monitor loop")
            next_t += dt_target
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.008:
                time.sleep(sleep_s)
            else:
                # Always yield briefly between software-rendered frames so 240 Hz VPP control
                # and FastAPI /api/goal never experience GIL starvation.
                time.sleep(0.012)
                if sleep_s < -0.1:
                    next_t = time.perf_counter()

    # ------------------------------------------------------------------
    # Thread Lifecycle & Deterministic Headless Execution Helper
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the decoupled 240 Hz control thread and 25 Hz perception/monitor thread."""
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._control_thread = threading.Thread(
            target=self._control_loop, name="vpp-control-240hz", daemon=True
        )
        self._perception_thread = threading.Thread(
            target=self._perception_monitor_loop, name="perception-symskill-25hz", daemon=True
        )
        self._control_thread.start()
        self._perception_thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Cleanly stop background loops and shut down VLM worker."""
        self._stop_event.set()
        if self._control_thread is not None:
            self._control_thread.join(timeout=timeout)
            self._control_thread = None
        if self._perception_thread is not None:
            self._perception_thread.join(timeout=timeout)
            self._perception_thread = None
        self._running = False

    def close(self) -> None:
        self.stop()
        self.grounder.shutdown(wait=False)
        if self._camera_sim is not None:
            try:
                self._camera_sim.close()
            except Exception:
                pass
            self._camera_sim = None

    @property
    def is_running(self) -> bool:
        return self._running

    def step_headless(
        self,
        sim_duration_s: float,
        *,
        stop_on_terminal: bool = True,
        perception_every_n: int | None = None,
    ) -> dict[str, Any]:
        """Deterministic stepped execution helper for tests & benchmarks (runs both loops synchronously)."""
        prev_headless = self._headless_mode
        self._headless_mode = True
        t_sim = float(self.adapter._sim_time)
        # Rebase wall-clock timestamps if a goal/blend was installed before entering headless sim-time mode
        if self.monitor.step_start_time > t_sim + 1.0 or self.monitor.step_start_time < 0.0:
            self.monitor.step_start_time = t_sim
        if getattr(self.monitor, "goal_start_time", 0.0) > t_sim + 1.0 or getattr(self.monitor, "goal_start_time", 0.0) < 0.0:
            self.monitor.goal_start_time = t_sim
        if self._blend_start_t > t_sim + 1.0 or self._blend_start_t < 0.0:
            self._blend_start_t = t_sim
        dt = 1.0 / max(self.cfg.control_hz, 50.0)
        n_steps = max(1, int(round(sim_duration_s / dt)))
        perc_period = (
            perception_every_n
            if perception_every_n is not None
            else max(1, int(round(self.cfg.control_hz / max(self.cfg.perception_hz, 1.0))))
        )
        qp_times: list[float] = []
        min_sca = float("inf")
        min_eca = float("inf")
        jnt_violations = 0

        try:
            for k in range(n_steps):
                if k % perc_period == 0:
                    self.perception_monitor_step(run_monitor=True)
                cmd = self.control_step(dt=dt, step_sim=True)
                if cmd is not None:
                    qp_times.append(cmd.safety.qp_ms)
                    min_sca = min(min_sca, cmd.safety.min_sca_score)
                    min_eca = min(min_eca, cmd.safety.min_eca_dist_m)
                    if not self.vpp.jnt_model.is_viable(cmd.q_cmd, cmd.q_dot_cmd):
                        jnt_violations += 1
                if stop_on_terminal:
                    st = self.get_plan_status().state
                    if st in ("SUCCEEDED", "FAILED") and self._pending_grounding_id is None and not self._recovering_open_gripper:
                        break
        finally:
            self._headless_mode = prev_headless

        return {
            "steps_executed": k + 1,
            "plan_status": self.get_plan_status().to_dict(),
            "mean_qp_ms": float(np.mean(qp_times)) if qp_times else 0.0,
            "max_qp_ms": float(np.max(qp_times)) if qp_times else 0.0,
            "min_sca_score": min_sca if math.isfinite(min_sca) else 10.0,
            "min_eca_dist_m": min_eca if math.isfinite(min_eca) else 10.0,
            "jnt_violations": jnt_violations,
            "max_jerk_norm": self._max_jerk_norm,
            "max_lin_vel": self._max_lin_vel,
        }

    # ------------------------------------------------------------------
    # Read-Only Snapshots & Studio HUD Telemetry Packet
    # ------------------------------------------------------------------

    def get_scene_belief(self) -> SceneBelief:
        with self._state_lock:
            return self._scene_belief

    def get_plan_status(self) -> PlanStatus:
        with self._state_lock:
            return self._plan_status

    def get_safety_status(self) -> SafetyStatus:
        with self._state_lock:
            return self._last_safety

    def get_hud_packet(self, include_bboxes: bool = True) -> dict[str, Any]:
        """Compact JSON-serializable telemetry payload streamed at 60 Hz to `local_studio.html`."""
        with self._state_lock:
            plan_d = self._plan_status.to_dict()
            safety_d = self._last_safety.to_dict()
            belief = self._scene_belief
            pmode = self.perception_mode
            tags = self.apriltags_allowed
            manual = self.manual_override
            ds_att = self._last_ds_attractor
            vlm_be = self._last_vlm_backend
            vlm_lat = self._last_vlm_latency_ms
            vlm_st = self._last_vlm_state
            ctrl_hz = (1.0 / float(np.mean(self._ctrl_dt_hist))) if self._ctrl_dt_hist else 0.0
            perc_hz = (1.0 / float(np.mean(self._perc_dt_hist))) if self._perc_dt_hist else 0.0
            mean_qp = float(np.mean(self._qp_ms_hist)) if self._qp_ms_hist else safety_d["qp_ms"]
            max_qp = float(np.max(self._qp_ms_hist)) if self._qp_ms_hist else safety_d["qp_ms"]
            perc_metrics = dict(self._perception.last_metrics) if self._perception is not None else {}

        bboxes: list[dict[str, Any]] = []
        if include_bboxes:
            obs_excl = {o.name: o.excluded for o in belief.obstacles}
            for obj in belief.objects:
                bboxes.append(
                    {
                        "id": obj.id,
                        "type": obj.obj_type,
                        "color": obj.color,
                        "pos": [round(float(v), 4) for v in obj.pose.pos],
                        "quat": [round(float(v), 4) for v in obj.pose.quat_xyzw],
                        "ext": [round(float(v), 4) for v in obj.bbox_extents],
                        "conf": round(float(obj.confidence), 2),
                        "excl": bool(obs_excl.get(obj.id, False)),
                    }
                )

        return {
            "physics_engine": str(getattr(self.twin, "physics_engine", "pybullet")),
            "zero_cheat_physics": bool(getattr(self.adapter, "zero_cheat_physics", False)),
            "plan": plan_d,
            "safety": safety_d,
            "control": {
                "hz": round(ctrl_hz, 1),
                "mean_qp_ms": round(mean_qp, 3),
                "max_qp_ms": round(max_qp, 3),
                "mode": self.cfg.control_mode,
                "manual_override": manual,
                "max_lin_vel": round(self._max_lin_vel, 3),
                "max_jerk": round(self._max_jerk_norm, 1),
            },
            "perception": {
                "mode": pmode,
                "apriltags_allowed": tags,
                "hz": round(perc_hz, 1),
                "tracked_objects": len(belief.objects),
                "wrist_refined": int(perc_metrics.get("wrist_refined", 0)),
                "pose_backend": str(perc_metrics.get("pose_backend", pmode)),
                "depth_backend": str(perc_metrics.get("depth_backend", pmode)),
            },
            "vlm": {
                "backend": vlm_be,
                "state": vlm_st,
                "latency_ms": round(vlm_lat, 1),
            },
            "competition": {
                "elapsed_s": round(self._goal_elapsed_s, 2),
                "precision": round(self._goal_precision, 4),
                "score": round(self._competition_score, 2),
                "goal_image_b64": self._goal_image_b64,
                "randomization": self._active_randomization.to_dict() if self._active_randomization else None,
                "slot_poses": {k: v.to_dict() for k, v in belief.slot_poses.items()},
            },
            "ds_attractor": [round(float(v), 4) for v in ds_att.pos] if ds_att is not None else None,
            "bboxes": bboxes,
        }


__all__ = [
    "PipelineConfig",
    "AutonomousPipeline",
    "DEFAULT_SYMSKILL_LIB_PATH",
]
