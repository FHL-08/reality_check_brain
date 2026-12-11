"""Sim interface: runs rate-free commands on a simulator at the simulator's own rate.

Skills (continuous-time SE(3) fields) and teacher trajectories (time-parameterised joint paths)
contain no control period or per-step limit. This module is the only place that knows them:

- `ServoAdapter.advance(tick)` integrates a skill field exactly over one adapter period
  (`SE3LPVDS.flow`), maps the integrated controlled-frame pose to a TCP target, and moves the
  joints there by a damped-least-squares step, clamped by the simulator's per-step joint limit and
  the robot's flange-speed stop, and admitted only inside the robot's safety box and J1/J3 ranges.
- `ServoAdapter.play(trajectory)` samples a timed joint trajectory at the adapter period,
  dilating time where the simulator's per-step clamp would otherwise cut the path.
- `ServoAdapter.hold(gripper, seconds, until)` holds the arm and commands the gripper.

`EngineAdapter` drives the a4979fc competition engine (20 Hz joint deltas). Track B's 2 ms UR servo
driver replaces it by implementing the same small interface; nothing above this module changes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from brain.symskill import ur_ik

FLANGE_MARGIN = 2.0 / 3.0  # fraction of the robot's flange-speed stop commanded at most
PLANE_MARGIN = 0.01  # m inside the safety planes
DLS_DAMPING = 0.01


@dataclass
class SkillTick:
    """One request to follow a skill field: the controlled frame's pose X in the skill frame, the
    field, and how a controlled-frame pose maps to a TCP pose in the robot base frame."""

    X: np.ndarray
    skill: object  # lpv_ds.SE3LPVDS
    to_tcp: Callable[[np.ndarray], np.ndarray]
    gripper: float


@dataclass
class Trajectory:
    """A timed joint path: q(t) piecewise linear through (t[i], q[i])."""

    t: np.ndarray
    q: np.ndarray

    def at(self, tau: float) -> np.ndarray:
        tau = min(max(tau, float(self.t[0])), float(self.t[-1]))
        return np.array([np.interp(tau, self.t, self.q[:, j]) for j in range(self.q.shape[1])])


_KIN = None


def _limits():
    """The robot's published limits (rc_engine/arm_limits.py) -- data, read from the engine pack."""
    from brain.symskill.cell import import_engine

    import_engine()
    from rc_engine import arm_limits

    return arm_limits


def robot_limits_margin(q) -> float:
    """Minimum clearance (m) inside the robot's safety planes beyond PLANE_MARGIN, or -inf if
    any joint limit is violated."""
    global _KIN
    L = _limits()
    BOX_BODIES, J1_RANGE, J3_RANGE, SAFETY_PLANES = L.BOX_BODIES, L.J1_RANGE, L.J3_RANGE, L.SAFETY_PLANES
    q_arr = np.asarray(q, dtype=np.float64)
    if np.any(np.abs(q_arr) > 2.0 * math.pi - 0.02):
        return -float("inf")
    if not (J1_RANGE[0] <= q_arr[0] <= J1_RANGE[1] and J3_RANGE[0] <= q_arr[2] <= J3_RANGE[1]):
        return -float("inf")
    if _KIN is None:
        from brain.control.dq_kinematics import UR12eDQKinematics

        _KIN = UR12eDQKinematics(base_pos=(0.0, 0.0, 0.0), tcp_offset=(0.0, 0.0, 0.0))
    frames, _, _ = _KIN.fk_chain(q_arr)
    pts = np.array([frames[b][0] for b in BOX_BODIES])
    return min(
        float(np.min(sign * (pts[:, axis] - bound)) - PLANE_MARGIN)
        for axis, bound, sign in SAFETY_PLANES.values()
    )


def robot_limits_ok(q) -> bool:
    """The real arm's safety configuration (rc_engine/arm_limits.py): J1/J3 inside their ranges,
    all revolute joints inside +-2pi, and every UR joint origin inside the safety planes
    (PLANE_MARGIN inside), URDF link chain."""
    return robot_limits_margin(q) >= 0.0


def _pose_err(T_from, T_to) -> np.ndarray:
    return ur_ik._pose_err(T_from, T_to)


class ServoAdapter:
    """Shared servo logic; subclasses set PERIOD (s), CLAMP (rad per period) and implement _send."""

    PERIOD: float
    CLAMP: float

    def __init__(self):
        self.success = False
        self.stop = None
        self.q_meas = np.zeros(6)
        self.g_meas = 1.0
        self.step_diag: dict = {}

    # ---- to implement
    def _send(self, delta: np.ndarray, g: float) -> None: ...
    def target(self) -> np.ndarray: ...
    def time(self) -> float: ...
    def scene(self): ...

    def q(self) -> np.ndarray:
        return self.q_meas.copy()

    def gripper(self) -> float:
        return self.g_meas

    def done(self) -> bool:
        """The simulator will not move the robot any more (a protective stop ended the episode).
        Task success is reported separately (`success`): a demonstration keeps recording past it."""
        return self.stop is not None

    # ---- motion
    def _admissible_step(self, dq: np.ndarray) -> np.ndarray:
        """dq scaled into the per-period clamp and the flange-speed limit, then shortened until the
        resulting configuration is inside the robot's limits (zero if no fraction is)."""
        STOP_SPEED = _limits().STOP_SPEED
        s = 1.0
        m = float(np.abs(dq).max())
        joint_clamped = m > self.CLAMP
        if joint_clamped:
            s = self.CLAMP / m
        f0 = ur_ik.fk_tool0(self.q_meas)[:3, 3]
        f1 = ur_ik.fk_tool0(self.q_meas + dq * s)[:3, 3]
        v = float(np.linalg.norm(f1 - f0)) / self.PERIOD
        vmax = FLANGE_MARGIN * STOP_SPEED
        flange_scaled = v > vmax
        if flange_scaled:
            s *= vmax / v
        for frac in (1.0, 0.5, 0.25):
            if robot_limits_ok(self.q_meas + dq * s * frac):
                step = dq * s * frac
                self.step_diag = {
                    "input_max_rad": m,
                    "output_max_rad": float(np.abs(step).max()),
                    "joint_clamped": joint_clamped,
                    "flange_scaled": flange_scaled,
                    "safety_fraction": float(frac),
                    "safety_veto": False,
                }
                return step
        self.step_diag = {
            "input_max_rad": m,
            "output_max_rad": 0.0,
            "joint_clamped": joint_clamped,
            "flange_scaled": flange_scaled,
            "safety_fraction": 0.0,
            "safety_veto": True,
        }
        return np.zeros(6)

    def advance(self, tick: SkillTick) -> bool:
        """Integrate the skill field over one period and servo toward the resulting TCP pose.
        Returns False when the robot's limits admit no motion."""
        X = tick.X
        x1, R1 = tick.skill.flow(X[:3, 3], X[:3, :3], self.PERIOD)
        X1 = np.eye(4)
        X1[:3, :3], X1[:3, 3] = R1, x1
        T_goal = tick.to_tcp(X1)
        T_now = ur_ik.fk_tcp(self.q_meas)
        J = ur_ik.jacobian_tcp(self.q_meas)
        err = _pose_err(T_now, T_goal)
        dq = J.T @ np.linalg.solve(J @ J.T + DLS_DAMPING**2 * np.eye(6), err)
        step = self._admissible_step(dq)
        self._send(self.q_meas + step - self.target(), tick.gripper)
        return bool(np.any(step))

    def hold(self, g: float, seconds: float, until: Callable[[], bool] | None = None) -> None:
        for _ in range(max(1, math.ceil(seconds / self.PERIOD))):
            if self.done():
                return
            self._send(np.zeros(6), g)
            if until is not None and until():
                return

    def play(self, traj: Trajectory, g: float, on_tick: Callable[[], bool] | None = None) -> bool:
        """Follow a timed joint trajectory from the current servo target. Time is dilated wherever a
        period of the trajectory would exceed the per-step clamp. on_tick() returning True stops
        early (e.g. a force threshold). Returns False if it stopped early or the episode ended."""
        tau = float(traj.t[0])
        while tau < float(traj.t[-1]):
            if self.done():
                return False
            q_now = self.target()
            dt = self.PERIOD
            while True:
                q_next = traj.at(tau + dt)
                if float(np.abs(q_next - q_now).max()) <= self.CLAMP or dt < 1e-6:
                    break
                dt *= 0.5
            tau += dt
            self._send(traj.at(tau) - q_now, g)
            if on_tick is not None and on_tick():
                return False
        return not self.done()


class EngineAdapter(ServoAdapter):
    """The a4979fc engine (RC_SAFETY_STOP governs protective stops): 20 Hz joint deltas."""

    def __init__(self, env, on_step: Callable | None = None, initial_obs=None):
        super().__init__()
        from rc_engine.arm_limits import JOINT_STEP_CLAMP
        from rc_engine.tasks.tabletop import CONTROL_DT

        self.env = env
        self.PERIOD = float(CONTROL_DT)
        self.CLAMP = float(JOINT_STEP_CLAMP)
        self.on_step = on_step
        steps = env.max_steps if getattr(env, "max_steps", None) is not None else env.spec.episode_length
        self.budget_s = float(steps) * self.PERIOD
        obs0 = initial_obs if initial_obs is not None else env._obs()
        self.q_meas = np.array(obs0.joint_pos, dtype=np.float64)
        self.g_meas = float(obs0.gripper)
        self.g_cmd = 1.0
        self.peaks: dict = {}

    def _send(self, delta, g):
        from rc_engine.schema import JointDelta

        res = self.env.step(JointDelta(np.asarray(delta, dtype=np.float64), float(g)))
        self.g_cmd = float(g)
        self.q_meas = np.array(res.obs.joint_pos, dtype=np.float64)
        self.g_meas = float(res.obs.gripper)
        lim = res.limits or {}
        if lim.get("protective_stop") and self.stop is None:
            self.stop = lim["protective_stop"]
        self.peaks = dict(lim.get("safety_peaks") or self.peaks)  # measured even when stops are not enforced
        self.success = bool(res.success) or self.success
        if self.on_step is not None:
            self.on_step(res, float(g))

    def target(self) -> np.ndarray:
        return np.array(self.env.target, dtype=np.float64)

    def time(self) -> float:
        return self.env.step_count * self.PERIOD

    def observation_time(self) -> float:
        """Exposure time of the newest runtime observation; the oracle scene is current."""
        return self.time()

    def observation_failure_count(self) -> int:
        return 0

    def wait_for_observation_after(self, exposure_time: float) -> bool:
        """Wait until the runtime scene includes an exposure after `exposure_time`.

        The oracle/noisy stand-ins evaluate the current state after every control step. Camera-fed
        subclasses override this with their asynchronous sensor cadence.
        """
        deadline = self.time() + 1.0
        while not self.done() and self.time() <= deadline:
            if self.observation_time() >= float(exposure_time):
                return True
            self.hold(self.g_cmd, self.PERIOD)
        return self.observation_time() >= float(exposure_time)

    def truth(self):
        """The simulator's true object poses (evaluation, and the perception stand-in's input)."""
        from brain.symskill.scene import sim_scene

        return sim_scene(self.env)

    def scene(self):
        """Oracle scene contract: exact truth mean with exact covariance.

        Posterior-width evaluation belongs to NoisyPoseEngineAdapter or the camera-fed provider.
        Keeping a nonzero perception covariance here would make the oracle simultaneously know
        the truth and not know it, and would make static fixture survey error dominate control
        noise that the oracle explicitly does not have.
        """
        scene = self.truth()
        return replace(
            scene, objects=tuple(replace(obj, pose_covariance=np.zeros((6, 6))) for obj in scene.objects)
        )


class ObservedEngineAdapter(EngineAdapter):
    """Engine adapter whose runtime scene comes only from RGB plus measured FK.

    Engine object state remains available to the oracle adapter for scoring/oracle evaluation,
    but this class never calls that path. `scene()` returns the newest completed camera posterior.
    """

    PERCEPTION_STRIDE_STEPS = 10

    def __init__(self, env, initial_obs=None, seed: int = 0, on_step=None):
        obs0 = initial_obs if initial_obs is not None else env._obs()
        super().__init__(env, on_step=on_step, initial_obs=obs0)
        from brain.symskill.hybrid import warm_chance_workers
        from brain.symskill.observed_scene import ObservationSceneProvider

        # Fork chance workers before CUDA, GL and camera threads exist. They then persist for the
        # episode instead of being recreated inside the control loop.
        warm_chance_workers()
        self._user_on_step = on_step
        self.on_step = self._observe_step
        # Camera discovery owns instance count, class and existence. The instruction/goal
        # specification is parsed later by the planner; no task inventory is injected here.
        self.provider = ObservationSceneProvider()
        self.episode_seed = int(seed)
        self.latest_obs = obs0
        if not self.latest_obs.images:
            raise ValueError("observation-fed runtime requires env.render=True")
        self._localizing = True
        self.localization_seconds = 0.0
        try:
            self._localize_cameras()
        finally:
            self._localizing = False
        if self.provider.calibration is None:
            loc = getattr(self.provider, "localizer", None)
            diag = ""
            if loc is not None:
                n_stereo = sum(
                    1 for _f, _d, st in getattr(loc, "_pending", {}).get("wrist", []) if st is not None
                )
                diag = (
                    f" (frames={getattr(loc, 'frames_seen', 0)}, "
                    f"fixture_guess={getattr(loc, '_fixture_guess', None) is not None}, "
                    f"side_guesses={sorted(getattr(loc, '_side_guess', {}).keys())}, "
                    f"wrist_stereo={n_stereo})"
                )
            raise RuntimeError(f"online side-camera localisation did not initialise{diag}")
        self.localization_seconds = float(self.time())
        self._last_loc_q = self.q().copy()
        self.provider.update(
            self.latest_obs, self.episode_seed, self.time(), block=True, commanded_opening=float(self.g_cmd)
        )
        self._last_perception_step = int(self.env.step_count)
        # Cameras are rendered strictly on deterministic sim-time cadence boundaries so episode
        # observations and timing do not depend on CPU/GPU wall-clock latency.
        self.env.render = False

    def _localize_cameras(self) -> None:
        """Estimate left/right camera extrinsics and table plane from wrist motion stereo and arm contours.

        Drives ordinary limit-checked joint motion around the start configuration, feeding
        synchronous RGB/encoder bundles into Track E's SideCameraLocalizer at the calibrated
        10-step (0.5 s) stride. No nominal or true camera pose is read.
        """

        def _validate_rgb(obs) -> None:
            for v in ("wrist", "left", "right"):
                im = obs.images.get(v)
                if im is None or not np.all(np.isfinite(im)) or float(np.std(im)) < 2.0:
                    std_v = float(np.std(im)) if im is not None else -1.0
                    raise RuntimeError(f"EGL render corruption: degenerate {v} frame (std={std_v:.3f})")

        q0 = self.q()
        _validate_rgb(self.latest_obs)
        self.provider.localize_cameras(self.latest_obs, self.episode_seed, self.time())
        offsets = (
            np.array([0.35, -0.28, 0.22, 0.18, -0.32, 0.20]),
            np.array([-0.28, 0.24, -0.25, -0.15, 0.30, -0.18]),
            np.array([0.20, 0.12, -0.18, 0.24, 0.18, 0.15]),
            np.array([-0.22, -0.16, 0.26, -0.22, -0.20, 0.18]),
            np.zeros(6),
        )
        step_counter = 0
        stride = 10
        for offset in offsets:
            target = q0 + offset
            for _ in range(50):
                if self.done():
                    return
                delta = target - self.q()
                if float(np.max(np.abs(delta))) < 0.015:
                    break
                step = self._admissible_step(delta)
                if not np.any(step):
                    break
                step_counter += 1
                capture = step_counter % stride == 0
                self.env.render = capture
                try:
                    super()._send(self.q_meas + step - self.target(), 1.0)
                finally:
                    self.env.render = False
                if capture and self.latest_obs.images:
                    _validate_rgb(self.latest_obs)
                    self.provider.localize_cameras(self.latest_obs, self.episode_seed, self.time())
        # Ensure one final rendered observation at the returned home pose for initial scene discovery.
        self.env.render = True
        try:
            super()._send(np.zeros(6), 1.0)
        finally:
            self.env.render = False
        if self.latest_obs.images:
            _validate_rgb(self.latest_obs)
            self.provider.localize_cameras(self.latest_obs, self.episode_seed, self.time())

    def _perception_due(self) -> bool:
        last_step = getattr(self, "_last_perception_step", -self.PERCEPTION_STRIDE_STEPS)
        return (int(self.env.step_count) + 1 - int(last_step)) >= int(self.PERCEPTION_STRIDE_STEPS)

    def _send(self, delta, g):
        self.env.render = self._perception_due()
        try:
            super()._send(delta, g)
        finally:
            self.env.render = False

    def _observe_step(self, res, g):
        if res.obs.images:
            self.latest_obs = res.obs
            if not getattr(self, "_localizing", False):
                self._last_perception_step = int(self.env.step_count)
                # Feed ordinary open-arm manipulation frames into SideCameraLocalizer whenever
                # the arm moves to a new pose (strictly on the control thread so GL never crosses
                # threads, and gated on open jaws so a carried part never distorts arm contours).
                q_now = np.asarray(res.obs.joint_pos, dtype=float)
                last_loc_q = getattr(self, "_last_loc_q", None)
                if float(res.obs.gripper) >= 0.8 and (
                    last_loc_q is None or float(np.linalg.norm(q_now - last_loc_q)) >= 0.15
                ):
                    self.provider.localize_cameras(res.obs, self.episode_seed, self.time())
                    self._last_loc_q = q_now.copy()
                self.provider.update(
                    res.obs, self.episode_seed, self.time(), block=True, commanded_opening=float(g)
                )
        if self._user_on_step is not None:
            self._user_on_step(res, g)

    def clear_held_class_prior(self):
        self.provider.clear_held_class_prior()

    def set_held_class_prior(self, class_distribution):
        """Camera-only grasp context: class evidence belonging to the bound perceived instance."""
        self.provider.set_held_class_prior(class_distribution)

    def scene(self):
        """Newest completed camera-derived posterior; never simulator object truth."""
        return self.provider.scene()

    def observation_time(self) -> float:
        """Oldest camera exposure contributing to the newest completed posterior.

        The three cameras belong to one exposure bundle. Taking the minimum is conservative when
        their timestamps ever differ: a decision after `t` must not use any older pixels.
        """
        timestamps = self.scene().timestamps
        vals = [float(timestamps[v]) for v in ("left", "right", "wrist") if v in timestamps]
        return min(vals) if vals else float("-inf")

    def observation_failure_count(self) -> int:
        return int(self.provider.failure_count)

    def observation_state(self):
        """Newest posterior and synchronized joint encoders as one atomic pair."""
        return self.provider.observation_state()

    def observation_joint_positions(self) -> np.ndarray:
        """Joint encoders belonging to the newest completed camera posterior."""
        return self.provider.observation_joint_positions()

    def wait_for_observation_after(self, exposure_time: float) -> bool:
        """Hold the arm until a post-`exposure_time` camera bundle reaches the posterior.

        Driven strictly on the deterministic sim-time perception cadence so waiting time and
        observed exposures are invariant to CPU/GPU wall-clock latency.
        """
        deadline = self.time() + float(self.PERCEPTION_STRIDE_STEPS + 2) * self.PERIOD
        while not self.done() and self.time() <= deadline:
            if self.observation_time() >= float(exposure_time):
                return True
            self.hold(self.g_cmd, self.PERIOD)
        return bool(self.observation_time() >= float(exposure_time))

    def close(self):
        self.provider.close()


STATIC_POSTERIOR_SIGMA = np.array([0.002, 0.002, 0.002] + [math.radians(2.0)] * 3)
HELD_POSTERIOR_SIGMA = np.array([0.005, 0.005, 0.005] + [math.radians(45.0)] * 3)
STATIC_POSTERIOR_COVARIANCE = np.diag(STATIC_POSTERIOR_SIGMA**2)
HELD_POSTERIOR_COVARIANCE = np.diag(HELD_POSTERIOR_SIGMA**2)
HELD_LIFT_Z_M = 0.03


class NoisyPoseEngineAdapter(EngineAdapter):
    """Engine adapter whose perception stand-in uses mode-aware posterior widths.

    Static objects use a few-millimetre/few-degree posterior. A lifted object uses the wide held-part
    posterior measured by Track E before recalibration (median rotational spread about 39-56 deg,
    represented here by 45 deg sigma). The physical simulator is unchanged. Errors are fixed within
    each mode rather than resampled every frame; the held error is added when lift is first observed.
    """

    def __init__(self, env, noise_seed: int, on_step=None):
        super().__init__(env, on_step=on_step)
        self.noise_rng = np.random.default_rng(int(noise_seed))
        self._pose_errors = {}
        self._held_errors = {}
        self._initial_z = {}

    def scene(self):
        from scipy.spatial.transform import Rotation

        from brain.types import PoseSE3

        scene = super().scene()
        objs = []
        for obj in scene.objects:
            T = obj.pose.to_matrix()
            z = float(T[2, 3])
            self._initial_z.setdefault(obj.id, z)
            held = obj.id != "fixture" and z - self._initial_z[obj.id] > HELD_LIFT_Z_M
            if obj.id not in self._pose_errors:
                self._pose_errors[obj.id] = self.noise_rng.multivariate_normal(
                    np.zeros(6), STATIC_POSTERIOR_COVARIANCE
                )
            err = np.array(self._pose_errors[obj.id], dtype=np.float64, copy=True)
            if held:
                if obj.id not in self._held_errors:
                    self._held_errors[obj.id] = self.noise_rng.multivariate_normal(
                        np.zeros(6), HELD_POSTERIOR_COVARIANCE
                    )
                err = err + self._held_errors[obj.id]
            cov = HELD_POSTERIOR_COVARIANCE if held else STATIC_POSTERIOR_COVARIANCE
            Tn = np.asarray(T, dtype=np.float64).copy()
            # Contract convention: translation in base frame, rotational error as a left perturbation.
            Tn[:3, :3] = Rotation.from_rotvec(err[3:]).as_matrix() @ Tn[:3, :3]
            Tn[:3, 3] = Tn[:3, 3] + err[:3]
            objs.append(replace(obj, pose=PoseSE3.from_matrix(Tn), pose_covariance=cov))
        return replace(scene, objects=tuple(objs))
