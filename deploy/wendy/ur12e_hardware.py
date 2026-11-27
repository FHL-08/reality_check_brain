"""UR12e + Robotiq 2F-140 + OAK-D Lite + Robotiq Wrist Camera Hardware Adapter for WendyOS.

Implements the same runtime interface as `brain/runtime/sim_adapter.py` (`PyBulletSimAdapter`)
so our 3-loop `AutonomousPipeline` (SymSkill + VPP-VC + MultiCamPerception) runs identically
across three selectable hardware backends (`--hardware mock|sim_bridge|ur12e`):

  1. `MockUR12eHardwareAdapter` (`mock`):
     Pure-NumPy + `UR12eDQKinematics` kinematic simulator with synthetic 3D-printed & metallic
     tabletop parts, grasp attachment simulation, synthetic overhead RGB-D frames, and wrist RGB
     frames with metric depth recovered via `DanielDepthEstimator`.
  2. `SimBridgeUR12eHardwareAdapter` (`sim_bridge`):
     HTTP/MJPEG bridge to a live Isaac Sim or `sim/dashboard/local_studio.py` simulation server.
  3. `RealUR12eHardwareAdapter` (`ur12e`):
     Production competition hardware driver:
       - UR12e RTDE (port 30004) 500 Hz `speedJ` velocity control + `speedStop` E-stop
       - Robotiq 2F-140 URCap TCP socket (port 63352) with jaw position & object-detect readout
       - Overhead OAK-D Lite (`depthai` ColorCamera + aligned StereoDepth -> metric depth)
       - Robotiq Wrist Camera (`/dev/video0` OpenCV UVC) + `DanielDepthEstimator` metric depth
       - Independent `HardwareSafetyGuard` enforcing workspace geofence, pedestal keep-out,
         joint velocity/acceleration bounds, command watchdog, and latched E-stop.
"""
from __future__ import annotations

import abc
import io
import json
import logging
import math
import os
import socket
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Self

import cv2
import numpy as np
from PIL import Image

from brain.control.dq_kinematics import (
    UR12E_BASE_POS,
    UR12E_Q_DDOT_MAX,
    UR12E_Q_DOT_MAX,
    UR12E_Q_MAX,
    UR12E_Q_MIN,
    UR12E_READY_Q,
    UR12eDQKinematics,
)
from brain.perception.calibration import MultiCameraRig
from brain.perception.camera_sim import RGBDFrame
from brain.perception.daniel_adapter import DanielDepthEstimator, compute_table_plane_depth
from brain.types import (
    OBJECT_TYPE_SYMMETRY,
    TCP_OFFSET_IN_TOOL0,
    DetectedObject,
    Obstacle3D,
    PoseSE3,
    RobotState,
    SceneBelief,
)
from sim.config import DEFAULT_SCENE_CFG, SceneConfig

logger = logging.getLogger(__name__)

DEFAULT_UR12E_RTDE_PORT = 30004
DEFAULT_ROBOTIQ_URCAP_PORT = 63352


# ---------------------------------------------------------------------------
# Hardware Geofence & E-Stop Safety Guard (Independent of VPP-VC)
# ---------------------------------------------------------------------------


@dataclass
class HardwareGeofenceConfig:
    """World-frame physical safety envelope aligned with `sim/config.py` (table center = origin)."""

    # Green felt mat is X in [-0.28, +0.28], Y in [-0.45, +0.45], Z_top = 0.0025 m
    x_min: float = -0.36
    x_max: float = 0.36
    y_min: float = -0.52
    y_max: float = 0.52
    z_min: float = 0.008  # safe floor above green mat + 2F-140 pad clearance
    z_max: float = 0.68   # safe ceiling well below overhead OAK-D Lite (z=1.08 m)
    pedestal_xy: tuple[float, float] = (float(UR12E_BASE_POS[0]), float(UR12E_BASE_POS[1]))
    pedestal_exclusion_radius_m: float = 0.16
    max_reach_from_base_m: float = 1.24  # strictly inside UR12e 1.30 m reach

    # Kinematic rate & watchdog guards
    speed_scale: float = 0.75  # conservative scale factor on UR12e hardware speed limits
    max_joint_accel_rps2: float = 6.0
    max_gripper_rate_per_s: float = 3.0
    watchdog_timeout_s: float = 0.50


@dataclass
class SafetyGuardReport:
    """Outcome of hardware geofence / velocity / E-stop filtering for one control tick."""

    clamped: bool = False
    estopped: bool = False
    watchdog_tripped: bool = False
    geofence_clamped: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clamped": self.clamped,
            "estopped": self.estopped,
            "watchdog_tripped": self.watchdog_tripped,
            "geofence_clamped": self.geofence_clamped,
            "reasons": list(self.reasons),
        }


class HardwareSafetyGuard:
    """Thread-safe hardware-layer E-stop, watchdog, joint-rate, and Cartesian geofence guard."""

    def __init__(
        self,
        config: HardwareGeofenceConfig | None = None,
        kinematics: UR12eDQKinematics | None = None,
    ) -> None:
        self.cfg = config if config is not None else HardwareGeofenceConfig()
        self.kin = kinematics if kinematics is not None else UR12eDQKinematics(tcp_offset=TCP_OFFSET_IN_TOOL0)
        self._lock = threading.RLock()
        self._estopped: bool = False
        self._estop_reason: str = ""
        self._last_heartbeat_s: float = time.monotonic()
        self._prev_q_dot: np.ndarray = np.zeros(6, dtype=np.float64)
        self._q_dot_limit = UR12E_Q_DOT_MAX * float(np.clip(self.cfg.speed_scale, 0.05, 1.0))
        self._q_ddot_limit = np.minimum(UR12E_Q_DDOT_MAX, float(self.cfg.max_joint_accel_rps2))

    @property
    def is_estopped(self) -> bool:
        with self._lock:
            return self._estopped

    @property
    def estop_reason(self) -> str:
        with self._lock:
            return self._estop_reason

    def trigger_estop(self, reason: str = "operator_estop") -> None:
        with self._lock:
            self._estopped = True
            self._estop_reason = str(reason)
            self._prev_q_dot[:] = 0.0

    def clear_estop(self) -> None:
        with self._lock:
            self._estopped = False
            self._estop_reason = ""
            self._prev_q_dot[:] = 0.0
            self._last_heartbeat_s = time.monotonic()

    def pet_watchdog(self, now: float | None = None) -> None:
        with self._lock:
            self._last_heartbeat_s = time.monotonic() if now is None else float(now)

    def watchdog_age_s(self, now: float | None = None) -> float:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            return max(0.0, t - self._last_heartbeat_s)

    def is_watchdog_expired(self, now: float | None = None) -> bool:
        return self.watchdog_age_s(now) > self.cfg.watchdog_timeout_s

    def geofence_violation_margin(self, pos_xyz: np.ndarray) -> tuple[float, list[str]]:
        """Return `(max_violation_m, reasons)` where `max_violation_m == 0.0` means strictly inside geofence."""
        p = np.asarray(pos_xyz, dtype=np.float64).reshape(3)
        reasons: list[str] = []
        v = 0.0

        if p[0] < self.cfg.x_min:
            v = max(v, self.cfg.x_min - float(p[0]))
            reasons.append("geofence_x_min")
        elif p[0] > self.cfg.x_max:
            v = max(v, float(p[0]) - self.cfg.x_max)
            reasons.append("geofence_x_max")

        if p[1] < self.cfg.y_min:
            v = max(v, self.cfg.y_min - float(p[1]))
            reasons.append("geofence_y_min")
        elif p[1] > self.cfg.y_max:
            v = max(v, float(p[1]) - self.cfg.y_max)
            reasons.append("geofence_y_max")

        if p[2] < self.cfg.z_min:
            v = max(v, self.cfg.z_min - float(p[2]))
            reasons.append("geofence_z_min")
        elif p[2] > self.cfg.z_max:
            v = max(v, float(p[2]) - self.cfg.z_max)
            reasons.append("geofence_z_max")

        px, py = self.cfg.pedestal_xy
        d_ped = math.hypot(float(p[0]) - px, float(p[1]) - py)
        if d_ped < self.cfg.pedestal_exclusion_radius_m:
            v = max(v, self.cfg.pedestal_exclusion_radius_m - d_ped)
            reasons.append("pedestal_keepout")

        d_base = float(np.linalg.norm(p - np.array([px, py, 0.0], dtype=np.float64)))
        if d_base > self.cfg.max_reach_from_base_m:
            v = max(v, d_base - self.cfg.max_reach_from_base_m)
            reasons.append("max_reach")

        return v, reasons

    def filter_velocity_command(
        self,
        q_current: np.ndarray,
        q_dot_cmd: np.ndarray,
        gripper_norm: float | None,
        current_gripper: float,
        dt: float,
        *,
        check_watchdog: bool = False,
        now: float | None = None,
    ) -> tuple[np.ndarray, float, SafetyGuardReport]:
        """Validate and clamp a 6-DoF joint velocity + gripper command before hitting UR12e `speedJ`."""
        dt = max(float(dt), 1e-4)
        q_cur = np.asarray(q_current, dtype=np.float64).reshape(6)
        qd = np.asarray(q_dot_cmd, dtype=np.float64).reshape(6).copy()
        cur_g = float(np.clip(current_gripper, 0.0, 1.0))
        report = SafetyGuardReport()

        with self._lock:
            if self._estopped:
                report.clamped = True
                report.estopped = True
                report.reasons.append(f"estop:{self._estop_reason}")
                self._prev_q_dot[:] = 0.0
                return np.zeros(6, dtype=np.float64), cur_g, report

            if check_watchdog:
                t_now = time.monotonic() if now is None else float(now)
                if (t_now - self._last_heartbeat_s) > self.cfg.watchdog_timeout_s:
                    report.clamped = True
                    report.watchdog_tripped = True
                    report.reasons.append("watchdog_timeout")
                    self._prev_q_dot[:] = 0.0
                    return np.zeros(6, dtype=np.float64), cur_g, report

            if not np.all(np.isfinite(qd)):
                report.clamped = True
                report.reasons.append("non_finite_q_dot")
                qd = np.zeros(6, dtype=np.float64)

            # 1. Joint velocity bounds
            qd_vel_clamped = np.clip(qd, -self._q_dot_limit, self._q_dot_limit)
            if not np.allclose(qd_vel_clamped, qd, atol=1e-9):
                report.clamped = True
                report.reasons.append("joint_vel_clamp")
                qd = qd_vel_clamped

            # 2. Joint acceleration bounds
            max_dqd = self._q_ddot_limit * dt
            dqd = qd - self._prev_q_dot
            if np.any(np.abs(dqd) > max_dqd + 1e-9):
                qd = self._prev_q_dot + np.clip(dqd, -max_dqd, max_dqd)
                report.clamped = True
                report.reasons.append("joint_accel_clamp")

            # 3. Joint position bounds: block motion further past UR12E_Q_MIN / MAX
            q_pred = q_cur + qd * dt
            for i in range(6):
                if (q_pred[i] < UR12E_Q_MIN[i] and qd[i] < 0.0) or (
                    q_pred[i] > UR12E_Q_MAX[i] and qd[i] > 0.0
                ):
                    qd[i] = 0.0
                    report.clamped = True
                    if "joint_pos_limit" not in report.reasons:
                        report.reasons.append("joint_pos_limit")

            # 4. Cartesian TCP workspace geofence via analytical DQ FK
            cur_tcp = self.kin.fk_ee(q_cur).pos
            pred_tcp = self.kin.fk_ee(q_cur + qd * dt).pos
            cur_viol, _ = self.geofence_violation_margin(cur_tcp)
            pred_viol, pred_reasons = self.geofence_violation_margin(pred_tcp)
            if pred_viol > 1e-6 and pred_viol >= cur_viol - 1e-9:
                # Outward geofence violation: halt outward velocity immediately (allows inward recovery!)
                qd[:] = 0.0
                report.clamped = True
                report.geofence_clamped = True
                report.reasons.extend(pred_reasons)

            # 5. Gripper rate & range guard
            if gripper_norm is None:
                safe_g = cur_g
            else:
                tgt_g = float(np.clip(gripper_norm, 0.0, 1.0))
                max_dg = self.cfg.max_gripper_rate_per_s * dt
                dg = float(np.clip(tgt_g - cur_g, -max_dg, max_dg))
                safe_g = float(np.clip(cur_g + dg, 0.0, 1.0))

            self._prev_q_dot = qd.copy()
            return qd, safe_g, report


# ---------------------------------------------------------------------------
# Twin & Camera Bridge Shims (Plug directly into AutonomousPipeline)
# ---------------------------------------------------------------------------


class HardwareTwinShim:
    """Minimal shim satisfying `AutonomousPipeline`'s `twin` attributes without PyBullet."""

    def __init__(self, adapter: UR12eHardwareAdapter, cfg: SceneConfig = DEFAULT_SCENE_CFG) -> None:
        self._adapter = adapter
        self.cfg = cfg
        self.sim_lock = adapter.lock
        self.arm_targets = np.array(cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target: float = 0.0
        self.paused: bool = False
        self.step_count: int = 0

    def reset(self, seed: int | None = None) -> None:
        self._adapter.reset_home(seed=seed)
        self.arm_targets = np.array(self.cfg.robot.ready_joints, dtype=np.float64)
        self.gripper_target = 0.0
        self.step_count = 0


class HardwareCameraBridge:
    """Drop-in replacement for `PyBulletCameraSim` backed by live/mock hardware RGB-D sensors."""

    def __init__(self, adapter: UR12eHardwareAdapter) -> None:
        self._adapter = adapter
        self._last_oh: RGBDFrame | None = None
        self._last_wr: RGBDFrame | None = None

    def sync_from_twin(self, _twin: Any) -> None:
        # Hardware cameras are live; capture synchronized pair once per perception tick
        self._last_oh, self._last_wr = self._adapter.get_camera_frames()

    def render_overhead(self, hide_robot: bool = False, hide_aruco: bool = False) -> RGBDFrame:
        if self._last_oh is None:
            self._last_oh, self._last_wr = self._adapter.get_camera_frames()
        return self._last_oh

    def render_wrist(
        self, T_world_wrist_optical: PoseSE3 | None = None, hide_aruco: bool = False
    ) -> RGBDFrame:
        if self._last_wr is None:
            self._last_oh, self._last_wr = self._adapter.get_camera_frames()
        return self._last_wr

    def get_robot_link_positions(self) -> list[np.ndarray]:
        return self._adapter.get_robot_link_positions()

    def close(self) -> None:
        self._last_oh = None
        self._last_wr = None


# ---------------------------------------------------------------------------
# Abstract Hardware Adapter (Interface-Compatible with PyBulletSimAdapter)
# ---------------------------------------------------------------------------


class UR12eHardwareAdapter(abc.ABC):
    """Base adapter matching `PyBulletSimAdapter` + real hardware `send_velocity_command`."""

    def __init__(
        self,
        *,
        cfg: SceneConfig = DEFAULT_SCENE_CFG,
        safety_config: HardwareGeofenceConfig | None = None,
        rig: MultiCameraRig | None = None,
        control_hz: float = 240.0,
        daniel_onnx_path: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.lock = threading.RLock()
        self.kin = UR12eDQKinematics(base_pos=cfg.robot.base_pos, tcp_offset=TCP_OFFSET_IN_TOOL0)
        self.safety = HardwareSafetyGuard(config=safety_config, kinematics=self.kin)
        self.rig = rig if rig is not None else MultiCameraRig.default_ur12e_rig(
            cfg=cfg, overhead_res=(320, 240), wrist_res=(320, 240), apriltags_allowed=False
        )
        from brain.perception.daniel_adapter import DanielConfig

        self.daniel = DanielDepthEstimator(DanielConfig(onnx_path=daniel_onnx_path))
        self.dt: float = 1.0 / max(float(control_hz), 1.0)
        self._sim_time: float = 0.0
        self._grasped_obj_name: str | None = None
        self._last_safety_report: SafetyGuardReport = SafetyGuardReport()
        self._last_wrist_depth_meta: dict[str, Any] = {}
        self._connected: bool = False
        self.twin = HardwareTwinShim(self, cfg=cfg)

    @property
    def grasped_object_name(self) -> str | None:
        return self._grasped_obj_name

    @property
    def last_safety_report(self) -> SafetyGuardReport:
        return self._last_safety_report

    @property
    def is_estopped(self) -> bool:
        return self.safety.is_estopped

    @property
    def estop_reason(self) -> str:
        return self.safety.estop_reason

    def trigger_estop(self, reason: str = "operator_estop") -> None:
        self.safety.trigger_estop(reason)
        self.stop()

    def clear_estop(self) -> None:
        self.safety.clear_estop()

    def release_grasp(self) -> None:
        with self.lock:
            self._grasped_obj_name = None

    def make_camera_bridge(self) -> HardwareCameraBridge:
        return HardwareCameraBridge(self)

    def get_tool0_pose(self) -> PoseSE3:
        rstate = self.get_robot_state()
        return self.kin.fk_tool0(rstate.q)

    def get_robot_link_positions(self) -> list[np.ndarray]:
        rstate = self.get_robot_state()
        link_frames, _, _ = self.kin.fk_chain(rstate.q)
        return [pos.copy() for pos, _ in link_frames.values()]

    @abc.abstractmethod
    def connect(self) -> None:
        """Open hardware/sensor connections."""

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Stop arm safely and close connections."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Immediately halt arm motion (`speedStop`)."""

    @abc.abstractmethod
    def reset_home(self, seed: int | None = None) -> None:
        """Move robot cleanly to ready/home configuration with gripper open."""

    @abc.abstractmethod
    def get_robot_state(self) -> RobotState:
        """Read 6-DoF joint angles, velocities, TCP pose, and normalized gripper aperture."""

    @abc.abstractmethod
    def _send_raw_velocity(self, q_dot: np.ndarray, gripper_norm: float, dt: float) -> None:
        """Backend-specific actuation after `HardwareSafetyGuard` filtering."""

    @abc.abstractmethod
    def get_camera_frames(self) -> tuple[RGBDFrame, RGBDFrame]:
        """Return `(overhead_rgbd, wrist_rgbd)` with calibrated intrinsics/extrinsics."""

    def send_velocity_command(
        self,
        q_dot: np.ndarray,
        gripper_norm: float | None = None,
        dt: float | None = None,
    ) -> SafetyGuardReport:
        """Filter `(q_dot, gripper_norm)` through `HardwareSafetyGuard` and send to robot."""
        step_dt = self.dt if dt is None else max(float(dt), 1e-4)
        self.safety.pet_watchdog()
        rstate = self.get_robot_state()
        safe_qd, safe_g, report = self.safety.filter_velocity_command(
            q_current=rstate.q,
            q_dot_cmd=np.asarray(q_dot, dtype=np.float64).reshape(6),
            gripper_norm=gripper_norm,
            current_gripper=rstate.gripper_norm,
            dt=step_dt,
        )
        self._last_safety_report = report
        if report.estopped:
            self.stop()
        else:
            self._send_raw_velocity(safe_qd, safe_g, step_dt)
        return report

    def apply_joint_command(
        self,
        q_target: np.ndarray,
        q_dot_target: np.ndarray | None = None,
        gripper_norm: float | None = None,
        *,
        tau_target: np.ndarray | None = None,
        mode: str = "velocity",
        step_sim: bool = True,
    ) -> None:
        """PyBulletSimAdapter-compatible actuation hook called by `AutonomousPipeline.control_step`."""
        q_arr = np.asarray(q_target, dtype=np.float64).reshape(6)
        with self.lock:
            self.twin.arm_targets = q_arr.copy()
            if gripper_norm is not None:
                self.twin.gripper_target = float(np.clip(gripper_norm, 0.0, 1.0))

        if q_dot_target is not None:
            qd = np.asarray(q_dot_target, dtype=np.float64).reshape(6)
        else:
            rstate = self.get_robot_state()
            qd = np.clip((q_arr - rstate.q) / max(self.dt, 1e-3), -1.2, 1.2)

        self.send_velocity_command(qd, gripper_norm=gripper_norm, dt=self.dt)

    def build_sim_debug_belief(
        self,
        *,
        exclude_names: set[str] | None = None,
        apriltags_allowed: bool = False,
    ) -> SceneBelief:
        """Default scene belief (overridden in `MockUR12eHardwareAdapter` with synthetic objects)."""
        rstate = self.get_robot_state()
        return SceneBelief(
            timestamp=rstate.timestamp,
            objects=[],
            obstacles=[],
            ee_pose=rstate.ee_pose,
            gripper_norm=rstate.gripper_norm,
            source_mode="hardware_init",
            apriltags_used=apriltags_allowed,
        )

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.disconnect()


# ---------------------------------------------------------------------------
# 1. MockUR12eHardwareAdapter (--hardware mock)
# ---------------------------------------------------------------------------


@dataclass
class _MockObject:
    name: str
    obj_type: str
    material: str
    color: str
    pose: PoseSE3
    extents: np.ndarray
    rgb_bgr: tuple[int, int, int]


class MockUR12eHardwareAdapter(UR12eHardwareAdapter):
    """Self-contained kinematic UR12e + 2F-140 mock with synthetic 3D-printed parts & DANIEL wrist depth."""

    def __init__(
        self,
        *,
        cfg: SceneConfig = DEFAULT_SCENE_CFG,
        safety_config: HardwareGeofenceConfig | None = None,
        control_hz: float = 240.0,
        daniel_onnx_path: str | None = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            safety_config=safety_config,
            control_hz=control_hz,
            daniel_onnx_path=daniel_onnx_path,
        )
        self._q = np.array(UR12E_READY_Q, dtype=np.float64)
        self._q_dot = np.zeros(6, dtype=np.float64)
        self._gripper: float = 0.0
        self._held_rel_pose: PoseSE3 | None = None
        self._objects: dict[str, _MockObject] = {}
        self._populate_default_scene()

    def _populate_default_scene(self) -> None:
        """Spawn representative competition 3D-printed PLA & metallic fasteners + fixture plate."""
        z_mat = self.cfg.table.mat_thickness
        self._objects = {
            "fixture_plate": _MockObject(
                name="fixture_plate",
                obj_type="fixture",
                material="pla_grey",
                color="gray",
                pose=PoseSE3(pos=np.array([0.08, 0.16, z_mat + 0.009], dtype=np.float64)),
                extents=np.array([0.180, 0.110, 0.018], dtype=np.float64),
                rgb_bgr=(155, 160, 168),
            ),
            "bolt_m8_0": _MockObject(
                name="bolt_m8_0",
                obj_type="bolt",
                material="pla_orange",
                color="orange",
                pose=PoseSE3(pos=np.array([-0.04, -0.10, z_mat + 0.007], dtype=np.float64)),
                extents=np.array([0.040, 0.014, 0.014], dtype=np.float64),
                rgb_bgr=(235, 110, 32),
            ),
            "nut_m8_0": _MockObject(
                name="nut_m8_0",
                obj_type="nut",
                material="pla_blue",
                color="blue",
                pose=PoseSE3(pos=np.array([0.06, -0.14, z_mat + 0.004], dtype=np.float64)),
                extents=np.array([0.015, 0.015, 0.007], dtype=np.float64),
                rgb_bgr=(40, 115, 220),
            ),
            "washer_m10_0": _MockObject(
                name="washer_m10_0",
                obj_type="washer",
                material="steel_zinc",
                color="silver",
                pose=PoseSE3(pos=np.array([-0.08, 0.04, z_mat + 0.002], dtype=np.float64)),
                extents=np.array([0.020, 0.020, 0.003], dtype=np.float64),
                rgb_bgr=(195, 200, 208),
            ),
        }

    def connect(self) -> None:
        with self.lock:
            self._connected = True
            self.safety.pet_watchdog()

    def disconnect(self) -> None:
        self.stop()
        with self.lock:
            self._connected = False

    def stop(self) -> None:
        with self.lock:
            self._q_dot[:] = 0.0

    def reset_home(self, seed: int | None = None) -> None:
        with self.lock:
            self._q = np.array(UR12E_READY_Q, dtype=np.float64)
            self._q_dot[:] = 0.0
            self._gripper = 0.0
            self._grasped_obj_name = None
            self._held_rel_pose = None
            self._sim_time = 0.0
            self._populate_default_scene()
            self.safety.pet_watchdog()

    def get_robot_state(self) -> RobotState:
        with self.lock:
            q = self._q.copy()
            qd = self._q_dot.copy()
            g = float(self._gripper)
            ts = self._sim_time if self._sim_time > 0.0 else time.perf_counter()
        ee_pose = self.kin.fk_ee(q)
        return RobotState(q=q, q_dot=qd, ee_pose=ee_pose, gripper_norm=g, timestamp=ts)

    def _send_raw_velocity(self, q_dot: np.ndarray, gripper_norm: float, dt: float) -> None:
        with self.lock:
            self._q_dot = np.asarray(q_dot, dtype=np.float64).reshape(6).copy()
            self._q = np.clip(self._q + self._q_dot * dt, UR12E_Q_MIN, UR12E_Q_MAX)
            self._gripper = float(np.clip(gripper_norm, 0.0, 1.0))
            self._sim_time += dt
            self.twin.step_count += 1
            self._update_mock_grasp_unlocked()

    def _update_mock_grasp_unlocked(self) -> None:
        ee = self.kin.fk_ee(self._q)
        if self._gripper < 0.25:
            if self._grasped_obj_name is not None and self._grasped_obj_name in self._objects:
                obj = self._objects[self._grasped_obj_name]
                # Settle onto fixture or green felt mat
                pos = obj.pose.pos.copy()
                fix = self._objects.get("fixture_plate")
                if fix is not None and abs(pos[0] - fix.pose.pos[0]) <= 0.07 and abs(pos[1] - fix.pose.pos[1]) <= 0.055:
                    pos[2] = float(fix.pose.pos[2] + 0.5 * fix.extents[2] + 0.5 * obj.extents[2])
                else:
                    pos[2] = float(self.cfg.table.mat_thickness + 0.5 * obj.extents[2])
                obj.pose = PoseSE3(pos=pos, quat_xyzw=obj.pose.quat_xyzw)
            self._grasped_obj_name = None
            self._held_rel_pose = None
            return

        if self._grasped_obj_name is None and self._gripper >= 0.45:
            pinch_tip = ee.pos + ee.rot_matrix()[:, 2] * 0.036
            best_name: str | None = None
            best_d = 0.045
            for name, obj in self._objects.items():
                if obj.obj_type == "fixture":
                    continue
                d = min(
                    float(np.linalg.norm(obj.pose.pos - ee.pos)),
                    float(np.linalg.norm(obj.pose.pos - pinch_tip)),
                )
                if d < best_d:
                    best_d = d
                    best_name = name
            if best_name is not None:
                self._grasped_obj_name = best_name
                self._held_rel_pose = self._objects[best_name].pose.relative_to(ee)

        if self._grasped_obj_name is not None and self._held_rel_pose is not None:
            obj = self._objects.get(self._grasped_obj_name)
            if obj is not None:
                obj.pose = ee.compose(self._held_rel_pose)

    def build_sim_debug_belief(
        self,
        *,
        exclude_names: set[str] | None = None,
        apriltags_allowed: bool = False,
    ) -> SceneBelief:
        exclude = exclude_names or set()
        rstate = self.get_robot_state()
        objs: list[DetectedObject] = []
        obstacles: list[Obstacle3D] = []
        with self.lock:
            for obj in self._objects.values():
                sym = OBJECT_TYPE_SYMMETRY.get(obj.obj_type, "C1")
                objs.append(
                    DetectedObject(
                        id=obj.name,
                        name=obj.name,
                        obj_type=obj.obj_type,
                        material=obj.material,
                        color=obj.color,
                        pose=PoseSE3(pos=obj.pose.pos.copy(), quat_xyzw=obj.pose.quat_xyzw.copy()),
                        bbox_extents=obj.extents.copy(),
                        symmetry=sym,
                        confidence=1.0,
                        source_cams=["mock_hardware"],
                        mesh_name=obj.name.rsplit("_", 1)[0] if obj.obj_type in ("bolt", "nut", "washer") else obj.name,
                    )
                )
                obstacles.append(
                    Obstacle3D(
                        name=obj.name,
                        center=obj.pose.pos.copy(),
                        radii=0.5 * obj.extents + np.array([0.004, 0.004, 0.003], dtype=np.float64),
                        quat_xyzw=obj.pose.quat_xyzw.copy(),
                        excluded=(obj.name in exclude or obj.name == self._grasped_obj_name),
                    )
                )
        return SceneBelief(
            timestamp=rstate.timestamp,
            objects=objs,
            obstacles=obstacles,
            ee_pose=rstate.ee_pose,
            gripper_norm=rstate.gripper_norm,
            source_mode="sim_debug",
            apriltags_used=apriltags_allowed,
        )

    def _render_synthetic_camera(
        self,
        *,
        camera_name: str,
        intrinsics: Any,
        T_world_cam: PoseSE3,
        include_sensor_depth: bool,
    ) -> RGBDFrame:
        h, w = intrinsics.height, intrinsics.width
        # Emerald green Texas Hold'em felt background
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = 22
        rgb[:, :, 1] = 112
        rgb[:, :, 2] = 56
        depth_m = compute_table_plane_depth(intrinsics, T_world_cam, table_plane_z=self.cfg.table.mat_thickness)
        depth_m = np.where(np.isfinite(depth_m), depth_m, 1.2).astype(np.float32)

        T_cam_world = T_world_cam.inverse()
        with self.lock:
            objs_snap = list(self._objects.values())

        for obj in objs_snap:
            pt_cam = T_cam_world.transform_point(obj.pose.pos)
            if pt_cam[2] <= 0.03:
                continue
            uv, valid = intrinsics.project(pt_cam[None, :])
            if not valid[0]:
                continue
            u, v = round(uv[0, 0]), round(uv[0, 1])
            rad_px_x = max(3, round(0.5 * obj.extents[0] * intrinsics.fx / pt_cam[2]))
            rad_px_y = max(3, round(0.5 * obj.extents[1] * intrinsics.fy / pt_cam[2]))
            x0, x1 = max(0, u - rad_px_x), min(w, u + rad_px_x + 1)
            y0, y1 = max(0, v - rad_px_y), min(h, v + rad_px_y + 1)
            if x1 > x0 and y1 > y0:
                rgb[y0:y1, x0:x1] = obj.rgb_bgr
                depth_m[y0:y1, x0:x1] = float(max(0.04, pt_cam[2] - 0.5 * obj.extents[2]))

        if include_sensor_depth:
            return RGBDFrame(
                camera_name=camera_name,
                timestamp=time.time(),
                rgb=rgb,
                depth_m=depth_m,
                intrinsics=intrinsics,
                extrinsics=T_world_cam,
                depth_source="oakd_mock",
            )

        # Wrist camera is monocular RGB -> recover metric depth via DanielDepthEstimator!
        wrist_depth, meta = self.daniel.recover_metric_depth(
            rgb=rgb,
            intrinsics=intrinsics,
            T_world_cam=T_world_cam,
            table_plane_z=self.cfg.table.mat_thickness,
        )
        self._last_wrist_depth_meta = meta
        return RGBDFrame(
            camera_name=camera_name,
            timestamp=time.time(),
            rgb=rgb,
            depth_m=wrist_depth,
            intrinsics=intrinsics,
            extrinsics=T_world_cam,
            depth_source=str(meta.get("backend_used", "monocular_table_prior")),
        )

    def get_camera_frames(self) -> tuple[RGBDFrame, RGBDFrame]:
        T_oh = self.rig.get_overhead_cam_pose_world()
        T_tool0 = self.get_tool0_pose()
        T_wr = self.rig.get_wrist_cam_pose_world(T_world_tool0=T_tool0)
        oh = self._render_synthetic_camera(
            camera_name="overhead",
            intrinsics=self.rig.overhead_intrinsics,
            T_world_cam=T_oh,
            include_sensor_depth=True,
        )
        wr = self._render_synthetic_camera(
            camera_name="wrist",
            intrinsics=self.rig.wrist_intrinsics,
            T_world_cam=T_wr,
            include_sensor_depth=False,
        )
        return oh, wr


# ---------------------------------------------------------------------------
# 2. SimBridgeUR12eHardwareAdapter (--hardware sim_bridge)
# ---------------------------------------------------------------------------


class SimBridgeUR12eHardwareAdapter(UR12eHardwareAdapter):
    """Bridges WendyOS edge runner to an Isaac Sim or `local_studio.py` HTTP/MJPEG stream."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8030",
        *,
        timeout_s: float = 4.0,
        cfg: SceneConfig = DEFAULT_SCENE_CFG,
        safety_config: HardwareGeofenceConfig | None = None,
        control_hz: float = 60.0,
        daniel_onnx_path: str | None = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            safety_config=safety_config,
            control_hz=control_hz,
            daniel_onnx_path=daniel_onnx_path,
        )
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._q = np.array(UR12E_READY_Q, dtype=np.float64)
        self._q_dot = np.zeros(6, dtype=np.float64)
        self._gripper: float = 0.0
        self._stop_evt = threading.Event()
        self._stream_threads: list[threading.Thread] = []
        self._frames: dict[str, np.ndarray] = {
            "overhead": np.zeros((self.rig.overhead_intrinsics.height, self.rig.overhead_intrinsics.width, 3), dtype=np.uint8),
            "wrist": np.zeros((self.rig.wrist_intrinsics.height, self.rig.wrist_intrinsics.width, 3), dtype=np.uint8),
        }

    def _http_json(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        if payload is None:
            req = urllib.request.Request(url, method="GET")
        else:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw

    def _mjpeg_worker(self, cam: str) -> None:
        url = f"{self.base_url}/stream/{cam}"
        while not self._stop_evt.is_set():
            try:
                with urllib.request.urlopen(urllib.request.Request(url), timeout=self.timeout_s) as resp:
                    buf = bytearray()
                    while not self._stop_evt.is_set():
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        soi = buf.find(b"\xff\xd8")
                        eoi = buf.find(b"\xff\xd9", soi + 2) if soi != -1 else -1
                        if soi != -1 and eoi != -1:
                            jpg = bytes(buf[soi : eoi + 2])
                            del buf[: eoi + 2]
                            img = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype=np.uint8)
                            with self.lock:
                                self._frames[cam] = img
            except (OSError, ValueError) as exc:
                logger.debug("SimBridge MJPEG stream %s reconnect: %s", cam, exc)
                time.sleep(0.25)

    def connect(self) -> None:
        self._stop_evt.clear()
        self._connected = True
        self.safety.pet_watchdog()
        for cam in ("overhead", "wrist"):
            t = threading.Thread(target=self._mjpeg_worker, args=(cam,), daemon=True, name=f"sim-bridge-{cam}")
            t.start()
            self._stream_threads.append(t)

    def disconnect(self) -> None:
        self._stop_evt.set()
        for t in self._stream_threads:
            t.join(timeout=1.0)
        self._stream_threads.clear()
        self._connected = False

    def stop(self) -> None:
        with self.lock:
            self._q_dot[:] = 0.0

    def reset_home(self, seed: int | None = None) -> None:
        try:
            self._http_json("/api/reset", {"seed": seed} if seed is not None else {})
        except (OSError, ValueError) as exc:
            logger.warning("SimBridge reset request failed: %s", exc)
        with self.lock:
            self._q = np.array(UR12E_READY_Q, dtype=np.float64)
            self._q_dot[:] = 0.0
            self._gripper = 0.0

    def get_robot_state(self) -> RobotState:
        try:
            st = self._http_json("/api/state")
            q_list = st.get("arm_q", st.get("target_arm", self._q.tolist()))
            q_new = np.asarray(q_list, dtype=np.float64).reshape(6)
            g_new = float(st.get("gripper_norm", st.get("gripper_closed", self._gripper)))
            with self.lock:
                self._q_dot = (q_new - self._q) / max(self.dt, 1e-3)
                self._q = q_new
                self._gripper = g_new
        except (OSError, ValueError, KeyError) as exc:
            logger.debug("SimBridge state poll fell back to cached state: %s", exc)
        with self.lock:
            q = self._q.copy()
            qd = self._q_dot.copy()
            g = float(self._gripper)
        return RobotState(q=q, q_dot=qd, ee_pose=self.kin.fk_ee(q), gripper_norm=g, timestamp=time.time())

    def _send_raw_velocity(self, q_dot: np.ndarray, gripper_norm: float, dt: float) -> None:
        with self.lock:
            self._q_dot = np.asarray(q_dot, dtype=np.float64).reshape(6).copy()
            self._q = np.clip(self._q + self._q_dot * dt, UR12E_Q_MIN, UR12E_Q_MAX)
            self._gripper = float(np.clip(gripper_norm, 0.0, 1.0))
            q_cmd = self._q.tolist()
            g_cmd = self._gripper
            self._sim_time += dt
        try:
            self._http_json("/api/command", {"arm_rad": q_cmd, "q_dot": self._q_dot.tolist(), "gripper": g_cmd})
        except (OSError, ValueError) as exc:
            logger.debug("SimBridge command send failed: %s", exc)

    def get_camera_frames(self) -> tuple[RGBDFrame, RGBDFrame]:
        with self.lock:
            oh_rgb = self._frames["overhead"].copy()
            wr_rgb = self._frames["wrist"].copy()
        T_oh = self.rig.get_overhead_cam_pose_world()
        T_wr = self.rig.get_wrist_cam_pose_world(T_world_tool0=self.get_tool0_pose())
        oh_depth, _ = self.daniel.recover_metric_depth(
            oh_rgb, self.rig.overhead_intrinsics, T_oh, table_plane_z=self.cfg.table.mat_thickness
        )
        wr_depth, wr_meta = self.daniel.recover_metric_depth(
            wr_rgb, self.rig.wrist_intrinsics, T_wr, table_plane_z=self.cfg.table.mat_thickness
        )
        self._last_wrist_depth_meta = wr_meta
        return (
            RGBDFrame("overhead", time.time(), oh_rgb, oh_depth, self.rig.overhead_intrinsics, T_oh, "sim_bridge"),
            RGBDFrame(
                "wrist",
                time.time(),
                wr_rgb,
                wr_depth,
                self.rig.wrist_intrinsics,
                T_wr,
                str(wr_meta.get("backend_used", "monocular_table_prior")),
            ),
        )


# ---------------------------------------------------------------------------
# 3. RealUR12eHardwareAdapter (--hardware ur12e)
# ---------------------------------------------------------------------------


@dataclass
class UR12eHardwareConfig:
    """Connection parameters for physical UR12e + Robotiq 2F-140 + OAK-D Lite + Wrist Camera."""

    ur_host: str = "192.168.1.102"
    rtde_port: int = DEFAULT_UR12E_RTDE_PORT
    robotiq_host: str = "192.168.1.102"
    robotiq_port: int = DEFAULT_ROBOTIQ_URCAP_PORT
    oakd_mxid: str | None = None
    wrist_cam_device: str | int = "/dev/video0"
    tcp_offset_z: float = float(TCP_OFFSET_IN_TOOL0[2])
    control_hz: float = 500.0  # UR12e RTDE speedJ 500 Hz native rate
    speedj_accel: float = 3.5
    speedstop_accel: float = 4.0
    overhead_width: int = 640
    overhead_height: int = 480
    wrist_width: int = 640
    wrist_height: int = 480


class _Robotiq2F140SocketClient:
    """Robotiq 2F-140 driver over URCap TCP socket (port 63352)."""

    def __init__(self, host: str, port: int = DEFAULT_ROBOTIQ_URCAP_PORT, timeout_s: float = 2.0) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._last_pos: float = 0.0
        self._last_obj_status: int = 0  # 0=moving, 1=detected opening, 2=detected closing, 3=at pos

    def connect(self) -> None:
        with self._lock:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            self._sock.settimeout(self.timeout_s)
            self._cmd_unlocked("SET ACT 1\n")
            self._cmd_unlocked("SET GTO 1\n")
            self._cmd_unlocked("SET SPE 200\n")
            self._cmd_unlocked("SET FOR 120\n")

    def _cmd_unlocked(self, cmd: str) -> str:
        assert self._sock is not None
        self._sock.sendall(cmd.encode("ascii"))
        return self._sock.recv(256).decode("ascii", errors="ignore").strip()

    def set_gripper_norm(self, norm: float) -> None:
        val = float(np.clip(norm, 0.0, 1.0))
        pos_byte = round(val * 255.0)
        with self._lock:
            self._last_pos = val
            if self._sock is not None:
                self._cmd_unlocked(f"SET POS {pos_byte}\n")

    def read_state(self) -> tuple[float, int]:
        with self._lock:
            if self._sock is not None:
                resp = self._cmd_unlocked("GET POS\n")
                parts = resp.split()
                if len(parts) >= 2 and parts[-1].isdigit():
                    self._last_pos = float(np.clip(int(parts[-1]) / 255.0, 0.0, 1.0))
                obj_resp = self._cmd_unlocked("GET OBJ\n")
                oparts = obj_resp.split()
                if len(oparts) >= 2 and oparts[-1].isdigit():
                    self._last_obj_status = int(oparts[-1])
            return self._last_pos, self._last_obj_status

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                finally:
                    self._sock = None


class RealUR12eHardwareAdapter(UR12eHardwareAdapter):
    """Production physical UR12e (`speedJ` RTDE) + Robotiq 2F-140 (63352) + OAK-D Lite + Wrist Cam."""

    def __init__(
        self,
        hw_config: UR12eHardwareConfig | None = None,
        *,
        cfg: SceneConfig = DEFAULT_SCENE_CFG,
        safety_config: HardwareGeofenceConfig | None = None,
        daniel_onnx_path: str | None = None,
    ) -> None:
        self.hw_cfg = hw_config if hw_config is not None else UR12eHardwareConfig()
        rig = MultiCameraRig.default_ur12e_rig(
            cfg=cfg,
            overhead_res=(self.hw_cfg.overhead_width, self.hw_cfg.overhead_height),
            wrist_res=(self.hw_cfg.wrist_width, self.hw_cfg.wrist_height),
            apriltags_allowed=False,
        )
        super().__init__(
            cfg=cfg,
            safety_config=safety_config,
            rig=rig,
            control_hz=self.hw_cfg.control_hz,
            daniel_onnx_path=daniel_onnx_path,
        )
        self._rtde_c: Any = None
        self._rtde_r: Any = None
        self._gripper_client: _Robotiq2F140SocketClient | None = None
        self._oakd_device: Any = None
        self._oakd_rgb_q: Any = None
        self._oakd_depth_q: Any = None
        self._wrist_cap: Any = None
        self._last_oh_rgb = np.zeros((self.hw_cfg.overhead_height, self.hw_cfg.overhead_width, 3), dtype=np.uint8)
        self._last_oh_depth = np.full((self.hw_cfg.overhead_height, self.hw_cfg.overhead_width), 1.0, dtype=np.float32)
        self._last_wr_rgb = np.zeros((self.hw_cfg.wrist_height, self.hw_cfg.wrist_width, 3), dtype=np.uint8)

    def connect(self) -> None:
        # 1. UR12e RTDE (port 30004, 500 Hz velocity control)
        try:
            import rtde_control
            import rtde_receive
        except ImportError as exc:
            raise ImportError(
                "ur-rtde is required for `--hardware ur12e`. "
                "Install via `pip install ur-rtde` or build Wendy image with `--build-arg HARDWARE_EXTRAS=1`."
            ) from exc

        self._rtde_c = rtde_control.RTDEControlInterface(self.hw_cfg.ur_host)
        self._rtde_r = rtde_receive.RTDEReceiveInterface(self.hw_cfg.ur_host)
        self._rtde_c.setTcp([0.0, 0.0, float(self.hw_cfg.tcp_offset_z), 0.0, 0.0, 0.0])

        # 2. Robotiq 2F-140 URCap TCP socket (port 63352)
        self._gripper_client = _Robotiq2F140SocketClient(
            host=self.hw_cfg.robotiq_host,
            port=self.hw_cfg.robotiq_port,
        )
        self._gripper_client.connect()

        # 3. Overhead OAK-D Lite RGB-D via DepthAI
        try:
            import depthai as dai
        except ImportError as exc:
            raise ImportError(
                "depthai is required for the overhead OAK-D Lite RGB-D camera (`pip install depthai`)."
            ) from exc

        pipeline = dai.Pipeline()
        cam_rgb = pipeline.create(dai.node.ColorCamera)
        cam_rgb.setPreviewSize(self.hw_cfg.overhead_width, self.hw_cfg.overhead_height)
        cam_rgb.setInterleaved(False)
        cam_rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.RGB)
        cam_rgb.setFps(30)

        mono_l = pipeline.create(dai.node.MonoCamera)
        mono_r = pipeline.create(dai.node.MonoCamera)
        stereo = pipeline.create(dai.node.StereoDepth)
        mono_l.setBoardSocket(dai.CameraBoardSocket.CAM_B)
        mono_r.setBoardSocket(dai.CameraBoardSocket.CAM_C)
        mono_l.setResolution(dai.MonoCameraProperties.SensorResolution.THE_480_P)
        mono_r.setResolution(dai.MonoCameraProperties.SensorResolution.THE_480_P)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_ACCURACY)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        stereo.setOutputSize(self.hw_cfg.overhead_width, self.hw_cfg.overhead_height)
        mono_l.out.link(stereo.left)
        mono_r.out.link(stereo.right)

        xout_rgb = pipeline.create(dai.node.XLinkOut)
        xout_rgb.setStreamName("rgb")
        cam_rgb.preview.link(xout_rgb.input)

        xout_depth = pipeline.create(dai.node.XLinkOut)
        xout_depth.setStreamName("depth")
        stereo.depth.link(xout_depth.input)

        if self.hw_cfg.oakd_mxid:
            self._oakd_device = dai.Device(pipeline, dai.DeviceInfo(self.hw_cfg.oakd_mxid))
        else:
            self._oakd_device = dai.Device(pipeline)
        self._oakd_rgb_q = self._oakd_device.getOutputQueue(name="rgb", maxSize=1, blocking=False)
        self._oakd_depth_q = self._oakd_device.getOutputQueue(name="depth", maxSize=1, blocking=False)

        # 4. Robotiq Wrist Camera (/dev/video0) via OpenCV UVC
        dev: str | int = self.hw_cfg.wrist_cam_device
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)
        self._wrist_cap = cv2.VideoCapture(dev)
        if not self._wrist_cap.isOpened():
            raise RuntimeError(f"Failed to open Robotiq Wrist Camera at {self.hw_cfg.wrist_cam_device!r}")
        self._wrist_cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.hw_cfg.wrist_width)
        self._wrist_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.hw_cfg.wrist_height)
        self._wrist_cap.set(cv2.CAP_PROP_FPS, 30)

        self._connected = True
        self.safety.pet_watchdog()

    def disconnect(self) -> None:
        self.stop()
        if self._wrist_cap is not None:
            self._wrist_cap.release()
            self._wrist_cap = None
        if self._oakd_device is not None:
            self._oakd_device.close()
            self._oakd_device = None
            self._oakd_rgb_q = None
            self._oakd_depth_q = None
        if self._gripper_client is not None:
            self._gripper_client.close()
            self._gripper_client = None
        if self._rtde_c is not None:
            self._rtde_c.disconnect()
            self._rtde_c = None
        if self._rtde_r is not None:
            self._rtde_r.disconnect()
            self._rtde_r = None
        self._connected = False

    def stop(self) -> None:
        if self._rtde_c is not None:
            try:
                self._rtde_c.speedStop(float(self.hw_cfg.speedstop_accel))
            except (RuntimeError, OSError) as exc:
                logger.warning("UR12e speedStop raised error during stop(): %s", exc)

    def reset_home(self, seed: int | None = None) -> None:
        if self._rtde_c is not None:
            self._rtde_c.speedStop(float(self.hw_cfg.speedstop_accel))
            self._rtde_c.moveJ(UR12E_READY_Q.tolist(), 0.5, 0.5)
        if self._gripper_client is not None:
            self._gripper_client.set_gripper_norm(0.0)
        self.release_grasp()

    def get_robot_state(self) -> RobotState:
        if self._rtde_r is None:
            raise RuntimeError("RealUR12eHardwareAdapter is not connected; call connect() first.")
        q = np.asarray(self._rtde_r.getActualQ(), dtype=np.float64).reshape(6)
        qd = np.asarray(self._rtde_r.getActualQd(), dtype=np.float64).reshape(6)
        g_norm = 0.0
        if self._gripper_client is not None:
            g_norm, obj_status = self._gripper_client.read_state()
            # obj_status == 2 means Robotiq 2F-140 fingers stopped on a grasped part while closing
            if obj_status == 2 and self._grasped_obj_name is None:
                self._grasped_obj_name = "grasped_part"
            elif g_norm < 0.20:
                self._grasped_obj_name = None
        ee_pose = self.kin.fk_ee(q)
        return RobotState(q=q, q_dot=qd, ee_pose=ee_pose, gripper_norm=g_norm, timestamp=time.time())

    def _send_raw_velocity(self, q_dot: np.ndarray, gripper_norm: float, dt: float) -> None:
        if self._rtde_c is None:
            raise RuntimeError("RealUR12eHardwareAdapter is not connected.")
        self._rtde_c.speedJ(
            [float(v) for v in q_dot],
            float(self.hw_cfg.speedj_accel),
            float(dt),
        )
        if self._gripper_client is not None:
            self._gripper_client.set_gripper_norm(gripper_norm)
        self._sim_time += dt

    def get_camera_frames(self) -> tuple[RGBDFrame, RGBDFrame]:
        # Overhead OAK-D Lite RGB + aligned metric depth (mm -> m)
        if self._oakd_rgb_q is not None:
            pkt = self._oakd_rgb_q.tryGet()
            if pkt is not None:
                self._last_oh_rgb = np.asarray(pkt.getCvFrame(), dtype=np.uint8)
        if self._oakd_depth_q is not None:
            dpkt = self._oakd_depth_q.tryGet()
            if dpkt is not None:
                depth_mm = np.asarray(dpkt.getFrame(), dtype=np.float32)
                self._last_oh_depth = np.where(depth_mm > 0.0, depth_mm * 0.001, np.nan).astype(np.float32)

        # Robotiq Wrist Camera (/dev/video0) RGB + DanielDepthEstimator metric depth
        if self._wrist_cap is not None:
            ok, bgr = self._wrist_cap.read()
            if ok and bgr is not None:
                self._last_wr_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        T_oh = self.rig.get_overhead_cam_pose_world()
        T_wr = self.rig.get_wrist_cam_pose_world(T_world_tool0=self.get_tool0_pose())
        wr_depth, wr_meta = self.daniel.recover_metric_depth(
            rgb=self._last_wr_rgb,
            intrinsics=self.rig.wrist_intrinsics,
            T_world_cam=T_wr,
            table_plane_z=self.cfg.table.mat_thickness,
        )
        self._last_wrist_depth_meta = wr_meta
        now = time.time()
        return (
            RGBDFrame(
                camera_name="overhead",
                timestamp=now,
                rgb=self._last_oh_rgb.copy(),
                depth_m=self._last_oh_depth.copy(),
                intrinsics=self.rig.overhead_intrinsics,
                extrinsics=T_oh,
                depth_source="oakd_stereo",
            ),
            RGBDFrame(
                camera_name="wrist",
                timestamp=now,
                rgb=self._last_wr_rgb.copy(),
                depth_m=wr_depth,
                intrinsics=self.rig.wrist_intrinsics,
                extrinsics=T_wr,
                depth_source=str(wr_meta.get("backend_used", "monocular_table_prior")),
            ),
        )


# ---------------------------------------------------------------------------
# Hardware Adapter Factory
# ---------------------------------------------------------------------------


def create_hardware_adapter(mode: str | None = None, **kwargs: Any) -> UR12eHardwareAdapter:
    """Create `mock`, `sim_bridge`, or `ur12e` hardware adapter from CLI/env config."""
    hw_mode = (mode or os.environ.get("HARDWARE_MODE") or "mock").strip().lower()
    if hw_mode == "mock":
        return MockUR12eHardwareAdapter(**kwargs)
    if hw_mode in ("sim", "sim_bridge", "sim-bridge"):
        url = kwargs.pop("base_url", None) or os.environ.get("SIM_BRIDGE_URL") or "http://127.0.0.1:8030"
        return SimBridgeUR12eHardwareAdapter(base_url=url, **kwargs)
    if hw_mode in ("ur12e", "real", "hardware"):
        hw_cfg = UR12eHardwareConfig(
            ur_host=kwargs.pop("ur_host", None) or os.environ.get("UR12E_HOST") or "192.168.1.102",
            rtde_port=int(kwargs.pop("rtde_port", None) or os.environ.get("UR12E_RTDE_PORT") or DEFAULT_UR12E_RTDE_PORT),
            robotiq_host=kwargs.pop("robotiq_host", None)
            or os.environ.get("ROBOTIQ_HOST")
            or os.environ.get("UR12E_HOST")
            or "192.168.1.102",
            robotiq_port=int(
                kwargs.pop("robotiq_port", None) or os.environ.get("ROBOTIQ_PORT") or DEFAULT_ROBOTIQ_URCAP_PORT
            ),
            oakd_mxid=kwargs.pop("oakd_mxid", None) or os.environ.get("OAKD_MXID") or None,
            wrist_cam_device=kwargs.pop("wrist_cam_device", None)
            or os.environ.get("WRIST_CAM_DEVICE")
            or "/dev/video0",
            control_hz=float(kwargs.pop("control_hz", None) or os.environ.get("CONTROL_HZ") or 500.0),
        )
        return RealUR12eHardwareAdapter(hw_config=hw_cfg, **kwargs)
    raise ValueError(f"Unknown hardware mode {hw_mode!r}; expected one of: mock, sim_bridge, ur12e")


__all__ = [
    "DEFAULT_ROBOTIQ_URCAP_PORT",
    "DEFAULT_UR12E_RTDE_PORT",
    "HardwareCameraBridge",
    "HardwareGeofenceConfig",
    "HardwareSafetyGuard",
    "HardwareTwinShim",
    "MockUR12eHardwareAdapter",
    "RealUR12eHardwareAdapter",
    "SafetyGuardReport",
    "SimBridgeUR12eHardwareAdapter",
    "UR12eHardwareAdapter",
    "UR12eHardwareConfig",
    "create_hardware_adapter",
]
