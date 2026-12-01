"""Geometry-first hybrid manipulation primitives.

Hand-owned schemas own the symbolic contract and contact geometry. Continuous execution is a
stable pose-error field inside waypoints whose clearance is checked explicitly against the fixture
and table model. Learning may adapt continuous offsets and reliability later; it does not invent
object names, seat names, or contact-critical geometry here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from brain.symskill import ur_ik
from brain.symskill.scene import object_poses

BASE_Z = 0.187  # robot base is 187 mm above the tabletop world frame
PAD_PINCH_Z = 0.264  # proven 2F-140 pinch point along tool0 +Z
TCP_Z = 0.1314  # compiled gripperframe offset along tool0 +Z
PINCH_BEYOND_TCP = PAD_PINCH_Z - TCP_Z

# Robotiq 2F-140 gap calibration measured in MuJoCo by the proven submission runtime.
_G2F_CMD = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
_G2F_GAP = np.array([-0.0006, -0.0004, 0.0107, 0.0265, 0.0421, 0.0574, 0.0725, 0.1011, 0.1272])

PARTS = {
    "bolt_m16x50": dict(kind="bolt", across_flats=0.024, diameter=0.016, length=0.050, head_height=0.010),
    "bolt_m24x70": dict(kind="bolt", across_flats=0.036, diameter=0.024, length=0.070, head_height=0.015),
    "bolt_m30x100": dict(kind="bolt", across_flats=0.046, diameter=0.030, length=0.100, head_height=0.0187),
    "nut_m12": dict(kind="nut", across_flats=0.018, thickness=0.0108),
    "nut_m16": dict(kind="nut", across_flats=0.024, thickness=0.0148),
    "nut_m20": dict(kind="nut", across_flats=0.030, thickness=0.0180),
    "nut_m24": dict(kind="nut", across_flats=0.036, thickness=0.0215),
    "nut_m30": dict(kind="nut", across_flats=0.046, thickness=0.0256),
    "nut_m36": dict(kind="nut", across_flats=0.055, thickness=0.0310),
}

FIXTURE_BLOCK_MIN = np.array([-0.026, -0.115])
FIXTURE_BLOCK_MAX = np.array([0.125, 0.115])
FIXTURE_SEATS_LOCAL = {
    "tray": dict(xy=(-0.0735, 0.000), floor_z=0.004, top_z=0.022, kind="tray"),
    "hex_m24": dict(xy=(0.07735, -0.0825), floor_z=0.105, top_z=0.115, kind="hex_pocket", flats_m=0.041),
    "hex_m30": dict(xy=(0.07735, 0.0775), floor_z=0.102, top_z=0.115, kind="hex_pocket", flats_m=0.051),
    "hex_m36": dict(xy=(0.07735, -0.0050), floor_z=0.100, top_z=0.115, kind="hex_pocket", flats_m=0.060),
}

# Modelled tool footprint in the horizontal tool-mount frame. The opening-axis endpoints are the
# wide jaws; +Y is the wrist-camera side. Clearance selection uses these points, not a mean TCP.
JAW_HALF_SPAN_M = 0.046
WRIST_SIDE_M = 0.110
MIN_HORIZONTAL_CLEARANCE_M = 0.006
POSE_MARGIN_M = 0.004


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def R_down_with_yaw(finger_open_yaw: float) -> np.ndarray:
    """tool_mount rotation: +Z down, +X finger-opening axis at world yaw."""
    x = np.array([math.cos(finger_open_yaw), math.sin(finger_open_yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def g2f_cmd_for_gap(gap_m: float) -> float:
    return float(np.clip(np.interp(gap_m, _G2F_GAP[1:], _G2F_CMD[1:]), 0.0, 1.0))


def seat_world_pos(fixture_xy: np.ndarray, fixture_yaw: float, seat_id: str) -> np.ndarray:
    s = FIXTURE_SEATS_LOCAL[seat_id]
    c, sn = math.cos(fixture_yaw), math.sin(fixture_yaw)
    lx, ly = s["xy"]
    return np.array([fixture_xy[0] + c * lx - sn * ly,
                     fixture_xy[1] + sn * lx + c * ly, float(s["top_z"])], dtype=np.float64)


def fixture_yaw(T_fixture: np.ndarray) -> float:
    return float(math.atan2(T_fixture[1, 0], T_fixture[0, 0]))


def obb_xy_distance(p_xy: np.ndarray, fixture_xy: np.ndarray, yaw: float) -> float:
    """Signed horizontal distance to the fixture block OBB (negative inside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(p_xy, dtype=np.float64) - fixture_xy
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    q = np.maximum(np.maximum(FIXTURE_BLOCK_MIN - local, local - FIXTURE_BLOCK_MAX), 0.0)
    outside = float(np.linalg.norm(q))
    if outside > 0.0:
        return outside
    return float(-min(local[0] - FIXTURE_BLOCK_MIN[0], FIXTURE_BLOCK_MAX[0] - local[0],
                     local[1] - FIXTURE_BLOCK_MIN[1], FIXTURE_BLOCK_MAX[1] - local[1]))


def tool_clearance(center_xy: np.ndarray, yaw: float, fixture_xy: np.ndarray, fixture_y: float) -> float:
    """Minimum explicit horizontal clearance of the modelled jaw/wrist footprint to the fixture."""
    x = np.array([math.cos(yaw), math.sin(yaw)])
    y = np.array([-math.sin(yaw), math.cos(yaw)])
    pts = [center_xy, center_xy + JAW_HALF_SPAN_M * x, center_xy - JAW_HALF_SPAN_M * x,
           center_xy + WRIST_SIDE_M * y]
    return min(obb_xy_distance(p, fixture_xy, fixture_y) for p in pts)


def pose_uncertainty_margin(cov: np.ndarray | None) -> float:
    if cov is None or not np.asarray(cov).size:
        return POSE_MARGIN_M
    c = np.asarray(cov, dtype=np.float64)
    return float(max(POSE_MARGIN_M, 3.0 * math.sqrt(max(c[0, 0], c[1, 1]))))


def choose_clear_yaw(center_xy, fixture_xy, fyaw: float, preferred_yaw: float, symmetry: float,
                     margin: float = MIN_HORIZONTAL_CLEARANCE_M) -> tuple[float, float] | None:
    """Best finger-opening yaw among object-symmetry equivalents, or None if none is feasible."""
    best = None
    n = max(1, int(round(2 * math.pi / symmetry)))
    for k in range(n):
        yaw = preferred_yaw + k * symmetry
        yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
        cl = tool_clearance(center_xy, yaw, fixture_xy, fyaw)
        align = abs((yaw - preferred_yaw + math.pi) % (2 * math.pi) - math.pi)
        score = cl - 0.002 * align
        if best is None or score > best[1]:
            best = (yaw, cl)
    if best is None or best[1] < margin:
        return None
    return best


@dataclass(frozen=True)
class PrimitiveSchema:
    """Auditable hand-owned primitive contract."""
    name: str
    params: tuple[str, ...]
    pre: frozenset
    add: frozenset
    delete: frozenset
    contact_critical: bool
    symmetry_rad: float


SCHEMAS = {
    "pick_flat_nut": PrimitiveSchema(
        "pick_flat_nut", ("part",),
        frozenset({("GripperOpen",), ("AtTable", "part"), ("Posture", "part", "flat")}),
        frozenset({("Holding", "part", "flat_nut")}),
        frozenset({("GripperOpen",), ("AtTable", "part")}), True, math.pi / 3.0),
    "topple_edge_nut": PrimitiveSchema(
        "topple_edge_nut", ("part",),
        frozenset({("GripperOpen",), ("AtTable", "part"), ("Posture", "part", "on_edge")}),
        frozenset({("AtTable", "part"), ("Posture", "part", "flat")}),
        frozenset({("Posture", "part", "on_edge")}), True, math.pi),
    "seat_nut_pocket": PrimitiveSchema(
        "seat_nut_pocket", ("part", "seat"),
        frozenset({("Holding", "part", "flat_nut"), ("SeatEmpty", "seat"), ("FitsSeat", "part", "seat")}),
        frozenset({("GripperOpen",), ("InSeat", "part", "seat")}),
        frozenset({("Holding", "part", "flat_nut"), ("SeatEmpty", "seat")}), True, math.pi / 3.0),
}


def validate_schemas() -> None:
    for s in SCHEMAS.values():
        assert s.contact_critical, f"{s.name}: contact-critical primitive lacks explicit geometry flag"
        assert s.params and "part" in s.params, f"{s.name}: schemas bind measured object ids, not invented atoms"


@dataclass
class MoveResult:
    ok: bool
    pos_err: float
    ori_err: float
    reason: str = ""


class HybridExecutor:
    """Execute hand-owned nut primitives through the existing rate-free servo adapter."""

    def __init__(self, sim, budget_s: float | None = None):
        self.sim = sim
        self.budget_s = budget_s or sim.budget_s
        self.t0 = sim.time()
        self.events: list[dict] = []
        self.grasp_yaw: float | None = None
        self.motion_observer = None

    def out_of_time(self) -> bool:
        return self.sim.time() - self.t0 >= self.budget_s or self.sim.done()

    def _world_pos(self, T: np.ndarray) -> np.ndarray:
        p = T[:3, 3].copy()
        p[2] += BASE_Z
        return p

    def tcp_target_for_pinch(self, p_world: np.ndarray, R_tool: np.ndarray) -> np.ndarray:
        """gripperframe target for a desired 2F-140 pinch pose in tabletop world coordinates."""
        p_base = np.asarray(p_world, dtype=np.float64).copy()
        p_base[2] -= BASE_Z
        zax = R_tool[:, 2]
        T = np.eye(4)
        T[:3, :3] = R_tool @ rz(-math.pi / 2.0)
        T[:3, 3] = p_base - zax * PINCH_BEYOND_TCP
        return T

    def _scaled_pose_error(self, Tcur: np.ndarray, Ttgt: np.ndarray, max_lin: float, max_ang: float) -> np.ndarray:
        e = ur_ik._pose_err(Tcur, Ttgt)
        dt = self.sim.PERIOD
        lp = float(np.linalg.norm(e[:3]))
        la = float(np.linalg.norm(e[3:]))
        s = min(1.0, max_lin * dt / max(lp, 1e-12), max_ang * dt / max(la, 1e-12))
        return e * s

    def move_pinch(self, p_world, R_tool, gripper: float, timeout_s: float = 5.0,
                   pos_tol: float = 0.0015, ori_tol: float = 0.04,
                   max_lin: float = 0.22, max_ang: float = 2.0) -> MoveResult:
        """Servo the pinch point with a contractive pose-error field, rate-limited per control period."""
        Ttgt = self.tcp_target_for_pinch(p_world, R_tool)
        end = self.sim.time() + timeout_s
        last = MoveResult(False, 1e9, 1e9, "timeout")
        while not self.out_of_time() and self.sim.time() < end:
            Tcur = ur_ik.fk_tcp(self.sim.q())
            raw = ur_ik._pose_err(Tcur, Ttgt)
            pe, oe = float(np.linalg.norm(raw[:3])), float(np.linalg.norm(raw[3:]))
            last = MoveResult(False, pe, oe, "timeout")
            if pe <= pos_tol and oe <= ori_tol:
                return MoveResult(True, pe, oe)
            e = self._scaled_pose_error(Tcur, Ttgt, max_lin, max_ang)
            J = ur_ik.jacobian_tcp(self.sim.q())
            dq = J.T @ np.linalg.solve(J @ J.T + 0.01 ** 2 * np.eye(6), e)
            step = self.sim._admissible_step(dq)
            if not np.any(step):
                return MoveResult(False, pe, oe, "robot limits veto")
            self.sim._send(self.sim.q() + step - self.sim.target(), gripper)
            if self.motion_observer is not None:
                self.motion_observer()
        return last

    def hold_gripper(self, g: float, seconds: float) -> None:
        self.sim.hold(g, seconds)

    def scene_parts(self) -> dict:
        return object_poses(self.sim.scene())

    def fixture_state(self, poses: dict) -> tuple[np.ndarray, float]:
        Tf = poses["fixture"][1]
        xy = self._world_pos(Tf)[:2]
        return xy, fixture_yaw(Tf)

    def nut_posture(self, T: np.ndarray) -> str:
        return "flat" if abs(float(T[2, 2])) > 0.65 else "on_edge"

    def pick_flat_nut(self, part: str, preferred_yaw: float) -> bool:
        poses = self.scene_parts()
        mid, T, cov = poses[part]
        spec = PARTS[mid]
        fx, fyaw = self.fixture_state(poses)
        center = self._world_pos(T)
        margin = MIN_HORIZONTAL_CLEARANCE_M + pose_uncertainty_margin(cov)
        candidates = []
        Tcur = ur_ik.fk_tcp(self.sim.q())
        for k in range(6):
            cand = (preferred_yaw + k * math.pi / 3.0 + math.pi) % (2 * math.pi) - math.pi
            cl = tool_clearance(center[:2], cand, fx, fyaw)
            if cl < margin:
                continue
            Rtrial = R_down_with_yaw(cand)
            e = ur_ik._pose_err(Tcur, self.tcp_target_for_pinch(center + [0.0, 0.0, 0.15], Rtrial))
            candidates.append((float(np.linalg.norm(e[3:])) - 0.03 * cl, cand, cl))
        if not candidates:
            self.events.append({"part": part, "primitive": "pick_flat_nut", "failure": "no clearance-feasible grasp yaw"})
            return False
        _cost, yaw, clearance = min(candidates)
        R = R_down_with_yaw(yaw)
        self.grasp_yaw = float(yaw)
        width = float(spec["across_flats"])
        preopen = g2f_cmd_for_gap(width + 0.024)
        close = g2f_cmd_for_gap(max(0.004, width - 0.0075))
        z0 = float(center[2])
        if not self.move_pinch(center + [0.0, 0.0, 0.15], R, preopen, 5.0, 0.004, 0.08, 0.28).ok:
            return False
        r = self.move_pinch(center + [0.0, 0.0, 0.005], R, preopen, 5.0, 0.0015, 0.05, 0.12)
        self.events.append({"part": part, "primitive": "pick_flat_nut", "yaw": yaw, "clearance": clearance,
                            "approach_err": r.pos_err})
        if not r.ok:
            return False
        self.hold_gripper(close, 0.65)
        lifted = center + [0.0, 0.0, 0.18]
        self.move_pinch(lifted, R, close, 3.5, 0.006, 0.08, 0.18)
        T2 = self.scene_parts()[part][1]
        z1 = float(self._world_pos(T2)[2])
        ok = z1 > z0 + 0.025
        self.events.append({"part": part, "primitive": "pick_flat_nut", "z_before": z0, "z_after": z1, "ok": ok})
        return ok

    def seat_nut_pocket(self, part: str, seat: str) -> bool:
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        seat_p = seat_world_pos(fx, fyaw, seat)
        # Proven submission geometry: the nut seating grasp is a quarter-turn from fixture yaw.
        # Hexagonal symmetry makes every 60-degree rotation the same physical seat orientation;
        # choose the equivalent nearest the grasp already in the hand instead of blindly rewinding.
        preferred = fyaw + math.pi / 2.0
        base = self.grasp_yaw if self.grasp_yaw is not None else preferred
        ks = range(-3, 4)
        yaw = min((preferred + k * math.pi / 3.0 for k in ks), key=lambda y: abs((y - base + math.pi) % (2 * math.pi) - math.pi))
        R = R_down_with_yaw(yaw)
        close = self.sim.gripper()
        if not self.move_pinch(seat_p + [0.0, 0.0, 0.15], R, close, 5.0, 0.004, 0.08, 0.24).ok:
            return False
        r = self.move_pinch(seat_p + [0.0, 0.0, 0.018], R, close, 4.0, 0.0018, 0.05, 0.10)
        self.events.append({"part": part, "primitive": "seat_nut_pocket", "seat": seat,
                            "approach_err": r.pos_err, "yaw": yaw})
        if not r.ok:
            return False
        self.hold_gripper(1.0, 0.75)
        self.move_pinch(seat_p + [0.0, 0.0, 0.16], R, 1.0, 3.5, 0.008, 0.10, 0.18)
        return not self.sim.done()

    def topple_edge_nut(self, part: str) -> bool:
        poses = self.scene_parts()
        mid, T, cov = poses[part]
        spec = PARTS[mid]
        fx, fyaw = self.fixture_state(poses)
        center = self._world_pos(T)
        axis = T[:3, 2].copy()
        axis[2] = 0.0
        if np.linalg.norm(axis) < 1e-6:
            return False
        axis /= np.linalg.norm(axis)
        best = None
        for sign in (1.0, -1.0):
            d = sign * axis
            behind = center[:2] - 0.055 * d[:2]
            end = center[:2] + 0.040 * d[:2]
            score = min(obb_xy_distance(behind, fx, fyaw), obb_xy_distance(end, fx, fyaw))
            if best is None or score > best[0]:
                best = (score, d)
        if best is None or best[0] < 0.018:
            self.events.append({"part": part, "primitive": "topple_edge_nut", "failure": "no push direction clears fixture"})
            return False
        d = best[1]
        yaw = math.atan2(d[1], d[0]) + math.pi / 2.0  # fingers span the push direction, closed pads push
        R = R_down_with_yaw(yaw)
        af = float(spec["across_flats"])
        zpush = 0.78 * af + 0.0055
        start = np.array([center[0] - 0.055 * d[0], center[1] - 0.055 * d[1], zpush])
        end = np.array([center[0] + 0.040 * d[0], center[1] + 0.040 * d[1], zpush])
        self.move_pinch(start + [0, 0, 0.12], R, 0.0, 4.0, 0.005, 0.10, 0.24)
        self.move_pinch(start, R, 0.0, 3.0, 0.002, 0.06, 0.10)
        self.move_pinch(end, R, 0.0, 2.5, 0.004, 0.08, 0.09)
        self.move_pinch(end + [0, 0, 0.14], R, 0.0, 2.5, 0.008, 0.10, 0.20)
        self.hold_gripper(1.0, 0.45)
        T2 = self.scene_parts()[part][1]
        post = self.nut_posture(T2)
        self.events.append({"part": part, "primitive": "topple_edge_nut", "posture_after": post})
        return post == "flat"

    def pinch_pos_world(self) -> np.ndarray:
        """Measured pinch position in tabletop coordinates for the current TCP pose."""
        T = ur_ik.fk_tcp(self.sim.q())
        # gripperframe Z is tool0 Z; the pinch point is PINCH_BEYOND_TCP further along it
        p = T[:3, 3] + T[:3, 2] * PINCH_BEYOND_TCP
        return p + np.array([0.0, 0.0, BASE_Z])

    def pinch_z_world(self) -> float:
        return float(self.pinch_pos_world()[2])

    def flat_bolt_head_target(self, part: str) -> tuple[np.ndarray, float, float]:
        """(head-centre pinch target, finger-opening yaw, head width) for a lying flat bolt.

        The approach target is mesh-derived, not a learned mean attractor: bolt +X is the shaft
        axis toward the head; the jaws close across the hex head, perpendicular to the shaft.
        """
        poses = self.scene_parts()
        mid, T, _cov = poses[part]
        spec = PARTS[mid]
        center = self._world_pos(T)
        axis = T[:3, 0].copy()
        axis[2] = 0.0
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        head = center + axis * (0.5 * float(spec["length"]))
        head[2] = max(float(spec["head_height"]) + 0.010, 0.018)
        shaft_yaw = math.atan2(float(axis[1]), float(axis[0]))
        return head, shaft_yaw + math.pi / 2.0, float(spec["across_flats"])

    def pick_flat_bolt_head(self, part: str) -> dict:
        """Vertical-slice bolt pick approach. Returns approach metrics, including minimum pinch height."""
        head, yaw, width = self.flat_bolt_head_target(part)
        R = R_down_with_yaw(yaw)
        preopen = g2f_cmd_for_gap(width + 0.024)
        close = g2f_cmd_for_gap(max(0.004, width - 0.006))
        zmin = [10.0]
        low_xy = [0.0]
        last_low = [None]
        old_observer = self.motion_observer

        def observe():
            p = self.pinch_pos_world()
            zmin[0] = min(zmin[0], float(p[2]))
            if p[2] < 0.060:
                if last_low[0] is not None:
                    low_xy[0] += float(np.linalg.norm(p[:2] - last_low[0][:2]))
                last_low[0] = p.copy()
            else:
                last_low[0] = None

        self.motion_observer = observe

        # Explicit approach corridor: horizontally align high above the tabletop before descent.
        self.move_pinch(head + [0.0, 0.0, 0.15], R, preopen, 5.0, 0.004, 0.08, 0.28)
        r = self.move_pinch(head, R, preopen, 4.0, 0.0018, 0.05, 0.11)
        if r.ok:
            self.hold_gripper(close, 0.55)
            self.move_pinch(head + [0.0, 0.0, 0.17], R, close, 3.0, 0.006, 0.08, 0.18)
        self.motion_observer = old_observer
        out = {"part": part, "primitive": "pick_flat_bolt_head", "ok": r.ok,
                   "approach_err": r.pos_err, "min_pinch_z": zmin[0], "low_xy_travel": low_xy[0], "yaw": yaw}
        self.events.append(out)
        return out

    def run_nut_to_seat(self, part: str, seat: str) -> bool:
        poses = self.scene_parts()
        fx, fyaw = self.fixture_state(poses)
        preferred = fyaw + math.pi / 2.0
        for _ in range(2):
            T = self.scene_parts()[part][1]
            if self.nut_posture(T) == "flat":
                break
            if not self.topple_edge_nut(part):
                return False
        if self.nut_posture(self.scene_parts()[part][1]) != "flat":
            return False
        return self.pick_flat_nut(part, preferred) and self.seat_nut_pocket(part, seat)

# ---------------------------------------------------------------------------
# Hand-owned symbolic interface over the existing FF/A* planner
# ---------------------------------------------------------------------------

def make_operators():
    """Hand-owned operator schemas in the planner's Operator shape (no invented vocabulary)."""
    from brain.symskill.invention import Operator  # noqa: PLC0415

    nut_classes = frozenset(k for k, v in PARTS.items() if v["kind"] == "nut")
    seat_classes = frozenset(k for k, v in FIXTURE_SEATS_LOCAL.items() if v["kind"] == "hex_pocket")
    return [
        Operator("pick_flat_nut", "pick", ("?o",), {"?o": nut_classes},
                 frozenset({("GripperOpen", ()), ("AtTable", ("?o",)), ("Posture", ("?o", "flat"))}),
                 frozenset({("Holding", ("?o", "flat_nut"))}),
                 frozenset({("GripperOpen", ()), ("AtTable", ("?o",))}),
                 0, {"hand": 1}),
        Operator("topple_edge_nut", "topple", ("?o",), {"?o": nut_classes},
                 frozenset({("GripperOpen", ()), ("AtTable", ("?o",)), ("Posture", ("?o", "on_edge"))}),
                 frozenset({("Posture", ("?o", "flat"))}),
                 frozenset({("Posture", ("?o", "on_edge"))}),
                 0, {"hand": 1}),
        Operator("seat_nut_pocket", "place", ("?o", "?s"), {"?o": nut_classes, "?s": seat_classes},
                 frozenset({("Holding", ("?o", "flat_nut")), ("SeatEmpty", ("?s",)), ("FitsSeat", ("?o", "?s"))}),
                 frozenset({("GripperOpen", ()), ("InSeat", ("?o", "?s"))}),
                 frozenset({("Holding", ("?o", "flat_nut")), ("SeatEmpty", ("?s",))}),
                 0, {"hand": 1}),
    ]


def fitting_seat(part_class: str, seat_id: str) -> bool:
    return part_class.startswith("nut_") and seat_id == "hex_" + part_class.removeprefix("nut_")


class HybridSymbolicExecutor:
    """Closed-loop schema executor: perceive hand-owned atoms, plan with the shared FF/A* planner,
    execute geometry-checked primitives, then perceive again. Continuous parameters remain in
    HybridExecutor; symbolic schemas remain owned and auditable."""

    def __init__(self, sim, goals: dict[str, str], budget_s: float | None = None):
        self.driver = HybridExecutor(sim, budget_s)
        self.sim = sim
        self.goal_seats = dict(goals)
        self.operators = make_operators()
        self.actions: list[dict] = []
        self.events: list[dict] = []

    def _seat_state(self, part: str, seat: str) -> bool:
        poses = self.driver.scene_parts()
        if part not in poses or "fixture" not in poses:
            return False
        mid, T, _cov = poses[part]
        if not fitting_seat(mid, seat):
            return False
        fx, fyaw = self.driver.fixture_state(poses)
        sp = seat_world_pos(fx, fyaw, seat)
        p = self.driver._world_pos(T)
        return bool(np.linalg.norm(p[:2] - sp[:2]) < 0.009 and abs(p[2] - sp[2]) < 0.022)

    def perceive(self) -> frozenset:
        poses = self.driver.scene_parts()
        atoms = set()
        parts = set(self.goal_seats)
        seats = set(self.goal_seats.values())
        seated = {p: self._seat_state(p, s) for p, s in self.goal_seats.items()}
        grip_open = float(getattr(self.sim, "g_cmd", self.sim.gripper())) > 0.8
        if grip_open:
            atoms.add(("GripperOpen", ()))
        for p in parts:
            mid, T, _cov = poses[p]
            seat = self.goal_seats[p]
            atoms.add(("FitsSeat", (p, seat)))
            z = float(self.driver._world_pos(T)[2])
            holding = z > 0.055 and not grip_open
            if holding:
                atoms.add(("Holding", (p, "flat_nut")))
            else:
                posture = self.driver.nut_posture(T)
                atoms.add(("Posture", (p, posture)))
                if z < 0.055 and not seated[p]:
                    atoms.add(("AtTable", (p,)))
            if seated[p]:
                atoms.add(("InSeat", (p, seat)))
        for seat in seats:
            occupied = any(self._seat_state(p, seat) for p in parts)
            if not occupied:
                atoms.add(("SeatEmpty", (seat,)))
        return frozenset(atoms)

    def goal_atoms(self) -> frozenset:
        return frozenset({("GripperOpen", ())} | {("InSeat", (p, s)) for p, s in self.goal_seats.items()})

    def execute_action(self, act) -> bool:
        args = act.args
        part = args.get("?o")
        if act.op.name == "topple_edge_nut":
            return self.driver.topple_edge_nut(part)
        if act.op.name == "pick_flat_nut":
            poses = self.driver.scene_parts()
            _fx, fyaw = self.driver.fixture_state(poses)
            return self.driver.pick_flat_nut(part, fyaw + math.pi / 2.0)
        if act.op.name == "seat_nut_pocket":
            return self.driver.seat_nut_pocket(part, args["?s"])
        raise ValueError(f"unknown hybrid primitive {act.op.name}")

    def run(self) -> dict:
        from brain.symskill.planner import ground, plan  # noqa: PLC0415

        goal = self.goal_atoms()
        cannot_start: set[str] = set()
        while not self.driver.out_of_time():
            atoms = self.perceive()
            if goal <= atoms:
                self.driver.hold_gripper(1.0, 1.0)
                atoms = self.perceive()
                return {"success": bool(goal <= atoms), "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events, "failure": None if goal <= atoms else "goal regressed"}
            objects = {}
            poses = self.driver.scene_parts()
            for p in self.goal_seats:
                objects[p] = poses[p][0]
            for seat in set(self.goal_seats.values()):
                objects[seat] = seat
            acts = [a for a in ground(self.operators, objects) if str(a) not in cannot_start]
            p = plan(atoms, goal, acts)
            if not p:
                return {"success": False, "atoms": atoms, "actions": self.actions,
                        "events": self.driver.events, "failure": "no hybrid plan"}
            act = p[0]
            rec = {"t": round(self.sim.time() - self.driver.t0, 2), "action": str(act), "plan_len": len(p)}
            self.actions.append(rec)
            ok = self.execute_action(act)
            rec["result"] = "done" if ok else "failed"
            if not ok:
                cannot_start.add(str(act))
                if len(cannot_start) >= len(acts):
                    return {"success": False, "atoms": atoms, "actions": self.actions,
                            "events": self.driver.events, "failure": "all primitive starts failed"}
        return {"success": False, "atoms": self.perceive(), "actions": self.actions,
                "events": self.driver.events, "failure": "budget or protective stop"}
