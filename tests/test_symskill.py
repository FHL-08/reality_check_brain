"""Comprehensive tests for the upgraded open-source SymSkill package (`brain/symskill/`).

Verifies:
1. Open-source CVXPY (CLARABEL/SCS) Lyapunov SDP certification (`A_k + A_k^T < 0`) on
   both synthetic policies and every operator in `assets/models/symskill_library.pkl`.
2. Global trajectory convergence from heavily perturbed initial SE(3) poses & online
   attractor resampling (`f' = T_sample f`).
3. Continuous gripper aperture shaping + Khansari-Zadeh/Billard local ellipsoid modulation.
4. Symmetry-aware SE(3) relative-pose predicates (`SO2`, `C6`, `C2`, `C1`) and pose sampling.
5. Contact-filtered unsegmented demo segmentation (ignores clutter bumps) + spurious
   precondition pruning (fixes SymSkill Table III `Op9` over-specialization bug).
6. Fast (< 15 ms) multi-step A* + FF planning over a full 56-object tabletop scene
   (4–8 step plans with obstacle clearing) + strict validation (zero false positives).
7. Continuous `ExecutionMonitor` recovery & attractor resampling on induced grasp drop,
   missed effect at convergence, and timeout.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from brain.symskill.co_invention import (
    DemoFrame,
    Demonstration,
    DemonstrationSegmenter,
    SpatialProximityRefSelector,
    SymSkillCoInventor,
    SymSkillLibrary,
    VLMSelectorAdapter,
)
from brain.symskill.lpv_ds import (
    GripperProfile,
    SE3LPVDSPolicy,
    modulate_velocity_ellipsoids,
    quat_log_error,
    rotmat_to_quat,
    so3_exp,
)
from brain.symskill.planner import (
    ExecutionMonitor,
    RecoveryAction,
    SymbolicPlanner,
)
from brain.symskill.predicates import (
    MAT_SURFACE_Z,
    PredicateEvaluator,
    SE3RelativePosePredicate,
    compute_seating_precision,
    compute_seating_precision_details,
    symmetry_orientation_distance,
)
from brain.symskill.train_skills import DEFAULT_LIBRARY_PATH, train_and_save_library
from brain.types import (
    FIXTURE_EXTENTS,
    FIXTURE_SLOTS,
    DetectedObject,
    Obstacle3D,
    PoseSE3,
    SceneBelief,
    SymbolicGoal,
    exp_so3,
)


def _seated_pose_for_test(fixture_pose: PoseSE3, obj_name: str, slot_name: str, tray_index: int = 0) -> PoseSE3:
    """Pure-geometry seated pose matching `brain/runtime/domain_randomizer.py::compute_seated_object_pose`."""
    slot = FIXTURE_SLOTS[slot_name]
    lx, ly, lz = slot.local_pos
    yaw = slot.local_yaw
    q_yaw = np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64)
    if slot.kind == "tray":
        offsets = [(-0.014, -0.020), (0.014, 0.018), (-0.014, 0.020), (0.014, -0.020)]
        ox, oy = offsets[tray_index % len(offsets)]
        z_half = 0.006 if obj_name.startswith("bolt_") else (0.0035 if obj_name.startswith("nut_") else 0.0015)
        return fixture_pose.compose(PoseSE3(pos=np.array([lx + ox, ly + oy, lz + z_half]), quat_xyzw=q_yaw))
    if slot.kind == "hex_pocket":
        nut_h = 0.0052 if "m6" in obj_name else (0.0068 if "m8" in obj_name else 0.0084)
        return fixture_pose.compose(PoseSE3(pos=np.array([lx, ly, lz + 0.5 * nut_h]), quat_xyzw=q_yaw))
    top_z = 0.5 * FIXTURE_EXTENTS[2]
    if obj_name.startswith("washer_"):
        return fixture_pose.compose(PoseSE3(pos=np.array([lx, ly, top_z + 0.0012]), quat_xyzw=q_yaw))
    return fixture_pose.compose(
        PoseSE3.from_pos_rot(np.array([lx, ly, top_z + 0.003]), exp_so3(np.array([0.0, 0.5 * math.pi, 0.0])))
    )


_COMPETITION_TASK_SPECS = [
    ("pub_1_sort_tray", [("bolt_m6_0", "tray"), ("nut_m8_0", "tray")]),
    ("pub_2_hex_pocket", [("nut_m8_0", "hex_m8")]),
    ("pub_3_bolt_holes", [("bolt_m6_0", "hole_m6"), ("bolt_m8_0", "hole_m8")]),
    ("pub_4_combo_seat", [("washer_m8_0", "hole_m8"), ("nut_m6_0", "hex_m6"), ("washer_m10_0", "tray")]),
    ("hid_1_m10_hex_and_hole", [("nut_m10_0", "hex_m10"), ("bolt_m10_0", "hole_m10")]),
    ("hid_2_multi_tray_sort", [("washer_m6_0", "tray"), ("washer_m8_0", "tray"), ("nut_m6_0", "tray")]),
    ("hid_3_all_hex_pockets", [("nut_m6_0", "hex_m6"), ("nut_m8_0", "hex_m8"), ("nut_m10_0", "hex_m10")]),
    ("hid_4_mixed_precision", [("bolt_m6_0", "hole_m6"), ("nut_m8_0", "hex_m8"), ("bolt_m10_0", "tray")]),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rot_z_quat(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rotmat_to_quat(R)


def _make_56_object_scene(rng_seed: int = 7) -> SceneBelief:
    """Construct a realistic 56-object tabletop SceneBelief matching sim/dashboard/local_studio.py."""
    rng = np.random.default_rng(rng_seed)
    objs: list[DetectedObject] = []
    obstacles: list[Obstacle3D] = []

    def add_obj(name: str, otype: str, pos: list[float], ext: list[float], sym: str, yaw: float = 0.0) -> None:
        pose = PoseSE3(pos=np.array(pos, dtype=np.float64), quat_xyzw=_rot_z_quat(yaw))
        objs.append(
            DetectedObject(
                id=name,
                name=name,
                obj_type=otype,
                material="metal" if otype in ("bolt", "nut", "washer", "fixture") else "plastic",
                color="gray",
                pose=pose,
                bbox_extents=np.array(ext, dtype=np.float64),
                symmetry=sym,  # type: ignore[arg-type]
            )
        )
        obstacles.append(
            Obstacle3D(
                name=name,
                center=pose.pos,
                radii=0.5 * np.array(ext, dtype=np.float64),
                quat_xyzw=pose.quat_xyzw,
            )
        )

    # 1 upgraded competition fixture plate (180 x 110 x 18 mm with tray, holes, hex pockets)
    add_obj("fixture_plate", "fixture", [0.10, 0.18, MAT_SURFACE_Z + 0.5 * FIXTURE_EXTENTS[2]], list(FIXTURE_EXTENTS), "C1", yaw=0.15)
    # 1 deck
    add_obj("card_deck", "deck", [-0.14, 0.25, MAT_SURFACE_Z + 0.009], [0.064, 0.090, 0.018], "C1", yaw=-0.15)
    # 4 ArUco markers
    for i, (ax, ay) in enumerate([(-0.22, -0.37), (-0.22, 0.37), (0.22, -0.37), (0.22, 0.37)]):
        add_obj(f"aruco_{i}", "aruco", [ax, ay, MAT_SURFACE_Z + 0.001], [0.070, 0.070, 0.002], "C1")

    # 12 playing cards
    for i in range(12):
        cx = -0.18 + 0.09 * (i % 4)
        cy = -0.30 + 0.16 * (i // 4)
        add_obj(f"card_{i}", "card", [cx, cy, MAT_SURFACE_Z + 0.001], [0.0635, 0.0889, 0.002], "C2", yaw=float(rng.uniform(-3.14, 3.14)))

    # 18 fasteners (6 bolts, 6 nuts, 6 washers)
    fastener_specs = [
        ("bolt_m6_0", "bolt", [0.030, 0.011, 0.011], "C2"),
        ("bolt_m6_1", "bolt", [0.030, 0.011, 0.011], "C2"),
        ("bolt_m8_0", "bolt", [0.040, 0.014, 0.014], "C2"),
        ("bolt_m8_1", "bolt", [0.040, 0.014, 0.014], "C2"),
        ("bolt_m10_0", "bolt", [0.048, 0.017, 0.017], "C2"),
        ("bolt_m10_1", "bolt", [0.048, 0.017, 0.017], "C2"),
        ("nut_m6_0", "nut", [0.012, 0.012, 0.006], "C6"),
        ("nut_m6_1", "nut", [0.012, 0.012, 0.006], "C6"),
        ("nut_m8_0", "nut", [0.015, 0.015, 0.006], "C6"),
        ("nut_m8_1", "nut", [0.015, 0.015, 0.006], "C6"),
        ("nut_m10_0", "nut", [0.019, 0.019, 0.006], "C6"),
        ("nut_m10_1", "nut", [0.019, 0.019, 0.006], "C6"),
        ("washer_m6_0", "washer", [0.013, 0.013, 0.0025], "SO2"),
        ("washer_m6_1", "washer", [0.013, 0.013, 0.0025], "SO2"),
        ("washer_m8_0", "washer", [0.017, 0.017, 0.0025], "SO2"),
        ("washer_m8_1", "washer", [0.017, 0.017, 0.0025], "SO2"),
        ("washer_m10_0", "washer", [0.021, 0.021, 0.0025], "SO2"),
        ("washer_m10_1", "washer", [0.021, 0.021, 0.0025], "SO2"),
    ]
    for idx, (fname, ftype, fext, fsym) in enumerate(fastener_specs):
        fx = -0.15 + 0.055 * (idx % 6)
        fy = -0.22 - 0.055 * (idx // 6)
        add_obj(fname, ftype, [fx, fy, MAT_SURFACE_Z + 0.5 * fext[2]], fext, fsym, yaw=float(rng.uniform(-3.14, 3.14)))

    # 20 poker chips (5 stacks x 4 chips)
    for s in range(5):
        sx = -0.20 + 0.08 * s
        sy = 0.05
        for c in range(4):
            cz = MAT_SURFACE_Z + 0.00165 + c * 0.0035
            add_obj(f"chip_{s}_{c}", "chip", [sx, sy, cz], [0.039, 0.039, 0.0033], "SO2", yaw=float(rng.uniform(0, 6.28)))

    assert len(objs) == 56
    return SceneBelief(
        timestamp=0.0,
        objects=objs,
        obstacles=obstacles,
        ee_pose=PoseSE3(pos=np.array([0.0, 0.0, 0.24]), quat_xyzw=np.array([0.7071, -0.7071, 0.0, 0.0])),
        gripper_norm=0.0,
        source_mode="sim_debug",
        apriltags_used=False,
    )


@pytest.fixture(scope="module")
def trained_library() -> SymSkillLibrary:
    if not DEFAULT_LIBRARY_PATH.exists():
        return train_and_save_library(DEFAULT_LIBRARY_PATH)
    return SymSkillLibrary.load(DEFAULT_LIBRARY_PATH)


# ---------------------------------------------------------------------------
# 1. SE(3) LPV-DS Lyapunov Stability, Convergence, Modulation & Resampling
# ---------------------------------------------------------------------------

def test_lpv_ds_lyapunov_stability_and_convergence():
    """Verify open-source CVXPY SDP produces strictly negative-definite A_k + A_k^T < 0
    and global convergence from heavily perturbed initial SE(3) poses."""
    rng = np.random.default_rng(123)
    dt = 1.0 / 30.0
    pos_trajs, quat_trajs = [], []
    att_p = np.array([0.0, 0.0, 0.015])
    att_R = np.diag([1.0, -1.0, -1.0])

    # Curved multi-directional approach trajectories
    for angle in np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False):
        T = 45
        t = np.linspace(0.0, 1.0, T)
        start_p = np.array([0.14 * math.cos(angle), 0.14 * math.sin(angle), 0.16])
        p_tr = np.zeros((T, 3))
        q_tr = np.zeros((T, 4))
        init_rot_err = rng.normal(0.0, 0.45, size=3)
        for i, u in enumerate(t):
            # Curved arch descending onto attractor
            p_tr[i] = (1.0 - u) ** 2 * start_p + 2.0 * (1.0 - u) * u * np.array([0.5 * start_p[0], 0.5 * start_p[1], 0.14]) + (u ** 2) * att_p
            R_i = so3_exp((1.0 - u) * init_rot_err) @ att_R
            q_tr[i] = rotmat_to_quat(R_i)
        pos_trajs.append(p_tr)
        quat_trajs.append(q_tr)

    policy = SE3LPVDSPolicy.fit(
        name="test_approach",
        rel_pos_trajs=pos_trajs,
        rel_quat_trajs=quat_trajs,
        gripper=GripperProfile(g_approach=0.15, g_target=0.66),
        dt=dt,
    )

    rep = policy.check_lyapunov_stability()
    assert rep["stable"] is True
    assert rep["pos_solver"] in ("CLARABEL", "SCS")
    assert rep["ori_solver"] in ("CLARABEL", "SCS")
    assert rep["pos_max_eigval"] < -1e-3
    assert rep["ori_max_eigval"] < -1e-3

    # Explicitly verify A_k + A_k^T < 0 for every component
    for A_k in policy.position_ds.A_list:
        eigvals = np.linalg.eigvalsh(A_k + A_k.T)
        assert np.all(eigvals < 0.0), f"Position A_k + A_k^T not negative definite: {eigvals}"
    for A_k in policy.orientation_ds.A_list:
        eigvals = np.linalg.eigvalsh(A_k + A_k.T)
        assert np.all(eigvals < 0.0), f"Orientation A_k + A_k^T not negative definite: {eigvals}"

    # Verify trajectory convergence from 5 strongly perturbed initial SE(3) states
    for _ in range(5):
        init_p = att_p + rng.uniform([-0.25, -0.25, 0.08], [0.25, 0.25, 0.28])
        init_q = rotmat_to_quat(so3_exp(rng.normal(0.0, 0.7, size=3)) @ att_R)
        p_hist, q_hist = policy.rollout_relative(init_p, init_q, dt=0.025, max_steps=500)
        assert np.linalg.norm(p_hist[-1] - policy.position_ds.attractor) < 0.005
        assert np.linalg.norm(quat_log_error(q_hist[-1], policy.orientation_ds.attractor_quat)) < 0.05

    # Verify online attractor transform f' = T_sample f preserves exact convergence to new target
    new_p = att_p + np.array([0.04, -0.03, 0.02])
    new_q = rotmat_to_quat(so3_exp(np.array([0.0, 0.0, 0.35])) @ att_R)
    policy.set_attractor_transform(new_rel_pos=new_p, new_rel_quat=new_q)
    p_hist2, q_hist2 = policy.rollout_relative(np.array([-0.12, 0.10, 0.18]), rotmat_to_quat(att_R), dt=0.025, max_steps=500)
    assert np.linalg.norm(p_hist2[-1] - new_p) < 0.005
    assert np.linalg.norm(quat_log_error(q_hist2[-1], new_q)) < 0.05


def test_continuous_gripper_and_ellipsoid_modulation():
    """Verify continuous gripper aperture shaping and Khansari-Zadeh/Billard obstacle deflection."""
    prof = GripperProfile(g_approach=0.15, g_target=0.68, engage_radius_m=0.015, blend_width_m=0.015)
    assert math.isclose(prof.evaluate(0.10), 0.15, abs_tol=1e-6)
    mid = prof.evaluate(0.0225)
    assert 0.15 < mid < 0.68
    assert math.isclose(prof.evaluate(0.005), 0.68, abs_tol=1e-6)
    # Tiny M6 nut requires tighter 2F-140 aperture calibrated to real URDF pad gaps
    assert GripperProfile.aperture_for_object("nut", "nut_m6_0") >= 0.95
    assert GripperProfile.aperture_for_object("nut", "nut_m8_0") >= 0.92
    assert GripperProfile.aperture_for_object("bolt", "bolt_m10_0") >= 0.88
    assert 0.78 <= GripperProfile.aperture_for_object("chip", "chip_0_0") <= 0.84
    assert 0.68 <= GripperProfile.aperture_for_object("card", "card_0") <= 0.76
    assert GripperProfile.aperture_for_object("nut", "nut_m6_0") > GripperProfile.aperture_for_object("chip", "chip_0_0")
    assert GripperProfile.aperture_for_object("chip", "chip_0_0") > GripperProfile.aperture_for_object("card", "card_0")

    # Obstacle directly in front of EE moving along +X
    obs = Obstacle3D(name="chip_stack", center=np.array([0.10, 0.0, 0.05]), radii=np.array([0.025, 0.025, 0.04]))
    ee_pos = np.array([0.04, 0.005, 0.05])  # slightly off-axis approaching obstacle
    v_nom = np.array([0.20, 0.0, 0.0])
    v_mod = modulate_velocity_ellipsoids(ee_pos, v_nom, [obs], ee_radius_m=0.02)
    # Normal velocity into obstacle must be reduced and tangential deflection added
    assert v_mod[0] < v_nom[0]
    assert abs(v_mod[1]) > 1e-3 or abs(v_mod[2]) > 1e-3
    # Excluded obstacle produces zero modulation
    obs_excl = Obstacle3D(name="target", center=obs.center, radii=obs.radii, excluded=True)
    v_excl = modulate_velocity_ellipsoids(ee_pos, v_nom, [obs_excl])
    assert np.allclose(v_excl, v_nom)


# ---------------------------------------------------------------------------
# 2. Symmetry-Aware SE(3) Predicates
# ---------------------------------------------------------------------------

def test_symmetry_aware_predicates():
    """Verify SO2, C6, C2, and C1 symmetry handling prevents false negatives while rejecting true tilts/misalignments."""
    ref_pose = PoseSE3.identity()

    # Washer (SO2): fit from random yaws around Z, evaluate any yaw -> True, 45 deg pitch -> False
    rng = np.random.default_rng(7)
    washer_p = [np.array([0.01, -0.01, 0.015]) + rng.normal(0.0, 0.002, size=3) for _ in range(12)]
    washer_q = [_rot_z_quat(float(rng.uniform(-math.pi, math.pi))) for _ in range(12)]
    pred_so2 = SE3RelativePosePredicate.fit("washer_on_fix", "fixture", "washer", washer_p, washer_q, symmetry="SO2")

    for angle in [0.0, 0.83, 2.31, -1.94, math.pi]:
        assert pred_so2.evaluate(ref_pose, PoseSE3(pos=np.array([0.01, -0.01, 0.015]), quat_xyzw=_rot_z_quat(angle)))
    # Tilted 50 deg about X must fail
    tilted_q = rotmat_to_quat(so3_exp(np.array([0.9, 0.0, 0.0])))
    assert not pred_so2.evaluate(ref_pose, PoseSE3(pos=np.array([0.01, -0.01, 0.015]), quat_xyzw=tilted_q))

    # Hex nut (C6): multiples of 60 deg -> True; 30 deg misalignment -> False (with tight ori cov)
    nut_p = [np.array([0.0, 0.0, 0.01]) for _ in range(6)]
    nut_q = [_rot_z_quat(k * math.pi / 3.0) for k in range(6)]
    pred_c6 = SE3RelativePosePredicate.fit("nut_grasp", "nut", "ee", nut_p, nut_q, symmetry="C6", ori_reg=0.002, eps_ori=3.0)
    for k in range(6):
        assert pred_c6.evaluate(ref_pose, PoseSE3(pos=np.array([0.0, 0.0, 0.01]), quat_xyzw=_rot_z_quat(k * math.pi / 3.0)))
    assert not pred_c6.evaluate(ref_pose, PoseSE3(pos=np.array([0.0, 0.0, 0.01]), quat_xyzw=_rot_z_quat(math.pi / 6.0)))

    # Bolt/Card (C2): 180 deg -> True; 90 deg -> False
    assert symmetry_orientation_distance(_rot_z_quat(math.pi), _rot_z_quat(0.0), symmetry="C2") < 1e-6
    assert symmetry_orientation_distance(_rot_z_quat(math.pi / 2.0), _rot_z_quat(0.0), symmetry="C2") > 1.4

    # Fixture (C1): 180 deg -> False
    assert symmetry_orientation_distance(_rot_z_quat(math.pi), _rot_z_quat(0.0), symmetry="C1") > 3.0

    # Pose sampler draws valid poses inside the predicate ellipsoid
    for _ in range(10):
        sp, sq = pred_so2.sample_relative_pose(rng=rng, scale=0.5)
        assert pred_so2.evaluate(ref_pose, PoseSE3(pos=sp, quat_xyzw=sq))


# ---------------------------------------------------------------------------
# 3. Co-Invention: Contact-Filtered Segmentation & Spurious Precondition Pruning
# ---------------------------------------------------------------------------

def test_contact_filtered_segmentation_and_spurious_precondition_pruning():
    """Verify:
    (a) incidental clutter bumps far from gripper are ignored by DemonstrationSegmenter,
    (b) unrelated constant background object relations (Table III Op9 bug) are pruned!
    """
    dt = 1.0 / 30.0
    demos: list[Demonstration] = []
    for d_idx in range(3):
        frames: list[DemoFrame] = []
        fix_pose = PoseSE3(pos=np.array([0.12, 0.18, MAT_SURFACE_Z + 0.007]))
        card_pose = PoseSE3(pos=np.array([-0.15, -0.20, MAT_SURFACE_Z + 0.001]))
        # Distractor chip sits on card_0 in EVERY single demo (Op9 trap!)
        distractor_pose = PoseSE3(pos=np.array([-0.15, -0.20, MAT_SURFACE_Z + 0.004]))
        bolt_start = np.array([-0.05 + 0.02 * d_idx, -0.05, MAT_SURFACE_Z + 0.007])
        bolt_end = np.array([0.12, 0.18, MAT_SURFACE_Z + 0.021])
        ee_start = np.array([-0.10, 0.0, 0.18])
        top_q = np.array([0.7071, -0.7071, 0.0, 0.0])

        T_pre, T_mot, T_post = 15, 20, 8
        for t in range(T_pre + T_mot + T_post):
            if t < T_pre:
                u = t / max(1, T_pre - 1)
                ee_p = (1.0 - u) * ee_start + u * (bolt_start + np.array([0.0, 0.0, 0.004]))
                b_p = bolt_start.copy()
                g = 0.0 if t < T_pre - 1 else 0.64
            elif t < T_pre + T_mot:
                u = (t - T_pre) / max(1, T_mot - 1)
                ee_p = (1.0 - u) * bolt_start + u * bolt_end + np.array([0.0, 0.0, 0.08 * math.sin(math.pi * u) + 0.004])
                b_p = ee_p - np.array([0.0, 0.0, 0.004])
                g = 0.64
            else:
                ee_p = bolt_end + np.array([0.0, 0.0, 0.006])
                b_p = bolt_end.copy()
                g = 0.0

            # Simulate an incidental clutter bump on distractor far from gripper at t=10..12
            bump = np.array([0.008, 0.0, 0.0]) if 10 <= t <= 12 else np.zeros(3)
            frames.append(
                DemoFrame(
                    timestamp=t * dt,
                    ee_pose=PoseSE3(pos=ee_p, quat_xyzw=top_q),
                    gripper_norm=g,
                    object_poses={
                        "bolt_m8_0": PoseSE3(pos=b_p),
                        "fixture_plate": fix_pose,
                        "card_0": card_pose,
                        "chip_distractor": PoseSE3(pos=distractor_pose.pos + bump),
                    },
                    object_types={
                        "bolt_m8_0": "bolt",
                        "fixture_plate": "fixture",
                        "card_0": "card",
                        "chip_distractor": "chip",
                    },
                    object_extents={
                        "bolt_m8_0": np.array([0.04, 0.014, 0.014]),
                        "fixture_plate": np.array([0.12, 0.09, 0.014]),
                        "card_0": np.array([0.0635, 0.0889, 0.002]),
                        "chip_distractor": np.array([0.039, 0.039, 0.0033]),
                    },
                )
            )
        demos.append(Demonstration(demo_id=f"d_{d_idx}", frames=frames))

    seg = DemonstrationSegmenter()
    eps = seg.segment(demos[0], ref_selector=SpatialProximityRefSelector())
    assert len(eps) == 1
    assert eps[0].o_int == "bolt_m8_0"
    assert eps[0].o_ref == "fixture_plate"

    # Also test VLMSelectorAdapter wiring
    vlm_called = []

    def fake_vlm(keyframes, candidates, o_int):
        vlm_called.append((len(keyframes), o_int))
        return "fixture_plate"

    adapter = VLMSelectorAdapter(vlm_fn=fake_vlm)
    demos[0].frames[16].rgb_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    demos[0].frames[30].rgb_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    assert adapter.select(demos[0], "bolt_m8_0", 15, 34) == "fixture_plate"
    assert len(vlm_called) == 1

    lib = SymSkillCoInventor(dt=dt).learn(demos)
    for op in lib.operators:
        # Ensure NO spurious distractor predicate leaked into pre or maintain (Op9 bug fix!)
        for atom in op.pre + op.maintain:
            assert "chip_distractor" not in atom
            assert "card_0" not in atom
        assert op.skill.check_lyapunov_stability()["stable"]


# ---------------------------------------------------------------------------
# 4. Trained Library Verification (`assets/models/symskill_library.pkl`)
# ---------------------------------------------------------------------------

def test_trained_library_artifact_lyapunov_and_completeness(trained_library: SymSkillLibrary):
    """Audit the saved `assets/models/symskill_library.pkl` trained on PyBullet UR12e demos."""
    assert DEFAULT_LIBRARY_PATH.exists()
    assert len(trained_library.operators) >= 8
    assert len(trained_library.predicates) >= 6

    op_by_name = {op.name: op for op in trained_library.operators}
    # Verify all 5 dedicated Round 2 competition seating operators are present & CLARABEL-certified
    for req_op in (
        "Pick_fastener",
        "Seat_bolt_in_hole",
        "Seat_nut_in_hex_pocket",
        "Seat_washer_in_hole",
        "Place_in_tray",
        "Place_fastener_on_fixture",
        "Pick_chip",
        "Place_chip_on_chip",
    ):
        assert req_op in op_by_name, f"Missing required operator {req_op} in {sorted(op_by_name)}"

    # Physical UR12e + 2F-140 attractor Z & aperture calibration regression assertions:
    # Measured URDF: 70mm finger pads extend 41.1mm below TCP (tool0 + 0.217) when closed (g=0.95),
    # so collision-free grasp height places ee_pose ~35-42mm above object center and ~45-62mm above fixture center!
    pick_att_z = float(op_by_name["Pick_fastener"].skill.position_ds.attractor[2])
    place_fix_att_z = float(op_by_name["Place_fastener_on_fixture"].skill.position_ds.attractor[2])
    assert 0.030 <= pick_att_z <= 0.044, f"Pick_fastener att_z={pick_att_z:.4f}m out of collision-free 2F-140 grasp range"
    assert 0.044 <= place_fix_att_z <= 0.064, f"Place_fastener_on_fixture att_z={place_fix_att_z:.4f}m out of range"
    assert op_by_name["Pick_fastener"].skill.gripper.g_target >= 0.88
    assert op_by_name["Pick_chip"].skill.gripper.g_target >= 0.78
    assert op_by_name["Seat_bolt_in_hole"].op_kind == "precision_seat"
    assert op_by_name["Seat_nut_in_hex_pocket"].op_kind == "precision_seat"
    assert op_by_name["Seat_washer_in_hole"].op_kind == "precision_seat"
    # All 3 precision-seating skills must have sub-6mm concentric XY attractors in the slot frame!
    for sname in ("Seat_bolt_in_hole", "Seat_nut_in_hex_pocket", "Seat_washer_in_hole"):
        att_xy = float(np.linalg.norm(op_by_name[sname].skill.position_ds.attractor[:2]))
        assert att_xy < 0.006, f"{sname} attractor XY off-center by {att_xy*1000:.2f} mm"

    report = trained_library.verify_all_lyapunov()
    for name, rep in report.items():
        assert rep["stable"] is True, f"{name} failed Lyapunov check: {rep}"
        assert rep["pos_max_eigval"] < -1e-3, f"{name} pos eigval >= 0: {rep}"
        assert rep["ori_max_eigval"] < -1e-3, f"{name} ori eigval >= 0: {rep}"
        assert rep["pos_solver"] in ("CLARABEL", "SCS")
        assert rep["ori_solver"] in ("CLARABEL", "SCS")


# ---------------------------------------------------------------------------
# 5. Fast Multi-Step A* + FF Planning Across Full 56-Object Scene (< 15 ms)
# ---------------------------------------------------------------------------

def test_fast_multistep_astar_planning_56_objects(trained_library: SymSkillLibrary):
    """Verify < 15 ms multi-step planning (2-step, 6-step, and obstacle-clearing plans) across 56 objects."""
    scene = _make_56_object_scene()
    planner = SymbolicPlanner(trained_library)

    # Case A: Single fastener onto fixture (2 steps)
    res_single = planner.plan(scene, [("OnSurface", "bolt_m8_0", "fixture_plate")])
    assert res_single.success, res_single.message
    assert len(res_single.actions) == 2
    assert res_single.planning_time_ms < 15.0

    # Case B: 6-step multi-object plan (sort 3 different fasteners onto fixture)
    goal_6 = SymbolicGoal(
        raw_text="Put bolt_m8_0, nut_m6_0, and washer_m10_0 on the fixture plate",
        target_atoms=[
            ("OnSurface", "bolt_m8_0", "fixture_plate"),
            ("OnSurface", "nut_m6_0", "fixture_plate"),
            ("OnSurface", "washer_m10_0", "fixture_plate"),
        ],
    )
    res_6 = planner.plan(scene, goal_6)
    assert res_6.success, res_6.message
    assert len(res_6.actions) == 6
    assert res_6.planning_time_ms < 15.0, f"6-step planning took {res_6.planning_time_ms:.2f} ms (> 15 ms)"

    # Case C: 6–8 step mixed task with obstacle clearing off a card + stacking chip + fastener on fixture
    # Put nut_m8_0 directly on top of card_0 so it must be cleared!
    card0 = scene.get_object("card_0")
    nut8 = scene.get_object("nut_m8_0")
    assert card0 is not None and nut8 is not None
    nut8.pose = PoseSE3(pos=card0.pose.pos + np.array([0.0, 0.0, 0.004]), quat_xyzw=nut8.pose.quat_xyzw)

    goal_mixed = SymbolicGoal(
        raw_text="Clear nut_m8_0 off card_0, place bolt_m6_0 and washer_m8_0 on fixture, stack chip_0_3 on chip_1_3",
        target_atoms=[
            ("ClearOf", "nut_m8_0", "card_0"),
            ("OnSurface", "bolt_m6_0", "fixture_plate"),
            ("OnSurface", "washer_m8_0", "fixture_plate"),
            ("StackedOn", "chip_0_3", "chip_1_3"),
        ],
    )
    res_mixed = planner.plan(scene, goal_mixed)
    assert res_mixed.success, res_mixed.message
    assert 6 <= len(res_mixed.actions) <= 8
    assert res_mixed.planning_time_ms < 15.0, f"Mixed 7-8 step plan took {res_mixed.planning_time_ms:.2f} ms"

    # Case D: Strict validation (zero false positives on unknown or unreachable objects or avoid_objects)
    res_bad = planner.plan(scene, [("OnSurface", "nonexistent_bolt", "fixture_plate")])
    assert not res_bad.success

    # Out-of-reach object (> 1.30 m from base at x=-0.58)
    bolt10 = scene.get_object("bolt_m10_1")
    assert bolt10 is not None
    bolt10.pose = PoseSE3(pos=np.array([1.20, 0.0, 0.01]))
    res_far = planner.plan(scene, [("OnSurface", "bolt_m10_1", "fixture_plate")])
    assert not res_far.success


# ---------------------------------------------------------------------------
# 6. Continuous ExecutionMonitor + Failure Recovery & Attractor Resampling
# ---------------------------------------------------------------------------

def test_execution_monitor_recovery_on_induced_grasp_drop(trained_library: SymSkillLibrary):
    """Verify real-time recovery & Gaussian attractor resampling when grasp drops mid-transport."""
    scene = _make_56_object_scene()
    planner = SymbolicPlanner(trained_library)
    monitor = ExecutionMonitor(planner, skill_timeout_s=8.0, maintain_grace_s=0.1, rng_seed=42)

    goal = SymbolicGoal(
        raw_text="Place bolt_m8_0 on fixture_plate",
        target_atoms=[("OnSurface", "bolt_m8_0", "fixture_plate")],
    )
    init_res = monitor.set_goal(goal, scene, now=0.0)
    assert init_res.success and len(init_res.actions) == 2
    assert monitor.active_action is not None
    assert monitor.active_action.operator.name == "Pick_fastener"

    # Evaluate skill -> returns valid TwistCommand
    cmd = monitor.active_action.evaluate_skill(scene)
    assert cmd.linear_vel.shape == (3,)
    assert cmd.angular_vel.shape == (3,)
    assert 0.0 <= cmd.gripper_norm <= 1.0

    # Simulate Pick_fastener succeeding: move EE to bolt_m8_0 and close gripper
    bolt = scene.get_object("bolt_m8_0")
    assert bolt is not None
    att_p, att_q = monitor.active_action.skill.active_attractor
    scene.ee_pose = bolt.pose.compose(PoseSE3(pos=att_p, quat_xyzw=att_q))
    scene.gripper_norm = 0.64

    dec1 = monitor.update(scene, now=1.0)
    assert dec1.recovery == RecoveryAction.ADVANCE
    assert dec1.active_action is not None
    assert dec1.active_action.operator.name == "Place_fastener_on_fixture"

    # Now carry halfway to fixture, then INDUCE GRASP DROP (bolt falls back to mat, EE stays high in air!)
    scene.ee_pose = PoseSE3(pos=np.array([0.02, 0.02, 0.16]), quat_xyzw=scene.ee_pose.quat_xyzw)
    bolt.pose = PoseSE3(pos=np.array([0.02, 0.02, MAT_SURFACE_Z + 0.007]), quat_xyzw=bolt.pose.quat_xyzw)
    scene.gripper_norm = 0.0  # Gripper lost object / reopened

    dec_drop = monitor.update(scene, now=2.0)
    assert dec_drop.recovery == RecoveryAction.RESAMPLE_PREV_SKILL
    assert dec_drop.replan_count == 1
    assert dec_drop.replan_ms < 15.0
    assert dec_drop.active_action is not None
    assert dec_drop.active_action.operator.name == "Pick_fastener"
    assert dec_drop.resampled_attractor is not None
    # Verify the resampled attractor differs from the nominal attractor (f' = T_sample f)
    nom_p, _ = dec_drop.active_action.skill.nominal_attractor
    act_p, _ = dec_drop.active_action.skill.active_attractor
    assert np.linalg.norm(act_p - nom_p) > 1e-6

    # Now simulate converging on Pick_fastener WITHOUT actually grasping (missed grasp!) -> RESAMPLE_CURR_SKILL
    scene.ee_pose = bolt.pose.compose(PoseSE3(pos=act_p, quat_xyzw=dec_drop.active_action.skill.active_attractor[1]))
    scene.gripper_norm = 0.0  # Effect Holding(bolt_m8_0) still False!
    dec_miss = monitor.update(scene, now=3.0)
    assert dec_miss.recovery == RecoveryAction.RESAMPLE_CURR_SKILL
    assert dec_miss.replan_count == 2
    assert dec_miss.resampled_attractor is not None

    # Finally simulate completing the goal -> GOAL_REACHED
    fix = scene.get_object("fixture_plate")
    assert fix is not None
    bolt.pose = PoseSE3(pos=fix.pose.pos + np.array([0.0, 0.0, 0.014]), quat_xyzw=fix.pose.quat_xyzw)
    scene.gripper_norm = 0.0
    dec_done = monitor.update(scene, now=4.0)
    assert dec_done.recovery == RecoveryAction.GOAL_REACHED
    status = monitor.to_plan_status(vlm_backend="test")
    assert status.state == "SUCCEEDED"
    assert status.replan_count == 2


# ---------------------------------------------------------------------------
# 7. Round 2 Competition Slot Predicates, Precision Metric & Ordering Upgrades
# ---------------------------------------------------------------------------

def test_competition_slot_predicates_and_precision_metric():
    """Verify SeatedInHole, SeatedInHexPocket (strict C6 hex-flat alignment!), InTray,
    and compute_seating_precision under a rotated/shifted fixture (±28 deg)."""
    scene = _make_56_object_scene()
    fix = scene.get_object("fixture_plate")
    assert fix is not None
    # Rotate and shift fixture like a randomized competition run
    fix.pose = PoseSE3(pos=np.array([0.05, -0.10, MAT_SURFACE_Z + 0.5 * FIXTURE_EXTENTS[2]]), quat_xyzw=_rot_z_quat(-0.48))
    scene.slot_poses = {sname: slot.world_pose(fix.pose) for sname, slot in FIXTURE_SLOTS.items()}
    ev = PredicateEvaluator()

    # 1. SeatedInHexPocket: exact C6 hex alignment passes for all 6 multiples of 60 deg, REJECTS 30 deg!
    nut8 = scene.get_object("nut_m8_0")
    assert nut8 is not None
    hex8_pose = _seated_pose_for_test(fix.pose, "nut_m8_0", "hex_m8")
    for k in range(6):
        rot_k = PoseSE3(pos=np.zeros(3), quat_xyzw=_rot_z_quat(k * math.pi / 3.0))
        nut8.pose = hex8_pose.compose(rot_k)
        assert ev.check_atom(("SeatedInHexPocket", "nut_m8_0", "hex_m8"), scene), f"Failed at {60*k} deg"
        assert compute_seating_precision(scene, [("SeatedInHexPocket", "nut_m8_0", "hex_m8")], ev) > 0.96

    # Rotate 30 deg off hex flats -> MUST FAIL SeatedInHexPocket and drop precision sharply!
    nut8.pose = hex8_pose.compose(PoseSE3(pos=np.zeros(3), quat_xyzw=_rot_z_quat(math.pi / 6.0)))
    assert not ev.check_atom(("SeatedInHexPocket", "nut_m8_0", "hex_m8"), scene)
    prec_misaligned = compute_seating_precision(scene, [("SeatedInHexPocket", "nut_m8_0", "hex_m8")], ev)
    assert prec_misaligned < 0.65

    # Restore exact alignment
    nut8.pose = hex8_pose

    # 2. SeatedInHole: upright bolt & concentric washer succeed; wrong size class rejected!
    bolt6 = scene.get_object("bolt_m6_0")
    washer8 = scene.get_object("washer_m8_0")
    assert bolt6 is not None and washer8 is not None
    bolt6.pose = _seated_pose_for_test(fix.pose, "bolt_m6_0", "hole_m6")
    washer8.pose = _seated_pose_for_test(fix.pose, "washer_m8_0", "hole_m8")
    assert ev.check_atom(("SeatedInHole", "bolt_m6_0", "hole_m6"), scene)
    assert ev.check_atom(("SeatedInHole", "washer_m8_0", "hole_m8"), scene)
    assert not ev.check_atom(("SeatedInHole", "bolt_m6_0", "hole_m10"), scene)  # size mismatch!

    # 3. InTray: seated cleanly on recessed tray floor -> True & precision ~ 1.0
    washer10 = scene.get_object("washer_m10_0")
    assert washer10 is not None
    washer10.pose = _seated_pose_for_test(fix.pose, "washer_m10_0", "tray", tray_index=0)
    assert ev.check_atom(("InTray", "washer_m10_0", "tray"), scene)

    combo_goal = SymbolicGoal(
        raw_text="Combo seating test",
        target_atoms=[
            ("SeatedInHexPocket", "nut_m8_0", "hex_m8"),
            ("SeatedInHole", "bolt_m6_0", "hole_m6"),
            ("SeatedInHole", "washer_m8_0", "hole_m8"),
            ("InTray", "washer_m10_0", "tray"),
        ],
    )
    details = compute_seating_precision_details(scene, combo_goal, ev)
    assert details["all_satisfied"] is True
    assert details["precision"] > 0.95


def test_competition_planning_ordering_and_precision_seating_hints(trained_library: SymSkillLibrary):
    """Verify:
    (a) Concentric washer-before-bolt dependency ordering on the same hole,
    (b) Travel-distance-minimizing nearest-first ordering for multi-nut hex seating,
    (c) All 4 public + 4 hidden competition tasks plan in < 15 ms,
    (d) Size-class mismatches rejected cleanly,
    (e) Precision-seating skills emit TwistCommand.precision_seating=True near slot target!
    """
    scene = _make_56_object_scene()
    planner = SymbolicPlanner(trained_library)

    # (a) Concentric washer + bolt into the SAME hole_m8 -> washer MUST be seated before bolt!
    res_dep = planner.plan(
        scene,
        [
            ("SeatedInHole", "bolt_m8_0", "hole_m8"),
            ("SeatedInHole", "washer_m8_0", "hole_m8"),
        ],
    )
    assert res_dep.success, res_dep.message
    assert len(res_dep.actions) == 4
    op_seq = [a.operator.name for a in res_dep.actions]
    assert op_seq.index("Seat_washer_in_hole") < op_seq.index("Seat_bolt_in_hole"), f"Wrong order: {op_seq}"
    assert res_dep.planning_time_ms < 15.0

    # (b) Nearest-first travel-distance optimization: place nut_m10_0 right next to EE, nut_m6_0 far away
    n6 = scene.get_object("nut_m6_0")
    n8 = scene.get_object("nut_m8_0")
    n10 = scene.get_object("nut_m10_0")
    assert n6 is not None and n8 is not None and n10 is not None
    scene.ee_pose = PoseSE3(pos=np.array([-0.15, -0.35, 0.22]), quat_xyzw=scene.ee_pose.quat_xyzw)
    n10.pose = PoseSE3(pos=np.array([-0.15, -0.33, MAT_SURFACE_Z + 0.004]))  # closest to EE!
    n8.pose = PoseSE3(pos=np.array([0.00, 0.00, MAT_SURFACE_Z + 0.0034]))
    n6.pose = PoseSE3(pos=np.array([0.20, -0.30, MAT_SURFACE_Z + 0.0026]))   # farthest!

    res_tsp = planner.plan(
        scene,
        [
            ("SeatedInHexPocket", "nut_m6_0", "hex_m6"),
            ("SeatedInHexPocket", "nut_m8_0", "hex_m8"),
            ("SeatedInHexPocket", "nut_m10_0", "hex_m10"),
        ],
    )
    assert res_tsp.success, res_tsp.message
    assert len(res_tsp.actions) == 6
    assert res_tsp.planning_time_ms < 15.0
    # First pick should grab the nearest nut (nut_m10_0) to minimize total travel time!
    assert res_tsp.actions[0].target_object_name == "nut_m10_0"

    # (c) All 4 Public + 4 Hidden competition tasks plan cleanly in < 15 ms!
    fresh_scene = _make_56_object_scene()
    for task_id, assignments in _COMPETITION_TASK_SPECS:
        atoms = []
        for obj_name, slot_name in assignments:
            kind = FIXTURE_SLOTS[slot_name].kind
            pred = "InTray" if kind == "tray" else ("SeatedInHole" if kind == "hole" else "SeatedInHexPocket")
            atoms.append((pred, obj_name, slot_name))
        res = planner.plan(fresh_scene, SymbolicGoal(raw_text=task_id, target_atoms=atoms))
        assert res.success, f"Task {task_id} failed to plan: {res.message}"
        assert len(res.actions) == 2 * len(atoms)
        assert res.planning_time_ms < 15.0, f"Task {task_id} planning took {res.planning_time_ms:.2f} ms"

    # (d) Reject mismatched metric size class (bolt_m10 into hole_m6)
    res_mismatch = planner.plan(fresh_scene, [("SeatedInHole", "bolt_m10_0", "hole_m6")])
    assert not res_mismatch.success

    # (e) Verify precision_seating hint triggers on TwistCommand when EE approaches hex pocket
    seat_act = res_tsp.actions[1]  # Seat_nut_in_hex_pocket
    slot_pose = seat_act.get_ref_pose(scene)
    att_p, att_q = seat_act.skill.active_attractor
    att_world = slot_pose.compose(PoseSE3(pos=att_p, quat_xyzw=att_q))
    scene.ee_pose = PoseSE3(pos=att_world.pos + np.array([0.005, -0.004, 0.025]), quat_xyzw=att_world.quat_xyzw)
    cmd = seat_act.evaluate_skill(scene)
    assert cmd.precision_seating is True
    assert cmd.seating_target_pose is not None
    assert cmd.stiffness_scale < 1.0


def test_transit_clearance_prevents_fixture_wall_collision(trained_library: SymSkillLibrary):
    """Regression test for #71 item 3: verify Place_*/Seat_*/Place_in_tray lift cleanly to
    safe vertical clearance (ee_z >= 0.12 m, >= 0.14 m for bolts) while xy_err > 0.025 m
    instead of dragging horizontally into the 18 mm concave fixture side wall!"""
    scene = _make_56_object_scene()
    planner = SymbolicPlanner(trained_library)

    cases = [
        (("SeatedInHexPocket", "nut_m8_0", "hex_m8"), "nut_m8_0", 0.122),
        (("SeatedInHole", "bolt_m8_0", "hole_m8"), "bolt_m8_0", 0.140),
        (("SeatedInHole", "washer_m8_0", "hole_m8"), "washer_m8_0", 0.122),
        (("InTray", "bolt_m6_0", "tray"), "bolt_m6_0", 0.122),
    ]
    for goal_atom, obj_name, min_transit_z in cases:
        res = planner.plan(scene, [goal_atom])
        assert res.success and len(res.actions) == 2
        seat_act = res.actions[1]
        ref_pose = seat_act.get_ref_pose(scene)
        att_p, att_q = seat_act.skill.active_attractor
        att_world = ref_pose.compose(PoseSE3(pos=att_p, quat_xyzw=att_q))

        # Start right after grasping on the mat (low ee_z = 0.043 m, 18 cm away from slot!)
        start_pos = att_world.pos + np.array([-0.15, -0.10, 0.0])
        start_pos[2] = 0.043
        ee_p = start_pos.copy()
        ee_R = att_world.rot_matrix().copy()

        # Roll out world-frame SE(3) LPV-DS with transit clearance envelope
        dt = 0.01
        max_z_during_transit = 0.0
        min_z_mid_transit = 1.0
        for _ in range(350):
            scene.ee_pose = PoseSE3.from_pos_rot(ee_p, ee_R)
            cmd = seat_act.evaluate_skill(scene, use_modulation=False)
            ee_p = ee_p + cmd.linear_vel * dt
            ee_R = exp_so3(cmd.angular_vel * dt) @ ee_R
            r_xy = math.hypot(float(ee_p[0] - att_world.pos[0]), float(ee_p[1] - att_world.pos[1]))
            if r_xy > 0.040:
                max_z_during_transit = max(max_z_during_transit, float(ee_p[2]))
            # Once mid-transit (3 cm < r_xy < 11 cm, approaching/crossing fixture edge), EE must be high!
            if 0.035 < r_xy < 0.110:
                min_z_mid_transit = min(min_z_mid_transit, float(ee_p[2]))
            if np.linalg.norm(ee_p - att_world.pos) < 0.004:
                break

        assert max_z_during_transit >= min_transit_z, (
            f"{seat_act.operator.name} max transit Z={max_z_during_transit:.3f}m < {min_transit_z:.3f}m"
        )
        assert min_z_mid_transit >= 0.115, (
            f"{seat_act.operator.name} dipped to Z={min_z_mid_transit:.3f}m while crossing fixture edge!"
        )
        assert np.linalg.norm(ee_p - att_world.pos) < 0.008, (
            f"{seat_act.operator.name} failed to converge to slot attractor: err={np.linalg.norm(ee_p - att_world.pos):.4f}m"
        )
