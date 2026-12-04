"""Synthetic pick-place episodes -> segmentation structure."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.symskill.episode import Episode, ObjectTrack  # noqa: E402
from brain.symskill.segmentation import GripperModel, segment  # noqa: E402


def _ep(cmd, open_, fps=20.0, eid="synth"):
    cmd = np.asarray(cmd, dtype=np.float64)
    open_ = np.asarray(open_, dtype=np.float64)
    T = len(cmd)
    rng = np.random.default_rng(0)
    q = np.cumsum(rng.normal(scale=0.02, size=(T, 6)), axis=0)
    qdot = np.gradient(q, axis=0) * fps
    return Episode(
        episode_id=eid,
        source="sim:synthetic",
        task_id="synthetic",
        fps=fps,
        q=q,
        qdot=qdot,
        gripper_cmd=cmd,
        gripper_open=open_,
        objects={},
        contacts=None,
        meta={},
    )


def _two_pick_place(fps=20.0, width=0.3, empty=False):
    """Scripted gripper/arm signals with 2 pick-places.

    Gripper: open (0.8) -> close on object (width) -> carry -> open -> repeat.
    When empty=True the second close is on nothing: opening reaches 0.
    """
    seg = []
    # [duration_frames, cmd, open] blocks, with tracking instant for simplicity
    def block(n, cmd, op):
        seg.append((np.full(n, cmd), np.full(n, op)))

    block(30, 0.8, 0.8)  # idle open
    block(15, 0.0, width)  # close cmd, object blocks at width
    block(40, 0.0, width)  # carry
    block(15, 0.8, 0.8)  # release
    block(20, 0.8, 0.8)  # move
    w2 = 0.0 if empty else width
    block(15, 0.0, w2)
    block(40, 0.0, w2)
    block(15, 0.8, 0.8)
    cmd = np.concatenate([b[0] for b in seg])
    op = np.concatenate([b[1] for b in seg])
    return _ep(cmd, op, fps)


def test_two_pick_places():
    ep = _two_pick_place()
    model = GripperModel.fit([ep])
    segs = segment(ep, model)
    motions = [s for s in segs if s.kind == "motion"]
    premotions = [s for s in segs if s.kind == "premotion"]
    assert len(motions) == 2, f"{[(s.kind, s.t0, s.t1) for s in segs]}"
    assert len(premotions) >= 1
    # first grasp at the first close command (frame 30), release at the first open command
    assert motions[0].t0 == 30
    assert motions[0].t1 <= 30 + 15 + 40 + 1
    # second grasp after the second close command
    assert motions[1].t0 == 30 + 15 + 40 + 15 + 20
    # motion residuals reflect the grasped width
    assert motions[0].mean_residual > 0.2
    # premotion before the first grasp exists
    pre = [s for s in premotions if s.t1 < motions[0].t0 or s.t1 == motions[0].t0 - 1]
    assert pre and pre[0].t1 == motions[0].t0 - 1


def test_empty_close_no_motion():
    ep = _two_pick_place(empty=True)
    model = GripperModel.fit([ep])
    segs = segment(ep, model)
    motions = [s for s in segs if s.kind == "motion"]
    assert len(motions) == 1, f"{[(s.kind, s.t0, s.t1) for s in segs]}"


def test_no_grasp_episode():
    ep = _ep(np.full(100, 0.8), np.full(100, 0.8))
    model = GripperModel.fit([ep])
    segs = segment(ep, model)
    assert all(s.kind != "motion" for s in segs)


# --------------------------------------------------------------- object fields


def _track_const(mesh_id, poses):
    T = len(poses)
    return ObjectTrack(
        mesh_id=mesh_id,
        pos=np.asarray(poses, dtype=np.float64),
        quat_xyzw=np.tile(np.array([0.0, 0, 0, 1]), (T, 1)),
        cov=np.zeros((T, 6, 6)),
        valid=np.ones(T, dtype=bool),
    )


def test_carried_object_and_support():
    """Synthetic pick-place with tracks: the carried object is identified by TCP-frame rigidity;
    support after release is the object directly below."""
    from brain.symskill.episode import ObjectTrack
    from brain.symskill.segmentation import support

    ep = _two_pick_place()
    T = ep.T
    tcp_pos, _ = ep.tcp
    # bolt rides 3 cm above the TCP during the first motion (frames 30..~85), then rests on the nut
    motions_hint = (30, 85)
    bolt_pos = []
    nut_rest = np.array([0.5, 0.0, 0.0128])  # nut_m30 lying flat: half thickness 12.8 mm
    bolt_rest = np.array([0.5, 0.0, 0.02685])  # washer_m12 resting on the nut's top face
    for t in range(T):
        if motions_hint[0] <= t <= motions_hint[1]:
            bolt_pos.append(tcp_pos[t] + np.array([0.0, 0.0, 0.03]))
        elif t < motions_hint[0]:
            bolt_pos.append(np.array([0.3, 0.0, 0.002]))
        else:
            bolt_pos.append(bolt_rest.copy())
    objects = {
        "bolt": _track_const("washer_m12", bolt_pos),
        "nut": _track_const("nut_m30", [nut_rest] * T),
    }
    ep = Episode(**{**ep.__dict__, "objects": objects})
    model = GripperModel.fit([ep])
    segs = segment(ep, model)
    motions = [s for s in segs if s.kind == "motion"]
    assert motions and motions[0].o_int == "bolt", [(s.kind, s.o_int) for s in segs]
    assert motions[0].o_ref == "nut", motions[0].o_ref


def test_support_table_when_alone():
    from brain.symskill.episode import ObjectTrack
    from brain.symskill.segmentation import support

    ep = _two_pick_place()
    T = ep.T
    objects = {
        "bolt": _track_const("washer_m12", [np.array([0.3, 0.0, 0.00125])] * T),
    }
    ep = Episode(**{**ep.__dict__, "objects": objects})
    assert support(ep, "bolt", 0) == "table"


def test_settle_time_pooling_is_fps_independent():
    """The same 0.2 s physical settle at 20 Hz and 100 Hz must pool as time, not frame counts."""
    class E:
        def __init__(self, fps, frames):
            self.fps = fps
            t = np.arange(frames) / fps
            self.gripper_cmd = (t >= 0.1).astype(float)
            # first-order opening, stationary after about 0.3 s; enough frames for the estimator
            self.gripper_open = 1.0 - np.exp(-np.maximum(t - 0.1, 0.0) / 0.06) * (t >= 0.1)
    m20 = GripperModel.fit([E(20.0, 100)], fps=20.0)
    mmix = GripperModel.fit([E(20.0, 100), E(100.0, 500)], fps=20.0)
    assert abs(mmix.settle_frames - m20.settle_frames) <= 2
