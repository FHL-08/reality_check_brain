"""BRAIN_FAST_DESCENT / BRAIN_FAST_DWELL / BRAIN_FAST_FINAL_RETRACT: each off by default; on = same poses and
gripper commands in fewer steps. Drives the real learned-skill executor against a kinematic stub (commanded joints are
reached exactly; the finger reading moves at a fixed rate and stops on the part). Skipped without the skill library."""
import base64
import io
import os
from pathlib import Path

import numpy as np
import pytest

from policy.kinematics_safety import HOME_Q, PAD_PINCH_Z, SafetyController, ur12e_fk_world

SWITCHES = ("BRAIN_FAST_DESCENT", "BRAIN_FAST_DWELL", "BRAIN_FAST_DWELL_OPEN", "BRAIN_FAST_FINAL_RETRACT")
PART_READING = 0.30  # finger reading with a part between the pads (empty closed jaws read about 0.073)
FINGER_RATE = 0.09   # reading change per 50 ms step


def _weights():
    for c in (os.environ.get("SYMSKILL_TEST_WEIGHTS", ""), "/weights", str(Path.home() / "work/rc-team/symskill-learn/weights")):
        if c and (Path(c) / "symskill_rc_lpvds.safetensors").exists():
            return Path(c)
    pytest.skip("no symskill weights on disk")


def _img():
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((360, 640, 3), 90, dtype=np.uint8)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def _run(monkeypatch, on=(), _keep_env=False, kind="bolt", seat_id="tray", seat_kind="tray", tall=False, pose="default", max_chunks=500, part_reading=PART_READING, must_finish=True):
    """Run one stubbed pick and place; return per-step records (op, subphase, gripper command, tcp xyz, joints)."""
    from policy.local_vlm import PlannedPlacement
    from policy.perception import DetectedCandidate, SceneAnalysis
    from policy.symskill_runtime import SymSkillEpisodeExecutor, SymSkillLibraryRuntime

    for s in ("BRAIN_FAST_TRAY_DESCENT", "BRAIN_FAST_LOW_RETRACT"):  # default on in the fast build; this file measures its own switches
        monkeypatch.setenv(s, "0")
    for s in () if _keep_env else SWITCHES:
        monkeypatch.delenv(s, raising=False)
    for s in on:
        monkeypatch.setenv(s, "1")
    lib = SymSkillLibraryRuntime()
    assert lib.load(_weights())
    xy = (0.45, -0.30)
    cand = DetectedCandidate(mark_id=1, pos_world=np.array([xy[0], xy[1], 0.012]), bbox_right=(300, 200, 30, 20), area_px=600,
                             aspect=2.0, is_tall=tall, est_kind="bolt" if kind == "bolt" else "nut_or_washer", dist_to_fixture=0.3)
    pl = PlannedPlacement(mark_id=1, pick_pos=np.array([xy[0], xy[1], 0.01]), is_tall=tall, est_kind=kind, seat_id=seat_id,
                          seat_pos=np.array([0.60, 0.02, 0.03]), seat_kind=seat_kind, fixture_yaw=0.0, goal_pose=pose)
    q = np.array(HOME_Q, dtype=np.float64)
    exe = SymSkillEpisodeExecutor("stub", q, SceneAnalysis((0.60, 0.0, 0.0), [cand], [], []), [pl], lib)
    safety = SafetyController()
    img = _img()
    grip, rec, step = 1.0, [], 0
    for _ in range(max_chunks):
        if exe.op_idx >= len(exe.plan):
            break
        op_i, name, sub = exe.op_idx, exe.plan[exe.op_idx].schema.name, exe.subphase
        obs = {"episode_id": "stub", "step": step, "instruction": "", "images": {k: img for k in ("wrist", "left", "right")},
               "goal": {k: img for k in ("wrist", "left", "right")}, "proprio": {"joint_pos": [float(x) for x in q], "gripper": grip}}
        out = exe.step(obs, safety)
        for a in (out["actions"] if out["type"] == "action_chunk" else [out]):
            d = np.asarray(a["values"], dtype=np.float64)
            assert float(np.abs(d).max()) <= 0.05
            f0, _, _ = ur12e_fk_world(q, tcp_z=0.0)
            q = q + d
            f1, _, _ = ur12e_fk_world(q, tcp_z=0.0)
            assert float(np.linalg.norm(f1 - f0)) / 0.05 <= 0.56  # flange speed stays under the fast cap and the 0.60 stop
            p1, _, _ = ur12e_fk_world(q, tcp_z=PAD_PINCH_Z)
            cmd = float(a["gripper"])
            floor = part_reading if exe.holding is not None or (name.startswith("Pick") and sub in ("HOLD_GRIP", "POST_RETRACT")) else 0.073
            grip = max(floor, grip - FINGER_RATE) if cmd < grip else min(cmd, grip + FINGER_RATE)
            rec.append((op_i, name, sub, cmd, p1.copy(), q.copy()))
            step += 1
    assert exe.op_idx >= len(exe.plan) or not must_finish, "stubbed plan did not finish"
    return rec


def _counts(rec):
    out = {}
    for op_i, name, sub, *_ in rec:
        out[(op_i, name, sub)] = out.get((op_i, name, sub), 0) + 1
    return out


def _phase_end(rec, sub):
    """Last tool position and gripper command of each operator's `sub` phase."""
    out = {}
    for op_i, name, s, cmd, p, _ in rec:
        if s == sub:
            out[(op_i, name)] = (p, cmd)
    return out


def _digest(rec):
    import hashlib

    h = hashlib.sha256()
    for op_i, name, sub, cmd, _, q in rec:
        h.update(repr((op_i, name, sub, round(cmd, 6), [round(float(x), 5) for x in q])).encode())
    return len(rec), h.hexdigest()[:16]


# Step count and digest of the action sequence of the unmodified base (313c52b) on the same stub. The digest depends on
# the skill library file, so it is only checked against the library it was recorded with.
BASE_LIB_SHA = "6afb05d89df6a1c0"
BASE = {"bolt": (160, "c465a856d890542a"), "nut": (120, "e0bf5281c1691797")}
CASES = {"bolt": {}, "nut": {"kind": "nut"}, "stand": {"pose": "standing"}}


@pytest.mark.parametrize("case", sorted(CASES))
def test_switches_off_is_the_base_action_sequence(monkeypatch, case):
    import hashlib

    off = _digest(_run(monkeypatch, **CASES[case]))
    for s in SWITCHES:  # an unset switch and a switch set to 0 are the same path
        monkeypatch.setenv(s, "0")
    assert _digest(_run(monkeypatch, _keep_env=True, **CASES[case])) == off
    lib_sha = hashlib.sha256((_weights() / "symskill_rc_lpvds.safetensors").read_bytes()).hexdigest()[:16]
    if case in BASE and lib_sha == BASE_LIB_SHA:
        assert off == BASE[case]


def _same_grasp_and_release(off, on, tol=0.003):
    """Same operators in the same order, and the same gripper command and tool position (within the base's own hand-over
    window, which is checked once per 2-step chunk) where each contact phase ends."""
    assert [k[:2] for k in _counts(off)] == [k[:2] for k in _counts(on)]
    for sub in ("LPVDS_EXEC", "HOLD_GRIP"):
        a, b = _phase_end(off, sub), _phase_end(on, sub)
        assert a.keys() == b.keys()
        for k in a:
            assert float(np.linalg.norm(a[k][0] - b[k][0])) <= tol and a[k][1] == b[k][1], (sub, k, a[k], b[k])


@pytest.mark.parametrize("case", ["bolt", "nut"])
def test_fast_descent_same_contact_fewer_steps(monkeypatch, case):
    off = _run(monkeypatch, **CASES[case])
    on = _run(monkeypatch, on=("BRAIN_FAST_DESCENT",), **CASES[case])
    _same_grasp_and_release(off, on)
    c_off, c_on = _counts(off), _counts(on)
    for k in c_off:
        if k[2] == "LPVDS_EXEC":
            assert c_on[k] < c_off[k], k
        else:
            assert c_on[k] == c_off[k], k
    # The last 30 mm above the pick contact height are no faster than the base descent.
    for rec in (off, on):
        z_end = _phase_end(rec, "LPVDS_EXEC")[(0, rec[0][1])][0][2]
        prev, peak = None, 0.0
        for op_i, _, sub, _, p, _ in rec:
            if op_i == 0 and sub == "LPVDS_EXEC" and prev is not None and p[2] < z_end + 0.030:
                peak = max(peak, float(np.linalg.norm(p - prev)) / 0.05)
            prev = p
        rec.append(peak)
    assert on.pop() <= off.pop() + 1e-3


def test_fast_descent_leaves_untested_operators_alone(monkeypatch):
    off = _run(monkeypatch, **CASES["stand"])
    on = _run(monkeypatch, on=("BRAIN_FAST_DESCENT",), **CASES["stand"])
    assert _digest(on) == _digest(off)


@pytest.mark.parametrize("case", sorted(CASES))
def test_fast_dwell_same_grasp_fewer_steps(monkeypatch, case):
    off = _run(monkeypatch, **CASES[case])
    on = _run(monkeypatch, on=("BRAIN_FAST_DWELL",), **CASES[case])
    _same_grasp_and_release(off, on, tol=1e-4)
    c_off, c_on = _counts(off), _counts(on)
    pick = next(k for k in c_off if k[0] == 0 and k[2] == "HOLD_GRIP")
    assert 6 <= c_on[pick] < c_off[pick]
    # The close ended only after the stub's fingers had stopped on the part.
    assert c_on[pick] * FINGER_RATE >= (1.0 - PART_READING) + 4 * FINGER_RATE * 0.5
    assert all(c_on[k] == c_off[k] for k in c_off if k != pick)


def test_fast_dwell_open_releases_at_the_same_pose(monkeypatch):
    """The open after a standing-bolt place ends once the stub's jaws read 0.20 wider than they held the bolt. The pose
    at which the jaws are told to open is the base one; the hand then leaves from at most 3 mm higher."""
    off = _run(monkeypatch, **CASES["stand"])
    on = _run(monkeypatch, on=("BRAIN_FAST_DWELL_OPEN",), **CASES["stand"])
    a, b = _phase_end(off, "LPVDS_EXEC"), _phase_end(on, "LPVDS_EXEC")
    assert all(float(np.linalg.norm(a[k][0] - b[k][0])) <= 1e-6 and a[k][1] == b[k][1] for k in a)
    _same_grasp_and_release(off, on)
    c_off, c_on = _counts(off), _counts(on)
    place = next(k for k in c_off if k[0] == 1 and k[2] == "HOLD_GRIP")
    assert 6 <= c_on[place] < c_off[place]
    assert c_on[place] * FINGER_RATE >= 0.20
    assert all(c_on[k] == c_off[k] for k in c_off if k != place)
    # Tray drops already use a 4-step open and are not changed.
    for case in ("bolt", "nut"):
        assert _digest(_run(monkeypatch, on=("BRAIN_FAST_DWELL_OPEN",), **CASES[case])) == _digest(_run(monkeypatch, **CASES[case]))


def test_fast_dwell_keeps_the_full_dwell_on_an_empty_close(monkeypatch):
    """Jaws that close on nothing (the reading falls to the empty value) are never cut short."""
    runs = []
    for on in ((), ("BRAIN_FAST_DWELL",)):
        rec = _run(monkeypatch, on=on, max_chunks=60, part_reading=0.073, must_finish=False)
        subs = [r[2] for r in rec]
        first = subs.index("HOLD_GRIP")
        runs.append(next(i for i in range(first, len(subs)) if subs[i] != "HOLD_GRIP") - first)
    assert runs[0] == runs[1] == 16


@pytest.mark.parametrize("case", ["bolt", "nut"])
def test_fast_final_retract_same_release_shorter_lift(monkeypatch, case):
    off = _run(monkeypatch, **CASES[case])
    on = _run(monkeypatch, on=("BRAIN_FAST_FINAL_RETRACT",), **CASES[case])
    _same_grasp_and_release(off, on, tol=1e-9)
    c_off, c_on = _counts(off), _counts(on)
    last = next(k for k in c_off if k[0] == 1 and k[2] == "POST_RETRACT")
    assert c_on[last] < c_off[last] and all(c_on[k] == c_off[k] for k in c_off if k != last)
    # Identical up to the cut: the shorter lift is a prefix of the base lift, and it ends at least 30 mm above the drop.
    assert _digest(on[: len(on)]) == _digest(off[: len(on)])
    assert on[-1][4][2] >= _phase_end(on, "HOLD_GRIP")[last[:2]][0][2] + 0.030 - 0.012
    assert all(r[3] == 1.0 for r in on if r[0] == 1 and r[2] == "POST_RETRACT")


def test_fast_final_retract_leaves_other_final_operators_alone(monkeypatch):
    assert _digest(_run(monkeypatch, on=("BRAIN_FAST_FINAL_RETRACT",), **CASES["stand"])) == _digest(_run(monkeypatch, **CASES["stand"]))
