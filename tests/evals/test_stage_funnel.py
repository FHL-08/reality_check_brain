"""Stage probe (evals/tools/rc_engine_probe.py) and funnel report (evals/tools/stage_funnel.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "tools"))
import rc_engine_probe as probe_mod
import run_evals
import stage_funnel

FAR = {
    "dist": 0.4,
    "left": False,
    "right": False,
    "slip": 0.0,
    "rise": 0.0,
    "moved": 0.0,
    "pos": (0.5, 0.0, 0.02),
    "goal_xy": 0.3,
    "pose_ok": False,
    "released": True,
    "met": False,
    "wrong_seat": None,
}


def _run(tracker, steps):
    for step, facts in enumerate(steps, start=1):
        tracker.update(step, {part: {**FAR, **f} for part, f in facts.items()})
    return tracker.summary()


def test_tracker_walks_every_stage_in_order() -> None:
    held = {"left": True, "right": True, "released": False}
    seated = {"goal_xy": 0.0, "moved": 0.3, "pose_ok": True}
    out = _run(
        probe_mod.StageTracker(["bolt"]),
        [
            {"bolt": {}},
            {"bolt": {"dist": 0.04}},
            {"bolt": {"left": True, "dist": 0.0}},
            *[{"bolt": held}] * 3,
            {"bolt": {**held, "rise": 0.05}},
            {"bolt": {**held, "rise": 0.1, "goal_xy": 0.03, "moved": 0.3}},
            {"bolt": {**held, **seated}},
            *[{"bolt": {**seated, "met": True}}] * 6,
        ],
    )
    assert out["stages"]["bolt"]["furthest"] == "held" and out["stages"]["bolt"]["index"] == 8
    assert out["stages"]["bolt"]["steps"] == {
        "approached": 2,
        "contacted": 3,
        "grasped": 6,
        "lifted": 7,
        "transported": 8,
        "at_pose": 9,
        "released": 10,
        "held": 15,
    }
    assert out["events"] == []  # let go at the seat is a release, not a drop


def test_tracker_nothing_without_motion_and_no_grasp_from_one_finger_or_slip() -> None:
    assert _run(probe_mod.StageTracker(["bolt"]), [{"bolt": {}}] * 5)["stages"]["bolt"]["index"] == 0
    one_finger = _run(probe_mod.StageTracker(["bolt"]), [{"bolt": {"left": True}}] * 8)
    slipping = _run(
        probe_mod.StageTracker(["bolt"]), [{"bolt": {"left": True, "right": True, "slip": 0.02}}] * 8
    )
    assert one_finger["stages"]["bolt"]["furthest"] == slipping["stages"]["bolt"]["furthest"] == "contacted"
    # A part that spawns beside its seat has not been transported until it moves.
    assert (
        "transported"
        not in _run(probe_mod.StageTracker(["bolt"]), [{"bolt": {"goal_xy": 0.01}}] * 3)["stages"]["bolt"][
            "steps"
        ]
    )


def test_tracker_carrying_one_part_past_another_is_not_an_approach() -> None:
    held = {"left": True, "right": True, "released": False}
    out = _run(
        probe_mod.StageTracker(["nut", "bolt"]),
        [
            *[{"nut": held, "bolt": {}}] * 3,
            {"nut": {**held, "rise": 0.1}, "bolt": {"dist": 0.04}},  # nut in hand passes 4 cm over the bolt
        ],
    )
    assert out["stages"]["nut"]["furthest"] == "lifted" and out["stages"]["bolt"]["index"] == 0
    assert out["stages"]["bolt"]["min_gripper_dist"] == 0.04  # the distance is still reported


def test_tracker_events() -> None:
    grip = {"left": True, "right": True, "rise": 0.1}
    tracker = probe_mod.StageTracker(["bolt"], ["decoy"])
    steps = [{"bolt": {}, "decoy": grip}] * 3 + [
        {"bolt": {}, "decoy": {"rise": 0.1}}
    ] * 2  # wrong part, then dropped
    steps[4] = {"bolt": {}, "decoy": {"rise": 0.0, "pos": (0.5, 0.0, -0.08)}}  # it falls 10 cm
    put = probe_mod.StageTracker(["bolt"])  # the same loss with the part staying where it is: a set-down
    assert [e["type"] for e in _run(put, [{"bolt": grip}] * 3 + [{"bolt": {"rise": 0.1}}] * 4)["events"]] == [
        "set_down"
    ]
    steps += [
        {"bolt": {"pose_ok": True, "released": False}, "decoy": {}},
        {"bolt": {"pose_ok": True}, "decoy": {}},
        {"bolt": {"wrong_seat": "bore_m24"}, "decoy": {}},
    ]  # seated, released, knocked into another hole
    flicker = probe_mod.StageTracker(["bolt"])
    recovered = _run(
        flicker,
        [{"bolt": {"pose_ok": True, "met": True}}, {"bolt": {}}, {"bolt": {"pose_ok": True, "met": True}}],
    )
    assert recovered["events"] == [] and recovered["stages"]["bolt"]["at_pose_losses"] == 1
    assert recovered["stages"]["bolt"]["end_met"] and recovered["stages"]["bolt"]["grasps"] == 0
    for step, facts in enumerate(steps, start=1):
        tracker.update(
            step,
            {p: {**FAR, **f} for p, f in facts.items()},
            {
                "violations": ["decoy decoy in tray"] if step == 4 else [],
                "protective_stop": {"limit": "tcp_force_n", "value": 300.0, "step": 8} if step == 8 else None,
                "peaks": {"tcp_speed_m_s": 0.1 * step},
            },
        )
    out = tracker.summary()
    events = {e["type"]: e for e in out["events"]}
    assert events["wrong_part_grasped"] == {
        "type": "wrong_part_grasped",
        "part": "decoy",
        "step": 3,
        "first": True,
    }
    assert events["dropped"]["part"] == "decoy" and events["dropped"]["step"] == 5
    assert events["decoy_or_clutter_in_goal_seat"]["step"] == 4
    assert events["knocked_out"] == {"type": "knocked_out", "part": "bolt", "step": 8, "after_release": True}
    assert events["wrong_seat"]["seat"] == "bore_m24"
    assert events["protective_stop"]["limit"] == "tcp_force_n" and events["protective_stop"]["step"] == 8
    assert out["peaks"]["tcp_speed_m_s"] == pytest.approx(0.8)
    assert out["stages"]["bolt"]["furthest"] == "released" and not out["stages"]["bolt"]["end_at_pose"]


def test_step_signals_and_funnel_report(tmp_path) -> None:
    signals: dict = {}
    summary = {
        "stages": {
            "bolt": {
                "furthest": "grasped",
                "index": 3,
                "steps": {"approached": 4, "contacted": 9, "grasped": 12},
            }
        },
        "events": [{"type": "dropped", "part": "bolt", "step": 30}],
        "peaks": {"tcp_speed_m_s": 0.4},
    }
    run_evals.step_signals(
        signals, {"score": 1.0, "doneness": 0.1, "step": 40, "info": {"stage_probe": summary}}
    )
    assert signals["stages"] == summary["stages"] and signals["events"] == summary["events"]
    row = {"system": "s", "category": "bolt_hole", **{k: signals[k] for k in ("stages", "events", "peaks")}}
    none = {
        "system": "s",
        "category": "bolt_hole",
        "stages": {"bolt": {"furthest": "none", "index": 0, "steps": {}}},
        "events": [],
    }
    groups = stage_funnel.funnel([row, none, none, {"system": "old", "category": "x"}])
    assert len(groups) == 1 and groups[0]["total"] == 3 and groups[0]["reached"]["grasped"] == 1
    assert groups[0]["top_loss"] == "approached" and groups[0]["top_loss_parts"] == 2
    flat = stage_funnel.flat_rows(groups)
    assert {
        "system": "s",
        "family": "bolt_hole",
        "stage": "lifted",
        "reached": 0,
        "total": 3,
        "stopped_here": 0,
    } in flat
    assert "| s | bolt_hole | 0/3 | 3 | 33% | 33% | 33% | 0% |" in stage_funnel.report(groups)
    assert stage_funnel.contradictions([row, none]) == []
    assert "never held" in stage_funnel.contradictions([{**row, "success": True, "task": "t", "seed": 1}])[0]
    assert (
        stage_funnel.funnel([{**row, "task": "t", "profile": "eval"}], "case")[0]["family"] == "t [bolt] eval"
    )


# ------------------------------------------------------------------ against the contest engine (CPU, MUJOCO_GL=egl)


@pytest.fixture(scope="module")
def engine():
    pack = run_evals.DEFAULT_PACK / "engine"
    if not (pack / "rc_engine").is_dir():
        pytest.skip("Contest pack engine is required")
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(pack))
    from rc_engine.episode import EpisodeManager
    from rc_engine.tasks import tabletop

    saved = tabletop.TabletopEnv.reset, tabletop.TabletopEnv.step, EpisodeManager.step
    env = tabletop.TabletopEnv("bolt_and_nut_to_fixture")  # goals: small_bolt, nut; large_bolt has none
    yield env, tabletop, EpisodeManager
    tabletop.TabletopEnv.reset, tabletop.TabletopEnv.step, EpisodeManager.step = saved
    tabletop.TabletopEnv._stage_probe_installed = False
    env.close()


def _zero(tabletop, gripper=1.0, values=(0.0,) * 6):
    from rc_engine.schema import JointDelta

    return JointDelta(values=tuple(values), gripper=gripper)


def test_engine_wire_is_byte_identical_and_idle_policy_reaches_nothing(engine) -> None:
    env, _tabletop, EpisodeManager = engine
    actions = [
        {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0},
        {"type": "joint_delta", "values": [0.01, -0.02, 0.01, 0.0, 0.0, 0.02], "gripper": 0.3},
        {"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0},
    ]

    def episode():
        manager = EpisodeManager({env.spec.task_id: env}, 90)
        # options: the manager checks reset's signature for it, so the patched reset must keep that signature
        payloads = [manager.reset({"task_id": env.spec.task_id, "seed": 3, "options": {"profile": "public"}})]
        for step, action in enumerate(actions):
            payloads.append(
                manager.step({"episode_id": payloads[0]["episode_id"], "step": step, "action": action})
            )
        return payloads

    plain = episode()
    probe_mod.install()
    probed = episode()
    for a, b in zip(plain, probed, strict=False):
        assert a["observation"] == b["observation"]  # everything the policy is sent (JPEGs and state)
        info = dict(b.get("info") or {})
        summary = info.pop("stage_probe", None)
        assert {k: v for k, v in b.items() if k not in ("episode_id", "info")} == {
            k: v for k, v in a.items() if k not in ("episode_id", "info")
        }
        assert info == (a.get("info") or {})  # state hashes, safety peaks
    assert "stage_probe" not in (plain[-1].get("info") or {})
    assert set(summary["stages"]) == {"small_bolt", "nut"}
    assert all(part["index"] == 0 for part in summary["stages"].values()) and summary["events"] == []


def test_engine_seated_goal_parts_reach_at_pose_released_held(engine) -> None:
    env, tabletop, _manager = engine
    env.reset(0)
    env.render = False
    probe = probe_mod.Probe(env)
    env._seat_goals(env.data)  # the engine's goal-picture code path
    for _ in range(tabletop.HOLD_STEPS + 2):
        result = env.step(_zero(tabletop))
        probe.after_step()
    env.render = True
    out = probe.summary()
    assert result.success, out
    for part in out["stages"].values():
        assert part["furthest"] == "held" and {"at_pose", "released", "held"} <= set(part["steps"]), out
        assert not {"contacted", "grasped", "lifted"} & set(part["steps"]), out
    assert out["events"] == []


@pytest.mark.parametrize("name,expect_wrong", [("small_bolt", False), ("large_bolt", True)])
def test_engine_real_grasp_lift_and_drop(engine, name, expect_wrong) -> None:
    """Hold a bolt between the open pads while the gripper closes on it, let physics carry it as the arm
    moves, then open the gripper high above the table."""
    import numpy as np

    env, tabletop, _manager = engine
    env.reset(0)
    env.render = False
    probe = probe_mod.Probe(env)
    for i in range(40):
        if i < 12:
            env._set_part(
                env.data,
                name,
                np.mean([env.data.geom_xpos[g] for g in probe.pads], axis=0),
                np.array(tabletop._HEAD_UP_QUAT),
            )
        move = (0.0, -0.02, 0.0, 0.0, 0.0, 0.0) if 15 <= i < 25 else (0.0,) * 6
        env.step(_zero(tabletop, gripper=0.0 if i < 30 else 1.0, values=move))
        probe.after_step()
        if i == 28:
            carried = probe.tracker._lifted[name]
    env.render = True
    out = probe.summary()
    assert carried, out  # still grasped and lifted after the arm moved 0.2 rad with no teleport
    steps = probe.tracker.first[name]
    assert steps["approached"] <= steps["contacted"] <= steps["grasped"] <= steps["lifted"], out
    events = {e["type"]: e for e in out["events"]}
    assert events["dropped"]["part"] == name and events["dropped"]["step"] > 30, out
    assert ("wrong_part_grasped" in events) == expect_wrong, out
    assert out["stages"]["small_bolt"]["furthest"] == ("none" if expect_wrong else "lifted"), out
    assert out["stages"]["nut"]["index"] == 0


def test_fixture_tracker_splits_collisions_at_seat_and_held_part() -> None:
    fx = probe_mod.FixtureTracker()
    fx.update(1, [], "nut approached")
    fx.update(
        2,
        [
            {"who": "held part", "force": 4.0, "at_seat": False},  # seating the nut: expected
            {"who": "pads", "force": 6.0, "at_seat": True},
        ],
        "nut transported (touching)",
    )
    fx.update(
        3,
        [
            {"who": "wrist camera", "force": 40.0, "at_seat": False},
            {"who": "forearm", "force": 12.0, "at_seat": False},
        ],
        "nut at_pose",
    )
    fx.update(4, [{"who": "forearm", "force": 90.0, "at_seat": False}], "nut released")
    out = fx.summary()
    assert out["fixture_contact"] is True and out["fixture_contact_links"] == ["forearm", "wrist camera"]
    assert (out["fixture_contact_first_step"], out["fixture_contact_phase"]) == (3, "nut at_pose")
    assert out["fixture"]["collision_steps"] == 2 and out["fixture"]["at_seat_steps"] == 1
    assert out["fixture"]["held_part_steps"] == 1 and out["fixture"]["link_steps"] == {
        "forearm": 2,
        "wrist camera": 1,
    }
    assert out["fixture_force_n"] == 90.0 and out["fixture"]["force_n"]["at_seat"] == 6.0
    assert out["events"] == [
        {
            "type": "fixture_contact",
            "step": 3,
            "links": ["forearm", "wrist camera"],
            "phase": "nut at_pose",
            "force_n": 40.0,
        }
    ]
    calm = probe_mod.FixtureTracker()
    calm.update(1, [{"who": "pads", "force": 3.0, "at_seat": True}])
    assert calm.summary()["fixture_contact"] is False and calm.summary()["events"] == []


def test_link_groups() -> None:
    g = probe_mod.link_group
    assert [
        g("gripper/left_follower", "gripper/left_pad1"),
        g("gripper/left_follower", ""),
        g("gripper/base", ""),
        g("tool0", "wrist_camera_collision"),
        g("tool0", "spacer_collision"),
        g("wrist_2_link", "wrist_2_collision"),
        g("forearm_link", "forearm_collision"),
        g("shoulder_link", "shoulder_collision"),
    ] == [
        "pads",
        "fingers",
        "gripper body",
        "wrist camera",
        "flange/wrist links",
        "flange/wrist links",
        "forearm",
        "upper arm/shoulder",
    ]


def test_run_evals_forwards_fixture_fields() -> None:
    signals: dict = {}
    run_evals.step_signals(
        signals,
        {
            "info": {
                "stage_probe": {
                    "stages": {},
                    "events": [],
                    "peaks": {"fixture_force_n": 9.0},
                    "fixture_contact": True,
                    "fixture_contact_links": ["forearm"],
                    "fixture_contact_first_step": 7,
                    "fixture_contact_phase": "x",
                    "fixture": {"collision_steps": 1},
                }
            }
        },
    )
    assert signals["fixture_contact"] is True and signals["fixture"] == {"collision_steps": 1}
    assert {"fixture_contact", "fixture_contact_links", "fixture"} <= set(run_evals.SIGNAL_KEYS)
