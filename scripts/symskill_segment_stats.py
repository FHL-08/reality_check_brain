"""Fit the gripper model on the real episodes, segment all of them, write stats."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.symskill.episode import iter_episodes
from brain.symskill.segmentation import GripperModel, segment

OUT = Path(__file__).resolve().parents[1] / "out" / "symskill_stats"


def summarize(group_eps, model):
    n_grasp_eps = 0
    grasps = []
    mot_dur, pre_dur, residuals = [], [], []
    unseg = []
    for ep in group_eps:
        segs = segment(ep, model)
        motions = [s for s in segs if s.kind == "motion"]
        pres = [s for s in segs if s.kind == "premotion"]
        grasps.append(len(motions))
        if motions:
            n_grasp_eps += 1
            mot_dur.extend(s.duration for s in motions)
            residuals.extend(s.mean_residual for s in motions)
        else:
            audit = ep.meta.get("audit", {})
            reasons = []
            for _fname, entry in (audit.get("curation") or {}).items():
                reasons.extend(entry.get("review_reasons") or [])
                reasons.extend(entry.get("reject_reasons") or [])
            span = float(ep.gripper_cmd.max() - ep.gripper_cmd.min())
            resid = ep.gripper_open - ep.gripper_cmd
            unseg.append(
                {
                    "episode_id": ep.episode_id,
                    "cmd_span": round(span, 4),
                    "max_resid": round(float(resid.max()), 4),
                    "audit_reasons": reasons,
                }
            )
        pre_dur.extend(s.duration for s in pres)
    grasps = np.array(grasps)
    return {
        "episodes": len(group_eps),
        "episodes_with_grasp": n_grasp_eps,
        "grasps_per_episode": {
            "mean": float(grasps.mean()),
            "min": int(grasps.min()),
            "max": int(grasps.max()),
        },
        "motion_duration_s": _iqr(mot_dur),
        "premotion_duration_s": _iqr(pre_dur),
        "holding_residual": _iqr(residuals),
        "unsegmentable": unseg,
    }


def _iqr(vals):
    if not vals:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    v = np.array(vals)
    return {
        "median": float(np.median(v)),
        "q25": float(np.percentile(v, 25)),
        "q75": float(np.percentile(v, 75)),
        "n": len(v),
    }


def main():
    root = Path(__file__).resolve().parents[1] / "out" / "symskill_episodes" / "real"
    episodes = list(iter_episodes(root))
    model = GripperModel.fit(episodes)
    print("=== fitted gripper model (real) ===")
    print(model.describe())

    by_task: dict = {}
    by_kind: dict = {}
    for ep in episodes:
        by_task.setdefault(ep.task_id, []).append(ep)
        by_kind.setdefault(ep.meta.get("source_kind_meaning", "?"), []).append(ep)

    report = {
        "gripper_model": {
            "noise_floor": model.noise_floor,
            "settle_frames": model.settle_frames,
            "means": model.means.tolist(),
            "sds": np.sqrt(model.covs).tolist(),
            "weights": model.weights.tolist(),
            "blocked": model.blocked.tolist(),
        },
        "per_task": {},
        "per_source_kind": {},
    }

    print("\n=== per task_id ===")
    for task, eps in sorted(by_task.items()):
        s = summarize(eps, model)
        report["per_task"][task] = s
        print(
            f"{task:<18} eps={s['episodes']:>3} with_grasp={s['episodes_with_grasp']:>3} "
            f"grasps/ep mean={s['grasps_per_episode']['mean']:.2f} min={s['grasps_per_episode']['min']} max={s['grasps_per_episode']['max']} "
            f"motion_med={s['motion_duration_s']['median'] and round(s['motion_duration_s']['median'], 2)}s "
            f"premotion_med={s['premotion_duration_s']['median'] and round(s['premotion_duration_s']['median'], 2)}s"
        )
    print("\n=== per source kind ===")
    for kind, eps in sorted(by_kind.items()):
        s = summarize(eps, model)
        report["per_source_kind"][kind] = s
        print(
            f"{kind:<15} eps={s['episodes']:>3} with_grasp={s['episodes_with_grasp']:>3} "
            f"grasps/ep mean={s['grasps_per_episode']['mean']:.2f} min={s['grasps_per_episode']['min']} max={s['grasps_per_episode']['max']} "
            f"motion_med={s['motion_duration_s']['median'] and round(s['motion_duration_s']['median'], 2)}s "
            f"premotion_med={s['premotion_duration_s']['median'] and round(s['premotion_duration_s']['median'], 2)}s "
            f"resid_med={s['holding_residual']['median'] and round(s['holding_residual']['median'], 3)}"
        )

    print("\n=== unsegmentable episodes (no motion segment) ===")
    for task in sorted(report["per_task"]):
        for u in report["per_task"][task]["unsegmentable"]:
            print(
                f"  {u['episode_id']}: cmd_span={u['cmd_span']} max_resid={u['max_resid']} audit={u['audit_reasons']}"
            )

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "real_segments.json"
    # also dump per-episode segment structure
    per_ep = {}
    for ep in episodes:
        per_ep[ep.episode_id] = [
            {
                "kind": s.kind,
                "t0": s.t0,
                "t1": s.t1,
                "duration": s.duration,
                "mean_residual": s.mean_residual,
                "tcp_path_len": s.tcp_path_len,
                "tcp_displacement": s.tcp_displacement,
                "grasp_index": s.grasp_index,
                "o_int": s.o_int,
                "o_ref": s.o_ref,
                "o_support_before": s.o_support_before,
            }
            for s in segment(ep, model)
        ]
    report["segments"] = per_ep
    out_path.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
