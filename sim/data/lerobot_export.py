"""Export collected `ur12e_episodes_v1` RC Isaac demo shards to a LeRobot v3.0 dataset whose
features match `w3joe/reality-check-dataset` exactly (T-1288 PART 2 -> king1atilade/rc-isaac-demos-v1):

  observation.state      float32 [7]  shoulder_pan..wrist_3 + gripper_opening
  observation.velocity   float32 [6]  joint velocities
  action                 float32 [7]  next MEASURED joints + gripper_opening (action[t]=state[t+1])
  next.done              bool    [1]
  observation.images.{left,right,wrist}  video 360x640 h264 @ 20 fps
  timestamp / frame_index / episode_index / index / task_index (auto)

`gripper_opening` follows the official dataset's finger-joint-rad convention observed in
`w3joe` (0.802 rad open -> 0.203 rad closed): opening = 0.802 - 0.599 * closed_frac.
`action[t]` is the next MEASURED state (Zeus rule, verified action[t] == state[t+1] in w3joe);
the collector stores measured `action` plus `action_cmd` (the commanded target) for debugging.
"""
from __future__ import annotations

import inspect
import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np

RC_FPS = 20
RC_HW = (360, 640)
JOINT_NAMES = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]
GRIP_OPEN_RAD, GRIP_CLOSED_RAD = 0.802, 0.203

CAM_KEY_TO_FEATURE = {
    "left_rgb": "observation.images.left",
    "right_rgb": "observation.images.right",
    "wrist_rgb": "observation.images.wrist",
}


def closed_frac_to_opening(closed_frac: np.ndarray | float) -> np.ndarray:
    cf = np.clip(np.asarray(closed_frac, dtype=np.float32), 0.0, 1.0)
    return GRIP_OPEN_RAD - (GRIP_OPEN_RAD - GRIP_CLOSED_RAD) * cf


def _read_video_rgb(mp4_path: Path) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video {mp4_path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def w3joe_features() -> dict[str, Any]:
    feats: dict[str, Any] = {}
    for feat in ("observation.images.left", "observation.images.right", "observation.images.wrist"):
        feats[feat] = {"dtype": "video", "shape": (RC_HW[0], RC_HW[1], 3), "names": ["height", "width", "channels"]}
    feats["observation.state"] = {
        "dtype": "float32", "shape": (7,), "names": JOINT_NAMES + ["gripper_opening"],
    }
    feats["observation.velocity"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
    feats["action"] = {
        "dtype": "float32", "shape": (7,), "names": JOINT_NAMES + ["gripper_opening"],
    }
    return feats


def export_rc_demos_to_lerobot(
    src_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    repo_id: str = "king1atilade/rc-isaac-demos-v1",
    success_only: bool = True,
) -> dict[str, Any]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out_path = Path(out_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    create_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "fps": RC_FPS,
        "root": out_path,
        "robot_type": "ur12e_robotiq_2f140",
        "features": w3joe_features(),
        "use_videos": True,
        "image_writer_processes": 0,
        "image_writer_threads": 4,
    }
    if "vcodec" in inspect.signature(LeRobotDataset.create).parameters:
        create_kwargs["vcodec"] = "h264"
    ds = LeRobotDataset.create(**create_kwargs)

    exported_eps = exported_frames = skipped = 0
    for src_item in src_dirs:
        src = Path(src_item)
        ep_jsonl = src / "episodes.jsonl"
        if not ep_jsonl.is_file():
            continue
        for line in ep_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if success_only and not bool(rec.get("success", False)):
                skipped += 1
                continue
            ep_dir = src / "episodes" / str(rec["episode_id"])
            arr_path = ep_dir / "arrays.npz"
            mp4s = {ck: ep_dir / f"{ck}.mp4" for ck in CAM_KEY_TO_FEATURE}
            if not (arr_path.is_file() and all(p.is_file() for p in mp4s.values())):
                skipped += 1
                continue
            arrays = np.load(arr_path)
            state13 = np.asarray(arrays["state"], dtype=np.float32)  # [qpos6, grip_closed, qvel6]
            act7 = np.asarray(arrays["action"], dtype=np.float32)    # [q_next6, grip_closed_cmd]
            cam_frames = {ck: _read_video_rgb(p) for ck, p in mp4s.items()}
            t_raw = min(len(state13), len(act7), *(len(v) for v in cam_frames.values()))
            if t_raw < 4:
                skipped += 1
                continue
            qpos = state13[:t_raw, :6]
            grip_closed_obs = state13[:t_raw, 6]
            qvel = state13[:t_raw, 7:13]
            q_next = act7[:t_raw, :6]
            grip_closed_cmd = act7[:t_raw, 6]
            states7 = np.concatenate([qpos, closed_frac_to_opening(grip_closed_obs)[:, None]], axis=1)
            actions7 = np.concatenate([q_next, closed_frac_to_opening(grip_closed_cmd)[:, None]], axis=1)
            prompt = str(rec.get("prompt") or "").strip()
            for t in range(t_raw):
                ds.add_frame(
                    {
                        "observation.images.left": cam_frames["left_rgb"][t],
                        "observation.images.right": cam_frames["right_rgb"][t],
                        "observation.images.wrist": cam_frames["wrist_rgb"][t],
                        "observation.state": states7[t].astype(np.float32),
                        "observation.velocity": qvel[t].astype(np.float32),
                        "action": actions7[t].astype(np.float32),
                        "task": prompt,
                    }
                )
            ds.save_episode()
            exported_eps += 1
            exported_frames += t_raw
    if hasattr(ds, "finalize"):
        ds.finalize()
    summary = {
        "repo_id": repo_id,
        "out_dir": str(out_path),
        "fps": RC_FPS,
        "episodes_exported": exported_eps,
        "frames_exported": exported_frames,
        "episodes_skipped": skipped,
    }
    (out_path / "rc_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
