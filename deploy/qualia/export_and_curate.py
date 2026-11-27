"""SymSkill Demonstration -> LeRobot v2.1 Exporter & Qualia CLI Curation Pipeline.

Supports two input demonstration formats:
  1. Native SymSkill `Demonstration` objects (`brain.symskill.co_invention.Demonstration` /
     `DemoFrame`, in-memory list or pickled `.pkl` file recorded from PyBullet or Isaac Sim).
  2. `ur12e_episodes_v1` episode directories (`meta.json`, `episodes.jsonl`, `episodes/ep_*/arrays.npz`
     + `{overhead_rgb,wrist_rgb}.mp4`).

Exports a valid LeRobot v2.1 dataset root accepted directly by `/home/j30695fl/.local/bin/qualia`:
  <output_dir>/
    meta/
      info.json
      episodes.jsonl
      tasks.jsonl
      episodes_stats.jsonl
      symskill_metadata.jsonl
    data/chunk-000/episode_000000.{parquet|jsonl}
    videos/chunk-000/observation.images.{overhead_rgb,wrist_rgb}/episode_000000.mp4

Runs offline structural & video readability preflight checks (`preflight_lerobot_dataset`) and
wraps the installed `qualia` CLI (`auth status`, `robot create`, `dataset upload`,
`check run --check vlm`, `curate` = `keep`/`reject`/`pin`/`mixture`) with full `--dry-run` support!
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from brain.symskill.co_invention import DemoFrame, Demonstration
from brain.types import TCP_OFFSET_IN_TOOL0, PoseSE3, log_so3

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF = REPO_ROOT / "assets" / "robot" / "ur12e_2f140_wristcam.urdf"
DEFAULT_QUALIA_BIN = Path.home() / ".local" / "bin" / "qualia"

IMAGE_KEYS = ("overhead_rgb", "wrist_rgb")
EE_POSE_NAMES = ["x", "y", "z", "rx", "ry", "rz", "gripper_norm"]
ACTION_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper_norm"]
STATE_NAMES_13D = [
    "shoulder_pan_pos",
    "shoulder_lift_pos",
    "elbow_pos",
    "wrist_1_pos",
    "wrist_2_pos",
    "wrist_3_pos",
    "gripper_closed",
    "shoulder_pan_vel",
    "shoulder_lift_vel",
    "elbow_vel",
    "wrist_1_vel",
    "wrist_2_vel",
    "wrist_3_vel",
]


def find_qualia_binary(explicit: str | None = None) -> str:
    """Resolve the `qualia` CLI executable (checking explicit path, PATH, then ~/.local/bin/qualia)."""
    if explicit:
        return explicit
    found = shutil.which("qualia")
    if found:
        return found
    if DEFAULT_QUALIA_BIN.exists():
        return str(DEFAULT_QUALIA_BIN)
    return "qualia"


# ---------------------------------------------------------------------------
# Video & Tabular Writers
# ---------------------------------------------------------------------------


def _encode_mp4(frames: np.ndarray, dst_path: Path, fps: float) -> tuple[int, int]:
    """Encode uint8 (T, H, W, 3) RGB frames to MP4 via OpenCV."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frames, dtype=np.uint8)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected uint8 [T, H, W, 3] frames, got {arr.shape}")
    _, h, w, _ = arr.shape

    for fourcc_name in ("mp4v", "avc1"):
        writer = cv2.VideoWriter(
            str(dst_path),
            cv2.VideoWriter_fourcc(*fourcc_name),
            max(1.0, float(fps)),
            (w, h),
        )
        if writer.isOpened():
            for frame in arr:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            if dst_path.exists() and dst_path.stat().st_size > 0:
                return h, w
        else:
            writer.release()

    raise RuntimeError(f"Failed to encode MP4 video at {dst_path}")


def _probe_mp4(video_path: Path, default_hw: tuple[int, int] = (240, 320)) -> tuple[int, int, int]:
    """Return `(height, width, frame_count)` from an MP4 file via OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return default_hw[0], default_hw[1], 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return (h if h > 0 else default_hw[0]), (w if w > 0 else default_hw[1]), max(0, n)


def _render_demo_frame_fallback(frame: DemoFrame, hw: tuple[int, int] = (240, 320)) -> np.ndarray:
    """Render a compact top-down visual frame when a `DemoFrame` has no captured RGB image."""
    h, w = hw
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 24
    img[:, :, 1] = 108
    img[:, :, 2] = 58

    def _to_px(pos: np.ndarray) -> tuple[int, int]:
        u = int(np.clip((float(pos[1]) + 0.45) / 0.90 * (w - 1), 3, w - 4))
        v = int(np.clip((float(pos[0]) + 0.28) / 0.56 * (h - 1), 3, h - 4))
        return u, v

    for name, pose in frame.object_poses.items():
        u, v = _to_px(pose.pos)
        otype = frame.object_types.get(name, "object")
        color = (170, 175, 185) if otype == "fixture" else (235, 130, 40)
        rad = 10 if otype == "fixture" else 4
        cv2.circle(img, (u, v), rad, color, -1)

    eu, ev = _to_px(frame.ee_pose.pos)
    grip_col = (240, 55, 55) if frame.gripper_norm > 0.45 else (245, 225, 45)
    cv2.drawMarker(img, (eu, ev), grip_col, markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2)
    return img


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "count": [int(a.shape[0])],
    }


def _write_episode_table(rows: dict[str, list[Any]], parquet_path: Path) -> str:
    """Write episode rows to Parquet (when pyarrow is available) or JSONL fallback."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table(rows)
        cols = []
        fields = []
        for f in table.schema:
            col = table[f.name]
            if pa.types.is_float64(f.type):
                col = col.cast(pa.float32())
                fields.append(pa.field(f.name, pa.float32()))
            elif pa.types.is_list(f.type) and pa.types.is_float64(f.type.value_type):
                col = col.cast(pa.list_(pa.float32()))
                fields.append(pa.field(f.name, pa.list_(pa.float32())))
            else:
                fields.append(f)
            cols.append(col)
        pq.write_table(pa.Table.from_arrays(cols, schema=pa.schema(fields)), parquet_path, compression="snappy")
        return "parquet"
    except ImportError:
        jsonl_path = parquet_path.with_suffix(".jsonl")
        n_rows = len(next(iter(rows.values())))
        keys = list(rows.keys())
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for i in range(n_rows):
                fh.write(json.dumps({k: rows[k][i] for k in keys}) + "\n")
        return "jsonl"


# ---------------------------------------------------------------------------
# SymSkill Demonstration -> LeRobot v2.1 Exporter
# ---------------------------------------------------------------------------


def _pose_to_vec6(pose: PoseSE3) -> np.ndarray:
    rotvec = log_so3(pose.rot_matrix())
    return np.concatenate([pose.pos, rotvec]).astype(np.float32)


def export_symskill_demos_to_lerobot(
    demos: Sequence[Demonstration],
    output_dir: str | Path,
    *,
    robot_type: str = "ur12e_robotiq_2f140",
    fps: float = 30.0,
    chunk_size: int = 1000,
    render_fallback_rgb: bool = True,
    fallback_hw: tuple[int, int] = (240, 320),
    overwrite: bool = True,
) -> dict[str, Any]:
    """Export SymSkill `Demonstration` trajectories into a valid LeRobot v2.1 directory for Qualia."""
    dst_root = Path(output_dir)
    if dst_root.exists() and overwrite:
        shutil.rmtree(dst_root)
    (dst_root / "meta").mkdir(parents=True, exist_ok=True)

    task_to_idx: dict[str, int] = {}
    lerobot_episodes: list[dict[str, Any]] = []
    episodes_stats: list[dict[str, Any]] = []
    symskill_meta: list[dict[str, Any]] = []

    global_frame_idx = 0
    total_videos = 0
    table_backend = "parquet"
    present_cameras: set[str] = set()
    video_shapes: dict[str, tuple[int, int]] = {"overhead_rgb": fallback_hw, "wrist_rgb": fallback_hw}

    for ep_idx, demo in enumerate(demos):
        frames = demo.frames
        num_steps = len(frames)
        if num_steps < 2:
            continue

        ee_poses = np.zeros((num_steps, 7), dtype=np.float32)
        actions = np.zeros((num_steps, 7), dtype=np.float32)
        timestamps = np.zeros(num_steps, dtype=np.float32)

        t0 = float(frames[0].timestamp)
        for t, fr in enumerate(frames):
            ee_poses[t, :6] = _pose_to_vec6(fr.ee_pose)
            ee_poses[t, 6] = float(np.clip(fr.gripper_norm, 0.0, 1.0))
            timestamps[t] = float(fr.timestamp - t0)

        for t in range(num_steps):
            nxt = min(t + 1, num_steps - 1)
            dpos = frames[nxt].ee_pose.pos - frames[t].ee_pose.pos
            drot = frames[t].ee_pose.so3_error_to(frames[nxt].ee_pose)
            actions[t, :3] = dpos.astype(np.float32)
            actions[t, 3:6] = drot.astype(np.float32)
            actions[t, 6] = float(np.clip(frames[nxt].gripper_norm, 0.0, 1.0))

        # Estimate fps from timestamps if consistent
        if num_steps >= 2 and timestamps[-1] > 1e-3:
            ep_fps = float(round((num_steps - 1) / float(timestamps[-1])))
            if 5.0 <= ep_fps <= 120.0:
                fps = ep_fps

        prompt = str(
            demo.metadata.get("prompt")
            or demo.metadata.get("task")
            or f"SymSkill demonstration {demo.demo_id}"
        )
        if prompt not in task_to_idx:
            task_to_idx[prompt] = len(task_to_idx)
        task_idx = task_to_idx[prompt]

        ep_success = bool(demo.metadata.get("success", True))
        done_flags = [False] * (num_steps - 1) + [True]
        success_flags = [False] * (num_steps - 1) + [ep_success]

        chunk_idx = ep_idx // chunk_size
        chunk_name = f"chunk-{chunk_idx:03d}"

        rows: dict[str, list[Any]] = {
            "observation.state": ee_poses.tolist(),
            "observation.ee_pose": ee_poses.tolist(),
            "action": actions.tolist(),
            "timestamp": timestamps.tolist(),
            "frame_index": list(range(num_steps)),
            "episode_index": [ep_idx] * num_steps,
            "index": list(range(global_frame_idx, global_frame_idx + num_steps)),
            "task_index": [task_idx] * num_steps,
            "next.done": done_flags,
            "next.success": success_flags,
        }
        table_path = dst_root / "data" / chunk_name / f"episode_{ep_idx:06d}.parquet"
        table_backend = _write_episode_table(rows, table_path)

        # Overhead RGB video (native rgb_frame or rendered fallback)
        rgb_list: list[np.ndarray] = []
        for fr in frames:
            if fr.rgb_frame is not None:
                rgb_list.append(np.asarray(fr.rgb_frame, dtype=np.uint8))
            elif render_fallback_rgb:
                rgb_list.append(_render_demo_frame_fallback(fr, hw=fallback_hw))

        if len(rgb_list) == num_steps:
            oh_mp4 = (
                dst_root
                / "videos"
                / chunk_name
                / "observation.images.overhead_rgb"
                / f"episode_{ep_idx:06d}.mp4"
            )
            h, w = _encode_mp4(np.stack(rgb_list, axis=0), oh_mp4, fps=fps)
            video_shapes["overhead_rgb"] = (h, w)
            present_cameras.add("overhead_rgb")
            total_videos += 1

        # Optional wrist RGB video stored in demo.metadata["wrist_frames"]
        wrist_frames = demo.metadata.get("wrist_frames")
        if wrist_frames is not None and len(wrist_frames) == num_steps:
            wr_mp4 = (
                dst_root
                / "videos"
                / chunk_name
                / "observation.images.wrist_rgb"
                / f"episode_{ep_idx:06d}.mp4"
            )
            h, w = _encode_mp4(np.asarray(wrist_frames, dtype=np.uint8), wr_mp4, fps=fps)
            video_shapes["wrist_rgb"] = (h, w)
            present_cameras.add("wrist_rgb")
            total_videos += 1

        lerobot_episodes.append({"episode_index": ep_idx, "tasks": [prompt], "length": num_steps})
        episodes_stats.append(
            {
                "episode_index": ep_idx,
                "stats": {
                    "observation.state": _array_stats(ee_poses),
                    "observation.ee_pose": _array_stats(ee_poses),
                    "action": _array_stats(actions),
                    "timestamp": _array_stats(timestamps),
                },
            }
        )
        symskill_meta.append(
            {
                "episode_index": ep_idx,
                "demo_id": demo.demo_id,
                "prompt": prompt,
                "num_steps": num_steps,
                "success": ep_success,
                "source": demo.metadata.get("source", "symskill_pybullet"),
                "object_types": dict(frames[0].object_types),
                "has_3d_printed_parts": bool(demo.metadata.get("has_3d_printed_parts", True)),
            }
        )
        global_frame_idx += num_steps

    num_episodes = len(lerobot_episodes)
    total_chunks = max(1, (num_episodes + chunk_size - 1) // chunk_size) if num_episodes else 0

    with (dst_root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for task_text, tid in sorted(task_to_idx.items(), key=lambda kv: kv[1]):
            fh.write(json.dumps({"task_index": tid, "task": task_text}) + "\n")
    with (dst_root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as fh:
        for ep in lerobot_episodes:
            fh.write(json.dumps(ep) + "\n")
    with (dst_root / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as fh:
        for st in episodes_stats:
            fh.write(json.dumps(st) + "\n")
    with (dst_root / "meta" / "symskill_metadata.jsonl").open("w", encoding="utf-8") as fh:
        for md in symskill_meta:
            fh.write(json.dumps(md) + "\n")

    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [7], "names": EE_POSE_NAMES},
        "observation.ee_pose": {"dtype": "float32", "shape": [7], "names": EE_POSE_NAMES},
        "action": {"dtype": "float32", "shape": [7], "names": ACTION_NAMES},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
        "next.success": {"dtype": "bool", "shape": [1], "names": None},
    }
    for cam in IMAGE_KEYS:
        if cam in present_cameras:
            h, w = video_shapes[cam]
            features[f"observation.images.{cam}"] = {
                "dtype": "video",
                "shape": [h, w, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.fps": float(fps),
                    "video.height": int(h),
                    "video.width": int(w),
                    "video.channels": 3,
                    "video.codec": "mp4v",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }

    data_ext = "parquet" if table_backend == "parquet" else "jsonl"
    info_json = {
        "codebase_version": "v2.1",
        "robot_type": robot_type,
        "total_episodes": num_episodes,
        "total_frames": global_frame_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": total_videos,
        "total_chunks": total_chunks,
        "chunks_size": chunk_size,
        "fps": round(fps),
        "splits": {"train": f"0:{num_episodes}"},
        "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{data_ext}",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
        "metadata": {
            "source_format": "symskill_demonstrations_v1",
            "control_hz": round(fps),
            "action_space": "world_se3_ee_delta_plus_gripper_norm",
            "cameras": sorted(present_cameras),
            "symskill_metadata_file": "meta/symskill_metadata.jsonl",
        },
    }
    (dst_root / "meta" / "info.json").write_text(json.dumps(info_json, indent=2), encoding="utf-8")

    return {
        "output_dir": str(dst_root),
        "format": "lerobot_v2_1",
        "table_backend": table_backend,
        "total_episodes": num_episodes,
        "total_frames": global_frame_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": total_videos,
        "cameras": sorted(present_cameras),
    }


def export_episodes_dir_to_lerobot(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    robot_type: str = "ur12e_robotiq_2f140",
    chunk_size: int = 1000,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Export an Isaac Sim / `ur12e_episodes_v1` directory OR pickled SymSkill `.pkl` into LeRobot v2.1."""
    src = Path(input_dir)
    if src.is_file() and src.suffix == ".pkl":
        with src.open("rb") as fh:
            demos = pickle.load(fh)
        if not isinstance(demos, list) or not all(isinstance(d, Demonstration) for d in demos):
            raise TypeError(f"Expected list[Demonstration] inside {src}")
        return export_symskill_demos_to_lerobot(
            demos, output_dir, robot_type=robot_type, chunk_size=chunk_size, overwrite=overwrite
        )

    ep_index = src / "episodes.jsonl"
    if not ep_index.exists():
        raise FileNotFoundError(f"Expected SymSkill .pkl or episodes.jsonl in {src}")

    meta_path = src / "meta.json"
    src_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    fps = round(float(src_meta.get("fps", 20)))

    dst_root = Path(output_dir)
    if dst_root.exists() and overwrite:
        shutil.rmtree(dst_root)
    (dst_root / "meta").mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in ep_index.read_text().splitlines() if line.strip()]
    task_to_idx: dict[str, int] = {}
    lerobot_episodes: list[dict[str, Any]] = []
    episodes_stats: list[dict[str, Any]] = []
    global_frame_idx = 0
    total_videos = 0
    table_backend = "parquet"
    present_cameras: set[str] = set()
    video_shapes: dict[str, tuple[int, int]] = {k: (480, 640) for k in IMAGE_KEYS}

    for ep_idx, rec in enumerate(records):
        ep_id = str(rec.get("episode_id", f"ep_{ep_idx:06d}"))
        ep_dir = src / "episodes" / ep_id
        data = np.load(ep_dir / "arrays.npz", allow_pickle=False)
        state = np.asarray(data["state"], dtype=np.float32)
        action = np.asarray(data["action"], dtype=np.float32)
        num_steps = int(state.shape[0])
        if num_steps == 0:
            continue

        ee_pose = (
            np.asarray(data["ee_pose"], dtype=np.float32)
            if "ee_pose" in data
            else np.zeros((num_steps, 7), dtype=np.float32)
        )
        timestamps = (
            np.asarray(data["timestamp"], dtype=np.float32)
            if "timestamp" in data
            else (np.arange(num_steps, dtype=np.float32) / float(fps))
        )
        prompt = str(rec.get("prompt", "manipulate fastener on workbench"))
        if prompt not in task_to_idx:
            task_to_idx[prompt] = len(task_to_idx)
        task_idx = task_to_idx[prompt]
        ep_success = bool(rec.get("success", True))

        chunk_name = f"chunk-{ep_idx // chunk_size:03d}"
        rows = {
            "observation.state": state.tolist(),
            "observation.ee_pose": ee_pose.tolist(),
            "action": action.tolist(),
            "timestamp": timestamps.tolist(),
            "frame_index": list(range(num_steps)),
            "episode_index": [ep_idx] * num_steps,
            "index": list(range(global_frame_idx, global_frame_idx + num_steps)),
            "task_index": [task_idx] * num_steps,
            "next.done": [False] * (num_steps - 1) + [True],
            "next.success": [False] * (num_steps - 1) + [ep_success],
        }
        table_backend = _write_episode_table(
            rows, dst_root / "data" / chunk_name / f"episode_{ep_idx:06d}.parquet"
        )

        for cam in IMAGE_KEYS:
            src_mp4 = ep_dir / f"{cam}.mp4"
            dst_mp4 = (
                dst_root
                / "videos"
                / chunk_name
                / f"observation.images.{cam}"
                / f"episode_{ep_idx:06d}.mp4"
            )
            dst_mp4.parent.mkdir(parents=True, exist_ok=True)
            if src_mp4.exists():
                shutil.copy2(src_mp4, dst_mp4)
                h, w, _ = _probe_mp4(dst_mp4, video_shapes[cam])
                video_shapes[cam] = (h, w)
                present_cameras.add(cam)
                total_videos += 1
            elif cam in data:
                h, w = _encode_mp4(data[cam], dst_mp4, fps=fps)
                video_shapes[cam] = (h, w)
                present_cameras.add(cam)
                total_videos += 1

        lerobot_episodes.append({"episode_index": ep_idx, "tasks": [prompt], "length": num_steps})
        episodes_stats.append(
            {
                "episode_index": ep_idx,
                "stats": {
                    "observation.state": _array_stats(state),
                    "observation.ee_pose": _array_stats(ee_pose),
                    "action": _array_stats(action),
                    "timestamp": _array_stats(timestamps),
                },
            }
        )
        global_frame_idx += num_steps

    num_episodes = len(lerobot_episodes)
    with (dst_root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for task_text, tid in sorted(task_to_idx.items(), key=lambda kv: kv[1]):
            fh.write(json.dumps({"task_index": tid, "task": task_text}) + "\n")
    with (dst_root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as fh:
        for ep in lerobot_episodes:
            fh.write(json.dumps(ep) + "\n")
    with (dst_root / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as fh:
        for st in episodes_stats:
            fh.write(json.dumps(st) + "\n")

    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [13], "names": STATE_NAMES_13D},
        "observation.ee_pose": {"dtype": "float32", "shape": [7], "names": EE_POSE_NAMES},
        "action": {"dtype": "float32", "shape": [7], "names": ACTION_NAMES},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
        "next.success": {"dtype": "bool", "shape": [1], "names": None},
    }
    for cam in IMAGE_KEYS:
        if cam in present_cameras:
            h, w = video_shapes[cam]
            features[f"observation.images.{cam}"] = {
                "dtype": "video",
                "shape": [h, w, 3],
                "names": ["height", "width", "channels"],
                "info": {"video.fps": float(fps), "video.height": int(h), "video.width": int(w)},
            }

    data_ext = "parquet" if table_backend == "parquet" else "jsonl"
    info_json = {
        "codebase_version": "v2.1",
        "robot_type": robot_type,
        "total_episodes": num_episodes,
        "total_frames": global_frame_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": total_videos,
        "total_chunks": max(1, (num_episodes + chunk_size - 1) // chunk_size) if num_episodes else 0,
        "chunks_size": chunk_size,
        "fps": fps,
        "splits": {"train": f"0:{num_episodes}"},
        "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{data_ext}",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (dst_root / "meta" / "info.json").write_text(json.dumps(info_json, indent=2), encoding="utf-8")

    return {
        "output_dir": str(dst_root),
        "format": "lerobot_v2_1",
        "table_backend": table_backend,
        "total_episodes": num_episodes,
        "total_frames": global_frame_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": total_videos,
        "cameras": sorted(present_cameras),
    }


# ---------------------------------------------------------------------------
# Offline LeRobot v2.1 Preflight Validator
# ---------------------------------------------------------------------------


@dataclass
class PreflightReport:
    """Offline validation result for a LeRobot v2.1 dataset before `qualia dataset upload`."""

    dataset_dir: str
    valid: bool
    format_detected: str
    total_episodes: int = 0
    total_frames: int = 0
    fps: float = 0.0
    video_files_found: int = 0
    readable_videos: int = 0
    data_files_found: int = 0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def preflight_lerobot_dataset(local_dir: str | Path) -> PreflightReport:
    """Run offline structural, metadata, and MP4 decode checks on a LeRobot v2.1 dataset."""
    root = Path(local_dir)
    info_path = root / "meta" / "info.json"
    issues: list[str] = []

    if not root.exists():
        return PreflightReport(str(root), False, "missing", issues=[f"Directory does not exist: {root}"])
    if not info_path.exists():
        return PreflightReport(str(root), False, "unknown", issues=[f"Missing metadata file: {info_path}"])

    info = json.loads(info_path.read_text(encoding="utf-8"))
    ver = str(info.get("codebase_version", "v2.1"))
    fmt = "lerobot_v3" if ver.startswith("v3") else "lerobot_v2_1"
    total_episodes = int(info.get("total_episodes", 0))
    total_frames = int(info.get("total_frames", 0))
    fps = float(info.get("fps", 0.0))

    if total_episodes <= 0:
        issues.append("meta/info.json reports total_episodes <= 0")
    if total_frames <= 0:
        issues.append("meta/info.json reports total_frames <= 0")
    if fps <= 0.0:
        issues.append("meta/info.json reports fps <= 0")

    for req_meta in ("episodes.jsonl", "tasks.jsonl"):
        if fmt == "lerobot_v2_1" and not (root / "meta" / req_meta).exists():
            issues.append(f"Missing required LeRobot v2.1 file: meta/{req_meta}")

    data_files = sorted(list(root.glob("data/**/*.parquet")) + list(root.glob("data/**/*.jsonl")))
    video_files = sorted(root.glob("videos/**/*.mp4"))

    if len(data_files) < total_episodes:
        issues.append(f"Found {len(data_files)} data files for {total_episodes} episodes")

    features = info.get("features", {})
    video_keys = [k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") == "video"]
    if video_keys and not video_files:
        issues.append(f"Declared video features {video_keys} but found zero .mp4 files under videos/")

    readable = 0
    for vf in video_files:
        _, _, n_frames = _probe_mp4(vf)
        if n_frames > 0:
            readable += 1
        else:
            issues.append(f"Video file unreadable or 0 frames: {vf}")

    return PreflightReport(
        dataset_dir=str(root),
        valid=len(issues) == 0,
        format_detected=fmt,
        total_episodes=total_episodes,
        total_frames=total_frames,
        fps=fps,
        video_files_found=len(video_files),
        readable_videos=readable,
        data_files_found=len(data_files),
        issues=issues,
    )


# ---------------------------------------------------------------------------
# Qualia CLI Wrapper
# ---------------------------------------------------------------------------


@dataclass
class QualiaCommandResult:
    argv: list[str]
    dry_run: bool
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    parsed_json: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QualiaCLIWrapper:
    """Thin wrapper around `/home/j30695fl/.local/bin/qualia` with full `--dry-run` support."""

    def __init__(
        self,
        *,
        dry_run: bool = False,
        qualia_bin: str | None = None,
        workspace: str | None = None,
        token: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.dry_run = bool(dry_run)
        self.qualia_bin = find_qualia_binary(qualia_bin)
        self.workspace = workspace or os.environ.get("QUALIA_WORKSPACE")
        self.token = token or os.environ.get("QUALIA_API_KEY")
        self.base_url = base_url or os.environ.get("QUALIA_BASE_URL")

    def _base_argv(self) -> list[str]:
        argv = [self.qualia_bin]
        if self.token:
            argv.extend(["--token", self.token])
        if self.base_url:
            argv.extend(["--base-url", self.base_url])
        if self.workspace:
            argv.extend(["--workspace", self.workspace])
        return argv

    def run_cli(self, args: list[str], *, expect_json: bool = True, timeout_s: float = 300.0) -> QualiaCommandResult:
        argv = self._base_argv() + list(args)
        if self.dry_run:
            return QualiaCommandResult(
                argv=argv,
                dry_run=True,
                returncode=0,
                stdout=json.dumps({"dry_run": True, "argv": argv}),
                parsed_json={"dry_run": True, "argv": argv},
            )

        proc = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        parsed = None
        if expect_json and proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError:
                parsed = None
        return QualiaCommandResult(
            argv=argv,
            dry_run=False,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            parsed_json=parsed,
        )

    def auth_status(self) -> QualiaCommandResult:
        return self.run_cli(["auth", "status"], expect_json=False, timeout_s=30.0)

    def robot_create(
        self,
        name: str = "ur12e-robotiq-2f140",
        *,
        robot_type: str = "ur12e",
        urdf_path: str | Path | None = DEFAULT_URDF,
        wait: bool = True,
    ) -> QualiaCommandResult:
        args = ["robot", "create", name, "--type", robot_type]
        if urdf_path is not None and Path(urdf_path).exists():
            args.extend(["--urdf", str(urdf_path)])
            args.append("--wait" if wait else "--no-wait")
        args.append("--json")
        return self.run_cli(args)

    def configure_robot_tcp(
        self,
        robot: str = "ur12e-robotiq-2f140",
        tcp_z: float = float(TCP_OFFSET_IN_TOOL0[2]),
    ) -> QualiaCommandResult:
        return self.run_cli(
            ["robot", "gripper", "tcp", robot, "--hand", f"right:tool0:0,0,{tcp_z:.4f}", "--json"]
        )

    def dataset_upload(
        self,
        local_dir: str | Path,
        dataset_name: str,
        *,
        source_format: str | None = None,
        standalone: bool = True,
    ) -> tuple[PreflightReport, QualiaCommandResult]:
        report = preflight_lerobot_dataset(local_dir)
        args = ["dataset", "upload", str(local_dir), dataset_name]
        fmt = source_format or report.format_detected
        if fmt in ("lerobot_v2_1", "lerobot_v3"):
            args.extend(["--source-format", fmt])
        if standalone:
            args.append("--standalone")
        args.append("--json")
        return report, self.run_cli(args)

    def check_run(
        self,
        dataset: str,
        *,
        check_slug: str = "vlm",
        max_episodes: int = 50,
        wait: bool = False,
    ) -> QualiaCommandResult:
        args = ["check", "run", dataset, "--check", check_slug, "--max-episodes", str(max_episodes)]
        if wait:
            args.append("--wait")
        args.append("--json")
        return self.run_cli(args)

    def curate(
        self,
        local_dir: str | Path,
        dataset_name: str,
        *,
        robot_name: str = "ur12e-robotiq-2f140",
        version_tag: str = "v1.0",
        mixture_name: str | None = None,
        max_check_episodes: int = 50,
    ) -> dict[str, Any]:
        """Run full Qualia curation workflow: preflight -> auth -> robot -> upload -> VLM check -> keep/reject -> pin."""
        preflight, upload_res = self.dataset_upload(local_dir, dataset_name)
        if not preflight.valid:
            raise ValueError(f"LeRobot v2.1 preflight failed for {local_dir}: {preflight.issues}")

        steps: dict[str, Any] = {
            "preflight": preflight.to_dict(),
            "auth_status": self.auth_status().to_dict(),
            "robot_create": self.robot_create(name=robot_name).to_dict(),
            "robot_tcp": self.configure_robot_tcp(robot=robot_name).to_dict(),
            "dataset_upload": upload_res.to_dict(),
            "check_estimate": self.run_cli(
                ["check", "estimate", dataset_name, "--max-episodes", str(max_check_episodes), "--json"]
            ).to_dict(),
            "check_run_vlm": self.check_run(
                dataset_name, check_slug="vlm", max_episodes=max_check_episodes
            ).to_dict(),
            "check_findings": self.run_cli(
                ["check", "findings", dataset_name, "--check", "vlm", "--limit", "100", "--json"]
            ).to_dict(),
            "keep_clean": self.run_cli(
                [
                    "dataset",
                    "keep",
                    dataset_name,
                    "--filter",
                    "open_issue_count = 0",
                    "--reason",
                    "Zero open SymSkill/Qualia VLM issues",
                    "--json",
                ]
            ).to_dict(),
            "reject_flagged": self.run_cli(
                [
                    "dataset",
                    "reject",
                    dataset_name,
                    "--filter",
                    "open_issue_count > 0",
                    "--reason",
                    "Flagged by Qualia VLM check",
                    "--json",
                ]
            ).to_dict(),
            "pin_version": self.run_cli(
                [
                    "dataset",
                    "pin",
                    dataset_name,
                    version_tag,
                    "--note",
                    "Curated SymSkill UR12e + 2F-140 snapshot",
                    "--include",
                    "kept",
                    "--json",
                ]
            ).to_dict(),
        }
        if mixture_name:
            steps["mixture_create"] = self.run_cli(
                [
                    "mixture",
                    "create",
                    mixture_name,
                    "--description",
                    "Curated UR12e SymSkill manipulation mixture",
                    "--source",
                    f"dataset={dataset_name}",
                    "--json",
                ]
            ).to_dict()
        return steps


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Export SymSkill PyBullet/Isaac demos to LeRobot v2.1 and curate via Qualia CLI."
    )
    ap.add_argument("--dry-run", action="store_true", help="Run local preflight and print Qualia CLI commands without network calls")
    ap.add_argument("--qualia-bin", default=None, help="Path to qualia CLI executable")
    ap.add_argument("--workspace", default=None, help="Qualia workspace ID or name")
    sub = ap.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export SymSkill .pkl or episodes dir to LeRobot v2.1")
    p_exp.add_argument("input_path")
    p_exp.add_argument("output_dir")
    p_exp.add_argument("--robot-type", default="ur12e_robotiq_2f140")

    p_pre = sub.add_parser("preflight", help="Run offline LeRobot v2.1 preflight check")
    p_pre.add_argument("lerobot_dir")

    sub.add_parser("auth-status", help="Check Qualia CLI auth status")

    p_rob = sub.add_parser("robot-create", help="Register UR12e + 2F-140 URDF in Qualia")
    p_rob.add_argument("--name", default="ur12e-robotiq-2f140")
    p_rob.add_argument("--urdf", default=str(DEFAULT_URDF))

    p_up = sub.add_parser("upload", help="Preflight + upload LeRobot v2.1 dataset to Qualia")
    p_up.add_argument("lerobot_dir")
    p_up.add_argument("dataset_name")

    p_chk = sub.add_parser("check-vlm", help="Launch Qualia VLM video-understanding check")
    p_chk.add_argument("dataset_name")
    p_chk.add_argument("--max-episodes", type=int, default=50)
    p_chk.add_argument("--wait", action="store_true")

    p_cur = sub.add_parser("curate", help="Run full Qualia upload + VLM check + keep/reject + pin workflow")
    p_cur.add_argument("lerobot_dir")
    p_cur.add_argument("dataset_name")
    p_cur.add_argument("--robot-name", default="ur12e-robotiq-2f140")
    p_cur.add_argument("--tag", default="v1.0")
    p_cur.add_argument("--mixture", default=None)
    p_cur.add_argument("--max-episodes", type=int, default=50)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cli = QualiaCLIWrapper(
        dry_run=args.dry_run,
        qualia_bin=args.qualia_bin,
        workspace=args.workspace,
    )

    if args.command == "export":
        out = export_episodes_dir_to_lerobot(args.input_path, args.output_dir, robot_type=args.robot_type)
    elif args.command == "preflight":
        rep = preflight_lerobot_dataset(args.lerobot_dir)
        out = rep.to_dict()
        print(json.dumps(out, indent=2))
        return 0 if rep.valid else 1
    elif args.command == "auth-status":
        out = cli.auth_status().to_dict()
    elif args.command == "robot-create":
        out = {
            "robot_create": cli.robot_create(name=args.name, urdf_path=args.urdf).to_dict(),
            "robot_tcp": cli.configure_robot_tcp(robot=args.name).to_dict(),
        }
    elif args.command == "upload":
        rep, res = cli.dataset_upload(args.lerobot_dir, args.dataset_name)
        out = {"preflight": rep.to_dict(), "upload": res.to_dict()}
    elif args.command == "check-vlm":
        out = cli.check_run(args.dataset_name, check_slug="vlm", max_episodes=args.max_episodes, wait=args.wait).to_dict()
    elif args.command == "curate":
        out = cli.curate(
            args.lerobot_dir,
            args.dataset_name,
            robot_name=args.robot_name,
            version_tag=args.tag,
            mixture_name=args.mixture,
            max_check_episodes=args.max_episodes,
        )
    else:
        raise SystemExit(f"Unsupported command: {args.command}")

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
