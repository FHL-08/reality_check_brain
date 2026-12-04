"""Convert the LeRobot v3 real teleop dataset (out/real_dataset) into SymSkill episodes.

Everything recorded in `meta` is provenance: source file, source kind and its meaning per the
dataset README ("json" = human teleop demonstration, "mcap" = policy rollout), curation/audit
notes, video refs. None of it is ever a runtime input or a branch condition.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from brain.symskill.episode import Episode, save_episode

SOURCE_KIND_MEANING = {
    "json": "human_teleop",  # dataset README: json episodes are human teleop demonstrations
    "mcap": "policy_rollout",  # dataset README: mcap episodes are policy rollouts
}

LICENSE_NOTE = {
    "dataset_readme": "No dataset license has been specified",
    "requester": "MIT",
}


def dataset_root() -> Path:
    root = Path(__file__).resolve().parents[2] / "out" / "real_dataset"
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"real dataset not found at {root}")
    return root


def _load_curation(root: Path) -> dict[str, dict]:
    """source path -> merged curation/audit entries across curation/*.json manifests."""
    out: dict[str, dict] = {}
    cur = root / "curation"
    if not cur.is_dir():
        return out
    for f in sorted(cur.glob("*.json")):
        doc = json.loads(f.read_text())
        entries = doc if isinstance(doc, list) else doc.get("removed_episodes", [])
        for e in entries:
            path = e.get("path") or e.get("source_path")
            if not path:
                continue
            slot = out.setdefault(path, {})
            slot[f.name] = {
                k: v
                for k, v in e.items()
                if k in ("reject_reasons", "review_reasons", "curation", "ended_by", "kind", "task_id")
            }
    return out


def _load_annotations(root: Path) -> dict[str, dict]:
    """source path -> raw recording index entries from annotations/tasks/*.json."""
    out: dict[str, dict] = {}
    tasks = root / "annotations" / "tasks"
    if not tasks.is_dir():
        return out
    for f in sorted(tasks.glob("*.json")):
        doc = json.loads(f.read_text())
        entries = doc if isinstance(doc, list) else doc.get("recordings", doc.get("episodes", []))
        if isinstance(entries, dict):
            entries = list(entries.values())
        for e in entries if isinstance(entries, list) else []:
            if not isinstance(e, dict):
                continue
            path = e.get("path") or e.get("filename") or e.get("source_path")
            if path:
                out.setdefault(path, {})[f.name] = e
    return out


def convert_dataset(root: Path | None = None, out_root: Path | None = None) -> list[Path]:
    root = root or dataset_root()
    if out_root is None:
        out_root = Path(__file__).resolve().parents[2] / "out" / "symskill_episodes" / "real"
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    info = json.loads((root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    provenance = json.loads((root / "conversion_provenance.json").read_text())
    prov_by_index = {int(e["episode_index"]): e for e in provenance}
    curation = _load_curation(root)
    annotations = _load_annotations(root)

    meta_ep = pq.read_table(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    data_cache: dict[int, list[dict]] = {}

    def data_file(idx: int) -> list[dict]:
        if idx not in data_cache:
            data_cache[idx] = pq.read_table(root / "data" / "chunk-000" / f"file-{idx:03d}.parquet").to_pylist()
        return data_cache[idx]

    written: list[Path] = []
    for ep_row in meta_ep:
        ei = int(ep_row["episode_index"])
        prov = prov_by_index.get(ei, {})
        lo, hi = int(ep_row["dataset_from_index"]), int(ep_row["dataset_to_index"])
        fidx = int(ep_row["data/file_index"])
        rows = data_file(fidx)[lo:hi] if fidx == 0 else None
        if rows is None or len(rows) != hi - lo:
            # episodes can span the file boundary: gather by global index across files
            rows = []
            for fi in range(2):
                rows.extend(data_file(fi))
            rows = rows[lo:hi]
        state = np.array([r["observation.state"] for r in rows], dtype=np.float64)
        vel = np.array([r["observation.velocity"] for r in rows], dtype=np.float64)
        action = np.array([r["action"] for r in rows], dtype=np.float64)

        source_path = prov.get("source_path", "")
        source_kind = prov.get("source_kind", "")
        videos = {}
        for cam in ("left", "right", "wrist"):
            key = f"videos/observation.images.{cam}"
            if f"{key}/file_index" in ep_row:
                videos[cam] = {
                    "file": f"videos/observation.images.{cam}/chunk-{int(ep_row[key + '/chunk_index']):03d}/file-{int(ep_row[key + '/file_index']):03d}.mp4",
                    "from_timestamp": float(ep_row[f"{key}/from_timestamp"]),
                    "to_timestamp": float(ep_row[f"{key}/to_timestamp"]),
                }
        audit = {}
        if source_path in curation:
            audit["curation"] = curation[source_path]
        if source_path in annotations:
            audit["annotations"] = annotations[source_path]

        ep = Episode(
            episode_id=f"real_{ei:03d}",
            source="real:w3joe/reality-check-dataset",
            task_id=str(prov.get("task_id", "")),
            fps=fps,
            q=state[:, :6],
            qdot=vel,
            gripper_cmd=action[:, 6],
            gripper_open=state[:, 6],
            objects={},
            contacts=None,
            meta={
                "provenance": prov,
                "source_kind": source_kind,
                "source_kind_meaning": SOURCE_KIND_MEANING.get(source_kind, source_kind),
                "lerobot_episode_index": ei,
                "original_episode_index": prov.get("original_episode_index"),
                "instruction": ep_row.get("tasks", [None])[0],
                "audit": audit,
                "videos": videos,
                "license": LICENSE_NOTE,
                "outcome": {"verified": None, "checker": "none"},
            },
        )
        written.append(save_episode(ep, out_root))
    return written
