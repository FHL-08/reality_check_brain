"""Goal-image synthesis via Black Forest Labs FLUX 3 Image API (`https://api.bfl.ai/v1/flux-3-image`).

Given a current workbench camera image (`left_rgb` or `[left_rgb, right_rgb]`) and a plain-language
manipulation instruction (e.g. "pick up the M12 bolt and seat it into the M12 round hole"), edits
ONLY the target fastener(s) into their physically completed seated pose while keeping the exact
workbench, lighting, camera angle, fixture pose, and distractor parts identical.

Requires `BFL_API_KEY` in the environment (or passed explicitly via `api_key`).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

BFL_FLUX3_IMAGE_ENDPOINT = "https://api.bfl.ai/v1/flux-3-image"


def _rgb_to_data_uri(rgb: np.ndarray, *, fmt: str = "PNG") -> str:
    arr = np.asarray(rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_goal_edit_prompt(instruction: str) -> str:
    """Build a strict scene-preserving FLUX 3 Image edit prompt for a finished manipulation goal state."""
    clean = " ".join(str(instruction).strip().split())
    return (
        f"Edit image 1 to show the EXACT finished tabletop state after completing this robot task: \"{clean}\". "
        "Keep the exact same camera angle, workbench surface, lighting, fixture position, and all unrelated fasteners "
        "in their exact original positions. Remove the robot arm and gripper completely so the workbench and fixture "
        "are unobstructed. Show the target fastener cleanly and physically seated in its exact target location on the "
        "fixture (for a bolt into a round hole, show the bolt standing straight upright seated inside the round bore "
        "with its hex head resting flush on top of the fixture; for a hex nut into a hex pocket, show the nut seated "
        "flush inside the hexagonal recess; for a washer or tray sort, show the part resting cleanly in its target "
        "bore or recessed sorting tray). Photorealistic industrial robotics photo, no text overlays."
    )


def resolve_bfl_api_key(api_key: str | None = None) -> str:
    """Resolve BFL FLUX 3 Image API key from explicit arg, env vars (`BFL_API_KEY`/`FLUX_API_KEY`/`FLUX_KEY`),
    or repo-root `.env` file. Never prints or logs the secret value."""
    for cand in (
        api_key,
        os.environ.get("BFL_API_KEY"),
        os.environ.get("FLUX_API_KEY"),
        os.environ.get("FLUX_KEY"),
    ):
        if cand and str(cand).strip():
            return str(cand).strip()
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() in ("BFL_API_KEY", "FLUX_API_KEY", "FLUX_KEY"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def has_bfl_api_key(api_key: str | None = None) -> bool:
    return bool(resolve_bfl_api_key(api_key))


def generate_goal_image_flux3(
    source_rgb: np.ndarray,
    instruction: str,
    *,
    extra_reference_rgbs: Sequence[np.ndarray] | None = None,
    api_key: str | None = None,
    endpoint: str = BFL_FLUX3_IMAGE_ENDPOINT,
    timeout_s: float = 90.0,
    poll_interval_s: float = 1.0,
    cache_dir: str | Path | None = None,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Synthesize a photorealistic goal image from `source_rgb` + `instruction` via FLUX 3 Image API."""
    key = resolve_bfl_api_key(api_key)
    if not key:
        raise RuntimeError(
            "BFL_API_KEY / FLUX_KEY is not set. Set BFL_API_KEY or FLUX_KEY (or place it in .env) to generate "
            "goal images via https://api.bfl.ai/v1/flux-3-image."
        )

    src = np.asarray(source_rgb, dtype=np.uint8)
    out_h, out_w = target_hw if target_hw is not None else (int(src.shape[0]), int(src.shape[1]))

    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        h = hashlib.blake2b(digest_size=16)
        h.update(instruction.encode("utf-8"))
        h.update(src.tobytes())
        cache_path = cdir / f"flux3_goal_{h.hexdigest()}.png"
        if cache_path.is_file():
            im = Image.open(cache_path).convert("RGB")
            if im.size != (out_w, out_h):
                im = im.resize((out_w, out_h), Image.Resampling.LANCZOS)
            return np.asarray(im, dtype=np.uint8)

    images_payload = [_rgb_to_data_uri(src)]
    if extra_reference_rgbs:
        for ref in extra_reference_rgbs:
            images_payload.append(_rgb_to_data_uri(np.asarray(ref, dtype=np.uint8)))

    payload: dict[str, Any] = {
        "prompt": build_goal_edit_prompt(instruction),
        "images": images_payload,
        "aspect_ratio": "auto",
        "resolution": "match_input",
        "grounding": False,
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-key": key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=min(30.0, timeout_s)) as resp:
        submit = json.loads(resp.read().decode("utf-8"))

    polling_url = submit.get("polling_url")
    sample_url = None
    if not polling_url:
        # Some synchronous gateways return result directly
        res_obj = submit.get("result") or {}
        sample_url = res_obj.get("sample") or submit.get("sample")
        if not sample_url:
            raise RuntimeError(f"FLUX 3 Image API returned unexpected response: {submit}")
    else:
        while True:
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"FLUX 3 Image API timed out after {timeout_s:.1f}s")
            preq = urllib.request.Request(
                polling_url,
                headers={"x-key": key, "Accept": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(preq, timeout=20.0) as presp:
                poll = json.loads(presp.read().decode("utf-8"))
            status = str(poll.get("status", ""))
            if status == "Ready":
                sample_url = (poll.get("result") or {}).get("sample")
                if not sample_url:
                    raise RuntimeError(f"FLUX 3 Image API Ready response missing result.sample: {poll}")
                break
            if status in ("Error", "Failed", "Request Moderated", "Content Moderated", "Task not found"):
                raise RuntimeError(f"FLUX 3 Image API failed ({status}): {poll}")
            time.sleep(max(0.25, float(poll_interval_s)))

    with urllib.request.urlopen(sample_url, timeout=30.0) as iresp:
        raw_bytes = iresp.read()

    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if im.size != (out_w, out_h):
        im = im.resize((out_w, out_h), Image.Resampling.LANCZOS)
    if cache_path is not None:
        im.save(cache_path, format="PNG")
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
