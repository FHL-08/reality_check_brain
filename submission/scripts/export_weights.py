"""Export competition weights for offline `/weights` mounting (`SUBMIT.md` compliant).

Exports:
1. `ur12e_sca_viability.safetensors` + `config.json` (4-layer VPP-TC SCA Viability Transformer)
2. Optional `--include-qwen3-vl` (Apache-2.0 ungated `Qwen/Qwen3-VL-4B-Instruct` -> `qwen3_vl/`)
   including its LICENSE & config files so the full local VLM + multi-view CV + SymSkill pipeline
   runs 100% offline inside the judged RTX PRO 6000 container (`HF_HUB_OFFLINE=1`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PT = REPO_ROOT / "assets" / "models" / "ur12e_sca_viability.pt"
DEFAULT_OUT = REPO_ROOT / "out" / "submission_weights"
DEFAULT_VLM_ID = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def export_sca_weights(pt_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    clean_sd = {k: v.detach().cpu().contiguous() for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
    st_out = out_dir / "ur12e_sca_viability.safetensors"
    save_file(clean_sd, str(st_out))

    cfg = {
        "format": "reality_check_vpp_sca_v1",
        "model_config": ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {},
        "gamma_thr": float(ckpt.get("gamma_thr", 1.6)) if isinstance(ckpt, dict) else 1.6,
        "tensors": len(clean_sd),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Exported SCA weights -> {st_out} ({len(clean_sd)} tensors)")


def bundle_local_vlm(model_id: str, out_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    vlm_dir = out_dir / "qwen3_vl"
    vlm_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(vlm_dir),
        ignore_patterns=["*.bin", "*.pt", "*.pth", "*.gguf", "*.onnx", "**/.cache/**"],
    )
    print(f"Bundled offline VLM ({model_id}, Apache-2.0) -> {vlm_dir}")


def bundle_depth_anything(model_id: str, out_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    depth_dir = out_dir / "depth_anything"
    depth_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(depth_dir),
        ignore_patterns=["*.bin", "*.pt", "*.pth", "*.onnx", "**/.cache/**"],
    )
    print(f"Bundled offline DepthAnythingV2 ({model_id}, Apache-2.0) -> {depth_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", type=Path, default=DEFAULT_PT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--include-qwen3-vl", action="store_true", help="Bundle offline Apache-2.0 Qwen3-VL-4B-Instruct")
    parser.add_argument("--include-depth-anything", action="store_true", help="Bundle offline Apache-2.0 Depth-Anything-V2-Small")
    parser.add_argument("--vlm-id", default=DEFAULT_VLM_ID)
    parser.add_argument("--depth-id", default=DEFAULT_DEPTH_ID)
    args = parser.parse_args()

    export_sca_weights(args.pt, args.out)
    if args.include_qwen3_vl:
        bundle_local_vlm(args.vlm_id, args.out)
    if args.include_depth_anything:
        bundle_depth_anything(args.depth_id, args.out)


if __name__ == "__main__":
    main()
