"""Modal GPU Serverless VLM Endpoint (Qwen3-VL-8B / 4B) & Isaac Sim 6.2 Competition Eval Runner.

Plugs straight into `brain/vlm/vlm_backend.py`'s `ModalVLMBackend` (`VLM_MODAL_URL`):
  1. OpenAI-compatible multimodal API:
       - `GET  /v1/models`
       - `POST /v1/chat/completions`  (when `VLM_MODAL_URL=https://<your-modal-url>/v1`)
  2. Direct grounding endpoint:
       - `POST /ground`               (when `VLM_MODAL_URL=https://<your-modal-url>/ground`)
  3. Health check:
       - `GET  /health`

Also includes a Modal Isaac Sim 6.2 competition evaluation runner stub (`run_isaac_sim_competition_eval`)
implementing the official 4-public + 4-hidden domain-randomized scoring formula:
  `score(finished, precision, t) = 70 + precision * (5 + 10 * log2(60 / t))` if finished
                                   else `<= 14.9 * progress`
  `total = (sum(4 public_tasks) + 1.5 * sum(4 hidden_tasks)) / 8`

Deployment commands:
  # Serve ephemerally during development (prints HTTPS URL to set as VLM_MODAL_URL)
  modal serve deploy/modal_vlm.py

  # Production persistent deployment
  modal deploy deploy/modal_vlm.py

  # Run Isaac Sim 6.2 competition evaluation stub on Modal L40S
  modal run deploy/modal_vlm.py::eval_competition
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

try:
    import modal

    HAS_MODAL = True
except ImportError:  # Allows clean import & unit-testing in minimal local venvs without modal
    modal = None  # type: ignore[assignment]
    HAS_MODAL = False

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODAL_VLM_MODEL = os.environ.get("VLM_MODAL_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
FALLBACK_MODAL_VLM_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
VLM_GPU_SPEC: str | list[str] = os.environ.get("RCB_VLM_GPU") or ["L40S", "A100-40GB", "A10G"]
ISAAC_GPU_SPEC: str | list[str] = os.environ.get("RCB_ISAAC_GPU") or ["L40S", "RTX-PRO-6000", "A10G"]


# ---------------------------------------------------------------------------
# Configuration & Official Competition Scoring Helpers
# ---------------------------------------------------------------------------


@dataclass
class ModalVLMConfig:
    """Server configuration for Qwen3-VL on Modal GPU."""

    model_id: str = DEFAULT_MODAL_VLM_MODEL
    max_image_side: int = 768
    default_max_tokens: int = 512
    default_temperature: float = 0.0
    dtype: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompetitionTaskResult:
    """Single task evaluation record under official competition scoring."""

    task_id: str
    split: str  # "public" | "hidden"
    finished: bool
    precision: float  # [0.0, 1.0]
    elapsed_s: float  # seconds (> 0)
    progress: float = 0.0  # [0.0, 1.0] used when finished == False
    points: float = 0.0
    notes: str = ""


@dataclass
class CompetitionEvalConfig:
    """Configuration for Modal Isaac Sim 6.2 competition qualification runs."""

    public_tasks: list[str] = field(
        default_factory=lambda: [
            "sort_fasteners_into_tray",
            "seat_m8_nut_hex_pocket",
            "seat_m6_m8_bolts_in_holes",
            "washer_bolt_nut_combo",
        ]
    )
    hidden_tasks: list[str] = field(
        default_factory=lambda: [
            "hidden_rotated_fixture_pla_sort",
            "hidden_color_randomized_nut_insertion",
            "hidden_cluttered_washer_stack",
            "hidden_multi_part_precision_kit",
        ]
    )
    apriltags_allowed: bool = False
    domain_randomization: bool = True
    time_limit_s: float = 60.0
    seed: int = 42


def compute_competition_task_score(
    *,
    finished: bool,
    precision: float,
    elapsed_s: float,
    progress: float = 0.0,
) -> float:
    """Official competition scoring formula per task."""
    prec = max(0.0, min(1.0, float(precision)))
    prog = max(0.0, min(1.0, float(progress)))
    if not finished:
        return round(min(14.9, 14.9 * prog), 4)
    t_eff = max(1.0, min(60.0, float(elapsed_s)))
    pts = 70.0 + prec * (5.0 + 10.0 * math.log2(60.0 / t_eff))
    return round(pts, 4)


def compute_competition_total_score(results: list[CompetitionTaskResult]) -> dict[str, Any]:
    """Compute weighted total competition score `(sum(public) + 1.5 * sum(hidden)) / 8`."""
    pub = [r for r in results if r.split == "public"]
    hid = [r for r in results if r.split == "hidden"]
    pub_sum = sum(r.points for r in pub)
    hid_sum = sum(r.points for r in hid)
    total = (pub_sum + 1.5 * hid_sum) / 8.0
    return {
        "public_count": len(pub),
        "hidden_count": len(hid),
        "public_sum": round(pub_sum, 4),
        "hidden_sum": round(hid_sum, 4),
        "total_score": round(total, 4),
    }


# ---------------------------------------------------------------------------
# Protocol-Compliant VLM Request Handlers (Testable Without GPU or Modal)
# ---------------------------------------------------------------------------


InferenceFn = Callable[
    [str, str | None, list[Any], dict[str, Any] | None, int, float],
    tuple[str, dict[str, int]],
]


def _decode_b64_image(b64_str: str, max_side: int = 768) -> Any:
    from PIL import Image

    clean = b64_str.split(",", 1)[-1].strip()
    raw = base64.b64decode(clean)
    pil = Image.open(io.BytesIO(raw)).convert("RGB")
    if max_side > 0 and max(pil.size) > max_side:
        scale = max_side / float(max(pil.size))
        pil = pil.resize(
            (max(1, round(pil.width * scale)), max(1, round(pil.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return pil


def parse_openai_messages(
    messages: list[dict[str, Any]],
    *,
    max_image_side: int = 768,
) -> tuple[str | None, str, list[Any]]:
    """Extract `(system_prompt, user_prompt, pil_images)` from OpenAI multimodal `messages`."""
    system_parts: list[str] = []
    user_parts: list[str] = []
    images: list[Any] = []

    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        content = msg.get("content", "")
        if isinstance(content, str):
            if role == "system":
                system_parts.append(content)
            else:
                user_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type", "")
                if itype == "text":
                    txt = str(item.get("text", ""))
                    if role == "system":
                        system_parts.append(txt)
                    else:
                        user_parts.append(txt)
                elif itype == "image_url":
                    url_obj = item.get("image_url", {})
                    url = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
                    if url.startswith("data:image/"):
                        images.append(_decode_b64_image(url, max_side=max_image_side))

    system_prompt = "\n".join(system_parts).strip() or None
    user_prompt = "\n".join(user_parts).strip()
    return system_prompt, user_prompt, images


def handle_chat_completions_request(
    payload: dict[str, Any],
    *,
    infer_fn: InferenceFn,
    default_model_id: str = DEFAULT_MODAL_VLM_MODEL,
    max_image_side: int = 768,
) -> dict[str, Any]:
    """Process an OpenAI-compatible `POST /v1/chat/completions` request."""
    t0 = time.perf_counter()
    model_id = str(payload.get("model") or default_model_id)
    messages = payload.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise ValueError("`messages` must be a non-empty list.")

    system_prompt, user_prompt, images = parse_openai_messages(messages, max_image_side=max_image_side)
    max_tokens = int(payload.get("max_tokens", payload.get("max_completion_tokens", 512)))
    temperature = float(payload.get("temperature", 0.0))

    json_schema: dict[str, Any] | None = None
    resp_fmt = payload.get("response_format")
    if isinstance(resp_fmt, dict) and resp_fmt.get("type") == "json_schema":
        js_obj = resp_fmt.get("json_schema") or {}
        if isinstance(js_obj, dict) and isinstance(js_obj.get("schema"), dict):
            json_schema = js_obj["schema"]

    text, usage = infer_fn(user_prompt, system_prompt, images, json_schema, max_tokens, temperature)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def handle_ground_request(
    payload: dict[str, Any],
    *,
    infer_fn: InferenceFn,
    default_model_id: str = DEFAULT_MODAL_VLM_MODEL,
    max_image_side: int = 768,
) -> dict[str, Any]:
    """Process a direct `POST /ground` request from `brain/vlm/vlm_backend.py`'s `ModalVLMBackend`."""
    t0 = time.perf_counter()
    model_id = str(payload.get("model") or default_model_id)
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("`prompt` must not be empty.")
    system_prompt = payload.get("system_prompt")
    json_schema = payload.get("json_schema")
    max_new_tokens = int(payload.get("max_new_tokens", 512))
    temperature = float(payload.get("temperature", 0.0))

    raw_imgs = payload.get("images_b64_jpeg") or payload.get("images_b64") or []
    images = [_decode_b64_image(str(b64), max_side=max_image_side) for b64 in raw_imgs]

    text, usage = infer_fn(prompt, system_prompt, images, json_schema, max_new_tokens, temperature)
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    return {
        "model": model_id,
        "text": text,
        "parsed_json": parsed,
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_fastapi_app(
    *,
    infer_fn: InferenceFn,
    model_id: str = DEFAULT_MODAL_VLM_MODEL,
    max_image_side: int = 768,
) -> Any:
    """Create the FastAPI app serving `/health`, `/v1/models`, `/v1/chat/completions`, and `/ground`."""
    from fastapi import FastAPI, HTTPException, Request

    web_app = FastAPI(title="Reality Check Brain — Qwen3-VL Modal Server", version="0.2.0")

    @web_app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "model": model_id, "endpoints": ["/v1/models", "/v1/chat/completions", "/ground"]}

    @web_app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "owned_by": "reality-check-brain"}],
        }

    @web_app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> dict[str, Any]:
        payload = await request.json()
        try:
            return handle_chat_completions_request(
                payload,
                infer_fn=infer_fn,
                default_model_id=model_id,
                max_image_side=max_image_side,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/ground")
    async def ground(request: Request) -> dict[str, Any]:
        payload = await request.json()
        try:
            return handle_ground_request(
                payload,
                infer_fn=infer_fn,
                default_model_id=model_id,
                max_image_side=max_image_side,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return web_app


# ---------------------------------------------------------------------------
# Modal App Definition (Active whenever `modal` package is installed)
# ---------------------------------------------------------------------------

if HAS_MODAL:
    app = modal.App("reality-check-brain-vlm")

    hf_cache_vol = modal.Volume.from_name("rcb-vlm-hf-cache", create_if_missing=True)
    isaac_cache_vol = modal.Volume.from_name("rcb-isaac-cache", create_if_missing=True)
    assets_vol = modal.Volume.from_name("rcb-assets", create_if_missing=True)

    vlm_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch>=2.5",
            "torchvision>=0.20",
            "transformers>=4.51",
            "accelerate>=1.0",
            "qwen-vl-utils>=0.0.8",
            "pillow>=10.0",
            "fastapi>=0.115",
            "uvicorn>=0.30",
        )
        .env(
            {
                "HF_HOME": "/vol/hf_cache",
                "PYTHONUNBUFFERED": "1",
                "VLM_MODAL_MODEL": DEFAULT_MODAL_VLM_MODEL,
            }
        )
    )

    isaac_eval_image = (
        modal.Image.from_registry("nvcr.io/nvidia/isaac-sim:6.2.0", add_python="3.12")
        .entrypoint([])
        .apt_install("git", "curl", "ca-certificates", "vulkan-tools")
        .run_commands(
            "/isaac-sim/python.sh -m pip install --no-cache-dir "
            "'trimesh>=4.4' 'pillow>=10.0' 'scipy>=1.13' 'pyyaml>=6.0' 'opencv-python-headless>=4.9'"
        )
        .env(
            {
                "NVIDIA_DRIVER_CAPABILITIES": "all",
                "NVIDIA_VISIBLE_DEVICES": "all",
                "OMNI_KIT_ACCEPT_EULA": "YES",
                "ACCEPT_EULA": "Y",
                "PRIVACY_CONSENT": "N",
                "PYTHONUNBUFFERED": "1",
                "XDG_CACHE_HOME": "/vol/cache/xdg",
            }
        )
        .add_local_dir(REPO_ROOT / "brain", remote_path="/workspace/brain")
        .add_local_dir(REPO_ROOT / "sim", remote_path="/workspace/sim")
    )

    @app.cls(
        image=vlm_image,
        gpu=VLM_GPU_SPEC,
        cpu=4.0,
        memory=32768,
        scaledown_window=300,
        timeout=600,
        volumes={"/vol/hf_cache": hf_cache_vol},
    )
    class Qwen3VLServer:
        """Serverless Modal GPU host for Qwen3-VL-8B-Instruct / 4B-Instruct."""

        @modal.enter()
        def load_model(self) -> None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self.model_id = os.environ.get("VLM_MODAL_MODEL", DEFAULT_MODAL_VLM_MODEL)
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
            self._model.eval()
            hf_cache_vol.commit()

        def _infer(
            self,
            prompt: str,
            system_prompt: str | None,
            images: list[Image.Image],
            json_schema: dict[str, Any] | None,
            max_new_tokens: int,
            temperature: float,
        ) -> tuple[str, dict[str, int]]:
            import torch

            user_content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
            full_prompt = prompt
            if json_schema is not None and "JSON" not in prompt.upper():
                full_prompt = f"{prompt}\n\nRespond ONLY with valid JSON matching:\n{json.dumps(json_schema)}"
            user_content.append({"type": "text", "text": full_prompt})

            messages: list[dict[str, Any]] = []
            if system_prompt:
                messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
            messages.append({"role": "user", "content": user_content})

            with torch.inference_mode():
                text_prompt = self._processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                proc_kwargs: dict[str, Any] = {"text": [text_prompt], "padding": True, "return_tensors": "pt"}
                if images:
                    proc_kwargs["images"] = images
                inputs = self._processor(**proc_kwargs).to(self._model.device)

                gen_kwargs: dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
                if temperature > 1e-5:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = float(temperature)
                else:
                    gen_kwargs["do_sample"] = False

                output_ids = self._model.generate(**inputs, **gen_kwargs)
                in_len = int(inputs["input_ids"].shape[1])
                gen_ids = output_ids[:, in_len:]
                decoded = self._processor.batch_decode(
                    gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0].strip()
                return decoded, {
                    "prompt_tokens": in_len,
                    "completion_tokens": int(gen_ids.shape[1]),
                }

        @modal.asgi_app()
        def web(self) -> Any:
            return build_fastapi_app(
                infer_fn=self._infer,
                model_id=getattr(self, "model_id", DEFAULT_MODAL_VLM_MODEL),
            )

    @app.function(
        image=isaac_eval_image,
        gpu=ISAAC_GPU_SPEC,
        cpu=8.0,
        memory=32768,
        timeout=1800,
        volumes={"/vol/cache": isaac_cache_vol, "/workspace/assets": assets_vol},
    )
    def run_isaac_sim_competition_eval(config_dict: dict[str, Any] | None = None) -> dict[str, Any]:
        """Modal Isaac Sim 6.2 competition evaluation runner stub (4 public + 4 hidden DR tasks)."""
        cfg = CompetitionEvalConfig(**(config_dict or {}))
        results: list[CompetitionTaskResult] = []
        for split_name, tasks in (("public", cfg.public_tasks), ("hidden", cfg.hidden_tasks)):
            for tid in tasks:
                results.append(
                    CompetitionTaskResult(
                        task_id=tid,
                        split=split_name,
                        finished=False,
                        precision=0.0,
                        elapsed_s=cfg.time_limit_s,
                        progress=0.0,
                        points=compute_competition_task_score(
                            finished=False, precision=0.0, elapsed_s=cfg.time_limit_s, progress=0.0
                        ),
                        notes="Isaac Sim 6.2 competition evaluation runner stub ready for benchmark wiring.",
                    )
                )
        summary = compute_competition_total_score(results)
        return {
            "simulator": "nvidia-isaac-sim-6.2.0",
            "apriltags_allowed": cfg.apriltags_allowed,
            "domain_randomization": cfg.domain_randomization,
            "seed": cfg.seed,
            "summary": summary,
            "tasks": [asdict(r) for r in results],
        }

    @app.local_entrypoint()
    def eval_competition(seed: int = 42) -> None:
        """Invoke the Modal Isaac Sim 6.2 competition evaluation runner stub."""
        out = run_isaac_sim_competition_eval.remote({"seed": seed})
        print(json.dumps(out, indent=2))
else:
    app = None
    Qwen3VLServer = None
    run_isaac_sim_competition_eval = None


__all__ = [
    "DEFAULT_MODAL_VLM_MODEL",
    "FALLBACK_MODAL_VLM_MODEL",
    "HAS_MODAL",
    "CompetitionEvalConfig",
    "CompetitionTaskResult",
    "ModalVLMConfig",
    "app",
    "build_fastapi_app",
    "compute_competition_task_score",
    "compute_competition_total_score",
    "handle_chat_completions_request",
    "handle_ground_request",
    "parse_openai_messages",
]
