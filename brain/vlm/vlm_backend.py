"""Multi-backend open-source VLM interface with strict JSON validation and explicit telemetry.

Supports four transparent backends (zero reliance on proprietary APIs such as Gemini):
1. ``hf_local``: Local HuggingFace ``transformers`` open-source VLM on GPU/CPU
   (default ``Qwen/Qwen3-VL-4B-Instruct`` in 4-bit NF4 / FP8 or ``Qwen/Qwen3-VL-2B-Instruct`` in BF16,
   plus full compatibility with ``Qwen/Qwen2.5-VL-3B-Instruct`` and ``Qwen/Qwen2.5-VL-7B-Instruct``).
2. ``openai_compat``: Local or LAN OpenAI-compatible HTTP endpoint (Ollama, vLLM, llama.cpp ``llama-server``)
   configured via ``VLM_BASE_URL`` and ``VLM_MODEL``.
3. ``modal_endpoint``: Optional Modal serverless GPU endpoint (L40S / A10G running Qwen3-VL-8B / Qwen2.5-VL-7B)
   configured via ``VLM_MODAL_URL``.
4. ``local_parser``: Fast, transparent rule-based + fuzzy-semantic parser when no neural VLM weights or
   server are active. Always reports ``telemetry.is_neural_vlm = False`` and ``telemetry.backend = "local_parser"``
   so callers and UIs never confuse deterministic parsing with neural VLM inference.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Verified open-source HuggingFace models (Apache-2.0, ungated, strong spatial + JSON grounding)
DEFAULT_LOCAL_HF_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
FAST_LOCAL_HF_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
LEGACY_LOCAL_HF_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
MODAL_CLOUD_HF_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

ImageInput = np.ndarray | Image.Image | str | Path
SemanticValidator = Callable[[dict[str, Any]], list[str]]


@dataclass
class VLMTelemetry:
    """Explicit observability record for every VLM / parser invocation."""

    backend: str
    model_id: str
    latency_ms: float
    is_neural_vlm: bool
    repaired: bool = False
    repair_attempts: int = 0
    cache_hit: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    num_images: int = 0
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model_id": self.model_id,
            "latency_ms": round(self.latency_ms, 2),
            "is_neural_vlm": self.is_neural_vlm,
            "repaired": self.repaired,
            "repair_attempts": self.repair_attempts,
            "cache_hit": self.cache_hit,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "num_images": self.num_images,
            "warning": self.warning,
        }


@dataclass
class VLMResponse:
    """Raw and validated structured output returned by a VLM backend."""

    raw_text: str
    parsed_json: dict[str, Any] | None
    telemetry: VLMTelemetry
    validation_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.parsed_json is not None and not self.validation_errors


def ensure_pil_image(image: ImageInput, max_side: int = 768) -> Image.Image:
    """Convert numpy array, PIL Image, or file path to bounded-size RGB PIL Image."""
    if isinstance(image, Image.Image):
        pil = image.convert("RGB")
    elif isinstance(image, (str, Path)):
        pil = Image.open(image).convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0 + 1e-6:
                arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil = Image.fromarray(arr, mode="RGB")
    else:
        raise TypeError(f"Unsupported image input type: {type(image)!r}")

    if max_side > 0 and max(pil.size) > max_side:
        scale = max_side / float(max(pil.size))
        new_size = (max(1, round(pil.width * scale)), max(1, round(pil.height * scale)))
        pil = pil.resize(new_size, Image.Resampling.LANCZOS)
    return pil


def encode_image_base64_jpeg(image: ImageInput, max_side: int = 768, quality: int = 88) -> str:
    """Encode an image as a base64 JPEG string for OpenAI-compatible / Modal HTTP APIs."""
    pil = ensure_pil_image(image, max_side=max_side)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from model output (raw, fenced, or wrapped in prose)."""
    if not text or not text.strip():
        raise ValueError("Empty model output; expected JSON object.")

    stripped = text.strip()
    # 1. Direct parse
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` fence
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    for candidate in fenced:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # 3. Balanced brace scan (string-aware)
    start_idx = stripped.find("{")
    while start_idx != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start_idx, len(stripped)):
            ch = stripped[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = stripped[start_idx : i + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start_idx = stripped.find("{", start_idx + 1)

    raise ValueError(f"Could not extract valid JSON object from response: {stripped[:240]!r}")


def _matches_json_type(value: Any, expected: str | list[str]) -> bool:
    if isinstance(expected, list):
        return any(_matches_json_type(value, t) for t in expected)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def validate_json_schema(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Lightweight strict JSON Schema subset validator (zero external dependencies)."""
    errors: list[str] = []
    if not schema:
        return errors

    if "type" in schema and not _matches_json_type(data, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']}, got {type(data).__name__}")
        return errors

    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: value {data!r} not in allowed enum {schema['enum']!r}")

    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: {data} < minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: {data} > maximum {schema['maximum']}")

    if isinstance(data, dict):
        for req in schema.get("required", []):
            if req not in data:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for k in data:
                if k not in props:
                    errors.append(f"{path}: unexpected key {k!r}")
        for k, subschema in props.items():
            if k in data:
                errors.extend(validate_json_schema(data[k], subschema, f"{path}.{k}"))

    if isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            errors.append(f"{path}: array length {len(data)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(data)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(data):
                errors.extend(validate_json_schema(item, schema["items"], f"{path}[{idx}]"))

    return errors


class VLMBackend(ABC):
    """Abstract base class for open-source VLM and local parser backends."""

    backend_name: str = "abstract"
    is_neural_vlm: bool = True

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifier of the active model or parser."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return ``(available, reason)`` without performing expensive downloads."""

    @abstractmethod
    def generate_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[ImageInput] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, int | None]]:
        """Execute one raw completion and return ``(text, token_usage_dict)``."""

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[ImageInput] | None = None,
        json_schema: dict[str, Any] | None = None,
        semantic_validator: SemanticValidator | None = None,
        max_repairs: int = 1,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> VLMResponse:
        """Generate, parse, schema-validate, and optionally self-repair structured JSON output."""
        t0 = time.perf_counter()
        num_images = len(images) if images else 0
        current_prompt = prompt
        total_prompt_tokens: int | None = None
        total_completion_tokens: int | None = None
        last_raw = ""
        parsed: dict[str, Any] | None = None
        errors: list[str] = []
        repair_attempts = 0

        for attempt in range(max_repairs + 1):
            last_raw, usage = self.generate_raw(
                current_prompt,
                system_prompt=system_prompt,
                images=images,
                json_schema=json_schema,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                metadata=metadata,
            )
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            if pt is not None:
                total_prompt_tokens = (total_prompt_tokens or 0) + pt
            if ct is not None:
                total_completion_tokens = (total_completion_tokens or 0) + ct

            errors = []
            parsed = None
            try:
                parsed = extract_json_object(last_raw)
            except ValueError as exc:
                errors.append(str(exc))

            if parsed is not None and json_schema is not None:
                errors.extend(validate_json_schema(parsed, json_schema))

            if parsed is not None and not errors and semantic_validator is not None:
                errors.extend(semantic_validator(parsed))

            if parsed is not None and not errors:
                break

            if attempt < max_repairs:
                repair_attempts += 1
                err_bullet = "\n".join(f"- {e}" for e in errors)
                req_keys = json_schema.get("required", []) if isinstance(json_schema, dict) else []
                key_hint = (
                    f"Top-level JSON object MUST contain ONLY these keys: {req_keys} "
                    "(do NOT wrap your answer inside 'properties' or output a JSON Schema definition)."
                    if req_keys
                    else "Output ONLY the target JSON data object (not a JSON Schema)."
                )
                current_prompt = (
                    f"{prompt}\n\n"
                    "PREVIOUS OUTPUT FAILED VALIDATION:\n"
                    f"{last_raw[:500]}\n\n"
                    "VALIDATION ERRORS TO FIX:\n"
                    f"{err_bullet}\n\n"
                    f"{key_hint}\n"
                    "Return ONLY a single corrected JSON object."
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        warning = None
        if not self.is_neural_vlm:
            warning = (
                "Executed with transparent deterministic local_parser (no neural VLM weights or "
                "VLM HTTP endpoint active)."
            )
        telemetry = VLMTelemetry(
            backend=self.backend_name,
            model_id=self.model_id,
            latency_ms=latency_ms,
            is_neural_vlm=self.is_neural_vlm,
            repaired=repair_attempts > 0 and not errors,
            repair_attempts=repair_attempts,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            num_images=num_images,
            warning=warning,
        )
        return VLMResponse(
            raw_text=last_raw,
            parsed_json=parsed,
            telemetry=telemetry,
            validation_errors=errors,
        )


def _is_hf_model_cached(model_id: str) -> bool:
    """Check whether a HuggingFace model snapshot already exists in the local HF cache."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub"))
    repo_dir = hub_dir / ("models--" + model_id.replace("/", "--"))
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return False
    return any(p.is_dir() and any(p.iterdir()) for p in snapshots_dir.iterdir())


class HFLocalVLMBackend(VLMBackend):
    """Local HuggingFace ``transformers`` backend for Qwen3-VL / Qwen2.5-VL on 8 GB GPUs.

    Optimized for NVIDIA RTX PRO 1000 Blackwell (8 GB VRAM):
    - Uses 4-bit NF4 quantization via ``bitsandbytes`` for 3B–7B models when VRAM <= 10 GB,
      native FP8 for ``*-FP8`` checkpoints, or BF16 for <=2.5B models / >=16 GB GPUs.
    - Caps vision resolution (``max_image_side=640``) to keep vision tokens & KV cache compact.
    - Serializes GPU inference with an internal lock so concurrent async callers never OOM.
    """

    backend_name = "hf_local"
    is_neural_vlm = True

    def __init__(
        self,
        model_id: str | None = None,
        *,
        quantization: str = "auto",
        device: str = "auto",
        max_image_side: int = 640,
        allow_download: bool = True,
    ) -> None:
        self._model_id = model_id or os.environ.get("VLM_HF_MODEL", DEFAULT_LOCAL_HF_MODEL)
        self.quantization = quantization
        self.device = device
        self.max_image_side = max_image_side
        self.allow_download = allow_download
        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            return False, f"Missing local HF dependency: {exc.name}"
        if not self.allow_download and not _is_hf_model_cached(self._model_id):
            return False, f"Model {self._model_id} not cached locally and allow_download=False"
        return True, f"transformers + torch + torchvision ready for {self._model_id}"

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        with self._lock:
            if self._model is not None and self._processor is not None:
                return
            import torch
            from transformers import AutoProcessor

            # Prefer AutoModelForImageTextToText (Qwen3-VL & modern Qwen2.5-VL)
            try:
                from transformers import AutoModelForImageTextToText as AutoVLM
            except ImportError:
                from transformers import AutoModelForVision2Seq as AutoVLM  # type: ignore

            use_cuda = torch.cuda.is_available() and self.device != "cpu"
            vram_gb = 0.0
            if use_cuda:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / float(1024**3)

            quant_mode = self.quantization
            if quant_mode == "auto":
                low_id = self._model_id.lower()
                if "fp8" in low_id or "awq" in low_id or "gptq" in low_id:
                    quant_mode = "pretrained"
                elif not use_cuda:
                    quant_mode = "none"
                elif "2b" in low_id and vram_gb >= 6.5:
                    quant_mode = "bf16"
                elif vram_gb <= 10.5:
                    quant_mode = "4bit"
                else:
                    quant_mode = "bf16"

            load_kwargs: dict[str, Any] = {
                "low_cpu_mem_usage": True,
                "local_files_only": not self.allow_download,
            }
            if use_cuda:
                load_kwargs["device_map"] = "auto" if self.device == "auto" else self.device
            if quant_mode == "4bit":
                try:
                    from transformers import BitsAndBytesConfig

                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16
                        if (use_cuda and torch.cuda.is_bf16_supported())
                        else torch.float16,
                    )
                except (ImportError, RuntimeError, ValueError) as exc:
                    logger.warning("4-bit bitsandbytes unavailable (%s); falling back to bf16/fp16.", exc)
                    load_kwargs["dtype"] = (
                        torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
                    )
            elif quant_mode == "bf16":
                load_kwargs["dtype"] = (
                    torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
                )
            elif quant_mode == "none":
                load_kwargs["dtype"] = torch.float32

            logger.info("Loading local open-source VLM %s (quant=%s, cuda=%s)...", self._model_id, quant_mode, use_cuda)
            self._processor = AutoProcessor.from_pretrained(
                self._model_id,
                local_files_only=not self.allow_download,
            )
            try:
                self._model = AutoVLM.from_pretrained(self._model_id, **load_kwargs)
            except TypeError:
                if "dtype" in load_kwargs:
                    load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                    self._model = AutoVLM.from_pretrained(self._model_id, **load_kwargs)
                else:
                    raise
            self._model.eval()

    def generate_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[ImageInput] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, int | None]]:
        self._ensure_loaded()
        import torch

        pil_images = [ensure_pil_image(img, max_side=self.max_image_side) for img in (images or [])]
        user_content: list[dict[str, Any]] = []
        for pil in pil_images:
            user_content.append({"type": "image", "image": pil})

        full_prompt = prompt
        if json_schema is not None and "JSON" not in prompt.upper():
            full_prompt = f"{prompt}\n\nRespond ONLY with valid JSON matching:\n{json.dumps(json_schema)}"
        user_content.append({"type": "text", "text": full_prompt})

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        messages.append({"role": "user", "content": user_content})

        with self._lock, torch.inference_mode():
            text_prompt = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            proc_kwargs: dict[str, Any] = {"text": [text_prompt], "padding": True, "return_tensors": "pt"}
            if pil_images:
                proc_kwargs["images"] = pil_images
            inputs = self._processor(**proc_kwargs)
            target_device = getattr(self._model, "device", None)
            if target_device is not None:
                inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "repetition_penalty": 1.08,
            }
            if temperature > 1e-5:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
            else:
                gen_kwargs["do_sample"] = False

            output_ids = self._model.generate(**inputs, **gen_kwargs)
            in_len = int(inputs["input_ids"].shape[1])
            gen_ids = output_ids[:, in_len:]
            decoded = self._processor.batch_decode(
                gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            usage = {
                "prompt_tokens": in_len,
                "completion_tokens": int(gen_ids.shape[1]),
            }
            return decoded.strip(), usage


class OpenAICompatVLMBackend(VLMBackend):
    """OpenAI-compatible HTTP VLM backend for local Ollama, vLLM, or llama.cpp servers.

    Configured via environment variables or constructor args:
    - ``VLM_BASE_URL`` (e.g. ``http://127.0.0.1:11434/v1`` for Ollama or ``http://127.0.0.1:8000/v1`` for vLLM)
    - ``VLM_MODEL`` (e.g. ``qwen3-vl:4b`` or ``Qwen/Qwen3-VL-4B-Instruct``)
    - ``VLM_API_KEY`` (optional; defaults to ``"EMPTY"``)
    """

    backend_name = "openai_compat"
    is_neural_vlm = True

    def __init__(
        self,
        base_url: str | None = None,
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_image_side: int = 768,
    ) -> None:
        self.base_url = (base_url or os.environ.get("VLM_BASE_URL", "")).rstrip("/")
        self._model_id = model_id or os.environ.get("VLM_MODEL", DEFAULT_LOCAL_HF_MODEL)
        self.api_key = api_key or os.environ.get("VLM_API_KEY", "EMPTY")
        self.timeout_s = timeout_s
        self.max_image_side = max_image_side

    @property
    def model_id(self) -> str:
        return self._model_id

    def is_available(self) -> tuple[bool, str]:
        if not self.base_url:
            return False, "VLM_BASE_URL is not configured"
        # Lightweight reachability check on /models
        url = f"{self.base_url}/models"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=min(3.0, self.timeout_s)) as resp:
                if 200 <= resp.status < 300:
                    return True, f"OpenAI-compatible endpoint reachable at {self.base_url}"
                return False, f"HTTP {resp.status} from {url}"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return False, f"Endpoint {self.base_url} unreachable: {exc}"

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[ImageInput] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, int | None]]:
        if not self.base_url:
            raise RuntimeError("OpenAICompatVLMBackend requires VLM_BASE_URL to be set.")

        content: list[dict[str, Any]] = []
        for img in images or []:
            b64 = encode_image_base64_jpeg(img, max_side=self.max_image_side)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": prompt})

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_vlm_output",
                    "strict": True,
                    "schema": json_schema,
                },
            }

        try:
            body = self._post_chat(payload)
        except urllib.error.HTTPError as exc:
            # Some Ollama / llama.cpp builds support json_object but not json_schema
            if json_schema is not None and exc.code in (400, 422):
                payload["response_format"] = {"type": "json_object"}
                body = self._post_chat(payload)
            else:
                raise

        choice = body["choices"][0]["message"]["content"]
        if isinstance(choice, list):
            text = "".join(part.get("text", "") for part in choice if isinstance(part, dict))
        else:
            text = str(choice)
        usage_raw = body.get("usage") or {}
        usage = {
            "prompt_tokens": usage_raw.get("prompt_tokens"),
            "completion_tokens": usage_raw.get("completion_tokens"),
        }
        return text.strip(), usage


class ModalVLMBackend(VLMBackend):
    """Optional Modal serverless GPU VLM backend (e.g. L40S/A10G serving Qwen3-VL-8B-Instruct).

    Supports either:
    - An HTTP web endpoint via ``VLM_MODAL_URL`` (POST JSON with base64 images + prompt + schema), or
    - An OpenAI-compatible Modal vLLM web server if ``VLM_MODAL_URL`` ends with ``/v1``.
    """

    backend_name = "modal_endpoint"
    is_neural_vlm = True

    def __init__(
        self,
        endpoint_url: str | None = None,
        model_id: str | None = None,
        *,
        auth_token: str | None = None,
        timeout_s: float = 45.0,
        max_image_side: int = 768,
    ) -> None:
        self.endpoint_url = (endpoint_url or os.environ.get("VLM_MODAL_URL", "")).rstrip("/")
        self._model_id = model_id or os.environ.get("VLM_MODAL_MODEL", MODAL_CLOUD_HF_MODEL)
        self.auth_token = auth_token or os.environ.get("VLM_MODAL_TOKEN", "")
        self.timeout_s = timeout_s
        self.max_image_side = max_image_side

    @property
    def model_id(self) -> str:
        return self._model_id

    def is_available(self) -> tuple[bool, str]:
        if not self.endpoint_url:
            return False, "VLM_MODAL_URL is not configured"
        return True, f"Modal VLM endpoint configured at {self.endpoint_url}"

    def generate_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[ImageInput] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, int | None]]:
        if not self.endpoint_url:
            raise RuntimeError("ModalVLMBackend requires VLM_MODAL_URL to be set.")

        if self.endpoint_url.endswith("/v1"):
            compat = OpenAICompatVLMBackend(
                base_url=self.endpoint_url,
                model_id=self._model_id,
                api_key=self.auth_token or "EMPTY",
                timeout_s=self.timeout_s,
                max_image_side=self.max_image_side,
            )
            return compat.generate_raw(
                prompt,
                system_prompt=system_prompt,
                images=images,
                json_schema=json_schema,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                metadata=metadata,
            )

        payload = {
            "model": self._model_id,
            "system_prompt": system_prompt,
            "prompt": prompt,
            "images_b64_jpeg": [
                encode_image_base64_jpeg(img, max_side=self.max_image_side) for img in (images or [])
            ],
            "json_schema": json_schema,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        if "text" in body:
            text = str(body["text"])
        elif "output" in body:
            text = json.dumps(body["output"]) if isinstance(body["output"], dict) else str(body["output"])
        else:
            text = json.dumps(body)
        usage_raw = body.get("usage") or {}
        return text, {
            "prompt_tokens": usage_raw.get("prompt_tokens"),
            "completion_tokens": usage_raw.get("completion_tokens"),
        }


class LocalRuleParserBackend(VLMBackend):
    """Fast, transparent rule-based + fuzzy-semantic parser fallback.

    NEVER claims to be a neural VLM: ``is_neural_vlm`` is always ``False`` and
    ``backend_name`` is ``"local_parser"``. Uses structured task handlers registered
    for goal grounding and offline reference-object selection when no heavy VLM weights
    or local VLM server are active.
    """

    backend_name = "local_parser"
    is_neural_vlm = False

    def __init__(self, handler: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None) -> None:
        self._handler = handler

    @property
    def model_id(self) -> str:
        return "local_rule_fuzzy_parser_v1"

    def is_available(self) -> tuple[bool, str]:
        return True, "Deterministic local rule + fuzzy-semantic parser always ready (non-neural)"

    def generate_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[ImageInput] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, int | None]]:
        meta = metadata or {}
        handler = meta.get("local_parser_fn") or self._handler
        if handler is None:
            raise RuntimeError(
                "LocalRuleParserBackend requires metadata['local_parser_fn'] or a configured handler."
            )
        result = handler(prompt, meta)
        text = json.dumps(result)
        return text, {"prompt_tokens": None, "completion_tokens": None}


def create_vlm_backend(
    backend: str | None = None,
    *,
    model_id: str | None = None,
    base_url: str | None = None,
    modal_url: str | None = None,
    quantization: str = "auto",
    allow_hf_download: bool | None = None,
) -> VLMBackend:
    """Factory selecting a configured open-source VLM backend with explicit fallback telemetry.

    Selection order when ``backend="auto"`` (or ``None`` / env ``VLM_BACKEND``):
    1. ``openai_compat`` if ``VLM_BASE_URL`` (or ``base_url``) is configured and reachable.
    2. ``modal_endpoint`` if ``VLM_MODAL_URL`` (or ``modal_url``) is configured.
    3. ``hf_local`` if ``torch`` + ``transformers`` are installed AND (weights are already cached locally
       OR ``allow_hf_download=True``).
    4. ``local_parser`` (transparent non-neural fallback; never silently mimics a neural VLM).
    """
    mode = (backend or os.environ.get("VLM_BACKEND", "auto")).strip().lower()

    if mode == "openai_compat":
        return OpenAICompatVLMBackend(base_url=base_url, model_id=model_id)
    if mode == "modal_endpoint":
        return ModalVLMBackend(endpoint_url=modal_url, model_id=model_id)
    if mode == "hf_local":
        return HFLocalVLMBackend(
            model_id=model_id,
            quantization=quantization,
            allow_download=True if allow_hf_download is None else bool(allow_hf_download),
        )
    if mode == "local_parser":
        return LocalRuleParserBackend()
    if mode != "auto":
        raise ValueError(
            f"Unknown VLM backend {mode!r}; expected one of: auto, hf_local, openai_compat, "
            "modal_endpoint, local_parser."
        )

    # Auto-discovery
    resolved_base = base_url or os.environ.get("VLM_BASE_URL", "")
    if resolved_base:
        compat = OpenAICompatVLMBackend(base_url=resolved_base, model_id=model_id)
        ok, reason = compat.is_available()
        if ok:
            logger.info("VLM auto-selected openai_compat: %s", reason)
            return compat
        logger.warning("VLM openai_compat unavailable (%s); checking next backend.", reason)

    resolved_modal = modal_url or os.environ.get("VLM_MODAL_URL", "")
    if resolved_modal:
        modal_be = ModalVLMBackend(endpoint_url=resolved_modal, model_id=model_id)
        ok, reason = modal_be.is_available()
        if ok:
            logger.info("VLM auto-selected modal_endpoint: %s", reason)
            return modal_be

    candidate_models = (
        [model_id]
        if model_id is not None
        else [DEFAULT_LOCAL_HF_MODEL, FAST_LOCAL_HF_MODEL, LEGACY_LOCAL_HF_MODEL]
    )
    last_reason = ""
    for cand_model in candidate_models:
        hf = HFLocalVLMBackend(
            model_id=cand_model,
            quantization=quantization,
            allow_download=bool(allow_hf_download),
        )
        ok, reason = hf.is_available()
        if ok:
            logger.info("VLM auto-selected hf_local: %s", reason)
            return hf
        last_reason = reason
    logger.info("VLM hf_local skipped in auto mode (%s); using transparent local_parser.", last_reason)
    return LocalRuleParserBackend()
