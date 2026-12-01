"""Monocular optical-axis depth from ByteDance DA3METRIC-LARGE (Apache-2.0)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL = "depth-anything/DA3METRIC-LARGE"
REVISION = "4010e39f3634a45bc60553321fb49fb760bd594e"


class MetricDepth:
    """Use the official net and pixel preprocessing without importing the 3D exporters."""

    def __init__(self, weights: Path, device: str = "cuda"):
        import torch
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from safetensors.torch import load_file

        self.device = torch.device(device)
        self.processor = InputProcessor()
        self.model = create_object(load_config(MODEL_REGISTRY["da3metric-large"]))
        state = load_file(str(weights))
        self.model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        self.model.eval().to(self.device)

    def predict(self, rgb: np.ndarray, K: np.ndarray) -> np.ndarray:
        import torch

        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("expected rectified uint8 RGB")
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("invalid camera intrinsics")
        images, _, intr = self.processor([rgb], intrinsics=K[None], process_res_method="upper_bound_resize")
        # The upstream README's focal / 300 uses the network's pixel grid.
        focal_px = float((intr[0, 0, 0] + intr[0, 1, 1]) / 2)
        with torch.inference_mode():
            output = self.model(images[None].to(self.device)).depth[0, 0]
            z = output.float().cpu().numpy() * (focal_px / 300)
        if z.ndim != 2 or not np.isfinite(z).all() or np.any(z <= 0):
            raise ValueError("DA3 returned invalid depth")
        return cv2.resize(z, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
