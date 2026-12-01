"""Ingestion helpers: exposure-time state alignment and the stored-frame pixel convention."""

from __future__ import annotations

import numpy as np


def interpolate_state(times, states, exposure):
    times = np.asarray(times, dtype=float)
    states = np.asarray(states, dtype=float)
    if times.ndim != 1 or states.ndim != 2 or len(times) != len(states) or len(times) < 2 or not np.isfinite(times).all() or not np.isfinite(states).all() or not np.all(np.diff(times) > 0):
        raise ValueError('expected strictly increasing measured state samples')
    if not np.isfinite(exposure) or not times[0] <= exposure <= times[-1]:
        raise ValueError('camera exposure outside measured state coverage')
    return np.array([np.interp(exposure, times, column) for column in states.T])


def stored_intrinsics(frame):
    """K of a stored simulator frame in OpenCV pixel centres, the Exposure convention.

    New captures record pixel_origin. Older Kit frames report the principal point exactly at
    (W/2, H/2) in pixel-edge coordinates (parity.json: +0.5 px against the MuJoCo twin) and shift by
    half a pixel; MuJoCo frames are written at ((W-1)/2, (H-1)/2). Anything else is refused.
    """
    K = np.array(frame["K"], dtype=float)
    if "pixel_origin" in frame:
        if str(frame["pixel_origin"]) != "opencv_centre":
            raise ValueError(f"unsupported pixel origin {frame['pixel_origin']}")
        return K
    if np.allclose(K[:2, 2], [320.0, 180.0], atol=1e-6):
        K[:2, 2] -= 0.5
        return K
    if np.allclose(K[:2, 2], [319.5, 179.5], atol=1e-6):
        return K
    raise ValueError("stored frame has no recognised pixel convention")
