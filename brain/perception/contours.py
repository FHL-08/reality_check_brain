"""Oriented image evidence for visible CAD outlines, including a learned clutter component."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates


def gradients(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.stack([cv2.Scharr(gray, cv2.CV_32F, 1, 0), cv2.Scharr(gray, cv2.CV_32F, 0, 1)])


def arm_outline(depth, K, T):
    mask = (depth > 0).astype(np.uint8)
    outline = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    outline[[0, -1]] = 0
    outline[:, [0, -1]] = 0
    y, x = np.nonzero(outline)
    take = np.linspace(0, len(x), min(96, len(x)), endpoint=False, dtype=int)
    y, x = y[take], x[take]
    uv = np.column_stack([x, y])
    smooth = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 1)
    n = -np.column_stack(
        [cv2.Scharr(smooth, cv2.CV_32F, 1, 0)[y, x], cv2.Scharr(smooth, cv2.CV_32F, 0, 1)[y, x]]
    )
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), np.finfo(float).eps)
    pc = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T * depth[y, x, None]
    return pc @ T[:3, :3].T + T[:3, 3], uv, n


def peaks(grad, uv, normals, radius):
    """Search along the rendered normal. Tangential RGB edges have zero ideal response."""
    offsets = np.arange(-radius, radius + 1)
    xy = uv[:, None, :] + normals[:, None, :] * offsets[None, :, None]
    coords = xy.transpose(2, 0, 1)[::-1]
    gx, gy = (map_coordinates(g, coords, order=1, mode="constant", cval=0) for g in grad)
    dot = gx * normals[:, :1] + gy * normals[:, 1:]
    response = dot**2 / np.maximum(1, np.hypot(gx, gy))
    idx = response.argmax(axis=1)
    rows = np.arange(len(uv))
    strength = response[rows, idx]
    concentration = strength / np.maximum(1, response.sum(1))
    return xy[rows, idx], concentration


def support_points(vertices, T, K, n=None):
    """Sample the external CAD silhouette in uniformly spaced image-normal directions."""
    pc = vertices @ T[:3, :3].T + T[:3, 3]
    if np.any(pc[:, 2] <= 0):
        return None
    uv = (pc @ K.T)[:, :2] / pc[:, 2:]
    if n is None:
        # Bound the circular sagitta by half a rectified pixel. The diagonal is a
        # conservative image diameter. More distant/smaller parts need fewer normals.
        radius = np.linalg.norm(np.ptp(uv, axis=0)) / 2
        n = max(3, int(np.ceil(np.pi / np.arccos(np.clip(1 - 0.5 / max(radius, 0.5), -1, 1)))))
    angle = 2 * np.pi * np.arange(n) / n
    normals = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    ids = (uv @ normals.T).argmax(axis=0)
    return vertices[ids], uv[ids], normals
