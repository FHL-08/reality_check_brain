"""Camera intrinsics, extrinsics, offline Deltille/checkerboard hand-eye calibration, and tag-free rig.

References:
- Ha et al., "Deltille Grids for Geometric Camera Calibration", ICCV 2017 (`deltille/detector`).
- Tsai & Lenz, "A New Technique for Fully Autonomous and Efficient 3D Robotics Hand/Eye Calibration", 1989.

Competition constraint (`apriltags_allowed: bool = False`):
- All geometric calibration (intrinsics `K, dist`, static eye-to-hand overhead extrinsic
  `T_world_cam_overhead`, and eye-in-hand wrist extrinsic `T_tool0_cam_wrist`) is performed
  OFFLINE using a physical deltille or checkerboard target.
- During live online execution with `apriltags_allowed=False`, zero fiducial tags (AprilTags /
  ArUco) are ever queried: overhead world projection uses calibrated `T_world_cam_overhead`,
  and wrist camera world projection uses live UR12e forward kinematics
  `T_world_cam_wrist(q) = T_world_tool0(q) @ T_tool0_cam_wrist`.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from brain.types import PoseSE3
from sim.config import DEFAULT_SCENE_CFG, SceneConfig

# OpenGL camera (+X right, +Y up, -Z forward) <-> OpenCV optical (+X right, +Y down, +Z forward)
R_GL_TO_CV = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics in OpenCV optical convention (+X right, +Y down, +Z forward)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))

    def __post_init__(self) -> None:
        self.width = int(self.width)
        self.height = int(self.height)
        self.fx = float(self.fx)
        self.fy = float(self.fy)
        self.cx = float(self.cx)
        self.cy = float(self.cy)
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1)
        if self.dist_coeffs.size < 5:
            padded = np.zeros(5, dtype=np.float64)
            padded[: self.dist_coeffs.size] = self.dist_coeffs
            self.dist_coeffs = padded

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def fov_y_deg(self) -> float:
        return float(math.degrees(2.0 * math.atan(self.height / (2.0 * self.fy))))

    @property
    def fov_x_deg(self) -> float:
        return float(math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx))))

    @classmethod
    def from_focal_aperture(
        cls,
        width: int,
        height: int,
        focal_length_mm: float,
        horizontal_aperture_mm: float,
    ) -> CameraIntrinsics:
        """Compute pinhole intrinsics from physical lens focal length and sensor horizontal aperture."""
        fx = float(width) * (float(focal_length_mm) / float(horizontal_aperture_mm))
        fy = fx  # square pixels
        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=(width - 1) * 0.5,
            cy=(height - 1) * 0.5,
        )

    @classmethod
    def from_fov_y(cls, width: int, height: int, fov_y_deg: float) -> CameraIntrinsics:
        """Compute pinhole intrinsics matching an OpenGL perspective vertical FoV."""
        fy = (float(height) * 0.5) / math.tan(math.radians(float(fov_y_deg)) * 0.5)
        fx = fy
        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=(width - 1) * 0.5,
            cy=(height - 1) * 0.5,
        )

    def project(self, pts_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project camera-frame 3D points (N, 3) -> pixel coordinates (N, 2) and valid mask (N,)."""
        pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
        z = pts[:, 2]
        valid = z > 1e-4
        inv_z = np.where(valid, 1.0 / np.maximum(z, 1e-6), 0.0)
        u = self.fx * (pts[:, 0] * inv_z) + self.cx
        v = self.fy * (pts[:, 1] * inv_z) + self.cy
        uv = np.column_stack([u, v])
        valid = valid & (u >= 0.0) & (u < self.width) & (v >= 0.0) & (v < self.height)
        return uv, valid

    def unproject(
        self,
        depth_m: np.ndarray,
        mask: np.ndarray | None = None,
        stride: int = 1,
        max_depth_m: float = 4.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Backproject metric depth image (H, W) into camera-frame 3D points.

        Returns `(pts_cam (N, 3), ys (N,), xs (N,))`.
        """
        h, w = depth_m.shape[:2]
        if stride > 1:
            ys_grid = np.arange(0, h, stride, dtype=np.int32)
            xs_grid = np.arange(0, w, stride, dtype=np.int32)
            yy, xx = np.meshgrid(ys_grid, xs_grid, indexing="ij")
            d = depth_m[yy, xx]
            valid = np.isfinite(d) & (d > 0.01) & (d < max_depth_m)
            if mask is not None:
                valid &= mask[yy, xx].astype(bool)
            ys = yy[valid]
            xs = xx[valid]
            z = d[valid].astype(np.float64)
        else:
            valid = np.isfinite(depth_m) & (depth_m > 0.01) & (depth_m < max_depth_m)
            if mask is not None:
                valid &= mask.astype(bool)
            ys, xs = np.nonzero(valid)
            z = depth_m[ys, xs].astype(np.float64)

        x = (xs.astype(np.float64) - self.cx) * z / self.fx
        y = (ys.astype(np.float64) - self.cy) * z / self.fy
        return np.column_stack([x, y, z]), ys, xs

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist_coeffs": [float(v) for v in self.dist_coeffs],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CameraIntrinsics:
        return cls(
            width=int(d["width"]),
            height=int(d["height"]),
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            dist_coeffs=np.asarray(d.get("dist_coeffs", [0.0] * 5), dtype=np.float64),
        )


def fit_plane_ransac(
    pts: np.ndarray,
    dist_thresh_m: float = 0.0020,
    n_iters: int = 50,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Fit a dominant 3D plane `n . p + d = 0` (`||n|| = 1`) via fast deterministic RANSAC + SVD refit.

    Returns `(normal (3,), offset d, inlier_ratio)`. Completely color- and lighting-invariant.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    n_pts = len(arr)
    if n_pts < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), -0.0025, 0.0

    # Subsample for ultra-fast (<0.5 ms) RANSAC scoring when cloud is dense
    if n_pts > 1500:
        idx_sub = np.linspace(0, n_pts - 1, 1500, dtype=np.int32)
        sub = arr[idx_sub]
    else:
        sub = arr

    rng = np.random.default_rng(seed)
    m = len(sub)
    best_inliers = None
    best_count = 0

    for _ in range(n_iters):
        tri = rng.choice(m, size=3, replace=False)
        p0, p1, p2 = sub[tri[0]], sub[tri[1]], sub[tri[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-8:
            continue
        normal /= norm_len
        d = -float(np.dot(normal, p0))
        dists = np.abs(sub @ normal + d)
        inliers = dists <= dist_thresh_m
        cnt = int(np.sum(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
            if cnt > 0.88 * m:
                break

    if best_inliers is None or best_count < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), -float(np.median(arr[:, 2])), 0.0

    # Least-squares SVD plane refit on all RANSAC inliers
    inlier_pts = sub[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal /= np.linalg.norm(normal) + 1e-12
    d = -float(np.dot(normal, centroid))
    inlier_ratio = float(best_count) / float(m)
    return normal, d, inlier_ratio


def look_at_extrinsics_cv(
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (-1.0, 0.0, 0.0),
) -> PoseSE3:
    """Compute camera-to-world `PoseSE3` in OpenCV optical convention (+X right, +Y down, +Z forward)."""
    e = np.asarray(eye, dtype=np.float64).reshape(3)
    t = np.asarray(target, dtype=np.float64).reshape(3)
    u = np.asarray(up, dtype=np.float64).reshape(3)
    z_axis = t - e
    z_axis /= np.linalg.norm(z_axis) + 1e-12
    x_axis = np.cross(z_axis, u)
    if np.linalg.norm(x_axis) < 1e-6:
        u_alt = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_axis = np.cross(z_axis, u_alt)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis) + 1e-12
    R_world_cam_cv = np.column_stack([x_axis, y_axis, z_axis])
    return PoseSE3.from_pos_rot(e, R_world_cam_cv)


def cv_extrinsics_to_gl_view_matrix(T_world_cam_cv: PoseSE3) -> list[float]:
    """Convert OpenCV camera-to-world pose into a 16-float column-major OpenGL view matrix for PyBullet."""
    R_world_cv = T_world_cam_cv.rot_matrix()
    R_world_gl = R_world_cv @ R_GL_TO_CV
    t_world = T_world_cam_cv.pos
    T_gl_world = np.eye(4, dtype=np.float64)
    T_gl_world[:3, :3] = R_world_gl.T
    T_gl_world[:3, 3] = -(R_world_gl.T @ t_world)
    # PyBullet expects column-major flattened 4x4 matrix
    return T_gl_world.T.reshape(-1).tolist()


@dataclass(frozen=True)
class DeltilleTargetSpec:
    """Specification for an offline geometric calibration board (triangular deltille or checkerboard)."""

    pattern: Literal["deltille", "checkerboard"] = "deltille"
    rows: int = 5  # inner vertex rows
    cols: int = 7  # inner vertex cols
    square_size_m: float = 0.030  # edge length of each triangle or square (m)

    def object_points_3d(self) -> np.ndarray:
        """Return (N, 3) 3D corner coordinates in the board frame (Z = 0, origin at board center)."""
        pts = []
        if self.pattern == "deltille":
            # Regular triangular lattice (Ha et al. ICCV 2017): 60-deg basis vectors
            a = self.square_size_m
            dy = a * math.sqrt(3.0) * 0.5
            for r in range(self.rows):
                x_shift = 0.5 * a if (r % 2 == 1) else 0.0
                for c in range(self.cols):
                    pts.append([c * a + x_shift, r * dy, 0.0])
        else:
            a = self.square_size_m
            for r in range(self.rows):
                for c in range(self.cols):
                    pts.append([c * a, r * a, 0.0])
        arr = np.asarray(pts, dtype=np.float64)
        arr[:, 0] -= 0.5 * (arr[:, 0].min() + arr[:, 0].max())
        arr[:, 1] -= 0.5 * (arr[:, 1].min() + arr[:, 1].max())
        return arr


@dataclass
class CalibrationResult:
    """Output summary of an offline intrinsic / extrinsic / hand-eye calibration run."""

    success: bool
    reprojection_err_px: float
    num_corners: int
    method: str
    T_world_cam: PoseSE3 | None = None
    T_ee_cam: PoseSE3 | None = None
    intrinsics: CameraIntrinsics | None = None
    details: dict[str, Any] = field(default_factory=dict)


class DeltilleCalibrator:
    """Offline camera intrinsics, overhead eye-to-hand, and wrist eye-in-hand calibrator.

    Supports:
    1. External C++ `deltille` binary (`deltille/detector`) when `DELTILLE_BIN` is set/on PATH.
    2. Pure Python/OpenCV triangular deltille monkey-saddle vertex detector (Ha et al. ICCV 2017)
       and sub-pixel checkerboard detector (`cv2.findChessboardCornersSB`).
    3. `cv2.solvePnPRansac` + LM refinement for static eye-to-hand overhead extrinsics.
    4. Tsai-Lenz `cv2.calibrateHandEye` for eye-in-hand UR12e wrist camera extrinsics.
    """

    def __init__(self, deltille_bin: str | None = None) -> None:
        self.deltille_bin = deltille_bin or os.environ.get("DELTILLE_BIN") or shutil.which("deltille_detector")

    @staticmethod
    def render_synthetic_board(
        spec: DeltilleTargetSpec,
        px_per_cell: int = 48,
        margin_px: int = 48,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render a crisp high-contrast calibration pattern image + exact pixel coordinates of corners."""
        if spec.pattern == "checkerboard":
            n_sq_x = spec.cols + 1
            n_sq_y = spec.rows + 1
            w = n_sq_x * px_per_cell + 2 * margin_px
            h = n_sq_y * px_per_cell + 2 * margin_px
            img = np.full((h, w), 245, dtype=np.uint8)
            for r in range(n_sq_y):
                for c in range(n_sq_x):
                    val = 18 if ((r + c) % 2 == 0) else 242
                    y0 = margin_px + r * px_per_cell
                    x0 = margin_px + c * px_per_cell
                    img[y0 : y0 + px_per_cell, x0 : x0 + px_per_cell] = val
            corners = []
            for r in range(spec.rows):
                for c in range(spec.cols):
                    corners.append([margin_px + (c + 1) * px_per_cell, margin_px + (r + 1) * px_per_cell])
            return img, np.asarray(corners, dtype=np.float64)

        # Regular triangular deltille grid (alternating black/white equilateral triangles)
        dy = px_per_cell * math.sqrt(3.0) * 0.5
        n_rows_cells = spec.rows + 1
        n_cols_cells = spec.cols + 1
        w = int(math.ceil((n_cols_cells + 1.0) * px_per_cell + 2 * margin_px))
        h = int(math.ceil(n_rows_cells * dy + 2 * margin_px))
        img = np.full((h, w), 245, dtype=np.uint8)

        def _vtx(r: int, c: int) -> tuple[int, int]:
            x = margin_px + (c + (0.5 if (r % 2 == 1) else 0.0)) * px_per_cell
            y = margin_px + r * dy
            return (int(round(x)), int(round(y)))

        for r in range(n_rows_cells):
            for c in range(n_cols_cells):
                if r % 2 == 0:
                    p00 = _vtx(r, c)
                    p01 = _vtx(r, c + 1)
                    p10 = _vtx(r + 1, c)
                    p1m = _vtx(r + 1, c - 1) if c > 0 else None
                    # Down-pointing triangle (black)
                    cv2.fillConvexPoly(img, np.array([p00, p01, p10], dtype=np.int32), 18)
                    # Up-pointing triangle (white -> leave background)
                    if p1m is not None:
                        cv2.fillConvexPoly(img, np.array([p00, p10, p1m], dtype=np.int32), 242)
                else:
                    p00 = _vtx(r, c)
                    p01 = _vtx(r, c + 1)
                    p10 = _vtx(r + 1, c)
                    p11 = _vtx(r + 1, c + 1)
                    cv2.fillConvexPoly(img, np.array([p00, p01, p11], dtype=np.int32), 18)
                    cv2.fillConvexPoly(img, np.array([p00, p11, p10], dtype=np.int32), 242)

        corners = []
        for r in range(1, spec.rows + 1):
            for c in range(1, spec.cols + 1):
                x = margin_px + (c + (0.5 if (r % 2 == 1) else 0.0)) * px_per_cell
                y = margin_px + r * dy
                corners.append([x, y])
        return img, np.asarray(corners, dtype=np.float64)

    def detect_corners(
        self,
        image: np.ndarray,
        spec: DeltilleTargetSpec,
    ) -> tuple[bool, np.ndarray]:
        """Detect sub-pixel calibration corners for either a checkerboard or deltille target."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)

        if spec.pattern == "checkerboard":
            pattern_size = (spec.cols, spec.rows)
            found, corners = cv2.findChessboardCornersSB(
                gray, pattern_size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
            )
            if not found:
                found, corners = cv2.findChessboardCorners(
                    gray,
                    pattern_size,
                    flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
                )
                if found and corners is not None:
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
                    corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria)
            if not found or corners is None:
                return False, np.empty((0, 2), dtype=np.float64)
            return True, corners.reshape(-1, 2).astype(np.float64)

        # Deltille pattern detection: try external C++ binary if installed, else monkey-saddle detector
        if self.deltille_bin is not None:
            ok, pts = self._run_external_deltille_bin(gray, spec)
            if ok:
                return True, pts
        return self._detect_deltille_monkey_saddle(gray, spec)

    def _run_external_deltille_bin(
        self,
        gray: np.ndarray,
        spec: DeltilleTargetSpec,
    ) -> tuple[bool, np.ndarray]:
        """Invoke compiled `deltille/detector` CLI binary if present on system."""
        import tempfile

        try:
            with tempfile.TemporaryDirectory() as td:
                img_path = Path(td) / "board.png"
                out_path = Path(td) / "corners.txt"
                cv2.imwrite(str(img_path), gray)
                proc = subprocess.run(
                    [str(self.deltille_bin), str(img_path), str(out_path)],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode == 0 and out_path.exists():
                    pts = np.loadtxt(out_path, dtype=np.float64).reshape(-1, 2)
                    if len(pts) == spec.rows * spec.cols:
                        return True, pts
        except Exception:
            pass
        return False, np.empty((0, 2), dtype=np.float64)

    @staticmethod
    def _detect_deltille_monkey_saddle(
        gray: np.ndarray,
        spec: DeltilleTargetSpec,
    ) -> tuple[bool, np.ndarray]:
        """Detect triangular deltille 6-way vertices via Ha et al. (ICCV 2017) 3-fold symmetry response.

        At a deltille vertex, six alternating black/white 60-degree wedges meet (a monkey saddle
        `Re((x + i y)^3)` = `x^3 - 3 x y^2`). Sampling intensity on a ring of radius `r` around each
        pixel produces a strong 3rd angular harmonic (`cos(3 theta)`, `sin(3 theta)`) and near-zero
        1st/2nd harmonics, which uniquely separates deltille vertices from edges and standard corners.
        """
        img = cv2.GaussianBlur(gray.astype(np.float32) / 255.0, (0, 0), 1.4)
        h, w = img.shape
        n_expected = spec.rows * spec.cols

        # Build steerable 3rd-harmonic annular filter kernel (radius ~7 px)
        r_px = 7
        yy, xx = np.mgrid[-r_px : r_px + 1, -r_px : r_px + 1].astype(np.float32)
        rad = np.hypot(xx, yy)
        ring = np.exp(-0.5 * ((rad - (r_px * 0.72)) / 1.8) ** 2)
        ring /= np.sum(ring) + 1e-8
        theta = np.arctan2(yy, xx)
        k_cos3 = ring * np.cos(3.0 * theta)
        k_sin3 = ring * np.sin(3.0 * theta)
        k_cos1 = ring * np.cos(theta)
        k_sin1 = ring * np.sin(theta)
        k_cos2 = ring * np.cos(2.0 * theta)
        k_sin2 = ring * np.sin(2.0 * theta)

        c3 = cv2.filter2D(img, cv2.CV_32F, k_cos3)
        s3 = cv2.filter2D(img, cv2.CV_32F, k_sin3)
        c1 = cv2.filter2D(img, cv2.CV_32F, k_cos1)
        s1 = cv2.filter2D(img, cv2.CV_32F, k_sin1)
        c2 = cv2.filter2D(img, cv2.CV_32F, k_cos2)
        s2 = cv2.filter2D(img, cv2.CV_32F, k_sin2)

        mag3 = np.hypot(c3, s3)
        mag12 = np.hypot(c1, s1) + np.hypot(c2, s2)
        # Monkey-saddle score: strong 3rd harmonic, suppressed 1st/2nd harmonics
        score = np.maximum(0.0, mag3 - 0.55 * mag12)
        # Zero out image border where ring filter wraps
        border = r_px + 4
        score[:border, :] = 0.0
        score[-border:, :] = 0.0
        score[:, :border] = 0.0
        score[:, -border:] = 0.0

        # Non-maximum suppression with window ~15x15
        dil = cv2.dilate(score, np.ones((15, 15), np.uint8))
        max_val = float(score.max())
        if max_val < 0.03:
            return False, np.empty((0, 2), dtype=np.float64)

        peaks = (score == dil) & (score > 0.42 * max_val)
        py, px = np.nonzero(peaks)
        if len(px) < n_expected:
            return False, np.empty((0, 2), dtype=np.float64)

        # Keep top N peaks if spurious outer vertices were also detected, or filter inner lattice
        # Sub-pixel quadratic refinement on the 3x3 score neighborhood
        refined = []
        for y, x in zip(py, px):
            patch = score[y - 1 : y + 2, x - 1 : x + 2]
            dx_num = 0.5 * (patch[1, 2] - patch[1, 0])
            dx_den = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
            dy_num = 0.5 * (patch[2, 1] - patch[0, 1])
            dy_den = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
            ox = float(np.clip(-dx_num / dx_den, -0.5, 0.5)) if abs(dx_den) > 1e-6 else 0.0
            oy = float(np.clip(-dy_num / dy_den, -0.5, 0.5)) if abs(dy_den) > 1e-6 else 0.0
            refined.append((float(x + ox), float(y + oy), float(score[y, x])))

        refined.sort(key=lambda t: t[2], reverse=True)
        # Keep the strongest candidates, then sort into row-major order
        pts = np.array([[t[0], t[1]] for t in refined[:n_expected]], dtype=np.float64)
        # Cluster into rows by y coordinate
        order_y = np.argsort(pts[:, 1])
        pts_sorted = pts[order_y]
        rows_out = []
        for r in range(spec.rows):
            row_pts = pts_sorted[r * spec.cols : (r + 1) * spec.cols]
            row_pts = row_pts[np.argsort(row_pts[:, 0])]
            rows_out.append(row_pts)
        ordered = np.vstack(rows_out)
        return True, ordered

    def calibrate_intrinsics(
        self,
        images: Sequence[np.ndarray],
        spec: DeltilleTargetSpec,
    ) -> CalibrationResult:
        """Estimate pinhole intrinsics + distortion from multiple views of a calibration board."""
        obj_pts_single = spec.object_points_3d().astype(np.float32)
        obj_points: list[np.ndarray] = []
        img_points: list[np.ndarray] = []
        img_size: tuple[int, int] | None = None

        for im in images:
            h, w = im.shape[:2]
            img_size = (w, h)
            ok, corners = self.detect_corners(im, spec)
            if ok and len(corners) == len(obj_pts_single):
                obj_points.append(obj_pts_single)
                img_points.append(corners.astype(np.float32).reshape(-1, 1, 2))

        if len(obj_points) < 3 or img_size is None:
            return CalibrationResult(
                success=False,
                reprojection_err_px=float("inf"),
                num_corners=0,
                method=f"{spec.pattern}_intrinsics",
                details={"views_detected": len(obj_points)},
            )

        rms, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
        intr = CameraIntrinsics(
            width=img_size[0],
            height=img_size[1],
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            dist_coeffs=dist.reshape(-1)[:5],
        )
        return CalibrationResult(
            success=True,
            reprojection_err_px=float(rms),
            num_corners=int(len(obj_points) * len(obj_pts_single)),
            method=f"{spec.pattern}_intrinsics",
            intrinsics=intr,
            details={"views_detected": len(obj_points)},
        )

    def calibrate_overhead_extrinsics(
        self,
        image: np.ndarray,
        intrinsics: CameraIntrinsics,
        spec: DeltilleTargetSpec,
        T_world_target: PoseSE3 | None = None,
    ) -> CalibrationResult:
        """Solve static overhead camera pose `T_world_cam` via PnP-RANSAC + LM on an offline board capture."""
        ok, corners = self.detect_corners(image, spec)
        if not ok:
            return CalibrationResult(
                success=False,
                reprojection_err_px=float("inf"),
                num_corners=0,
                method=f"{spec.pattern}_pnp",
            )
        return self.solve_pnp_extrinsics(
            obj_points_target=spec.object_points_3d(),
            img_points_px=corners,
            intrinsics=intrinsics,
            T_world_target=T_world_target,
            method=f"{spec.pattern}_pnp",
        )

    @staticmethod
    def solve_pnp_extrinsics(
        obj_points_target: np.ndarray,
        img_points_px: np.ndarray,
        intrinsics: CameraIntrinsics,
        T_world_target: PoseSE3 | None = None,
        method: str = "deltille_pnp",
    ) -> CalibrationResult:
        """Compute `T_world_cam` from 3D target-frame points and 2D detected image corners."""
        obj_pts = np.asarray(obj_points_target, dtype=np.float64).reshape(-1, 3)
        img_pts = np.asarray(img_points_px, dtype=np.float64).reshape(-1, 2)
        if len(obj_pts) < 4:
            return CalibrationResult(False, float("inf"), len(obj_pts), method)

        is_planar = bool(np.ptp(obj_pts[:, 2]) < 1e-6)
        ok = False
        rvec = None
        tvec = None

        if is_planar and hasattr(cv2, "SOLVEPNP_IPPE"):
            # IPPE (Collins & Bartoli) is optimal for planar calibration boards viewed near fronto-parallel
            n_sol, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
                obj_pts,
                img_pts,
                intrinsics.K,
                intrinsics.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE,
            )
            if n_sol > 0:
                # Pick lowest-error physically valid solution (target in front of camera: tz > 0)
                best_idx = 0
                best_err = float("inf")
                for i in range(n_sol):
                    tz = float(tvecs[i][2, 0])
                    err_i = float(reproj_errs[i][0]) if reproj_errs is not None else 0.0
                    if tz > 0.0 and err_i < best_err:
                        best_err = err_i
                        best_idx = i
                rvec, tvec = rvecs[best_idx], tvecs[best_idx]
                ok = True

        if not ok:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_pts,
                img_pts,
                intrinsics.K,
                intrinsics.dist_coeffs,
                iterationsCount=200,
                reprojectionError=3.0,
                flags=cv2.SOLVEPNP_SQPNP if hasattr(cv2, "SOLVEPNP_SQPNP") else cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts, img_pts, intrinsics.K, intrinsics.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
                )
                if not ok:
                    return CalibrationResult(False, float("inf"), len(obj_pts), method)
            else:
                inlier_idx = inliers.reshape(-1) if inliers is not None and len(inliers) >= 4 else np.arange(len(obj_pts))
                rvec, tvec = cv2.solvePnPRefineLM(
                    obj_pts[inlier_idx],
                    img_pts[inlier_idx],
                    intrinsics.K,
                    intrinsics.dist_coeffs,
                    rvec,
                    tvec,
                )
        else:
            rvec, tvec = cv2.solvePnPRefineLM(
                obj_pts,
                img_pts,
                intrinsics.K,
                intrinsics.dist_coeffs,
                rvec,
                tvec,
            )

        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, intrinsics.K, intrinsics.dist_coeffs)
        err_px = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))

        R_cam_target, _ = cv2.Rodrigues(rvec)
        T_cam_target = PoseSE3.from_pos_rot(tvec.reshape(3), R_cam_target)
        T_target_cam = T_cam_target.inverse()
        T_world_t = T_world_target if T_world_target is not None else PoseSE3.identity()
        T_world_cam = T_world_t @ T_target_cam

        return CalibrationResult(
            success=True,
            reprojection_err_px=err_px,
            num_corners=len(obj_pts),
            method=method,
            T_world_cam=T_world_cam,
        )

    @staticmethod
    def calibrate_hand_eye_wrist(
        T_base_ee_list: Sequence[PoseSE3],
        T_cam_target_list: Sequence[PoseSE3],
        method: int = cv2.CALIB_HAND_EYE_TSAI,
    ) -> CalibrationResult:
        """Solve eye-in-hand `T_ee_cam` (wrist camera wrt tool0/EE) via Tsai-Lenz (`AX = XB`)."""
        if len(T_base_ee_list) != len(T_cam_target_list) or len(T_base_ee_list) < 3:
            return CalibrationResult(
                success=False,
                reprojection_err_px=float("inf"),
                num_corners=len(T_base_ee_list),
                method="tsai_lenz_hand_eye",
            )

        R_g2b = [pose.rot_matrix() for pose in T_base_ee_list]
        t_g2b = [pose.pos.reshape(3, 1) for pose in T_base_ee_list]
        R_t2c = [pose.rot_matrix() for pose in T_cam_target_list]
        t_t2c = [pose.pos.reshape(3, 1) for pose in T_cam_target_list]

        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_g2b, t_g2b, R_t2c, t_t2c, method=method
        )
        T_ee_cam = PoseSE3.from_pos_rot(t_cam2gripper.reshape(3), R_cam2gripper)

        # Evaluate loop-closure consistency across all pose pairs (target pose in base frame should be constant)
        T_base_target_est = [
            T_base_ee @ T_ee_cam @ T_cam_t
            for T_base_ee, T_cam_t in zip(T_base_ee_list, T_cam_target_list)
        ]
        positions = np.array([t.pos for t in T_base_target_est], dtype=np.float64)
        pos_std_m = float(np.linalg.norm(np.std(positions, axis=0)))

        return CalibrationResult(
            success=True,
            reprojection_err_px=pos_std_m * 1000.0,  # consistency metric in mm
            num_corners=len(T_base_ee_list),
            method="tsai_lenz_hand_eye",
            T_ee_cam=T_ee_cam,
            details={"target_pos_consistency_mm": pos_std_m * 1000.0},
        )


@dataclass
class MultiCameraRig:
    """Calibrated 3-camera competition rig (`left`, `right`, `wrist`) + legacy overhead reference."""

    overhead_intrinsics: CameraIntrinsics
    overhead_extrinsics: PoseSE3  # T_world_cam_overhead (OpenCV optical convention)
    wrist_intrinsics: CameraIntrinsics
    T_tool0_wrist_cam: PoseSE3  # calibrated eye-in-hand extrinsic (OpenCV optical convention)
    left_intrinsics: CameraIntrinsics | None = None
    left_extrinsics: PoseSE3 | None = None  # T_world_cam_left (-Y side camera)
    right_intrinsics: CameraIntrinsics | None = None
    right_extrinsics: PoseSE3 | None = None  # T_world_cam_right (+Y side camera)
    table_plane_z: float = 0.0025  # top surface of green felt mat in world frame (m)
    table_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    mat_half_extents_xy: tuple[float, float] = (0.28, 0.45)
    apriltags_allowed: bool = False  # strict competition default: 100% tag-free online!

    def __post_init__(self) -> None:
        n = np.asarray(self.table_normal, dtype=np.float64).reshape(3)
        self.table_normal = n / (np.linalg.norm(n) + 1e-12)
        self.apriltags_allowed = bool(self.apriltags_allowed)
        # Populate calibrated left & right side cameras if omitted by legacy callers
        if self.left_intrinsics is None:
            self.left_intrinsics = CameraIntrinsics.from_fov_y(
                self.overhead_intrinsics.width, self.overhead_intrinsics.height, fov_y_deg=50.0
            )
        if self.left_extrinsics is None:
            lc = DEFAULT_SCENE_CFG.left_cam
            self.left_extrinsics = look_at_extrinsics_cv(eye=lc.pos, target=lc.target, up=(0.0, 0.0, 1.0))
        if self.right_intrinsics is None:
            self.right_intrinsics = CameraIntrinsics.from_fov_y(
                self.overhead_intrinsics.width, self.overhead_intrinsics.height, fov_y_deg=50.0
            )
        if self.right_extrinsics is None:
            rc = DEFAULT_SCENE_CFG.right_cam
            self.right_extrinsics = look_at_extrinsics_cv(eye=rc.pos, target=rc.target, up=(0.0, 0.0, 1.0))

    @classmethod
    def default_ur12e_rig(
        cls,
        cfg: SceneConfig = DEFAULT_SCENE_CFG,
        overhead_res: tuple[int, int] = (640, 480),
        wrist_res: tuple[int, int] = (320, 240),
        side_res: tuple[int, int] | None = None,
        apriltags_allowed: bool = False,
    ) -> MultiCameraRig:
        """Build calibrated 3-camera (`left`, `right`, `wrist`) + overhead rig matching `sim/config.py`."""
        oc = cfg.overhead_cam
        overhead_intr = CameraIntrinsics.from_fov_y(overhead_res[0], overhead_res[1], fov_y_deg=48.0)
        overhead_ext = look_at_extrinsics_cv(eye=oc.pos, target=oc.target, up=(-1.0, 0.0, 0.0))

        s_res = side_res or overhead_res
        lc = cfg.left_cam
        rc = cfg.right_cam
        left_intr = CameraIntrinsics.from_fov_y(s_res[0], s_res[1], fov_y_deg=50.0)
        left_ext = look_at_extrinsics_cv(eye=lc.pos, target=lc.target, up=(0.0, 0.0, 1.0))
        right_intr = CameraIntrinsics.from_fov_y(s_res[0], s_res[1], fov_y_deg=50.0)
        right_ext = look_at_extrinsics_cv(eye=rc.pos, target=rc.target, up=(0.0, 0.0, 1.0))

        wrist_intr = CameraIntrinsics.from_fov_y(wrist_res[0], wrist_res[1], fov_y_deg=54.0)
        # Exact URDF offset `wrist_camera_optical_joint` relative to `tool0`: xyz=(0, -0.052, 0.024), +Z forward
        T_tool0_wrist = PoseSE3(
            pos=np.array([0.0, -0.052, 0.024], dtype=np.float64),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        )

        return cls(
            overhead_intrinsics=overhead_intr,
            overhead_extrinsics=overhead_ext,
            wrist_intrinsics=wrist_intr,
            T_tool0_wrist_cam=T_tool0_wrist,
            left_intrinsics=left_intr,
            left_extrinsics=left_ext,
            right_intrinsics=right_intr,
            right_extrinsics=right_ext,
            table_plane_z=cfg.table.mat_thickness,
            mat_half_extents_xy=(cfg.table.mat_size_x * 0.5, cfg.table.mat_size_y * 0.5),
            apriltags_allowed=apriltags_allowed,
        )

    def get_overhead_cam_pose_world(self) -> PoseSE3:
        """Return calibrated static overhead camera pose in world frame (zero tags queried)."""
        return self.overhead_extrinsics

    def get_left_cam_pose_world(self) -> PoseSE3:
        """Return calibrated static Left Side camera pose in world frame (zero tags queried)."""
        assert self.left_extrinsics is not None
        return self.left_extrinsics

    def get_right_cam_pose_world(self) -> PoseSE3:
        """Return calibrated static Right Side camera pose in world frame (zero tags queried)."""
        assert self.right_extrinsics is not None
        return self.right_extrinsics

    def with_camera_pose(
        self,
        overhead_extrinsics: PoseSE3 | None = None,
        T_tool0_wrist_cam: PoseSE3 | None = None,
        overhead_intrinsics: CameraIntrinsics | None = None,
        wrist_intrinsics: CameraIntrinsics | None = None,
        left_extrinsics: PoseSE3 | None = None,
        right_extrinsics: PoseSE3 | None = None,
    ) -> MultiCameraRig:
        """Return a new `MultiCameraRig` with per-run updated/perturbed camera poses or intrinsics."""
        return MultiCameraRig(
            overhead_intrinsics=overhead_intrinsics or self.overhead_intrinsics,
            overhead_extrinsics=overhead_extrinsics or self.overhead_extrinsics,
            wrist_intrinsics=wrist_intrinsics or self.wrist_intrinsics,
            T_tool0_wrist_cam=T_tool0_wrist_cam or self.T_tool0_wrist_cam,
            left_intrinsics=self.left_intrinsics,
            left_extrinsics=left_extrinsics or self.left_extrinsics,
            right_intrinsics=self.right_intrinsics,
            right_extrinsics=right_extrinsics or self.right_extrinsics,
            table_plane_z=self.table_plane_z,
            table_normal=self.table_normal.copy(),
            mat_half_extents_xy=self.mat_half_extents_xy,
            apriltags_allowed=self.apriltags_allowed,
        )

    def refine_overhead_extrinsics_from_table_plane(
        self,
        depth_m: np.ndarray,
        nominal_extrinsics: PoseSE3 | None = None,
        intrinsics: CameraIntrinsics | None = None,
        stride: int = 4,
    ) -> tuple[PoseSE3, dict[str, Any]]:
        """Tag-free online tilt + height correction from RANSAC tabletop plane fitting.

        Given a perturbed overhead camera pose (`±8 cm`, `±6 deg`), fits the dominant flat
        tabletop plane in camera coordinates via RANSAC and aligns its normal to world `+Z`
        at height `self.table_plane_z` (correcting pitch, roll, and Z height with zero tags!).
        """
        intr = intrinsics or self.overhead_intrinsics
        T_nom = nominal_extrinsics or self.overhead_extrinsics
        pts_cam, _, _ = intr.unproject(depth_m, stride=stride, max_depth_m=2.5)
        if len(pts_cam) < 50:
            return T_nom, {"refined": False, "reason": "too_few_points"}

        # Project using nominal extrinsics to focus RANSAC on the tabletop region
        pts_w_nom = T_nom.transform_point(pts_cam)
        hx, hy = self.mat_half_extents_xy
        near_table = (
            (np.abs(pts_w_nom[:, 0]) <= hx + 0.15)
            & (np.abs(pts_w_nom[:, 1]) <= hy + 0.15)
            & (np.abs(pts_w_nom[:, 2] - self.table_plane_z) <= 0.15)
        )
        cand_cam = pts_cam[near_table] if int(np.sum(near_table)) >= 40 else pts_cam
        n_cam, d_cam, inlier_ratio = fit_plane_ransac(cand_cam, dist_thresh_m=0.0025, n_iters=60)
        # Ensure plane normal points toward the camera (camera is above table, so n_cam . (-p) > 0 -> n_cam . p < 0)
        if float(np.dot(n_cam, np.mean(cand_cam, axis=0))) > 0.0:
            n_cam = -n_cam
            d_cam = -d_cam

        # Current nominal world-frame plane normal
        R_nom = T_nom.rot_matrix()
        n_world_nom = R_nom @ n_cam
        n_world_nom /= np.linalg.norm(n_world_nom) + 1e-12
        target_n = self.table_normal  # [0, 0, 1]

        # Shortest SO(3) rotation aligning n_world_nom -> target_n (corrects pitch/roll tilt!)
        v = np.cross(n_world_nom, target_n)
        s = float(np.linalg.norm(v))
        c = float(np.clip(np.dot(n_world_nom, target_n), -1.0, 1.0))
        if s > 1e-7:
            K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
            R_corr = np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))
        else:
            R_corr = np.eye(3, dtype=np.float64)

        R_ref = R_corr @ R_nom
        # Plane in cam frame: n_cam . p_cam + d_cam = 0 with n_cam pointing toward camera (n_cam . p_cam < 0),
        # so d_cam > 0 equals the exact perpendicular distance from camera origin to the tabletop plane!
        cam_height_above_plane = float(abs(d_cam))
        pos_ref = T_nom.pos.copy()
        pos_ref[2] = self.table_plane_z + cam_height_above_plane
        T_ref = PoseSE3.from_pos_rot(pos_ref, R_ref)

        tilt_corr_deg = float(math.degrees(math.acos(c)))
        dz_corr_mm = float((pos_ref[2] - T_nom.pos[2]) * 1000.0)
        return T_ref, {
            "refined": True,
            "tilt_corr_deg": tilt_corr_deg,
            "dz_corr_mm": dz_corr_mm,
            "inlier_ratio": float(inlier_ratio),
        }

    @staticmethod
    def refine_extrinsics_from_fk_correspondences(
        pts_cam: np.ndarray,
        pts_world_fk: np.ndarray,
    ) -> PoseSE3:
        """Full 6-DoF tag-free hand-eye extrinsic solve from matched 3D robot FK points in camera frame."""
        P = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
        Q = np.asarray(pts_world_fk, dtype=np.float64).reshape(-1, 3)
        if len(P) < 3 or len(P) != len(Q):
            raise ValueError("Need at least 3 matched 3D camera<->FK points")
        cP = np.mean(P, axis=0)
        cQ = np.mean(Q, axis=0)
        H = (P - cP).T @ (Q - cQ)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0.0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        t = cQ - R @ cP
        return PoseSE3.from_pos_rot(t, R)

    def get_wrist_cam_pose_world(
        self,
        T_world_tool0: PoseSE3 | None = None,
        T_world_wrist_optical: PoseSE3 | None = None,
    ) -> PoseSE3:
        """Return live wrist camera optical pose in world frame via UR12e FK (zero tags queried).

        Pass either `T_world_tool0` (preferred: applies calibrated `T_tool0_wrist_cam`) or the
        direct `wrist_camera_optical_frame` FK pose from URDF kinematics.
        """
        if T_world_wrist_optical is not None:
            return T_world_wrist_optical
        if T_world_tool0 is None:
            raise ValueError("Provide either T_world_tool0 or T_world_wrist_optical")
        return T_world_tool0 @ self.T_tool0_wrist_cam

    def detect_aruco_markers_if_allowed(self, rgb: np.ndarray) -> dict[int, np.ndarray]:
        """Optional ArUco detector strictly gated by `apriltags_allowed`.

        When `apriltags_allowed=False` (default competition mode), returns an empty dict without
        running any fiducial detector.
        """
        if not self.apriltags_allowed:
            return {}
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
        out: dict[int, np.ndarray] = {}
        if ids is not None:
            for c, mid in zip(corners, ids.reshape(-1)):
                out[int(mid)] = c.reshape(4, 2).astype(np.float64)
        return out

    def save(self, path: str | Path) -> None:
        payload = {
            "overhead_intrinsics": self.overhead_intrinsics.to_dict(),
            "overhead_extrinsics": self.overhead_extrinsics.to_dict(),
            "wrist_intrinsics": self.wrist_intrinsics.to_dict(),
            "T_tool0_wrist_cam": self.T_tool0_wrist_cam.to_dict(),
            "table_plane_z": float(self.table_plane_z),
            "table_normal": [float(v) for v in self.table_normal],
            "mat_half_extents_xy": [float(self.mat_half_extents_xy[0]), float(self.mat_half_extents_xy[1])],
            "apriltags_allowed": bool(self.apriltags_allowed),
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MultiCameraRig:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            overhead_intrinsics=CameraIntrinsics.from_dict(d["overhead_intrinsics"]),
            overhead_extrinsics=PoseSE3.from_dict(d["overhead_extrinsics"]),
            wrist_intrinsics=CameraIntrinsics.from_dict(d["wrist_intrinsics"]),
            T_tool0_wrist_cam=PoseSE3.from_dict(d["T_tool0_wrist_cam"]),
            table_plane_z=float(d["table_plane_z"]),
            table_normal=np.asarray(d["table_normal"], dtype=np.float64),
            mat_half_extents_xy=(float(d["mat_half_extents_xy"][0]), float(d["mat_half_extents_xy"][1])),
            apriltags_allowed=bool(d.get("apriltags_allowed", False)),
        )


__all__ = [
    "R_GL_TO_CV",
    "CameraIntrinsics",
    "DeltilleTargetSpec",
    "CalibrationResult",
    "DeltilleCalibrator",
    "MultiCameraRig",
    "fit_plane_ransac",
    "look_at_extrinsics_cv",
    "cv_extrinsics_to_gl_view_matrix",
]
