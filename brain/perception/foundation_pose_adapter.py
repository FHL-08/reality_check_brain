"""NVIDIA FoundationPose measurements. Poses map mesh coordinates to OpenCV camera coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseNoise:
    """Two isotropic variance blocks, fitted by likelihood on labeled spike errors."""

    views: list[str]
    sources: list[str]
    coefficients: list[list[float]]

    def features(self, mask_px: int, view: str, source: str) -> np.ndarray:
        if view not in self.views or source not in self.sources or mask_px <= 0:
            raise ValueError("view/source not calibrated or mask empty")
        return np.array(
            [
                1,
                np.log(mask_px),
                *(view == v for v in self.views[1:]),
                *(source == s for s in self.sources[1:]),
            ]
        )

    def covariance(self, mask_px: int, view: str, source: str) -> np.ndarray:
        var = np.exp(self.features(mask_px, view, source) @ np.asarray(self.coefficients))
        if var.shape != (2,) or not np.isfinite(var).all() or np.any(var <= 0):
            raise ValueError("invalid fitted pose covariance")
        return np.diag(var.repeat(3))


@dataclass(frozen=True)
class FoundationPoseResult:
    T_cam_obj: np.ndarray
    score: float  # NVIDIA's ranking logit, not a probability
    covariance: np.ndarray  # [delta t_camera (m), log(R_est R_true^T) (rad)]


class FoundationPoseAdapter:
    """One mesh per instance. Weights must exist where the pinned NVlabs predictors load them."""

    def __init__(self, mesh, noise: PoseNoise):
        import nvdiffrast.torch as dr
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

        self.noise = noise
        self.estimator = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            refiner=PoseRefinePredictor(),
            scorer=ScorePredictor(),
            glctx=dr.RasterizeCudaContext(),
            debug=0,
        )

    @staticmethod
    def refine_and_score(est, rgb, depth_m, K, hypotheses):
        """Raw network observation; also used to collect calibration labels."""
        from Utils import bilateral_filter_depth, depth2xyzmap, erode_depth

        hypotheses = np.asarray(hypotheses, dtype=np.float32)
        if hypotheses.ndim != 3 or hypotheses.shape[1:] != (4, 4) or not len(hypotheses):
            raise ValueError("expected nonempty (N,4,4) mesh-to-camera hypotheses")
        R = hypotheses[:, :3, :3]
        if (
            not np.isfinite(hypotheses).all()
            or not np.allclose(hypotheses[:, 3], [0, 0, 0, 1])
            or not np.allclose(np.linalg.det(R), 1, atol=1e-5)
            or not np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), atol=1e-5)
        ):
            raise ValueError("hypotheses must be rigid transforms")
        if (
            rgb.dtype != np.uint8
            or rgb.shape != (*depth_m.shape, 3)
            or depth_m.ndim != 2
            or K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.isfinite(depth_m).all()
            or np.any(depth_m < 0)
            or not np.any(depth_m > 0)
        ):
            raise ValueError("invalid rectified RGB-D or intrinsics")
        # The pinned crop-window kernel uses double-precision mesh coordinates.
        K = np.asarray(K, dtype=np.float64)
        depth = erode_depth(depth_m.astype(np.float32), radius=2, device="cuda")
        depth = bilateral_filter_depth(depth, radius=2, device="cuda")
        to_center = est.get_tf_to_centered_mesh()
        poses = hypotheses @ np.linalg.inv(to_center.detach().cpu().numpy())
        args = {
            "mesh": est.mesh,
            "mesh_tensors": est.mesh_tensors,
            "rgb": rgb,
            "depth": depth,
            "K": K,
            "normal_map": None,
            "glctx": est.glctx,
            "mesh_diameter": est.diameter,
            "get_vis": False,
        }
        poses, _ = est.refiner.predict(**args, ob_in_cams=poses, xyz_map=depth2xyzmap(depth, K), iteration=5)
        scores, _ = est.scorer.predict(**args, ob_in_cams=poses.detach().cpu().numpy())
        i = int(scores.argmax())
        T = (poses[i] @ to_center).detach().cpu().numpy()
        if not np.isfinite(T).all() or not np.isfinite(float(scores[i])):
            raise RuntimeError("FoundationPose returned a nonfinite measurement")
        return T, float(scores[i])

    def measure(self, rgb, depth_m, K, hypotheses, mask, view: str, depth_source: str):
        if mask.shape != depth_m.shape or mask.dtype != bool:
            raise ValueError("expected aligned boolean instance mask")
        cov = self.noise.covariance(int(mask.sum()), view, depth_source)
        T, score = self.refine_and_score(self.estimator, rgb, depth_m, K, hypotheses)
        return FoundationPoseResult(T, score, cov)
