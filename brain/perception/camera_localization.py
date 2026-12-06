"""Continuous side-camera localisation from arm-FK CAD and cross-view scene features.

The estimator owns no nominal camera pose.  Its state is initialised only after enough image
measurements have been seen to solve the joint side-camera/scene geometry.  Thereafter each
exposure is a recursive maximum-a-posteriori update: the previous information matrix is the
prior, and the new covariance is the curvature of the measurements actually used.

Interface contract for Track C:

* input: one :class:`CameraFrame` at a time, or a synchronous bundle through ``update_bundle``;
* output: ``poses()`` maps ``left``/``right`` to :class:`CameraPoseEstimate` or ``None``;
* covariance tangent order is translation x/y/z metres, then world-axis rotation x/y/z radians;
* ``camera_covariance()`` is the joint 12x12 covariance in ``(left, right)`` order.

The class is not thread-safe because MuJoCo rendering mutates the reference model.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from brain.perception.arm_reference import ArmReference
from brain.perception.contours import arm_outline, gradients
from brain.perception.held_keypoint_observations import FIXTURE
from brain.perception.online_calibration import contact_pose, project_points, retract

VIEWS = ("left", "right")
CHI2_95_DF6 = 12.592


@dataclass
class CameraFrame:
    """One rectified pinhole exposure.

    ``q`` is the measured six-axis encoder vector and ``opening`` the measured normalised jaw
    opening. ``K`` must use OpenCV pixel-centre coordinates. The current cell cameras are
    640x360 with principal point at the image centre; other pinhole intrinsics are accepted by
    projection, while inverse-render rasterisation currently uses the reference camera lattice.
    """

    view: str
    rgb: np.ndarray
    K: np.ndarray
    q: np.ndarray
    opening: float
    timestamp: float


@dataclass
class CameraPoseEstimate:
    pose: np.ndarray
    covariance: np.ndarray
    information: np.ndarray
    converged: bool
    timestamp: float

    def mahalanobis(self, truth: np.ndarray) -> float:
        """Scorer-side squared Mahalanobis error; runtime code never needs truth."""
        err = np.r_[
            self.pose[:3, 3] - truth[:3, 3],
            Rotation.from_matrix(self.pose[:3, :3] @ truth[:3, :3].T).as_rotvec(),
        ]
        return float(err @ np.linalg.solve(self.covariance, err))


@dataclass
class _Detection:
    fixture_uv: np.ndarray
    fixture_score: np.ndarray
    robot_probability: np.ndarray | None
    robot_sdf: np.ndarray | None
    image_gradient: tuple[np.ndarray, np.ndarray] | None
    table_probability: np.ndarray | None = None
    fixture_sdf: np.ndarray | None = None


def _as_pose(rvec, tvec):
    """OpenCV world/object-to-camera rotation+translation to this project's camera pose."""
    r_cv = Rotation.from_rotvec(np.asarray(rvec, dtype=float).reshape(3)).as_matrix()
    rot = r_cv.T
    centre = -rot @ np.asarray(tvec, dtype=float).reshape(3)
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = centre
    return out


def _pnp(object_points, image_points, K, reprojection=4.0):
    """Prior-free PnP. Returns None when the evidence cannot form a finite pose hypothesis."""
    obj = np.asarray(object_points, dtype=np.float32)
    img = np.asarray(image_points, dtype=np.float32)
    if len(obj) < 6:
        return None, None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj,
        img,
        np.asarray(K, dtype=float),
        None,
        flags=cv2.SOLVEPNP_SQPNP,
        reprojectionError=float(reprojection),
        iterationsCount=500,
        confidence=0.999,
    )
    if not ok or inliers is None or len(inliers) < 5:
        return None, None
    return (rvec, tvec), inliers


def _plane_fixture_from_pose(pose):
    """Initial table plane and planar fixture coordinates from one full rigid fixture hypothesis."""
    normal = pose[:3, 2] / np.linalg.norm(pose[:3, 2])
    if normal[2] < 0:
        normal = -normal
    if normal[2] < 1e-6:
        raise ValueError("fixture normal is horizontal; no stable contact-plane hypothesis")
    a, b = -normal[0] / normal[2], -normal[1] / normal[2]
    x, y, z = pose[:3, 3]
    plane = np.array([a, b, z - a * x - b * y])
    yaw = np.arctan2(pose[1, 0], pose[0, 0])
    return plane, np.array([x, y, yaw])


def _signed_distance(mask):
    mask = np.asarray(mask, dtype=bool)
    outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return outside - inside


def _interp(image, xy, cval=20.0):
    xy = np.asarray(xy, dtype=float)
    return map_coordinates(image, [xy[:, 1], xy[:, 0]], order=1, mode="constant", cval=cval)


def _cyan_fixture_mask(rgb):
    """Printed-cyan fixture segmentation; the cell fixture colour is intentional visual evidence."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 108) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 45)).astype(
        np.uint8
    )
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel).astype(bool)


def _edge_scan(gradient, uv, normals, radius=8):
    """Oriented edge maxima with quadratic subpixel refinement along rendered contour normals."""
    offsets = np.arange(-radius, radius + 1, dtype=float)
    xy = uv[:, None, :] + normals[:, None, :] * offsets[None, :, None]
    coords = xy.transpose(2, 0, 1)[::-1]
    gx, gy = (map_coordinates(g, coords, order=1, mode="constant", cval=0) for g in gradient)
    dot = gx * normals[:, :1] + gy * normals[:, 1:]
    response = dot**2 / np.maximum(1.0, np.hypot(gx, gy))
    index = response.argmax(1)
    rows = np.arange(len(uv))
    strength = response[rows, index]
    frac = np.zeros(len(uv))
    ym = response[rows, np.maximum(index - 1, 0)]
    y0 = strength
    yp = response[rows, np.minimum(index + 1, len(offsets) - 1)]
    denominator = ym - 2 * y0 + yp
    valid = (index > 0) & (index < len(offsets) - 1) & (np.abs(denominator) > 1e-9)
    frac[valid] = 0.5 * (ym[valid] - yp[valid]) / denominator[valid]
    frac = np.clip(frac, -1.0, 1.0)
    offset = offsets[index] + frac
    hit = uv + normals * offset[:, None]
    concentration = strength / np.maximum(1.0, response.sum(1))
    return hit, concentration


def _ray_world(uv, K, pose):
    direction = np.r_[np.asarray(uv, dtype=float), 1.0] @ np.linalg.inv(K).T @ pose[:3, :3].T
    return pose[:3, 3], direction / np.linalg.norm(direction)


def _intersect_plane(uv, K, pose, plane):
    centre, direction = _ray_world(uv, K, pose)
    a, b, h = plane
    denominator = direction[2] - a * direction[0] - b * direction[1]
    if abs(denominator) < 1e-9:
        return None
    distance = (a * centre[0] + b * centre[1] + h - centre[2]) / denominator
    if distance <= 0 or not np.isfinite(distance):
        return None
    return centre + distance * direction


def _static_match_inliers(uv1, uv2, K1, pose1, K2, pose2):
    """Known-motion epipolar/reprojection inliers for static world points, without using a plane."""
    good = []
    for index, (a, b) in enumerate(zip(uv1, uv2, strict=True)):
        c1, d1 = _ray_world(a, K1, pose1)
        c2, d2 = _ray_world(b, K2, pose2)
        A = np.column_stack((d1, -d2))
        if np.linalg.matrix_rank(A) < 2:
            continue
        distances = np.linalg.lstsq(A, c2 - c1, rcond=None)[0]
        if distances[0] <= 0 or distances[1] <= 0:
            continue
        x1 = c1 + distances[0] * d1
        x2 = c2 + distances[1] * d2
        if np.linalg.norm(x1 - x2) > 0.006:
            continue
        point = 0.5 * (x1 + x2)
        p1, f1 = project_points(point[None], pose1, K1)
        p2, f2 = project_points(point[None], pose2, K2)
        if f1[0] and f2[0] and np.linalg.norm(p1[0] - a) < 2.0 and np.linalg.norm(p2[0] - b) < 2.0:
            good.append(index)
    return np.asarray(good, dtype=int)


def _plane_transfer_errors(uv1, uv2, K1, pose1, K2, pose2, plane):
    """Symmetric planar transfer error in pixels for one correspondence."""
    out = []
    forward = _intersect_plane(uv1, K1, pose1, plane)
    if forward is None:
        out.extend((8.0, 8.0))
    else:
        prediction, front = project_points(forward[None], pose2, K2)
        out.extend((8.0, 8.0) if not front[0] else ((prediction[0] - uv2) / 1.5).tolist())
    backward = _intersect_plane(uv2, K2, pose2, plane)
    if backward is None:
        out.extend((8.0, 8.0))
    else:
        prediction, front = project_points(backward[None], pose1, K1)
        out.extend((8.0, 8.0) if not front[0] else ((prediction[0] - uv1) / 1.5).tolist())
    return out


def _invert_information(information):
    """Invert observed curvature without manufacturing certainty in zero-information directions."""
    information = (information + information.T) * 0.5
    values, vectors = np.linalg.eigh(information)
    largest = max(float(np.max(values)), 0.0)
    floor = max(largest * 1e-12, 1e-30)
    inverse = vectors @ np.diag(1.0 / np.maximum(values, floor)) @ vectors.T
    return (inverse + inverse.T) * 0.5


def _information_covariance(fit, dimension):
    """Laplace covariance of residuals already divided by their measurement sigma."""
    information = fit.jac.T @ fit.jac
    covariance = _invert_information(information)
    dof = max(1, len(fit.fun) - dimension)
    # Robust outliers make the raw Gaussian curvature optimistic. Inflate when the actual
    # robust cost is worse than the standardized noise model, never invent precision below it.
    covariance = covariance * max(1.0, 2.0 * float(fit.cost) / dof)
    covariance = (covariance + covariance.T) * 0.5
    return covariance, information


class SideCameraLocalizer:
    """Recursive static-camera filter for the left/right tripod cameras.

    ``scene_points`` are known local coordinates of a rigid scene feature set visible from wrist
    and side cameras. In this cell they are fixture keypoints, but they are an input rather than
    a hard-coded camera prior. If they are absent or invisible, only render-guided arm evidence
    can constrain the cameras; if that is insufficient the covariance remains wide.
    """

    def __init__(
        self,
        keypoints,
        reference: ArmReference | None = None,
        scene_points: np.ndarray | None = None,
        *,
        camera_walk=(2e-4, 3.5e-5),
        scene_walk=(2e-5, 1e-5),
        initial_score=0.2,
        covariance_inflation=19.250725039827522,
    ):
        self.keypoints = keypoints
        self.ref = ArmReference() if reference is None else reference
        self.scene_points = None if scene_points is None else np.asarray(scene_points, dtype=float)
        if self.scene_points is not None and (self.scene_points.ndim != 2 or self.scene_points.shape[1] != 3):
            raise ValueError("scene_points must be (N, 3) local metric coordinates")
        self.camera_walk = tuple(float(x) for x in camera_walk)  # m/sqrt(s), rad/sqrt(s)
        self.scene_walk = tuple(float(x) for x in scene_walk)  # m/sqrt(s), rad/sqrt(s)
        self.initial_score = float(initial_score)
        # Neighbouring contour residuals are correlated through the raster/edge extraction. The
        # filter uses the sharper covariance for mean estimation but publishes this conservative
        # correction, so downstream consumers do not treat correlated contour samples as independent.
        self.covariance_inflation = float(covariance_inflation)
        self._anchor_side = None
        self._anchor_plane = None
        self._anchor_fixture = None
        self._x = np.zeros(18)
        self._P = None
        self._time = None
        self._pending = {v: [] for v in ("wrist", *VIEWS)}
        self._plane_guess = None
        self._fixture_guess = None
        self._side_guess = {}
        self._wrist_features = None
        self._sift = (
            cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.015) if hasattr(cv2, "SIFT_create") else None
        )
        self.frames_seen = 0

    @property
    def initialized(self):
        return self._P is not None

    def reset_scene(self):
        """Forget movable-scene evidence while retaining the static tripod-camera posterior."""
        self._pending = {v: [] for v in ("wrist", *VIEWS)}
        self._fixture_guess = None
        self._side_guess = {}
        if self.initialized:
            self._x[15:] = 0.0
            # A moved fixture is a new scene variable. Keep camera information untouched and make
            # the scene block plus its cross-covariance non-informative.
            self._P[:, 15:] = 0.0
            self._P[15:, :] = 0.0
            self._P[15:, 15:] = np.diag([1.0, 1.0, np.pi**2])
            self._anchor_fixture = None

    def detect(self, frame: CameraFrame) -> _Detection:
        maps = self.keypoints.maps(frame.rgb)
        uv, score = self.keypoints.decode(maps)
        table = cv2.resize(maps.surface[0], (640, 360), interpolation=cv2.INTER_LINEAR)
        if frame.view == "wrist":
            return _Detection(uv[FIXTURE], score[FIXTURE], None, None, None, table, None)
        probability = cv2.resize(maps.surface[3], (640, 360), interpolation=cv2.INTER_LINEAR)
        mask = probability > 0.6
        fixture_probability = cv2.resize(maps.surface[2], (640, 360), interpolation=cv2.INTER_LINEAR)
        fixture_mask = (fixture_probability > 0.45) | _cyan_fixture_mask(frame.rgb)
        return _Detection(
            uv[FIXTURE],
            score[FIXTURE],
            probability,
            _signed_distance(mask),
            tuple(gradients(frame.rgb)),
            table,
            _signed_distance(fixture_mask),
        )

    def update_bundle(self, frames: Iterable[CameraFrame]):
        """Process one synchronous multi-camera capture in a deterministic view order."""
        out = None
        order = {"wrist": 0, "left": 1, "right": 2}
        for frame in sorted(frames, key=lambda f: order.get(f.view, 99)):
            out = self.update(frame)
        return out

    def update(self, frame: CameraFrame):
        if frame.view not in ("wrist", *VIEWS):
            raise ValueError(f"unsupported camera view {frame.view!r}")
        if frame.rgb.shape != (360, 640, 3):
            raise ValueError("expected 640x360 RGB")
        frame.K = np.asarray(frame.K, dtype=float)
        frame.q = np.asarray(frame.q, dtype=float)
        detection = self.detect(frame)
        stereo = self._track_plane_stereo(frame, detection)
        self.frames_seen += 1
        if not self.initialized:
            self._pending[frame.view].append((frame, detection, stereo))
            self._accumulate_guess(frame, detection)
            self._try_initialize()
            return self.poses()
        self._predict(float(frame.timestamp))
        self._update_initialized(frame, detection, stereo)
        return self.poses()

    def _accumulate_guess(self, frame, detection):
        """Data-only nonlinear initialization guesses. These are never prior information."""
        if self.scene_points is None:
            return
        visible = detection.fixture_score > self.initial_score
        if np.sum(visible) < 6:
            return
        obj = self.scene_points[visible]
        img = detection.fixture_uv[visible]
        if frame.view == "wrist":
            self.ref.set_joints(frame.q, frame.opening)
            _, wrist = self.ref.camera("wrist")
            answer, _ = _pnp(obj, img, frame.K)
            if answer is None:
                return
            rvec, tvec = answer
            object_in_camera = np.eye(4)
            object_in_camera[:3, :3] = Rotation.from_rotvec(rvec[:, 0]).as_matrix()
            object_in_camera[:3, 3] = tvec[:, 0]
            world_object = wrist @ object_in_camera
            self._plane_guess, self._fixture_guess = _plane_fixture_from_pose(world_object)
            return
        if self._fixture_guess is None:
            return
        fixture = contact_pose(self._plane_guess, self._fixture_guess)
        world = self.scene_points @ fixture[:3, :3].T + fixture[:3, 3]
        answer, _ = _pnp(world[visible], img, frame.K)
        if answer is not None:
            self._side_guess[frame.view] = _as_pose(*answer)

    def _try_initialize(self):
        if self._fixture_guess is None or set(self._side_guess) != set(VIEWS):
            return
        # Do not commit the coupled camera/plane/fixture solve before the first metric motion-stereo
        # plane constraint exists. Without it a large camera perturbation can be absorbed by plane tilt.
        if not any(stereo is not None for _frame, _detection, stereo in self._pending["wrist"]):
            return
        frames = []
        for view in ("wrist", *VIEWS):
            if self._pending[view]:
                frames.append(self._pending[view][-1])
        if not all(v in {f.view for f, _, _ in frames} for v in ("wrist", *VIEWS)):
            return
        self._anchor_side = dict(self._side_guess)
        self._anchor_plane = self._plane_guess.copy()
        self._anchor_fixture = self._fixture_guess.copy()
        self._x = np.zeros(18)
        measurements = self._measurements_for_initialization(frames)
        if measurements is None:
            self._anchor_side = None
            self._anchor_plane = None
            self._anchor_fixture = None
            return
        if len(self._measurement_residual(self._x, measurements)) < 15:
            self._anchor_side = None
            self._anchor_plane = None
            self._anchor_fixture = None
            return
        fit = least_squares(
            lambda x: self._measurement_residual(x, measurements),
            self._x,
            x_scale="jac",
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=120,
        )
        if not fit.success:
            self._anchor_side = None
            self._anchor_plane = None
            self._anchor_fixture = None
            return
        self._x = fit.x
        self._P, _information = _information_covariance(fit, 18)
        self._time = max(float(f.timestamp) for f, _, _ in frames)
        self._pending = {v: [] for v in ("wrist", *VIEWS)}

    def _measurements_for_initialization(self, frames):
        measurements = []
        side, _ = self._unpack(self._x)
        for frame, detection, stereo in frames:
            item = {"frame": frame, "detection": detection, "static_fixture": True}
            if stereo is not None:
                item["plane_stereo"] = stereo
            if frame.view != "wrist":
                scan = self._scan_arm(frame, detection, side[frame.view])
                if scan is not None:
                    item["arm"] = scan
            measurements.append(item)
        return measurements

    def _predict(self, timestamp):
        if self._time is None:
            self._time = timestamp
            return
        dt = max(0.0, timestamp - self._time)
        self._time = timestamp
        if dt == 0.0:
            return
        q = np.zeros((18, 18))
        st, sr = self.camera_walk
        for block in (0, 6):
            q[block : block + 3, block : block + 3] = np.eye(3) * st * st * dt
            q[block + 3 : block + 6, block + 3 : block + 6] = np.eye(3) * sr * sr * dt
        # The table is part of the anchored cell, not a moving scene object. Keep only numerical
        # diffusion there; the fixture itself may be moved between episodes.
        q[12:15, 12:15] = np.eye(3) * 1e-14 * dt
        ft, fr = self.scene_walk
        q[15:17, 15:17] = np.eye(2) * ft * ft * dt
        q[17, 17] = fr * fr * dt
        self._P = (self._P + q + self._P.T + q) * 0.5

    def _track_plane_stereo(self, frame, detection):
        """Metric table-plane correspondence evidence from known wrist-camera motion."""
        if frame.view != "wrist" or detection.table_probability is None or self._sift is None:
            return None
        pose = self._wrist_pose(frame)
        mask = (detection.table_probability > 0.45).astype(np.uint8) * 255
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self._sift.detectAndCompute(gray, mask)
        uv = (
            np.asarray([p.pt for p in keypoints], dtype=np.float32)
            if keypoints
            else np.empty((0, 2), np.float32)
        )
        current = {"K": frame.K.copy(), "pose": pose.copy(), "uv": uv, "descriptors": descriptors}
        result = None
        previous = self._wrist_features
        if previous is not None and len(uv) >= 12 and len(previous["uv"]) >= 12:
            baseline = np.linalg.norm(pose[:3, 3] - previous["pose"][:3, 3])
            if baseline > 0.025 and descriptors is not None and previous["descriptors"] is not None:
                raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(previous["descriptors"], descriptors, k=2)
                matched = [m[0] for m in raw if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
                if len(matched) >= 8:
                    uv1 = previous["uv"][[m.queryIdx for m in matched]]
                    uv2 = uv[[m.trainIdx for m in matched]]
                    static = _static_match_inliers(uv1, uv2, previous["K"], previous["pose"], frame.K, pose)
                    if len(static) >= 8:
                        uv1, uv2 = uv1[static], uv2[static]
                        _homography, inliers = cv2.findHomography(uv1, uv2, cv2.RANSAC, 2.5)
                        if inliers is not None and int(inliers.sum()) >= 8:
                            indices = np.flatnonzero(inliers[:, 0])
                            if len(indices) > 80:
                                indices = indices[np.linspace(0, len(indices) - 1, 80).round().astype(int)]
                            result = {
                                "uv1": uv1[indices].copy(),
                                "uv2": uv2[indices].copy(),
                                "K1": previous["K"].copy(),
                                "pose1": previous["pose"].copy(),
                                "K2": frame.K.copy(),
                                "pose2": pose.copy(),
                            }
        self._wrist_features = current
        return result

    def _update_initialized(self, frame, detection, stereo=None):
        prior_mean = self._x.copy()
        prior_covariance = self._P.copy()
        chol = np.linalg.cholesky((prior_covariance + prior_covariance.T) * 0.5 + np.eye(18) * 1e-15)

        def prior_residual(x):
            return np.linalg.solve(chol, x - prior_mean)

        def solve(measurements):
            # IRLS: prior information remains exactly quadratic while image measurements receive
            # Huber weights. scipy's joint robust loss cannot express that split; robustifying the
            # prior would let one consistent bad edge association move a static camera by centimetres.
            initial_measurement = self._measurement_residual(prior_mean, measurements)
            weights = np.minimum(1.0, 2.0 / np.maximum(np.abs(initial_measurement), 1e-12))
            weights[np.abs(initial_measurement) > 4.0] = 0.0
            fit = None
            for _ in range(3):
                root_weights = np.sqrt(weights)

                def residual(x, root_weights=root_weights):
                    return np.r_[
                        prior_residual(x), root_weights * self._measurement_residual(x, measurements)
                    ]

                fit = least_squares(residual, prior_mean, x_scale="jac", loss="linear", max_nfev=60)
                if not fit.success:
                    return None
                measured = self._measurement_residual(fit.x, measurements)
                weights = np.minimum(1.0, 2.0 / np.maximum(np.abs(measured), 1e-12))
                weights[np.abs(measured) > 4.0] = 0.0
            return fit

        item = {"frame": frame, "detection": detection}
        if stereo is not None:
            item["plane_stereo"] = stereo
        # Side fixture pixels are static after initialization. Reusing the identical deterministic
        # keypoint measurement as if independent locks in its recognition error; arm edges and the
        # moving wrist view supply the genuinely new recursive evidence.
        measurements = [item]
        fit = None
        # Scan matching is one nonlinear measurement, not a sequence of independent measurements.
        # Re-associate edges at the updated pose, then solve again from the same prior. The second
        # association replaces the first; it does not count the image twice.
        scans = 2 if frame.view != "wrist" else 1
        for _iteration in range(scans):
            if frame.view != "wrist":
                side, fixture_pose = self._unpack(prior_mean if fit is None else fit.x)
                scan = self._scan_arm(frame, detection, side[frame.view])
                if scan is None:
                    item.pop("arm", None)
                else:
                    item["arm"] = scan
                fixture_scan = self._scan_fixture(frame, detection, side[frame.view], fixture_pose)
                if fixture_scan is None:
                    item.pop("fixture_contour", None)
                else:
                    item["fixture_contour"] = fixture_scan
            fit = solve(measurements)
            if fit is None:
                return
        self._x = fit.x
        self._P, _ = _information_covariance(fit, 18)

    def _unpack(self, x):
        side = {v: retract(self._anchor_side[v], x[6 * i : 6 * i + 6]) for i, v in enumerate(VIEWS)}
        plane = self._anchor_plane + x[12:15] if self._anchor_plane is not None else x[12:15]
        fixture_z = self._anchor_fixture + x[15:18] if self._anchor_fixture is not None else x[15:18]
        return side, contact_pose(plane, fixture_z)

    def _measurement_residual(self, x, measurements):
        side, fixture = self._unpack(x)
        residuals = []
        if self.scene_points is not None:
            world = self.scene_points @ fixture[:3, :3].T + fixture[:3, 3]
        else:
            world = None
        for item in measurements:
            frame = item["frame"]
            detection = item["detection"]
            if world is not None and (frame.view == "wrist" or item.get("static_fixture")):
                visible = detection.fixture_score > 0.15
                if np.any(visible):
                    camera = self._wrist_pose(frame) if frame.view == "wrist" else side[frame.view]
                    prediction, _front = project_points(world[visible], camera, frame.K)
                    confidence = 0.7 + 0.3 * np.clip(detection.fixture_score[visible] / 0.8, 0.0, 1.0)
                    residuals.append(
                        ((prediction - detection.fixture_uv[visible]) * (confidence / 0.65)[:, None]).ravel()
                    )
            if "plane_stereo" in item:
                plane = self._anchor_plane + x[12:15] if self._anchor_plane is not None else x[12:15]
                stereo_item = item["plane_stereo"]
                stereo_residuals = []
                for uv1, uv2 in zip(stereo_item["uv1"], stereo_item["uv2"], strict=True):
                    stereo_residuals.extend(
                        _plane_transfer_errors(
                            uv1,
                            uv2,
                            stereo_item["K1"],
                            stereo_item["pose1"],
                            stereo_item["K2"],
                            stereo_item["pose2"],
                            plane,
                        )
                    )
                residuals.append(np.asarray(stereo_residuals))
            if "fixture_contour" in item:
                points = item["fixture_contour"]
                prediction, _front = project_points(points, side[frame.view], frame.K)
                # Point-to-visible-cyan-boundary signed distance. This uses the fixture's deliberate
                # colour as a segmentation measurement and avoids associating to text or wood-grain edges.
                distance = _interp(detection.fixture_sdf, prediction, cval=12.0)
                residuals.append(((distance + 1.3) / 1.2).ravel())
            if "arm" in item:
                points, hits, normals, scores = item["arm"]
                prediction, _front = project_points(points, side[frame.view], frame.K)
                weight = np.sqrt(np.clip(scores / 0.35, 0.25, 1.0))
                residuals.append((((prediction - hits) * normals).sum(1) / 0.8 * weight).ravel())
        if not residuals:
            return np.empty(0)
        return np.concatenate(residuals)

    def _scan_fixture(self, frame, detection, camera_pose, fixture_pose):
        """Visible fixture-silhouette points for the observed cyan-mask distance residual."""
        if detection.fixture_sdf is None:
            return None
        depth, _mask = self.ref.render_fixture(frame.view, {frame.view: camera_pose}, fixture_pose)
        # The visual STL has narrow non-manifold crevice gaps. Close those gaps before contouring;
        # otherwise internal block/tray joins become false silhouette constraints deep inside the
        # observed cyan region. Nearest-neighbour depth inpainting only affects closed seam pixels.
        raw = depth > 0
        closed = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(
            bool
        )
        filled = binary_fill_holes(closed)
        _distances, indices = distance_transform_edt(~raw, return_indices=True)
        inpainted = depth[tuple(indices)]
        depth = np.where(filled, inpainted, 0.0)
        ref_k = self.ref.camera(frame.view)[0]
        points, _uv, _normals = arm_outline(depth, ref_k, camera_pose)
        if len(points) < 12:
            return None
        return points

    def _wrist_pose(self, frame):
        self.ref.set_joints(frame.q, frame.opening)
        return self.ref.camera("wrist")[1]

    def _scan_arm(self, frame, detection, camera_pose):
        """Render-guided visible-arm edge measurements in one side image.

        The rendered silhouette chooses a search line. DINO robot segmentation gates clutter,
        and subpixel RGB gradient maxima supply the metric edge location.
        """
        if detection.robot_sdf is None or detection.image_gradient is None:
            return None
        self.ref.set_joints(frame.q, frame.opening)
        depth, _ = self.ref.render(frame.view, {frame.view: camera_pose})
        ref_k = self.ref.camera(frame.view)[0]
        points, uv, normals = arm_outline(depth, ref_k, camera_pose)
        if len(points) < 12:
            return None
        hits, scores = _edge_scan(detection.image_gradient, uv, normals, radius=14)
        # Raster contour pixels are inside-centre samples; the physical edge is half a pixel
        # outward along the silhouette normal. This calibration is geometric, not a pose prior.
        hits = hits - 0.5 * normals
        sdf_at_hit = _interp(detection.robot_sdf, hits)
        inside = (hits >= 0).all(1) & (hits < [640, 360]).all(1)
        good = (scores > 0.2) & (np.abs(sdf_at_hit) < 2.5) & inside
        if np.sum(good) < 8:
            return None
        return points[good], hits[good], normals[good], scores[good]

    def poses(self):
        """Current posterior. ``None`` means unconstrained; no nominal substitute exists."""
        if not self.initialized:
            return dict.fromkeys(VIEWS)
        side, _ = self._unpack(self._x)
        out = {}
        for i, view in enumerate(VIEWS):
            block = slice(6 * i, 6 * i + 6)
            covariance = (self._P[block, block] + self._P[block, block].T) * (0.5 * self.covariance_inflation)
            information_block = _invert_information(covariance)
            trace = np.trace(covariance)
            converged = bool(trace < (0.003**2 * 3 + np.deg2rad(0.3) ** 2 * 3))
            out[view] = CameraPoseEstimate(
                side[view].copy(), covariance, information_block, converged, float(self._time)
            )
        return out

    def camera_covariance(self):
        """Joint 12x12 left/right covariance, or None before the first observable initialization."""
        if not self.initialized:
            return None
        return (self._P[:12, :12] + self._P[:12, :12].T) * (0.5 * self.covariance_inflation)

    def fusion_covariance(self, plane_covariance=None):
        """15x15 covariance layout consumed by the existing RGB/object fusion.

        Blocks are ``left(6), right(6), table-plane(3)``. Camera blocks are the observed joint
        posterior. The plane block is the estimator's own posterior. The optional plane covariance argument is
        retained only as a legacy override for callers with an independent plane measurement.
        """
        joint = self.camera_covariance()
        if joint is None:
            return None
        out = (self._P[:15, :15] + self._P[:15, :15].T) * (0.5 * self.covariance_inflation)
        if plane_covariance is not None:
            # Backwards-compatible override for callers that own an independent plane measurement.
            plane_covariance = np.asarray(plane_covariance, dtype=float)
            if plane_covariance.shape != (3, 3):
                raise ValueError("plane_covariance must be 3x3")
            out[12:, 12:] = plane_covariance
        return out

    def plane(self):
        """Estimated table plane coefficients ``z = a*x + b*y + h`` and 3x3 covariance."""
        if not self.initialized:
            return None
        plane = self._anchor_plane + self._x[12:15]
        covariance = (self._P[12:15, 12:15] + self._P[12:15, 12:15].T) * (0.5 * self.covariance_inflation)
        return plane.copy(), covariance

    def fixture_pose(self):
        """Current scene-feature pose diagnostic. It is nuisance state, not a camera output."""
        if not self.initialized:
            return None
        return self._unpack(self._x)[1]

    def close(self):
        self.ref.close()
