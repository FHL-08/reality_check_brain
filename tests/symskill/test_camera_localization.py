import ast
from pathlib import Path

import numpy as np

from brain.perception.camera_localization import SideCameraLocalizer, _invert_information

ROOT = Path(__file__).resolve().parents[2]


def test_camera_localization_has_no_truth_or_nominal_pose_read():
    """Leak guard: runtime estimation must not read scorer truth or survey side-camera poses."""
    path = ROOT / "brain/perception/camera_localization.py"
    tree = ast.parse(path.read_text())
    forbidden_attributes = {"nominal", "cam_xpos", "cam_xmat", "camera_offset"}
    forbidden_strings = {"cell.json", "T_wc", "camera_poses"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attributes, f"forbidden truth/nominal attribute {node.attr}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in forbidden_strings, f"forbidden truth/nominal token {node.value}"
    source = path.read_text()
    assert "np.linalg.pinv(information" not in source
    assert "solve_rgb" not in source


def test_zero_information_direction_stays_wide():
    information = np.diag([4.0, 0.0, 1.0])
    covariance = _invert_information(information)
    assert covariance[0, 0] == 0.25
    assert covariance[1, 1] > 1e10
    assert covariance[2, 2] == 1.0


def test_uninitialized_localizer_publishes_no_pose_substitute():
    class EmptyKeypoints:
        def maps(self, rgb):
            raise AssertionError("no inference needed for constructor/interface test")

    # Reference construction is intentionally avoided here; the type is only needed after a frame.
    localizer = object.__new__(SideCameraLocalizer)
    localizer.keypoints = EmptyKeypoints()
    localizer.ref = None
    localizer.scene_points = np.zeros((8, 3))
    localizer.camera_walk = (0.0, 0.0)
    localizer.scene_walk = (0.0, 0.0)
    localizer.initial_score = 0.2
    localizer._anchor_side = None
    localizer._anchor_plane = None
    localizer._anchor_fixture = None
    localizer._x = np.zeros(18)
    localizer._P = None
    localizer._time = None
    localizer._pending = {v: [] for v in ("wrist", "left", "right")}
    localizer._plane_guess = None
    localizer._fixture_guess = None
    localizer._side_guess = {}
    localizer.frames_seen = 0
    assert localizer.poses() == {"left": None, "right": None}
    assert localizer.camera_covariance() is None


def test_fusion_covariance_layout_and_publication_inflation():
    localizer = object.__new__(SideCameraLocalizer)
    localizer._P = np.eye(18) * 1e-6
    localizer._anchor_side = {"left": np.eye(4), "right": np.eye(4)}
    localizer._anchor_plane = np.zeros(3)
    localizer._anchor_fixture = np.zeros(3)
    localizer._x = np.zeros(18)
    localizer._time = 0.0
    localizer.covariance_inflation = 2.0
    joint = localizer.camera_covariance()
    assert joint.shape == (12, 12)
    assert joint[0, 0] == 2e-6
    plane = np.eye(3) * 1e-8
    fusion = localizer.fusion_covariance(plane)
    assert fusion.shape == (15, 15)
    assert fusion[0, 0] == 2e-6
    assert fusion[11, 11] == 2e-6
    assert fusion[12, 12] == 1e-8
    poses = localizer.poses()
    assert set(poses) == {"left", "right"}
    assert poses["left"].covariance[0, 0] == 2e-6
