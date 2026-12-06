import numpy as np

from brain.perception.joint_multicam_fusion import held_class_index
from brain.perception.keypoint_observations import PARTS


def test_held_class_uses_network_crop_not_wrist_clutter():
    heat = np.zeros((len(PARTS), 90, 160), dtype=float)
    m36 = PARTS.index("nut_m36")
    m24 = PARTS.index("nut_m24")
    # Strong M36 clutter lies outside the fixed held-pose crop (x=192..448, y=40..360).
    heat[m36, 30, 10] = 0.99
    # The weaker in-crop detection is the only evidence the held network can actually use.
    heat[m24, 30, 60] = 0.40
    allowed = np.array([m24, m36])
    assert held_class_index(heat, allowed) == m24


def test_held_tracker_reuses_supplied_keypoint_maps(monkeypatch):
    from types import SimpleNamespace

    from brain.perception.held_tracking import HeldTracker

    class KP:
        def __init__(self):
            self.calls = 0

        def maps(self, rgb):
            self.calls += 1
            raise AssertionError("held keypoint network recomputed a supplied frame")

    class Geom:
        xpos = np.array([0.0, 0.02, 0.0])

    class Site:
        xmat = np.eye(3).ravel()
        xpos = np.zeros(3)

    class Data:
        def geom(self, name):
            return Geom()

        def site(self, name):
            return Site()

    class Ref:
        data = Data()
        aperture = 0.5

        def set_joints(self, q, opening):
            self.aperture = opening

        def camera(self, view):
            return np.eye(3), np.eye(4)

        def render(self, view, side):
            return np.zeros((360, 640), dtype=np.float32), None

    class Net:
        def infer(self, rgb, opening, shape):
            T = np.eye(4)
            return {
                "T_hand_object": T,
                "rotation": T[:3, :3],
                "translation": T[:3, 3],
                "sigma": np.array([0.02, 0.02, 0.02, 0.002, 0.002, 0.002]),
                "direction": 1,
                "direction_prob": 0.9,
                "flip": 1,
                "flip_prob": 0.9,
            }

    def fake_refine(
        vertices,
        prior,
        evidences,
        hand_poses,
        sigma,
        endpoint_observations=None,
        endpoint_offsets=None,
        max_nfev=8,
    ):
        return {"T_hand_object": prior, "correction": np.zeros(6), "nfev": 0, "cost": 0.0, "covariance": None}

    monkeypatch.setattr("brain.perception.held_tracking.refine_held_pose", fake_refine)
    kp = KP()
    tracker = object.__new__(HeldTracker)
    tracker.net = Net()
    tracker.kp = kp
    tracker.ref = Ref()
    tracker.vertices = np.zeros((4, 3))
    tracker.part_id = "nut_m24"
    tracker.shape = "nut"
    tracker.endpoint_offsets = None
    tracker.lm_nfev = 8
    tracker.state = None
    maps = SimpleNamespace(
        surface=np.zeros((6, 90, 160), dtype=np.float32),
        heat=np.zeros((29, 90, 160), dtype=np.float32),
        reg=np.zeros((8, 90, 160), dtype=np.float32),
    )
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    tracker.update(rgb, np.zeros(6), 0.5, np.zeros((360, 640), dtype=np.float32), keypoint_maps=maps)
    assert kp.calls == 0
