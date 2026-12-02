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

