"""Reference frames of the learned skills -- one definition shared by learning and execution.

approach (pick):  TCP pose in the canonical frame of the object to grasp (the object frame
                  composed with the body symmetry element that makes the grasp canonical).
lift / retreat:   TCP displacement from the grasp / release pose: position offset in base-frame
                  axes, orientation relative to the anchor TCP orientation.
transport (place): object pose in the reference object's frame (canonical up to the object's
                  symmetry); for the table plane, a frame on the plane under the object at the
                  start of transport, yawed with the object (the plane is translation and yaw
                  invariant, so its frame is anchored where the motion starts).
"""

from __future__ import annotations

import math

import numpy as np

# The operator contract: the arguments a skill's reference frame is built from. A pick runs in the
# canonical frame of the part to grasp (?o); a place moves the held part (?o) in the frame of its
# reference (?r: the supporting object, or the table plane). Every operator carries these
# parameters whether or not an invented atom mentions them; learning validates it before a
# library is published and the executor reads exactly these arguments.
FRAME_ARGS = {"pick": ("?o",), "place": ("?o", "?r")}


def sym_T(cm, S: np.ndarray) -> np.ndarray:
    """Body symmetry element as a rigid transform about the symmetry centre."""
    T = np.eye(4)
    T[:3, :3] = S
    T[:3, 3] = cm.center - S @ cm.center
    return T


def approach_frame(T_obj: np.ndarray, cm, S: np.ndarray) -> np.ndarray:
    return T_obj @ sym_T(cm, S)


def displacement_frame(T_anchor: np.ndarray) -> np.ndarray:
    return np.array(T_anchor, dtype=np.float64)


def displacement(F: np.ndarray, T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = F[:3, :3].T @ T[:3, :3]
    out[:3, 3] = T[:3, 3] - F[:3, 3]
    return out


def from_displacement(F: np.ndarray, D: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = F[:3, :3] @ D[:3, :3]
    out[:3, 3] = F[:3, 3] + D[:3, 3]
    return out


def plane_frame(T_obj: np.ndarray, plane_z: float) -> np.ndarray:
    yaw = math.atan2(T_obj[1, 0], T_obj[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    F = np.eye(4)
    F[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    F[:3, 3] = [T_obj[0, 3], T_obj[1, 3], plane_z]
    return F
