"""Proprioceptive object-track estimates for the real teleop episodes (perception stand-in).

Track A's multi-camera perception cannot yet be run on the real recordings, so real episodes get
object tracks from proprioception alone, written through the SAME perception contract
(`<episode>.tracks.npz`, with covariance) so learning reads them exactly like any other tracks:

- the manipulated part: its class is the most likely kit class given the measured gripper
  opening while holding (likelihood against the holding openings of every class in the sim
  demonstrations; the full distribution is kept in meta); its pose is the TCP pose composed with
  that class's most frequent invented grasp mode, with that mode's covariance; before the grasp
  it rests where it was grasped, after the release where it was released (vertical variance
  grows by the unmodelled settling drop);
- the fixture: the cell survey's nominal pose (cell.json fixture.nominal), with the survey's own
  scan-vs-nominal disagreement as covariance (likely optimistic; stated, not tuned).

Everything here is an estimate with covariance; nothing is a label. Provenance goes to meta.
"""

from __future__ import annotations

import math

import numpy as np

from brain.symskill.episode import ObjectTrack
from brain.symskill.invention import class_model, exp_so3
from brain.symskill.kinematics import mat_to_quat_xyzw
from brain.symskill.segmentation import _holding_intervals, _release_frame


def fixture_prior():
    """(T_base_fixture, 6x6 covariance) from the cell survey (cell.json)."""
    from brain.symskill.cell import cell_spec, table_top_z_base

    fx = cell_spec()["fixture"]
    nom, scan = fx["nominal"], fx["scan_pose"]
    yaw = math.radians(nom["yaw_deg"])
    T = np.eye(4)
    T[:3, :3] = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
    T[:3, 3] = [nom["xy"][0], nom["xy"][1], table_top_z_base()]
    dxy = np.subtract(scan["xy"], nom["xy"])
    dyaw = math.radians(scan["yaw_deg"] - nom["yaw_deg"])
    cov = np.diag([dxy[0] ** 2, dxy[1] ** 2, 0.0, 0.0, 0.0, dyaw**2])
    return T, cov


def grasp_mode_pose(gp, cm) -> tuple[np.ndarray, np.ndarray]:
    """Object pose in the TCP frame at an invented grasp mode's mean, and its 6x6 covariance."""
    f = gp.mean
    R = gp.R0 @ exp_so3(f[3:] / cm.L)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = f[:3] - R @ cm.center
    cov = np.zeros((6, 6))
    cov[:3, :3] = gp.cov[:3, :3]
    cov[3:, 3:] = gp.cov[3:, 3:] / cm.L**2
    return T, cov


def class_distribution(opening: float, open_stats: dict, noise: float) -> dict:
    """p(class | holding opening) under per-class Gaussian holding openings (uniform prior)."""
    ll = {}
    for c, (mu, sd) in open_stats.items():
        s2 = sd**2 + noise**2
        ll[c] = -0.5 * ((opening - mu) ** 2 / s2 + math.log(2 * math.pi * s2))
    m = max(ll.values())
    w = {c: math.exp(v - m) for c, v in ll.items()}
    z = sum(w.values())
    return {c: v / z for c, v in w.items()}


def estimate(ep, gm, lib, open_stats: dict) -> tuple[dict, dict]:
    """Tracks for one real episode: {"part": ObjectTrack, "fixture": ObjectTrack}, and meta."""
    holding = gm.holding(ep.gripper_open, ep.gripper_cmd)
    intervals = _holding_intervals(holding)
    T_fix, cov_fix = fixture_prior()
    n = ep.T
    tcp_p, tcp_q = ep.tcp
    fix = ObjectTrack(
        "fixture",
        np.repeat(T_fix[None, :3, 3], n, 0),
        np.repeat(mat_to_quat_xyzw(T_fix[:3, :3])[None], n, 0),
        np.repeat(cov_fix[None], n, 0),
        np.ones(n, dtype=bool),
    )
    if not intervals:
        return {"fixture": fix}, {"estimator": "proprioceptive", "events": 0}
    g, he = intervals[0]
    r = _release_frame(ep, g, he)
    hold = ep.gripper_open[g + gm.settle_frames : max(r, g + gm.settle_frames + 1)]
    opening = float(np.median(hold)) if len(hold) else float(ep.gripper_open[g])
    dist = class_distribution(opening, open_stats, gm.noise_floor)
    mesh = max(dist, key=dist.get)
    cm = class_model(mesh)
    modes = [p for p in lib.grasps if p.family == cm.family and mesh in p.classes] or [
        p for p in lib.grasps if p.family == cm.family
    ]
    gp = max(modes, key=lambda p: p.n)
    T_go, cov_go = grasp_mode_pose(gp, cm)
    pos, quat, cov = np.zeros((n, 3)), np.zeros((n, 4)), np.zeros((n, 6, 6))
    for t in range(n):
        tt = min(max(t, g), r)  # static before the grasp and after the release
        T_tcp = np.eye(4)
        from brain.symskill.kinematics import quat_xyzw_to_mat

        T_tcp[:3, :3], T_tcp[:3, 3] = quat_xyzw_to_mat(tcp_q[tt]), tcp_p[tt]
        T = T_tcp @ T_go
        pos[t], quat[t] = T[:3, 3], mat_to_quat_xyzw(T[:3, :3])
        Rt = T_tcp[:3, :3]
        c = np.zeros((6, 6))
        c[:3, :3] = Rt @ cov_go[:3, :3] @ Rt.T
        c[3:, 3:] = Rt @ cov_go[3:, 3:] @ Rt.T
        cov[t] = c
    return (
        {"part": ObjectTrack(mesh, pos, quat, cov, np.ones(n, dtype=bool)), "fixture": fix},
        {
            "estimator": "proprioceptive (grasp-mode composition; not Track A)",
            "holding_opening": opening,
            "class_distribution": dist,
            "grasp_mode": gp.name,
            "events": len(intervals),
        },
    )
