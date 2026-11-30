"""Engine launcher for practice_modal --perturb {drift,camera,combined}: seeded sensor and camera errors, then rc_engine.

Run with the engine's python in place of `-m rc_engine` (same argv). RC_PERTURB picks the mode. Every draw comes from
a generator seeded by (episode seed, our own tag), so a seed gives the same perturbation on every run and the engine's
own variation streams are untouched.

drift   what the POLICY sees, never what is scored: per-joint encoder offset U(±0.5°) plus a random walk with a
        1-minute std of 0.2° (0.2°/sqrt(1200) per 20 Hz step), gripper reading scaled by U(1±5%).
camera  left, right and wrist cameras: extra extrinsic offset U(±2 cm) per axis and U(±2°) about each axis on top of
        the engine's own tripod jitter, and fovy scaled by U(1±3%).
"""
from __future__ import annotations

import dataclasses
import os
import runpy
import sys

import numpy as np

MODES = ("drift", "camera", "combined")
FORCE_LOG_N = 150.0  # rc_engine arm_limits TCP force limit: peaks above it would safety-stop the real arm
ENCODER_OFFSET_DEG, WALK_STEP_DEG, GRIPPER_SCALE = 0.5, 0.2 / np.sqrt(1200), 0.05
CAM_POS_M, CAM_ROT_DEG, FOVY_SCALE = 0.02, 2.0, 0.03


def _rng(seed: int, kind: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), 0x7065, kind])  # 0x7065 "pe": apart from the engine's 0x7661 streams


def install(mode: str) -> None:
    import mujoco
    from rc_engine.tasks import tabletop

    if mode and mode not in MODES:
        raise SystemExit(f"RC_PERTURB must be empty or one of {MODES}, got {mode!r}")
    env_cls = tabletop.TabletopEnv
    step_fn = env_cls.step

    def step(self, action):
        # Every new per-episode TCP force peak over the real arm's limit, with where it happened.
        before = self.safety_peaks.get("tcp_force_n", 0.0)
        res = step_fn(self, action)
        peak = self.safety_peaks.get("tcp_force_n", 0.0)
        if peak > FORCE_LOG_N and peak > before:
            ep = getattr(self, "episode", None)
            print(f"[force] task={self.spec.task_id} seed={getattr(ep, 'seed', '?')} step={self.step_count} "
                  f"tcp_force={peak:.0f}N grip_cmd={float(action.gripper):.2f} "
                  f"ee={np.round(res.obs.ee_pos, 3).tolist()}", flush=True)
        stop = (getattr(res, "limits", None) or {}).get("protective_stop")
        if stop:  # SAFETY.md protective stop ended the repetition; practice_modal joins this onto the JSON row
            ep = getattr(self, "episode", None)
            print(f"[stop] task={self.spec.task_id} seed={getattr(ep, 'seed', '?')} limit={stop['limit']} "
                  f"value={stop['value']} step={stop['step']}", flush=True)
        return res
    env_cls.step = step

    if mode in ("camera", "combined"):
        apply_cameras = env_cls._apply_cameras

        def _apply_cameras(self, ep):
            apply_cameras(self, ep)  # resets to the configured poses first, so repeated calls never accumulate
            m, rng = self.model, _rng(ep.seed, 1)
            for name in ("left", "wrist", "right"):
                i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
                dpos = rng.uniform(-CAM_POS_M, CAM_POS_M, 3)
                drot = np.radians(rng.uniform(-CAM_ROT_DEG, CAM_ROT_DEG, 3))
                fov = 1.0 + rng.uniform(-FOVY_SCALE, FOVY_SCALE)
                if i < 0:
                    continue
                m.cam_pos[i] += dpos
                q = m.cam_quat[i].copy()
                mujoco.mju_quatIntegrate(q, drot, 1.0)
                m.cam_quat[i] = q
                m.cam_fovy[i] *= fov  # shortcut: intrinsics are fovy only (no principal-point or aspect error)
        env_cls._apply_cameras = _apply_cameras

    if mode in ("drift", "combined"):
        obs_fn = env_cls._obs

        def _obs(self):
            raw = obs_fn(self)
            ep = getattr(self, "episode", None)
            if ep is None:
                return raw
            st = self.__dict__.get("_perturb_drift")
            if st is None or st["seed"] != ep.seed or self.step_count < st["t"]:
                rng = _rng(ep.seed, 2)
                st = self.__dict__["_perturb_drift"] = {
                    "seed": ep.seed, "t": 0, "rng": rng,
                    "offset": np.radians(rng.uniform(-ENCODER_OFFSET_DEG, ENCODER_OFFSET_DEG, 6)),
                    "walk": np.zeros(6), "grip": 1.0 + rng.uniform(-GRIPPER_SCALE, GRIPPER_SCALE)}
            while st["t"] < self.step_count:
                st["t"] += 1
                st["walk"] = st["walk"] + np.radians(st["rng"].normal(0.0, WALK_STEP_DEG, 6))
            # shortcut: ee_pos/ee_quat stay true; a real arm reports FK of its drifted encoders (add FK if a
            # policy starts reading ee_pos)
            return dataclasses.replace(raw, joint_pos=raw.joint_pos + st["offset"] + st["walk"],
                                       gripper=float(np.clip(raw.gripper * st["grip"], 0.0, 1.0)))
        env_cls._obs = _obs


if __name__ == "__main__":
    install(os.environ.get("RC_PERTURB", ""))
    sys.argv = ["rc_engine", *sys.argv[1:]]
    runpy.run_module("rc_engine", run_name="__main__", alter_sys=True)
