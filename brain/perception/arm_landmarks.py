"""RGB arm landmarks with an explicit no-correspondence state per heatmap."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BODIES = (
    "base_link_inertia",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "gripper/base",
    "gripper/left_pad",
    "gripper/right_pad",
)


LANDMARKS = tuple(f"{body}:{side}" for body in BODIES for side in ("min", "max"))


@lru_cache(maxsize=2)
def surface_sites(model):
    """Choose fixed CAD vertices on opposite sides of each link in its body frame."""
    import mujoco
    from scipy.spatial.transform import Rotation

    sites = []
    for name in BODIES:
        body = model.body(name).id
        vertices = []
        for g in np.flatnonzero(model.geom_bodyid == body):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g] >= 3:
                continue
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            R = Rotation.from_quat(np.roll(model.geom_quat[g], -1))
            vertices.append(R.apply(v) + model.geom_pos[g])
        v = np.concatenate(vertices)
        sites.append(v[[v[:, 0].argmin(), v[:, 0].argmax()]])
    return sites


def fk_points(ref):
    return np.concatenate(
        [
            local @ ref.data.body(name).xmat.reshape(3, 3).T + ref.data.body(name).xpos
            for name, local in zip(BODIES, surface_sites(ref.model), strict=True)
        ]
    )


class ArmLandmarks(nn.Module):
    def __init__(self):
        super().__init__()

        def layer(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 5, 2, 2),
                nn.GroupNorm(4, co),
                nn.SiLU(),
                nn.Conv2d(co, co, 3, padding=1),
                nn.GroupNorm(4, co),
                nn.SiLU(),
            )

        self.a, self.b, self.c = layer(3, 16), layer(16, 24), layer(24, 32)
        self.head = nn.Sequential(
            nn.Conv2d(72, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, len(LANDMARKS), 1)
        )
        self.miss = nn.Conv2d(72, len(LANDMARKS), 1)

    def forward(self, x):
        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        feats = [a] + [
            F.interpolate(f, size=a.shape[2:], mode="bilinear", align_corners=False) for f in (b, c)
        ]
        local = torch.cat(feats, dim=1)
        heat = self.head(local)
        # Each landmark's own spatial posterior pools its local missing evidence.
        miss = torch.logsumexp(heat.flatten(2).log_softmax(2) + self.miss(local).flatten(2), dim=2)
        return heat, miss

    @torch.inference_mode()
    def detect(self, rgb):
        x = torch.as_tensor(np.ascontiguousarray(rgb), device=self.miss.weight.device)
        x = x.permute(2, 0, 1)[None].float() / 255
        h, w = rgb.shape[:2]
        hm, miss = self(F.interpolate(x, size=(180, 320), mode="area"))
        heat = hm.flatten(2)
        prob = torch.cat((heat, miss[..., None]), dim=2).softmax(2)
        score, idx = prob[:, :, :-1].max(2)
        u = (idx % hm.shape[3] + 0.5) * w / hm.shape[3] - 0.5
        v = (idx // hm.shape[3] + 0.5) * h / hm.shape[2] - 0.5
        return torch.stack([u, v], dim=-1)[0].cpu().numpy(), score[0].cpu().numpy()
