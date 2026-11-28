"""Integrated official Reality Check competition environment from `reality_check_learn`.

Provides:
- `OfficialRCIsaacEnv` (`sim.rc_cell.rc_isaac_env`): Full NVIDIA Isaac Sim 6.2 PhysX + RTX
  environment with real `projectsim/simready-hardware` 3D rooms (`office`, `workshop`,
  `industrial_bay`), SimReady USD fasteners with native PhysX collision variants, HDRI +
  OmniPBR shading, `toolbox_yellow` prop, exact `cell.json` cameras, and Schema v3 API.
- `generate_goal_image_flux3` (`sim.rc_cell.flux_goal_gen`): Black Forest Labs FLUX 3 Image API
  photorealistic goal-image generator.
"""
from sim.rc_cell.flux_goal_gen import generate_goal_image_flux3, has_bfl_api_key
from sim.rc_cell.rc_isaac_cell import (
    RC_HOME_Q,
    RC_SIMREADY_ROOMS,
    build_official_rc_isaac_scene,
)
from sim.rc_cell.rc_isaac_env import (
    OFFICIAL_RC_EVAL_TASKS,
    OfficialRCIsaacEnv,
    RCTaskSpec,
)

__all__ = [
    "OFFICIAL_RC_EVAL_TASKS",
    "OfficialRCIsaacEnv",
    "RC_HOME_Q",
    "RC_SIMREADY_ROOMS",
    "RCTaskSpec",
    "build_official_rc_isaac_scene",
    "generate_goal_image_flux3",
    "has_bfl_api_key",
]
