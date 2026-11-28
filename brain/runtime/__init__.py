"""Real-time multi-rate autonomous execution runtime for Reality Check Brain."""
from __future__ import annotations

from brain.runtime.autonomous_pipeline import AutonomousPipeline, PipelineConfig
from brain.runtime.domain_randomizer import (
    HIDDEN_COMPETITION_TASKS,
    PUBLIC_COMPETITION_TASKS,
    CompetitionTaskSpec,
    DomainRandConfig,
    apply_domain_randomization,
    compute_seated_object_pose,
    render_goal_scene,
    sample_domain_randomization,
)
from brain.runtime.isaac_adapter import IsaacCameraProvider, IsaacSimAdapter
from brain.runtime.sim_adapter import PyBulletSimAdapter

__all__ = [
    "HIDDEN_COMPETITION_TASKS",
    "PUBLIC_COMPETITION_TASKS",
    "AutonomousPipeline",
    "CompetitionTaskSpec",
    "DomainRandConfig",
    "IsaacCameraProvider",
    "IsaacSimAdapter",
    "PipelineConfig",
    "PyBulletSimAdapter",
    "apply_domain_randomization",
    "compute_seated_object_pose",
    "render_goal_scene",
    "sample_domain_randomization",
]
