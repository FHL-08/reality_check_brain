"""Offline VLM goal grounding and live-vs-goal visual verification."""

from brain.vlm.qwen_grounder import (
    compare_live_vs_goal_features,
    compare_live_vs_goal_roi,
    find_qwen_vl_weights,
    ground_goals_from_vlm,
    infer_goals_from_perceived_goal_views,
    parse_vlm_goal_json,
    parse_vlm_verification_json,
    perceive_goal_views,
    verify_completion_with_vlm,
)

__all__ = [
    "compare_live_vs_goal_features",
    "compare_live_vs_goal_roi",
    "find_qwen_vl_weights",
    "ground_goals_from_vlm",
    "infer_goals_from_perceived_goal_views",
    "parse_vlm_goal_json",
    "parse_vlm_verification_json",
    "perceive_goal_views",
    "verify_completion_with_vlm",
]
