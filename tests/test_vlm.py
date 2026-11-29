"""Unit & integration tests for brain/vlm/ (SoM grounding, JSON validation/repair, async, o_ref)."""
from __future__ import annotations

import asyncio
import http.server
import json
import os
import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from brain.types import (
    FIXTURE_EXTENTS,
    DetectedObject,
    Obstacle3D,
    PoseSE3,
    SceneBelief,
)
from brain.vlm import (
    DEFAULT_AVAILABLE_PREDICATES,
    FAST_LOCAL_HF_MODEL,
    AsyncGoalGrounder,
    HFLocalVLMBackend,
    ModalVLMBackend,
    OpenAICompatVLMBackend,
    ReferenceObjectSelector,
    VLMBackend,
    analyze_goal_image,
    build_keyframe_montage,
    create_vlm_backend,
    extract_json_object,
    render_som_overlay,
    sample_four_keyframes,
    validate_grounded_goal_payload,
    validate_json_schema,
)


def _make_obj(
    obj_id: str,
    obj_type: str,
    pos: tuple[float, float, float],
    *,
    name: str | None = None,
    material: str = "steel_zinc",
    color: str = "silver",
    extents: tuple[float, float, float] = (0.03, 0.02, 0.01),
    symmetry: str = "C1",
    bbox_2d_px: tuple[int, int, int, int] | None = None,
) -> DetectedObject:
    return DetectedObject(
        id=obj_id,
        name=name or obj_id,
        obj_type=obj_type,
        material=material,
        color=color,
        pose=PoseSE3(pos=np.array(pos, dtype=np.float64)),
        bbox_extents=np.array(extents, dtype=np.float64),
        symmetry=symmetry,  # type: ignore[arg-type]
        confidence=0.98,
        source_cams=["overhead"],
        bbox_2d_px=bbox_2d_px,
    )


def _make_tabletop_scene() -> SceneBelief:
    """Realistic UR12e poker-mat tabletop SceneBelief with fasteners, fixture, cards, deck, and chips."""
    objects = [
        _make_obj(
            "fixture_plate",
            "fixture",
            (0.14, 0.24, 0.010),
            name="aluminum_fixture_plate",
            material="aluminum",
            color="silver",
            extents=(0.120, 0.090, 0.014),
            symmetry="C1",
        ),
        # Two M8 brass nuts: nut_m8_0 is near card_deck, nut_m8_1 is near card_0 (10 of hearts)
        _make_obj(
            "nut_m8_0",
            "nut",
            (-0.14, 0.24, 0.007),
            name="nut_m8_brass_0",
            material="brass",
            color="brass",
            extents=(0.016, 0.016, 0.007),
            symmetry="C6",
        ),
        _make_obj(
            "nut_m8_1",
            "nut",
            (0.02, -0.18, 0.007),
            name="nut_m8_brass_1",
            material="brass",
            color="brass",
            extents=(0.016, 0.016, 0.007),
            symmetry="C6",
        ),
        # Bolts across the mat: bolt_m6_0 is leftmost (+Y=0.31), bolt_m8_0 is near card_0, bolt_m10_0 near card_4
        _make_obj(
            "bolt_m6_0",
            "bolt",
            (-0.04, 0.31, 0.008),
            material="steel_zinc",
            color="silver",
            extents=(0.030, 0.011, 0.011),
            symmetry="C2",
        ),
        _make_obj(
            "bolt_m8_0",
            "bolt",
            (0.04, -0.16, 0.009),
            material="steel_dark",
            color="dark",
            extents=(0.040, 0.014, 0.014),
            symmetry="C2",
        ),
        _make_obj(
            "bolt_m10_0",
            "bolt",
            (-0.08, -0.05, 0.010),
            material="steel_zinc",
            color="silver",
            extents=(0.048, 0.017, 0.017),
            symmetry="C2",
        ),
        _make_obj(
            "washer_m10_0",
            "washer",
            (0.10, -0.08, 0.004),
            material="brass",
            color="brass",
            extents=(0.021, 0.021, 0.003),
            symmetry="SO2",
        ),
        # Cards: card_0 = 10 of hearts, card_4 = king of hearts
        _make_obj(
            "card_0",
            "card",
            (0.03, -0.20, 0.004),
            name="card_10_H",
            material="card",
            color="white",
            extents=(0.0635, 0.0889, 0.002),
            symmetry="C2",
        ),
        _make_obj(
            "card_4",
            "card",
            (-0.09, -0.04, 0.004),
            name="card_K_H",
            material="card",
            color="white",
            extents=(0.0635, 0.0889, 0.002),
            symmetry="C2",
        ),
        # Full deck near nut_m8_0
        _make_obj(
            "card_deck",
            "deck",
            (-0.16, 0.27, 0.012),
            name="card_deck",
            material="deck",
            color="red",
            extents=(0.064, 0.090, 0.018),
            symmetry="C2",
        ),
        # Red chips (3) and blue chip (1)
        _make_obj(
            "chip_0_0",
            "chip",
            (-0.12, -0.24, 0.0042),
            material="chip_red",
            color="red",
            extents=(0.039, 0.039, 0.0033),
            symmetry="SO2",
        ),
        _make_obj(
            "chip_0_1",
            "chip",
            (-0.06, -0.26, 0.0042),
            material="chip_red",
            color="red",
            extents=(0.039, 0.039, 0.0033),
            symmetry="SO2",
        ),
        _make_obj(
            "chip_0_2",
            "chip",
            (-0.10, -0.31, 0.0042),
            material="chip_red",
            color="red",
            extents=(0.039, 0.039, 0.0033),
            symmetry="SO2",
        ),
        _make_obj(
            "chip_1_0",
            "chip",
            (0.16, -0.25, 0.0042),
            material="chip_blue",
            color="blue",
            extents=(0.039, 0.039, 0.0033),
            symmetry="SO2",
        ),
    ]
    obstacles = [
        Obstacle3D(name=o.id, center=o.pose.pos, radii=o.bbox_extents * 0.5)
        for o in objects
    ]
    return SceneBelief(
        timestamp=1.0,
        objects=objects,
        obstacles=obstacles,
        ee_pose=PoseSE3(pos=np.array([-0.15, 0.0, 0.35])),
        gripper_norm=0.0,
        source_mode="multicam",
        apriltags_used=False,
    )


def _make_synthetic_overhead_rgb(h: int = 480, w: int = 640) -> np.ndarray:
    """Create a synthetic green felt poker-mat RGB frame."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (24, 96, 54)  # emerald felt green
    return img


class _ScriptedVLMBackend(VLMBackend):
    """Test backend that returns scripted responses sequentially to verify validation & repair."""

    backend_name = "scripted_test_vlm"
    is_neural_vlm = True

    def __init__(self, responses: list[str], delay_s: float = 0.0) -> None:
        self._responses = list(responses)
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return "scripted-qwen3-vl-test"

    def is_available(self) -> tuple[bool, str]:
        return True, "scripted backend ready"

    def generate_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Sequence[Any] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, int | None]]:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        idx = min(len(self.calls), len(self._responses) - 1)
        self.calls.append({"prompt": prompt, "num_images": len(images or [])})
        return self._responses[idx], {"prompt_tokens": 120, "completion_tokens": 45}


# ---------------------------------------------------------------------------
# 1. Set-of-Mark (SoM) Visual Grounding Overlay Tests
# ---------------------------------------------------------------------------

def test_som_overlay_projection_and_labels() -> None:
    scene = _make_tabletop_scene()
    raw_rgb = _make_synthetic_overhead_rgb()

    som = render_som_overlay(raw_rgb, scene.objects, held_object_id="nut_m8_0")
    assert som.annotated_rgb.shape == raw_rgb.shape
    assert som.annotated_rgb.dtype == np.uint8
    # Overlay must visibly modify the image
    assert int(np.sum(som.annotated_rgb != raw_rgb)) > 1000
    # Every tabletop object inside the mat projects into the 640x480 overhead camera
    assert len(som.som_id_to_obj_id) == len(scene.objects)
    assert len(som.obj_id_to_som_id) == len(scene.objects)
    for mark, oid in som.som_id_to_obj_id.items():
        assert som.obj_id_to_som_id[oid] == mark
        x1, y1, x2, y2 = som.boxes_px[oid]
        assert 0 <= x1 < x2 < 640
        assert 0 <= y1 < y2 < 480
    assert "fixture_plate" in som.legend_text
    assert "nut_m8_1" in som.legend_text


def test_som_overlay_respects_explicit_bbox_2d() -> None:
    raw_rgb = _make_synthetic_overhead_rgb()
    obj = _make_obj("bolt_m8_0", "bolt", (0.0, 0.0, 0.01), bbox_2d_px=(100, 120, 160, 170))
    som = render_som_overlay(raw_rgb, [obj])
    assert som.boxes_px["bolt_m8_0"] == (100, 120, 160, 170)
    assert som.som_id_to_obj_id[1] == "bolt_m8_0"


# ---------------------------------------------------------------------------
# 2. Structured JSON Extraction, Schema Validation, & 1-Shot Self-Repair
# ---------------------------------------------------------------------------

def test_json_extraction_and_schema_validation() -> None:
    prose = 'Sure! Here is the grounded plan:\n```json\n{"a": 1, "b": ["x"]}\n```\nHope this helps.'
    assert extract_json_object(prose) == {"a": 1, "b": ["x"]}

    schema = {
        "type": "object",
        "required": ["selected_ref_id", "confidence"],
        "additionalProperties": False,
        "properties": {
            "selected_ref_id": {"type": "string", "enum": ["fixture_plate", "card_deck"]},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
    }
    assert validate_json_schema({"selected_ref_id": "fixture_plate", "confidence": 0.9}, schema) == []
    errs = validate_json_schema({"selected_ref_id": "hallucinated", "confidence": 1.5, "extra": 1}, schema)
    assert len(errs) == 3


def test_semantic_validator_rejects_bad_ids_predicates_and_self_relations() -> None:
    scene = _make_tabletop_scene()
    arities = {"OnSurface": 2, "Holding": 1, "GripperOpen": 0}
    allowed = list(arities.keys())

    # 1. Hallucinated object ID
    _, _, errs = validate_grounded_goal_payload(
        {"target_atoms": [{"predicate": "Holding", "args": ["nut_m99_ghost"]}], "avoid_objects": []},
        scene,
        allowed,
        arities,
    )
    assert any("nonexistent" in e for e in errs)

    # 2. Unknown predicate
    _, _, errs = validate_grounded_goal_payload(
        {"target_atoms": [{"predicate": "Telekinesis", "args": ["nut_m8_0"]}], "avoid_objects": []},
        scene,
        allowed,
        arities,
    )
    assert any("unknown predicate" in e for e in errs)

    # 3. Impossible self-relation
    _, _, errs = validate_grounded_goal_payload(
        {"target_atoms": [{"predicate": "OnSurface", "args": ["bolt_m6_0", "bolt_m6_0"]}], "avoid_objects": []},
        scene,
        allowed,
        arities,
    )
    assert any("self-relation" in e for e in errs)

    # 4. Physically impossible placing heavy fixture onto tiny nut
    _, _, errs = validate_grounded_goal_payload(
        {"target_atoms": [{"predicate": "OnSurface", "args": ["fixture_plate", "nut_m8_0"]}], "avoid_objects": []},
        scene,
        allowed,
        arities,
    )
    assert any("physically impossible" in e for e in errs)


def test_goal_grounder_self_repairs_invalid_vlm_output_and_resolves_som_marks() -> None:
    scene = _make_tabletop_scene()
    raw_rgb = _make_synthetic_overhead_rgb()

    # Attempt 1 hallucinates a nonexistent object ID; Attempt 2 repairs using SoM mark numbers!
    som_preview = render_som_overlay(raw_rgb, scene.objects)
    nut_mark = som_preview.obj_id_to_som_id["nut_m8_1"]
    fix_mark = som_preview.obj_id_to_som_id["fixture_plate"]

    bad_resp = json.dumps(
        {
            "target_atoms": [{"predicate": "OnSurface", "args": ["nut_m999", "fixture_plate"]}],
            "avoid_objects": [],
            "confidence": 0.9,
            "reasoning": "hallucinated id",
        }
    )
    repaired_resp = json.dumps(
        {
            "target_atoms": [{"predicate": "OnSurface", "args": [f"#{nut_mark}", f"[{fix_mark}]"]}],
            "avoid_objects": ["chip_0_0"],
            "confidence": 0.94,
            "reasoning": "repaired using Set-of-Mark IDs",
        }
    )

    backend = _ScriptedVLMBackend([bad_resp, repaired_resp])
    grounder = AsyncGoalGrounder(backend=backend, max_repairs=1)
    try:
        res = grounder.ground_sync(
            "pick up the brass nut near the 10 of hearts and place it on the aluminum fixture",
            scene,
            overhead_rgb=raw_rgb,
            available_predicates=DEFAULT_AVAILABLE_PREDICATES,
        )
        assert not res.validation_errors
        assert res.goal.target_atoms == [("OnSurface", "nut_m8_1", "fixture_plate")]
        assert res.goal.avoid_objects == ["chip_0_0"]
        assert res.telemetry.repaired is True
        assert res.telemetry.repair_attempts == 1
        assert res.telemetry.is_neural_vlm is True
        assert res.telemetry.num_images == 1
        assert len(backend.calls) == 2
        assert "VALIDATION ERRORS TO FIX" in backend.calls[1]["prompt"]
    finally:
        grounder.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 3. Multi-Object Spatial & Semantic Disambiguation Tests (local_parser)
# ---------------------------------------------------------------------------

def test_spatial_disambiguation_prompts_and_transparent_telemetry() -> None:
    scene = _make_tabletop_scene()
    raw_rgb = _make_synthetic_overhead_rgb()
    grounder = AsyncGoalGrounder(backend="local_parser")
    try:
        # Case A: "M8 brass nut near the 10 of hearts" -> nut_m8_1 (NOT nut_m8_0!)
        r1 = grounder.ground_sync(
            "pick up the M8 brass nut near the 10 of hearts and place it on the aluminum fixture",
            scene,
            overhead_rgb=raw_rgb,
            available_predicates=DEFAULT_AVAILABLE_PREDICATES,
        )
        assert not r1.validation_errors
        assert r1.goal.target_atoms == [("OnSurface", "nut_m8_1", "fixture_plate")]
        # Transparent telemetry: NEVER silently fakes a neural VLM!
        assert r1.telemetry.backend == "local_parser"
        assert r1.telemetry.is_neural_vlm is False
        assert r1.telemetry.warning is not None
        assert "local_parser" in r1.goal.backend_used

        # Case B: "M8 brass nut near the deck" -> nut_m8_0 (closest to card_deck!)
        r2 = grounder.ground_sync(
            "pick up the M8 brass nut near the deck and put it on the fixture",
            scene,
            overhead_rgb=raw_rgb,
        )
        assert not r2.validation_errors
        assert r2.goal.target_atoms == [("OnSurface", "nut_m8_0", "fixture_plate")]

        # Case C: "all bolts onto the fixture" -> all 3 bolts!
        r3 = grounder.ground_sync(
            "place all bolts onto the aluminum fixture",
            scene,
            overhead_rgb=raw_rgb,
        )
        assert not r3.validation_errors
        placed_bolts = {atom[1] for atom in r3.goal.target_atoms if atom[0] == "OnSurface" and atom[2] == "fixture_plate"}
        assert placed_bolts == {"bolt_m6_0", "bolt_m8_0", "bolt_m10_0"}

        # Case D: "stack all red chips" -> StackedOn chain over all 3 red chips (no blue chip!)
        r4 = grounder.ground_sync("stack all red chips", scene)
        assert not r4.validation_errors
        assert len(r4.goal.target_atoms) == 2
        assert all(a[0] == "StackedOn" for a in r4.goal.target_atoms)
        stacked_ids = {x for a in r4.goal.target_atoms for x in a[1:]}
        assert stacked_ids == {"chip_0_0", "chip_0_1", "chip_0_2"}
        assert "chip_1_0" not in stacked_ids

        # Case E: "clear the bolts off the cards" -> ClearOf(bolt_i, nearest_card)
        r5 = grounder.ground_sync("clear the bolts off the cards", scene)
        assert not r5.validation_errors
        assert all(a[0] == "ClearOf" for a in r5.goal.target_atoms)
        assert ("ClearOf", "bolt_m8_0", "card_0") in r5.goal.target_atoms
        assert ("ClearOf", "bolt_m10_0", "card_4") in r5.goal.target_atoms

        # Case F: "clear the cards" -> clears movable clutter near cards
        r6 = grounder.ground_sync("clear the cards", scene)
        assert not r6.validation_errors
        assert len(r6.goal.target_atoms) >= 1
        assert all(a[0] == "ClearOf" for a in r6.goal.target_atoms)

        # Case G: Leftmost bolt + avoid knocking over red chips
        r7 = grounder.ground_sync(
            "pick up the leftmost bolt and avoid knocking over the red chips",
            scene,
        )
        assert not r7.validation_errors
        assert r7.goal.target_atoms == [("Holding", "bolt_m6_0")]
        assert set(r7.goal.avoid_objects) == {"chip_0_0", "chip_0_1", "chip_0_2"}
    finally:
        grounder.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 4. Zero-Blocking Async Execution, Streaming Updates, & Cache Invalidation
# ---------------------------------------------------------------------------

def test_async_nonblocking_submit_and_caching() -> None:
    scene = _make_tabletop_scene()
    raw_rgb = _make_synthetic_overhead_rgb()

    good_resp = json.dumps(
        {
            "target_atoms": [{"predicate": "Holding", "args": ["bolt_m6_0"]}],
            "avoid_objects": ["chip_0_0"],
            "confidence": 0.96,
            "reasoning": "leftmost bolt selected",
        }
    )
    slow_backend = _ScriptedVLMBackend([good_resp], delay_s=0.18)
    grounder = AsyncGoalGrounder(backend=slow_backend)
    stages_seen: list[str] = []

    try:
        t0 = time.perf_counter()
        req_id = grounder.submit(
            "pick up the leftmost bolt",
            scene,
            overhead_rgb=raw_rgb,
            on_update=lambda job: stages_seen.append(job.state),
        )
        submit_ms = (time.perf_counter() - t0) * 1000.0
        # submit() MUST return almost instantaneously (zero blocking!)
        assert submit_ms < 25.0

        # Simulate a fast 240 Hz control loop running uninterrupted while VLM works in background
        ticks = 0
        max_tick_ms = 0.0
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            ts = time.perf_counter()
            job = grounder.poll(req_id)
            dt_ms = (time.perf_counter() - ts) * 1000.0
            max_tick_ms = max(max_tick_ms, dt_ms)
            ticks += 1
            if job is not None and job.done:
                break
            time.sleep(0.004)  # ~250 Hz tick

        assert ticks >= 15  # control loop ticked freely during 180 ms VLM call!
        assert max_tick_ms < 10.0
        final_job = grounder.poll(req_id)
        assert final_job is not None and final_job.state == "DONE"
        assert final_job.goal is not None
        assert final_job.goal.target_atoms == [("Holding", "bolt_m6_0")]
        assert "QUEUED" in stages_seen and "DONE" in stages_seen
        assert len(slow_backend.calls) == 1

        # Second identical call hits LRU cache without invoking backend again
        cached = grounder.ground_sync("pick up the leftmost bolt", scene, overhead_rgb=raw_rgb)
        assert cached.telemetry.cache_hit is True
        assert cached.telemetry.latency_ms < 10.0
        assert len(slow_backend.calls) == 1

        # Moving an object >1 cm invalidates cache automatically
        scene_moved = _make_tabletop_scene()
        scene_moved.objects[0].pose = PoseSE3(pos=np.array([0.20, 0.24, 0.010]))
        uncached = grounder.ground_sync("pick up the leftmost bolt", scene_moved, overhead_rgb=raw_rgb)
        assert uncached.telemetry.cache_hit is False
        assert len(slow_backend.calls) == 2
    finally:
        grounder.shutdown(wait=True)


def test_asyncio_ground_async() -> None:
    scene = _make_tabletop_scene()
    grounder = AsyncGoalGrounder(backend="local_parser")

    async def _run() -> None:
        res = await grounder.ground_async("pick up the M8 brass nut near the deck and place it on the fixture", scene)
        assert res.goal.target_atoms == [("OnSurface", "nut_m8_0", "fixture_plate")]

    try:
        asyncio.run(_run())
    finally:
        grounder.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 5. Offline SymSkill ReferenceObjectSelector (4 Keyframes + Constrained Enum)
# ---------------------------------------------------------------------------

def test_ref_object_selector_montage_enum_repair_and_fallback() -> None:
    scene = _make_tabletop_scene()
    frames = [_make_synthetic_overhead_rgb() for _ in range(10)]
    sampled = sample_four_keyframes(frames)
    assert len(sampled) == 4

    montage, som_map, legend = build_keyframe_montage(frames, scene.objects, moved_object_id="nut_m8_0")
    assert montage.shape == (288 * 2, 384 * 2, 3)
    assert montage.dtype == np.uint8
    assert len(som_map) == len(scene.objects)
    assert "fixture_plate" in legend

    # Trajectory moving nut_m8_0 from (-0.14, 0.24, 0.007) onto fixture_plate at (0.14, 0.24, 0.010)
    traj = np.linspace([-0.14, 0.24, 0.04], [0.13, 0.23, 0.02], num=8)

    # A. Transparent local_parser kinematic fallback picks fixture_plate
    sel_local = ReferenceObjectSelector(backend="local_parser")
    res_local = sel_local.select_ref_object(
        frames,
        moved_object_id="nut_m8_0",
        scene_or_candidates=scene,
        moved_obj_trajectory=traj,
    )
    assert res_local.ref_object_id == "fixture_plate"
    assert res_local.telemetry.is_neural_vlm is False
    assert res_local.montage_rgb is not None

    # B. Neural VLM with constrained-enum self-repair (attempt 1 returns held object -> repaired to fixture_plate)
    vlm = _ScriptedVLMBackend(
        [
            json.dumps({"selected_ref_id": "nut_m8_0", "confidence": 0.8, "reasoning": "oops held object"}),
            json.dumps({"selected_ref_id": "fixture_plate", "confidence": 0.95, "reasoning": "moving onto fixture"}),
        ]
    )
    sel_vlm = ReferenceObjectSelector(backend=vlm, max_repairs=1)
    res_vlm = sel_vlm.select_ref_object(
        frames,
        moved_object_id="nut_m8_0",
        scene_or_candidates=scene,
        moved_obj_trajectory=traj,
    )
    assert res_vlm.ref_object_id == "fixture_plate"
    assert res_vlm.telemetry.repaired is True
    assert res_vlm.telemetry.is_neural_vlm is True
    assert res_vlm.validation_errors is None


# ---------------------------------------------------------------------------
# 6. OpenAI-Compatible & Modal HTTP Backends (Real Loopback HTTP Test)
# ---------------------------------------------------------------------------

def test_openai_compat_and_modal_http_backends() -> None:
    received: list[dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "qwen3-vl:4b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append({"path": self.path, "payload": payload})
            if self.path == "/v1/chat/completions":
                # Simulate Ollama rejecting json_schema once -> backend retries with json_object
                if payload.get("response_format", {}).get("type") == "json_schema":
                    self.send_response(400)
                    self.end_headers()
                    return
                content = json.dumps(
                    {
                        "target_atoms": [{"predicate": "Holding", "args": ["nut_m8_0"]}],
                        "avoid_objects": [],
                        "confidence": 0.92,
                        "reasoning": "via openai_compat",
                    }
                )
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": content}}],
                        "usage": {"prompt_tokens": 210, "completion_tokens": 38},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/modal_vlm":
                body = json.dumps(
                    {
                        "output": {
                            "selected_ref_id": "fixture_plate",
                            "confidence": 0.91,
                            "reasoning": "via modal endpoint",
                        },
                        "usage": {"prompt_tokens": 180, "completion_tokens": 24},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        scene = _make_tabletop_scene()
        raw_rgb = _make_synthetic_overhead_rgb()

        # Test OpenAI-compatible auto-discovery + json_schema->json_object fallback
        compat = create_vlm_backend("auto", base_url=f"http://127.0.0.1:{port}/v1", model_id="qwen3-vl:4b")
        assert isinstance(compat, OpenAICompatVLMBackend)
        grounder = AsyncGoalGrounder(backend=compat)
        res = grounder.ground_sync("pick up nut_m8_0", scene, overhead_rgb=raw_rgb)
        grounder.shutdown(wait=True)
        assert not res.validation_errors
        assert res.goal.target_atoms == [("Holding", "nut_m8_0")]
        assert res.telemetry.backend == "openai_compat"
        assert res.telemetry.is_neural_vlm is True
        assert res.telemetry.prompt_tokens == 210

        # Test Modal HTTP endpoint backend
        modal_be = ModalVLMBackend(endpoint_url=f"http://127.0.0.1:{port}/modal_vlm", auth_token="test-tok")
        sel = ReferenceObjectSelector(backend=modal_be)
        ref_res = sel.select_ref_object([raw_rgb], "nut_m8_0", scene)
        assert ref_res.ref_object_id == "fixture_plate"
        assert ref_res.telemetry.backend == "modal_endpoint"
        assert ref_res.telemetry.is_neural_vlm is True
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 7. Round 2 Competition Dual-Input (Text + Finished-Scene Picture) Tests
# ---------------------------------------------------------------------------

def _make_full_fastener_scene() -> SceneBelief:
    """SceneBelief with the upgraded 180x110x18mm competition fixture and M6/M8/M10 bolts, nuts, washers."""
    objects = [
        _make_obj(
            "fixture_plate",
            "fixture",
            (0.08, 0.14, 0.0125),
            name="fixture_plate",
            material="aluminum",
            color="silver",
            extents=FIXTURE_EXTENTS,
            symmetry="C1",
        ),
        _make_obj("bolt_m6_0", "bolt", (-0.14, -0.20, 0.008), material="steel_zinc", color="silver", extents=(0.030, 0.011, 0.011), symmetry="C2"),
        _make_obj("bolt_m8_0", "bolt", (-0.08, -0.22, 0.009), material="steel_dark", color="dark", extents=(0.040, 0.014, 0.014), symmetry="C2"),
        _make_obj("bolt_m10_0", "bolt", (-0.02, -0.25, 0.010), material="pla_orange", color="orange", extents=(0.048, 0.017, 0.017), symmetry="C2"),
        _make_obj("nut_m6_0", "nut", (-0.16, -0.05, 0.006), material="steel_zinc", color="silver", extents=(0.012, 0.012, 0.005), symmetry="C6"),
        _make_obj("nut_m8_0", "nut", (-0.10, -0.06, 0.007), material="brass", color="brass", extents=(0.016, 0.016, 0.007), symmetry="C6"),
        _make_obj("nut_m10_0", "nut", (-0.04, -0.08, 0.008), material="pla_blue", color="blue", extents=(0.020, 0.020, 0.008), symmetry="C6"),
        _make_obj("washer_m6_0", "washer", (-0.15, 0.08, 0.004), material="steel_zinc", color="silver", extents=(0.013, 0.013, 0.002), symmetry="SO2"),
        _make_obj("washer_m8_0", "washer", (-0.10, 0.12, 0.004), material="pla_yellow", color="yellow", extents=(0.017, 0.017, 0.002), symmetry="SO2"),
        _make_obj("washer_m10_0", "washer", (-0.05, 0.24, 0.004), material="brass", color="brass", extents=(0.021, 0.021, 0.002), symmetry="SO2"),
    ]
    obstacles = [Obstacle3D(name=o.id, center=o.pose.pos, radii=o.bbox_extents * 0.5) for o in objects]
    return SceneBelief(
        timestamp=1.0,
        objects=objects,
        obstacles=obstacles,
        ee_pose=PoseSE3(pos=np.array([-0.15, 0.0, 0.35])),
        gripper_norm=0.0,
        source_mode="multicam",
        apriltags_used=False,
    )


def test_competition_slot_validation_and_all_public_hidden_text_tasks() -> None:
    try:
        from brain.runtime.domain_randomizer import HIDDEN_COMPETITION_TASKS, PUBLIC_COMPETITION_TASKS

        tasks_to_check = [(t.task_id, t.instruction, dict(t.slot_assignments)) for t in (*PUBLIC_COMPETITION_TASKS, *HIDDEN_COMPETITION_TASKS)]
    except ImportError:
        tasks_to_check = [
            ("pub_1_sort_tray", "Sort the M6 bolt and M8 brass nut into the fixture's sorting tray.", {"bolt_m6_0": "tray", "nut_m8_0": "tray"}),
            ("pub_2_hex_pocket", "Pick up the M8 hex nut and seat it flush inside the M8 hex pocket.", {"nut_m8_0": "hex_m8"}),
            ("pub_3_bolt_holes", "Seat the M6 bolt in the M6 hole and the M8 bolt in the M8 hole.", {"bolt_m6_0": "hole_m6", "bolt_m8_0": "hole_m8"}),
            ("pub_4_combo_seat", "Seat the M8 washer in the M8 hole, the M6 nut in the M6 hex pocket, and put the M10 washer in the tray.", {"washer_m8_0": "hole_m8", "nut_m6_0": "hex_m6", "washer_m10_0": "tray"}),
            ("hid_1_m10_hex_and_hole", "Seat the M10 hex nut in the M10 hex pocket and the M10 bolt in the M10 hole.", {"nut_m10_0": "hex_m10", "bolt_m10_0": "hole_m10"}),
            ("hid_2_multi_tray_sort", "Clear the M6 washer, M8 washer, and M6 nut into the sorting tray.", {"washer_m6_0": "tray", "washer_m8_0": "tray", "nut_m6_0": "tray"}),
            ("hid_3_all_hex_pockets", "Seat one M6 nut, one M8 nut, and one M10 nut into their matching hex pockets.", {"nut_m6_0": "hex_m6", "nut_m8_0": "hex_m8", "nut_m10_0": "hex_m10"}),
            ("hid_4_mixed_precision", "Seat the M6 bolt in the M6 hole, seat the M8 nut in the M8 hex pocket, and place the M10 bolt in the tray.", {"bolt_m6_0": "hole_m6", "nut_m8_0": "hex_m8", "bolt_m10_0": "tray"}),
        ]

    scene = _make_full_fastener_scene()
    arities = {"SeatedInHole": 2, "SeatedInHexPocket": 2, "InTray": 2}
    allowed = list(arities.keys())

    # Valid slot atoms pass
    atoms, _, errs = validate_grounded_goal_payload(
        {
            "target_atoms": [
                {"predicate": "SeatedInHole", "args": ["bolt_m8_0", "hole_m8"]},
                {"predicate": "SeatedInHexPocket", "args": ["nut_m8_0", "hex_m8"]},
                {"predicate": "InTray", "args": ["washer_m6_0", "tray"]},
            ],
            "avoid_objects": [],
        },
        scene,
        allowed,
        arities,
    )
    assert not errs
    assert atoms == [
        ("SeatedInHole", "bolt_m8_0", "hole_m8"),
        ("SeatedInHexPocket", "nut_m8_0", "hex_m8"),
        ("InTray", "washer_m6_0", "tray"),
    ]

    # Wrong slot kind (hole vs hex_pocket) rejected
    _, _, errs_kind = validate_grounded_goal_payload(
        {"target_atoms": [{"predicate": "SeatedInHole", "args": ["bolt_m8_0", "hex_m8"]}], "avoid_objects": []},
        scene,
        allowed,
        arities,
    )
    assert any("invalid slot" in e for e in errs_kind)

    # Non-nut in hex pocket rejected
    _, _, errs_type = validate_grounded_goal_payload(
        {"target_atoms": [{"predicate": "SeatedInHexPocket", "args": ["bolt_m8_0", "hex_m8"]}], "avoid_objects": []},
        scene,
        allowed,
        arities,
    )
    assert any("only a hex nut" in e for e in errs_type)

    # All 4 public + 4 unseen hidden competition instructions ground cleanly via local_parser
    grounder = AsyncGoalGrounder(backend="local_parser")
    try:
        for task_id, instruction, expected_slots in tasks_to_check:
            res = grounder.ground_sync(instruction, scene)
            assert not res.validation_errors, f"{task_id} failed: {res.validation_errors}"
            assert res.goal.slot_targets == expected_slots, (
                f"{task_id}: got {res.goal.slot_targets}, expected {expected_slots}"
            )
    finally:
        grounder.shutdown(wait=True)


def test_dual_input_real_pybullet_rendered_goal_image_under_domain_randomization() -> None:
    """Real PyBullet-rendered current + finished-scene pictures with PLA colors, lighting, rotated fixture & camera jitter."""
    pybullet = pytest.importorskip("pybullet")
    pytest.importorskip("torch")
    from brain.perception.calibration import MultiCameraRig
    from brain.perception.camera_sim import PyBulletCameraSim
    from brain.runtime.domain_randomizer import (
        HIDDEN_COMPETITION_TASKS,
        PUBLIC_COMPETITION_TASKS,
        apply_domain_randomization,
        render_goal_scene,
        sample_domain_randomization,
    )
    from brain.runtime.sim_adapter import PyBulletSimAdapter
    from sim.dashboard.local_studio import LocalPhysicsTwin

    twin = LocalPhysicsTwin()
    adapter = PyBulletSimAdapter(twin)
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(160, 120), apriltags_allowed=False)

    # Test 1 public + 2 unseen hidden tasks across randomized PLA colors, lighting, rotated fixture & perturbed camera!
    test_cases = [
        (PUBLIC_COMPETITION_TASKS[1], 11),  # pub_2_hex_pocket (nut_m8 -> hex_m8)
        (HIDDEN_COMPETITION_TASKS[0], 23),  # hid_1_m10_hex_and_hole (nut_m10 -> hex_m10, bolt_m10 -> hole_m10)
        (HIDDEN_COMPETITION_TASKS[3], 37),  # hid_4_mixed_precision (bolt_m6->hole_m6, nut_m8->hex_m8, bolt_m10->tray)
    ]

    grounder = AsyncGoalGrounder(backend="local_parser")
    try:
        with PyBulletCameraSim(rig=rig, cfg=twin.cfg) as cam_sim:
            prev_goal_img = None
            for task, seed in test_cases:
                rand_cfg = sample_domain_randomization(
                    seed,
                    allow_pla=True,
                    perturb_camera=True,
                    perturb_fixture=True,
                    perturb_lighting=True,
                )
                apply_domain_randomization(twin, rand_cfg, cam_sim=cam_sim, rig=rig, reset_sim=True)
                belief = adapter.build_sim_debug_belief(apriltags_allowed=False)
                current_rgb = cam_sim.render_overhead(hide_robot=True).rgb
                goal_rgb = render_goal_scene(twin, task, rand_cfg=rand_cfg, rig=rig, overhead_res=(320, 240))

                K = rig.overhead_intrinsics.K
                T_cam_world = rig.overhead_extrinsics.inverse().to_matrix()

                # Vague minimal text ("Match the finished scene picture") forces pure visual slot-diff grounding!
                res = grounder.ground_sync(
                    "Match the finished scene picture.",
                    belief,
                    overhead_rgb=current_rgb,
                    goal_image_rgb=goal_rgb,
                    camera_K=K,
                    camera_T_cam_world=T_cam_world,
                )
                assert not res.validation_errors, f"{task.task_id}: {res.validation_errors}"
                assert res.goal_analysis is not None
                assert res.goal_analysis.used_current_diff is True
                assert res.goal.goal_image_rgb is not None
                assert res.goal.goal_image_rgb.shape == goal_rgb.shape

                expected_slots = {slot for _, slot in task.slot_assignments}
                detected_slots = set(res.goal.slot_targets.values())
                assert expected_slots.issubset(detected_slots), (
                    f"{task.task_id} (seed={seed}): expected slots {expected_slots}, "
                    f"got {res.goal.slot_targets} | summary:\n{res.goal_analysis.summary_text}"
                )
                # Verify exact predicate types for every expected slot
                for _, slot_name in task.slot_assignments:
                    matching = [a for a in res.goal.target_atoms if len(a) == 3 and a[2] == slot_name]
                    assert matching, f"Missing atom for {slot_name} in {res.goal.target_atoms}"
                    if slot_name.startswith("hex_"):
                        assert matching[0][0] == "SeatedInHexPocket"
                        assert matching[0][1].startswith("nut_")
                    elif slot_name.startswith("hole_"):
                        assert matching[0][0] == "SeatedInHole"
                    elif slot_name == "tray":
                        assert matching[0][0] == "InTray"

                # Cache invalidates when goal_image_rgb changes even with identical text prompt
                if prev_goal_img is not None:
                    assert res.telemetry.cache_hit is False
                prev_goal_img = goal_rgb
    finally:
        grounder.shutdown(wait=True)
        pybullet.disconnect(twin.cid)


def test_dual_input_async_submit_and_ground_async_passes_two_images() -> None:
    scene = _make_full_fastener_scene()
    cur_rgb = _make_synthetic_overhead_rgb()
    goal_rgb = cur_rgb.copy()
    # Paint a bright orange nut inside hex_m8 region so goal image differs from current
    goal_rgb[200:260, 280:340] = (232, 105, 31)

    scripted_resp = json.dumps(
        {
            "reasoning": "hex_m8 is occupied by nut_m8_0 in finished scene",
            "target_atoms": [{"predicate": "SeatedInHexPocket", "args": ["nut_m8_0", "hex_m8"]}],
            "avoid_objects": [],
            "confidence": 0.96,
        }
    )
    vlm = _ScriptedVLMBackend([scripted_resp], delay_s=0.05)
    grounder = AsyncGoalGrounder(backend=vlm)
    try:
        req_id = grounder.submit(
            "Match the finished scene picture",
            scene,
            overhead_rgb=cur_rgb,
            goal_image_rgb=goal_rgb,
        )
        deadline = time.perf_counter() + 2.0
        job = None
        while time.perf_counter() < deadline:
            job = grounder.poll(req_id)
            if job is not None and job.done:
                break
            time.sleep(0.005)
        assert job is not None and job.state == "DONE"
        assert job.goal is not None
        assert job.goal.target_atoms == [("SeatedInHexPocket", "nut_m8_0", "hex_m8")]
        assert job.goal.slot_targets == {"nut_m8_0": "hex_m8"}
        assert job.telemetry is not None and job.telemetry.num_images == 2
        assert vlm.calls[0]["num_images"] == 2

        # Also test await ground_async(..., goal_image_rgb=...)
        async def _run() -> None:
            res = await grounder.ground_async(
                "Match the finished scene picture",
                scene,
                overhead_rgb=cur_rgb,
                goal_image_rgb=goal_rgb,
            )
            assert res.telemetry.cache_hit is True
            assert res.goal.target_atoms == [("SeatedInHexPocket", "nut_m8_0", "hex_m8")]

        asyncio.run(_run())
    finally:
        grounder.shutdown(wait=True)


def test_goal_image_analyzer_standalone_annotation() -> None:
    scene = _make_full_fastener_scene()
    cur_rgb = _make_synthetic_overhead_rgb()
    analysis = analyze_goal_image(cur_rgb, scene, current_rgb=cur_rgb)
    assert analysis.annotated_goal_rgb.shape == cur_rgb.shape
    assert len(analysis.slot_observations) == 7
    assert "FINISHED-SCENE VISUAL SLOT ANALYSIS" in analysis.summary_text


def test_dual_input_arm_visible_in_current_rgb_does_not_explode_atoms() -> None:
    """Regression (#71): current_rgb (hide_robot=False) + goal_image_rgb (hide_robot=True) must reject arm diff."""
    pybullet = pytest.importorskip("pybullet")
    pytest.importorskip("torch")
    from brain.perception.calibration import MultiCameraRig
    from brain.perception.camera_sim import PyBulletCameraSim
    from brain.runtime.domain_randomizer import (
        HIDDEN_COMPETITION_TASKS,
        PUBLIC_COMPETITION_TASKS,
        apply_domain_randomization,
        render_goal_scene,
        sample_domain_randomization,
    )
    from brain.runtime.sim_adapter import PyBulletSimAdapter
    from sim.dashboard.local_studio import LocalPhysicsTwin

    twin = LocalPhysicsTwin()
    adapter = PyBulletSimAdapter(twin)
    rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(160, 120), apriltags_allowed=False)
    grounder = AsyncGoalGrounder(backend="local_parser")
    try:
        with PyBulletCameraSim(rig=rig, cfg=twin.cfg) as cam_sim:
            for task, seed in ((PUBLIC_COMPETITION_TASKS[1], 102), (HIDDEN_COMPETITION_TASKS[0], 23)):
                rand_cfg = sample_domain_randomization(
                    seed, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
                )
                apply_domain_randomization(twin, rand_cfg, cam_sim=cam_sim, rig=rig, reset_sim=True)
                belief = adapter.build_sim_debug_belief(apriltags_allowed=False)
                # Live overhead camera WITH robot arm visible!
                current_rgb_with_arm = cam_sim.render_overhead(hide_robot=False).rgb
                goal_rgb = render_goal_scene(twin, task, rand_cfg=rand_cfg, rig=rig, overhead_res=(320, 240))
                K = rig.overhead_intrinsics.K
                T_cw = rig.overhead_extrinsics.inverse().to_matrix()

                res = grounder.ground_sync(
                    task.instruction,
                    belief,
                    overhead_rgb=current_rgb_with_arm,
                    goal_image_rgb=goal_rgb,
                    camera_K=K,
                    camera_T_cam_world=T_cw,
                )
                assert not res.validation_errors, f"{task.task_id}: {res.validation_errors}"
                assert res.goal_analysis is not None
                assert res.goal_analysis.used_current_diff is False
                expected_slots = {obj: slot for obj, slot in task.slot_assignments}
                assert res.goal.slot_targets == expected_slots, (
                    f"{task.task_id}: got {res.goal.slot_targets}, expected {expected_slots}"
                )
    finally:
        grounder.shutdown(wait=True)
        pybullet.disconnect(twin.cid)


# ---------------------------------------------------------------------------
# 8. Optional Live Local Open-Source HuggingFace VLM Inference Test (Single + Dual-Image)
# ---------------------------------------------------------------------------

def test_live_local_hf_vlm_inference_if_enabled() -> None:
    """Runs real GPU inference with Qwen3-VL when VLM_RUN_LIVE_HF=1 or weights are locally cached."""
    model_id = os.environ.get("VLM_HF_MODEL", FAST_LOCAL_HF_MODEL)
    allow_dl = os.environ.get("VLM_RUN_LIVE_HF", "0") == "1"
    hf = HFLocalVLMBackend(model_id=model_id, allow_download=allow_dl)
    ok, reason = hf.is_available()
    if not ok:
        pytest.skip(f"Live local HF VLM skipped: {reason}")

    scene = _make_tabletop_scene()
    raw_rgb = _make_synthetic_overhead_rgb()
    grounder = AsyncGoalGrounder(backend=hf, max_repairs=1)
    try:
        res = grounder.ground_sync(
            "pick up the M8 brass nut near the 10 of hearts and place it on the aluminum fixture",
            scene,
            overhead_rgb=raw_rgb,
        )
        assert res.telemetry.backend == "hf_local"
        assert res.telemetry.is_neural_vlm is True
        assert not res.validation_errors, f"Validation errors: {res.validation_errors} | raw={res.raw_vlm_text}"
        assert len(res.goal.target_atoms) == 1
        pred, src_id, dst_id = res.goal.target_atoms[0]
        assert pred == "OnSurface"
        assert src_id in ("nut_m8_0", "nut_m8_1")
        assert dst_id == "fixture_plate"

        # Also verify exact unambiguous grounding (brass washer -> aluminum fixture)
        res_exact = grounder.ground_sync(
            "pick up the brass washer and place it on the aluminum fixture",
            scene,
            overhead_rgb=raw_rgb,
        )
        assert not res_exact.validation_errors
        assert res_exact.goal.target_atoms == [("OnSurface", "washer_m10_0", "fixture_plate")]

        # Dual-input (text + real PyBullet-rendered finished-scene picture) live Qwen3-VL inference!
        try:
            import pybullet as p_mod

            from brain.perception.calibration import MultiCameraRig
            from brain.perception.camera_sim import PyBulletCameraSim
            from brain.runtime.domain_randomizer import (
                PUBLIC_COMPETITION_TASKS,
                apply_domain_randomization,
                render_goal_scene,
                sample_domain_randomization,
            )
            from brain.runtime.sim_adapter import PyBulletSimAdapter
            from sim.dashboard.local_studio import LocalPhysicsTwin

            twin = LocalPhysicsTwin()
            adapter = PyBulletSimAdapter(twin)
            rig = MultiCameraRig.default_ur12e_rig(overhead_res=(320, 240), wrist_res=(160, 120), apriltags_allowed=False)
            rand_cfg = sample_domain_randomization(
                11, allow_pla=True, perturb_camera=True, perturb_fixture=True, perturb_lighting=True
            )
            task = PUBLIC_COMPETITION_TASKS[1]  # pub_2_hex_pocket: nut_m8_0 -> hex_m8
            try:
                with PyBulletCameraSim(rig=rig, cfg=twin.cfg) as cam_sim:
                    apply_domain_randomization(twin, rand_cfg, cam_sim=cam_sim, rig=rig, reset_sim=True)
                    belief = adapter.build_sim_debug_belief(apriltags_allowed=False)
                    cur_oh = cam_sim.render_overhead(hide_robot=True).rgb
                    goal_pic = render_goal_scene(twin, task, rand_cfg=rand_cfg, rig=rig, overhead_res=(320, 240))
                    K = rig.overhead_intrinsics.K
                    T_cw = rig.overhead_extrinsics.inverse().to_matrix()
                    res_dual = grounder.ground_sync(
                        task.instruction,
                        belief,
                        overhead_rgb=cur_oh,
                        goal_image_rgb=goal_pic,
                        camera_K=K,
                        camera_T_cam_world=T_cw,
                    )
                assert res_dual.telemetry.backend == "hf_local"
                assert res_dual.telemetry.num_images == 2
                assert not res_dual.validation_errors, f"Dual-image VLM errors: {res_dual.validation_errors} | raw={res_dual.raw_vlm_text}"
                assert any(a[0] == "SeatedInHexPocket" and a[2] == "hex_m8" for a in res_dual.goal.target_atoms), (
                    f"Expected SeatedInHexPocket(_, hex_m8), got {res_dual.goal.target_atoms} | raw={res_dual.raw_vlm_text}"
                )
            finally:
                p_mod.disconnect(twin.cid)
        except ImportError:
            pass

        # Also verify live 4-keyframe ReferenceObjectSelector with visually moving held object
        traj = np.linspace([-0.14, 0.24, 0.04], [0.13, 0.23, 0.02], num=8)
        per_frame_objs = []
        for idx in (0, 2, 5, 7):
            objs_k = []
            for o in scene.objects:
                if o.id == "nut_m8_0":
                    objs_k.append(
                        _make_obj(
                            o.id,
                            o.obj_type,
                            tuple(float(v) for v in traj[idx]),
                            name=o.name,
                            material=o.material,
                            color=o.color,
                            extents=tuple(float(v) for v in o.bbox_extents),
                            symmetry=o.symmetry,
                        )
                    )
                else:
                    objs_k.append(o)
            per_frame_objs.append(objs_k)
        sel = ReferenceObjectSelector(backend=hf, max_repairs=1)
        ref_res = sel.select_ref_object(
            [raw_rgb] * 4,
            moved_object_id="nut_m8_0",
            scene_or_candidates=scene,
            objects_per_frame=per_frame_objs,
            moved_obj_trajectory=traj,
        )
        assert ref_res.telemetry.backend == "hf_local"
        assert ref_res.telemetry.is_neural_vlm is True
        assert ref_res.ref_object_id == "fixture_plate"
        print(
            f"\n[LIVE VLM OK] model={hf.model_id} | goal={res.goal.format_atoms()} "
            f"({res.telemetry.latency_ms:.0f} ms, repaired={res.telemetry.repaired}) | "
            f"o_ref={ref_res.ref_object_id} ({ref_res.telemetry.latency_ms:.0f} ms)"
        )
    finally:
        grounder.shutdown(wait=True)
