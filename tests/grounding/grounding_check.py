"""Sim-free, CPU-only check of Brain's instruction grounding: phrasing -> plan (part, seat, order).

Copied from Learn zeus/grounding-eval f95185b variant_suite/grounding_check.py and adapted to v2+ Brain: candidates carry
est_size_m (measured from the projected outline the way perception.py does, see blob_size_m), dist_to_tray and
dist_to_robot; a standing-bolt goal is the washer_on_bolt kind v2+ perception reports.

Calls Brain's real planner, policy/local_vlm.py LocalVLMReasoner.plan_episode, with the VLM off
(RC_DISABLE_VLM=1, Brain's own switch), on a synthetic ground-truth SceneAnalysis. No images, no
rendering, no physics: Brain's perception is replaced by what a perfect one would report.

Three perception assumptions per phrasing:
  ideal   goal seats = the true goal seats, candidates = only the parts that must move
  decoys  goal seats = the true goal seats, candidates = every part on the table
  text    no goal-seat evidence,            candidates = every part on the table
Each is run over every table layout (parts permuted over fixed -y slots) and both goal-seat
score orders. A phrasing is "right" only if every layout gives the expected plan.

Run (any Python with numpy, cv2, torch, scipy, PIL), BRAIN_FIX_<NAME>=1 to turn a fix on:
  python tests/grounding/grounding_check.py tests/grounding/heldout60.json --out-md table.md --out-json raw.json
"""
import argparse
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PACK_MANIFEST = Path(__file__).with_name("kit_manifest.json")  # dimensions from the pack's fasteners manifest
# Plausible lying-part positions on the -y side of the table (world x, y), around the public spawn regions.
SLOTS = [(0.70, -0.15), (0.70, -0.34), (0.87, -0.07), (0.80, -0.25), (0.60, -0.30), (0.88, -0.36)]
MODES = {"ideal": (True, False), "decoys": (True, True), "text": (False, True)}  # (goal seats known, decoys detected)
NEAREST_MARGIN = 0.03  # rc_engine/tasks/variation.py
MAX_LAYOUTS = 720
IN_STYLE = {"size_word", "nearest_farthest", "order_word", "public"}  # organiser-style wording; the rest is stress


def load_brain(root):
    if (root / "policy" / "local_vlm.py").is_file():
        pkg_root = root
    elif (root / "submission" / "policy" / "local_vlm.py").is_file():
        pkg_root = root / "submission"
    else:
        sys.exit(f"{root} has no policy/local_vlm.py")
    os.environ["RC_DISABLE_VLM"] = "1"  # Brain's own VLM-off switch (local_vlm.py load())
    sys.path.insert(0, str(pkg_root))
    from policy import kinematics_safety, local_vlm, perception

    reasoner = local_vlm.LocalVLMReasoner()
    reasoner.load(Path("/nonexistent-weights"))
    assert not reasoner.is_neural_vlm
    return kinematics_safety, local_vlm, perception, reasoner


def kit_boxes(manifest):
    """kit id -> lying bounding box (x, y, z) in metres."""
    boxes = {}
    for p in json.loads(manifest.read_text())["parts"]:
        if p["kind"] == "bolt":
            box = (p["length"] + p["head_height"], p["across_flats"], p["across_flats"])
        elif p["kind"] == "nut":
            box = (p["across_flats"], p["across_flats"], p["thickness"])
        else:
            box = (p["outer_diameter"], p["outer_diameter"], p["thickness"])
        boxes[p["file"].removesuffix(".obj")] = box
    return boxes


def blob_size_m(ks, perception, kit, box, xy, yaw=0.0):
    """est_size_m as Brain's perception measures it, from the part's outline projected into the right camera.

    Off: the box diagonal of perception.py detect_source_parts. BRAIN_FIX_SIZE_MEASURE on: perception.measured_size_m.
    """
    # shortcut: a flat outline at the part's top height, long axis along world x (no yaw, no side faces, no mask noise);
    # render real frames to measure what the real blob adds.
    kind = kit.split("_")[0]
    if kind == "bolt":
        outline = [(-box[0] / 2, -box[1] / 2), (box[0] / 2, -box[1] / 2), (box[0] / 2, box[1] / 2), (-box[0] / 2, box[1] / 2)]
    else:  # hex nut (corner radius = across-flats / sqrt 3) or washer (32-gon)
        n, r = (6, box[0] / math.sqrt(3)) if kind == "nut" else (32, box[0] / 2)
        outline = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    cy, sy = math.cos(yaw), math.sin(yaw)
    outline = [(cy * dx - sy * dy, sy * dx + cy * dy) for dx, dy in outline]
    z = 0.015  # perception.py z_est for a lying part
    p_cam, r_cam, fovy = ks.cam_pose_and_fovy("right")
    uv = ks.project_world_to_cam(np.array([[xy[0] + dx, xy[1] + dy, z] for dx, dy in outline]), p_cam, r_cam, fovy)
    x0, y0 = int(math.floor(uv[:, 0].min())), int(math.floor(uv[:, 1].min()))
    w, h = int(math.ceil(uv[:, 0].max())) - x0, int(math.ceil(uv[:, 1].max())) - y0
    area_px = 0.5 * abs(float(np.dot(uv[:, 0], np.roll(uv[:, 1], 1)) - np.dot(uv[:, 1], np.roll(uv[:, 0], 1))))
    if hasattr(perception, "measured_size_m") and perception.fix_on("SIZE_MEASURE"):
        return perception.measured_size_m("right", uv, area_px, z, False)
    p1 = ks.intersect_plane_z(*ks.cam_ray_world("right", float(x0), float(y0 + h)), z)  # perception.py detect_source_parts
    p2 = ks.intersect_plane_z(*ks.cam_ray_world("right", float(x0 + w), float(y0)), z)
    return float(np.linalg.norm(p2[:2] - p1[:2])) if (p1 is not None and p2 is not None) else 0.055


def candidate(ks, perception, kit, box, xy):
    """What a clean detection of a part lying at xy looks like to Brain: true footprint, right-camera pixel scale."""
    # shortcut: aspect is the true length/width (no yaw or bbox noise; a bolt lying diagonal in the image really reads
    # ~1.0 at perception.py:631) and area ignores part height; render real frames when shape-cue noise must be measured.
    p_cam, r_cam, fovy = ks.cam_pose_and_fovy("right")
    o, dx, dy = ks.project_world_to_cam(np.array([[xy[0], xy[1], 0.0], [xy[0] + 0.01, xy[1], 0.0], [xy[0], xy[1] + 0.01, 0.0]]),
                                        p_cam, r_cam, fovy)
    px2_per_m2 = abs(float(np.linalg.det(np.array([dx - o, dy - o])))) / 1e-4  # range and table foreshortening included
    area, aspect = 0.8 * box[0] * box[1] * px2_per_m2, box[0] / box[1]
    tray = ks.seat_world_pos(*ks.FIXTURE_NOMINAL_XY, ks.FIXTURE_NOMINAL_YAW, "tray")
    w, h = math.sqrt(area * aspect), math.sqrt(area / aspect)
    return perception.DetectedCandidate(
        mark_id=0, pos_world=np.array([xy[0], xy[1], 0.015]), bbox_right=(int(o[0] - w / 2), int(o[1] - h / 2), int(w), int(h)),
        area_px=int(area), aspect=float(aspect), is_tall=False,
        est_kind="bolt" if aspect >= 1.55 else "nut_or_washer",  # perception.py detect_source_parts rule
        dist_to_fixture=math.hypot(xy[0] - ks.FIXTURE_NOMINAL_XY[0], xy[1] - ks.FIXTURE_NOMINAL_XY[1]),
        est_size_m=blob_size_m(ks, perception, kit, box, xy),
        dist_to_tray=math.hypot(xy[0] - tray[0], xy[1] - tray[1]), dist_to_robot=math.hypot(*xy))  # perception.py:818-821


def read_scene(scene, boxes, where):
    kits = {p["name"]: p["kit"] for p in scene["parts"]}
    decoys = []
    for d in scene.get("decoys") or []:
        name = d if isinstance(d, str) else d.get("part") or d.get("name")
        if isinstance(d, dict) and "kit" in d:
            kits.setdefault(name, d["kit"])
        decoys.append(name)
    for i, kit in enumerate(scene.get("clutter") or []):  # static like a decoy, and a rival for "nearest"
        kits[f"clutter_{i}"] = kit
    goals = [(g["part"], g["seat"], g.get("on")) for g in scene["goals"]]
    for name in decoys + [g[0] for g in goals]:
        if name not in kits:
            raise ValueError(f"{where}: part {name!r} is not in scene.parts")
    for name, kit in kits.items():
        if kit not in boxes:
            raise ValueError(f"{where}: unknown kit {kit!r} for {name!r}")
    if len(kits) > len(SLOTS):
        raise ValueError(f"{where}: {len(kits)} parts, only {len(SLOTS)} table slots")
    return kits, goals, decoys


def when_holds(when, layout, kits, tray_xy):
    """rc_engine variation.check_conditions: the named part is nearest (to the tray, else the robot base) among its kind."""
    for cond in [when] if isinstance(when, str) else when or ():
        kind, name, *rest = cond.split(":")
        if kind != "nearest" or name not in layout:
            raise ValueError(f"unsupported when condition {cond!r}")
        ref = np.array(tray_xy if rest and rest[0] == "tray" else (0.0, 0.0))
        dist = {n: float(np.linalg.norm(np.array(xy) - ref)) for n, xy in layout.items()}
        shape = kits[name].split("_")[0]
        if any(dist[n] < dist[name] + NEAREST_MARGIN for n in layout if n != name and kits[n].split("_")[0] == shape):
            return False
    return True


def judge(got, expected, ordered):
    """got/expected: [(kit, seat)] in execution order -> (right?, reason)."""
    missing, extra = Counter(expected) - Counter(got), Counter(got) - Counter(expected)
    if missing or extra:
        asked = {k for k, _ in expected}
        parts = [f"missing {k}->{s}" for k, s in missing.elements()]
        parts += [f"{'wrong seat' if k in asked else 'unasked part'} {k}->{s}" for k, s in extra.elements()]
        return False, "; ".join(parts) if got else "empty plan"
    if ordered and got != expected:
        return False, "wrong order"
    return True, ""


assert judge([("b", "tray")], [("b", "tray")], True) == (True, "")
assert judge([("n", "hex_m30"), ("b", "bore_m16")], [("b", "bore_m16"), ("n", "hex_m30")], False)[0]
assert judge([("n", "hex_m30"), ("b", "bore_m16")], [("b", "bore_m16"), ("n", "hex_m30")], True) == (False, "wrong order")
assert judge([("d", "bore_m24")], [("b", "bore_m16")], False) == (False, "missing b->bore_m16; unasked part d->bore_m24")
assert judge([], [("b", "tray")], False) == (False, "empty plan")


def check_phrasing(brain, boxes, scene, phrasing, where):
    ks, local_vlm, perception, reasoner = brain
    if "variant" in phrasing:  # scene.variants[i] replaces parts/goals/decoys for this phrasing
        scene = {**scene, **scene["variants"][phrasing["variant"]]}
    kits, goals, decoys = read_scene(scene, boxes, where)
    pose = (*ks.FIXTURE_NOMINAL_XY, ks.FIXTURE_NOMINAL_YAW)
    tray_xy = ks.seat_world_pos(*pose, "tray")[:2]
    expected = [(e["part_kit"], e["seat"]) for e in sorted(phrasing["expected"], key=lambda e: e.get("order", 0))]
    ordered = bool(scene.get("ordered"))
    goal_ids = [s for s in ks.ALL_SEAT_IDS if s in {g[1] for g in goals}]
    on_part = next((on for _, seat, on in goals if seat is None), None)  # goal "on another part", no fixture seat
    unknown = {g[1] for g in goals} - set(ks.ALL_SEAT_IDS) - {None}
    if unknown:
        raise ValueError(f"{where}: seats {sorted(unknown)} are not Brain fixture seats")
    layouts = [dict(zip(kits, slots)) for slots in itertools.islice(itertools.permutations(SLOTS, len(kits)), MAX_LAYOUTS)]
    layouts = [lay for lay in layouts if when_holds(phrasing.get("when"), lay, kits, tray_xy)]
    result = {"inst_seats": [s if isinstance(s, str) else "/".join(s)  # e6696b7 returns (seat, kind) pairs
                             for s in local_vlm._detect_instruction_seat_order(phrasing["text"])], "layouts": len(layouts), "modes": {}}
    for mode, (goal_cv, see_decoys) in MODES.items():
        visible = [n for n in kits if see_decoys or n in {g[0] for g in goals}]
        runs = []
        for lay in layouts:
            cands = sorted((candidate(ks, perception, kits[n], boxes[kits[n]], lay[n]) for n in visible),
                           key=lambda c: (c.bbox_right[0], c.bbox_right[1]))  # perception.py sort
            by_pos = {tuple(lay[n]): n for n in visible}
            names = {}
            for i, c in enumerate(cands, 1):
                c.mark_id = i
                names[i] = by_pos[(c.pos_world[0], c.pos_world[1])]
            # Real goal-seat scores are unknown, so try both orders of equal-score seats.
            for seat_order in ((goal_ids, goal_ids[::-1]) if goal_cv and len(goal_ids) > 1 else (goal_ids,)):
                seats = [perception.GoalSeatEvidence(s, str(ks.FIXTURE_SEATS_LOCAL[s]["kind"]), 2.0, 0.0,
                                                     ks.seat_world_pos(*pose, s)) for s in seat_order] if goal_cv else []
                if goal_cv and on_part:  # the only way Brain can express it: perception.py's off-fixture "table_target"
                    seats.append(perception.GoalSeatEvidence("table_target", "washer_on_bolt", 0.9, 0.0,  # v2+ perception.py kind for a standing shank
                                                             np.array([*lay[on_part], 0.015])))
                analysis = perception.SceneAnalysis(pose, [perception.DetectedCandidate(**vars(c)) for c in cands], seats, [])
                plan = reasoner.plan_episode({"right": None}, {"right": None, "wrist": None}, analysis, phrasing["text"])
                steps = [(kits[names[p.mark_id]], None if p.seat_id == "table_target" else p.seat_id, p.est_kind)
                         for p in plan if not p.is_blocker_clear]
                ok, reason = judge([s[:2] for s in steps], expected, ordered)
                runs.append((ok, reason, "; ".join(f"{i}. {k}->{s} (as {e})" for i, (k, s, e) in enumerate(steps, 1)) or "(none)"))
        n_ok = sum(r[0] for r in runs)
        shown = next((r for r in runs if not r[0]), runs[0]) if runs else (False, "no layout satisfies `when`", "")
        verdict = "right" if runs and n_ok == len(runs) else ("wrong" if n_ok == 0 else "unstable")
        reason = shown[1] + (f" [{n_ok}/{len(runs)} layouts right]" if verdict == "unstable" else "")
        result["modes"][mode] = {"verdict": verdict, "right": n_ok, "runs": len(runs), "plan": shown[2], "reason": reason,
                                 "reasons": dict(Counter(r[1] for r in runs if not r[0]))}
    return result


def check_set(brain, boxes, phrasings):
    """Every phrasing of a phrasings file -> one result row each."""
    rows = []
    for design in json.loads(Path(phrasings).read_text())["designs"]:
        for ph in design["phrasings"]:
            res = check_phrasing(brain, boxes, design["scene"], ph, f"design {design['design']} {ph['id']}")
            rows.append({"id": ph["id"], "design": design["design"], "title": design.get("title", ""),
                         "category": ph.get("category", ""),
                         "group": "in-style" if ph.get("category") in IN_STYLE else "stress", "text": ph["text"], "when": ph.get("when"),
                         "expected": ph["expected"], "ordered": bool(design["scene"].get("ordered")), **res})
    return rows


def accuracy_table(rows, key, title):
    groups = defaultdict(list)
    for r in rows:
        groups[str(r[key])].append(r)
    groups["ALL"] = rows
    out = [f"\n## Accuracy by {title}\n", "| " + title + " | n | " + " | ".join(MODES) + " |", "|---|---|" + "---|" * len(MODES)]
    for name, grp in groups.items():
        cells = [f"{sum(r['modes'][m]['verdict'] == 'right' for r in grp)}/{len(grp)}" for m in MODES]
        out.append(f"| {name} | {len(grp)} | " + " | ".join(cells) + " |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phrasings", type=Path)
    ap.add_argument("--brain", type=Path, default=Path(__file__).resolve().parents[2], help="Brain tree: the directory holding policy/")
    ap.add_argument("--pack-manifest", type=Path, default=PACK_MANIFEST)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    rows = check_set(load_brain(args.brain.resolve()), kit_boxes(args.pack_manifest), args.phrasings)

    cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
    md = [f"# Brain grounding check: {args.phrasings.name}", "",
          f"Brain snapshot `{args.brain}`, planner `LocalVLMReasoner.plan_episode` with the VLM off (geometric composer). "
          "No sim, no images: perception is a synthetic ground truth.", "",
          "Modes: **ideal** = true goal seats + only the moving parts detected; **decoys** = true goal seats + every part "
          "detected; **text** = no goal-seat evidence + every part detected. right = every table layout gives the expected "
          "plan; unstable = only some layouts do (counted as not right). The plan column is the ideal-mode plan "
          "(a failing layout when one exists).", "",
          "| id | category | text | plan (ideal) | right/wrong | reason | decoys | text |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["modes"]
        seats = ",".join(r["inst_seats"]) or "none"
        others = [m[k]["verdict"] + (f": {m[k]['reason']}" if m[k]["reason"] else "") for k in ("decoys", "text")]
        md.append("| " + " | ".join(cell(x) for x in (
            r["id"], r["category"], r["text"], m["ideal"]["plan"], m["ideal"]["verdict"],
            (m["ideal"]["reason"] + " " if m["ideal"]["reason"] else "") + f"[text seats: {seats}]", *others)) + " |")
    tables = accuracy_table(rows, "group", "group") + accuracy_table(rows, "category", "category") + accuracy_table(rows, "design", "design")
    md += tables
    args.out_md.write_text("\n".join(md) + "\n")
    if args.out_json:
        args.out_json.write_text(json.dumps({"brain": str(args.brain), "phrasings": str(args.phrasings), "results": rows}, indent=1))
    print("\n".join(tables))


if __name__ == "__main__":
    main()
