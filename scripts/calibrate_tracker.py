#!/usr/bin/env python3
"""Calibrate unified tracker miss, false-alarm, jaw-width, and wrist-presence models on seeds 200-202.

Strictly uses seeds 200, 201, 202 ONLY (never 1000-1002 or 3000-3002). Saves fitted parameters to
`brain/perception/tracker_model.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ALLOWED_CALIBRATION_SEEDS = frozenset({200, 201, 202})

DEFAULT_CAL_SPECS = (
    ("hv_05_nut_m36_pocket", "out/symskill_evals/evals/tasks/packs/tier_v1/hv_05_nut_m36_pocket.json"),
    ("w_07_n36_on_edge_pocket", "out/symskill_evals/evals/tasks/packs/tier_w2/w_07_n36_on_edge_pocket.json"),
    ("a4_bolt_standing_in_tray", "out/symskill_evals/evals/tasks/packs/tier_a/a4_bolt_standing_in_tray.json"),
    (
        "hv_09_bolt_m30_stand_tray",
        "out/symskill_evals/evals/tasks/packs/tier_v2/hv_09_bolt_m30_stand_tray.json",
    ),
)


def collect_episode_samples(spec_path: str, seed: int, episode_seconds: float = 50.0) -> dict:
    if seed not in ALLOWED_CALIBRATION_SEEDS:
        raise ValueError(f"calibration seed {seed} not in {sorted(ALLOWED_CALIBRATION_SEEDS)}")

    from brain.symskill import cell

    cell.import_engine()
    from rc_engine.tasks.tabletop import TabletopEnv

    from brain.perception.pose_distribution import calibrate_object
    from brain.perception.tracker_model import (
        cad_view_visibility,
        pad_contact_geometry,
        wrist_presence_features,
    )
    from brain.symskill.goal_binding import (
        InstructionSpec,
        expand_quantified_goals,
        parse_goal_specification,
        parse_instruction_specification,
    )
    from brain.symskill.hybrid import HybridSymbolicExecutor
    from brain.symskill.perception_scoring import perturb_cameras_and_table
    from brain.symskill.sim_interface import ObservedEngineAdapter

    task = cell.load_task_spec(REPO / spec_path)
    env = TabletopEnv(task)
    env.render = True
    env.max_steps = round(episode_seconds * 20.0)

    view_samples: list[dict] = []
    obj3d_samples: list[dict] = []
    fa_samples: list[dict] = []
    presence_samples: list[dict] = []
    jaw_samples: list[dict] = []
    n_ticks = 0

    try:
        initial_obs = env.reset(seed, {"profile": "public"})
        pert = perturb_cameras_and_table(env, seed)
        initial_obs = env._obs()
        plane_truth = np.asarray(pert["true_plane"], dtype=np.float64)
        n_raw = np.array([-plane_truth[0], -plane_truth[1], 1.0], dtype=np.float64)
        n_norm = max(float(np.linalg.norm(n_raw)), 1e-9)
        true_n = n_raw / n_norm
        true_d = -float(plane_truth[2]) / n_norm

        sim = ObservedEngineAdapter(env, initial_obs=initial_obs, seed=seed)
        provider = sim.provider
        perc = provider.perception

        # Capture the exact modes, held_maps, wrist_frame, and uncached detections during raw_scene
        # WITHOUT running objects.estimate twice per tick!
        orig_raw_scene = perc.raw_scene
        orig_mf = perc.measurement_factors
        captured: dict = {"modes": {}, "hands": {}, "wrist_frame": None, "held_maps": None}

        def wrapped_mf(frame, maps, calibration, occluder=None):
            m, px = orig_mf(frame, maps, calibration, occluder=occluder)
            captured["modes"][frame.view] = m
            return m, px

        def wrapped_raw_scene(bundle, calibration, episode, occluders=None):
            nonlocal n_ticks
            captured["modes"] = {}
            # Always force uncached table estimation during calibration so we measure real miss rates!
            perc._table_object_cache = None
            record, arrays = orig_raw_scene(bundle, calibration, episode, occluders=occluders)
            n_ticks += 1
            modes = dict(captured["modes"])
            wrist_frame = next((f for f in bundle if f.view == "wrist"), None)
            held_maps = (
                perc._held_kp.maps(wrist_frame.rgb)
                if (wrist_frame is not None and perc._held_kp is not None)
                else None
            )

            cal_objs = [calibrate_object(dict(o)) for o in record["objects"]]
            ref_v = record.get("reference")
            if ref_v is None or wrist_frame is None:
                return record, arrays
            hand = record["hands"][ref_v]
            H_hand = np.asarray(hand["H"], dtype=np.float64)
            pad_centre_w = np.asarray(hand["pad_centre"], dtype=np.float64)
            pad_centre_h = np.linalg.solve(H_hand, np.r_[pad_centre_w, 1.0])[:3]
            pad_size = np.asarray(hand["pad_size"], dtype=np.float64)
            aperture_m = float(hand["aperture"])
            opening = float(wrist_frame.opening)

            # Gather simulator truth parts (OFFLINE CALIBRATION ONLY!)
            truth_parts = []
            names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
            for name in names:
                pos, R = env.part_pose(name)
                part_id = env._parts[name].part.part_id
                T_w = np.eye(4)
                T_w[:3, :3] = np.asarray(R, dtype=np.float64)
                T_w[:3, 3] = np.asarray(pos, dtype=np.float64)
                h_above = float(np.dot(true_n, T_w[:3, 3]) + float(true_d))
                verts, pspec = perc.objects.cad[part_id]
                T_h = np.linalg.solve(H_hand, T_w)
                pg = pad_contact_geometry(verts, T_h, pad_centre_h, pad_size)
                is_held = bool(
                    h_above > 0.020
                    and pg["min_dist_xz_m"] < 0.025
                    and pg["y_center_offset_m"] < 0.045
                    and aperture_m > 0.004
                    and aperture_m <= pg["cad_width_m"] + 0.020
                )
                truth_parts.append(
                    {
                        "name": name,
                        "part_id": part_id,
                        "kind": pspec["kind"],
                        "T_w": T_w,
                        "T_h": T_h,
                        "verts": verts,
                        "h_above": h_above,
                        "pad_geom": pg,
                        "is_held": is_held,
                    }
                )

            det_matched = [False] * len(cal_objs)
            for tp in truth_parts:
                best_j = None
                best_d = 0.05
                for j, o in enumerate(cal_objs):
                    d = float(np.linalg.norm(np.asarray(o["T_world_object"])[:3, 3] - tp["T_w"][:3, 3]))
                    if d < best_d:
                        best_d = d
                        best_j = j
                matched_views = set()
                if best_j is not None:
                    det_matched[best_j] = True
                    matched_views = set(cal_objs[best_j].get("assignment", {}).keys())

                per_view_vis = {}
                for v, m in modes.items():
                    vis = cad_view_visibility(tp["verts"], tp["T_w"], m)
                    view_has_det = v in matched_views
                    if not view_has_det and vis["center_uv"] is not None and len(m.uv) > 0:
                        cuv = np.asarray(vis["center_uv"], dtype=np.float64)
                        dists_px = np.linalg.norm(m.uv - cuv[None, :], axis=1)
                        if float(np.min(dists_px)) <= 20.0:
                            view_has_det = True
                    thr = float(m.threshold) if np.isfinite(m.threshold) else None
                    per_view_vis[v] = {
                        "vis_frac": vis["vis_frac"],
                        "area_px": vis["area_px"],
                        "heat_max": vis["heat_max"],
                        "has_trunc": thr is not None,
                        "thr": 0.0 if thr is None else float(np.clip(thr, -10.0, 10.0)),
                        "detected": int(view_has_det),
                    }
                    if vis["in_front"] and vis["area_px"] > 0.0:
                        view_samples.append(
                            {
                                "seed": seed,
                                "view": v,
                                "kind": tp["kind"],
                                "is_held": int(tp["is_held"]),
                                "vis_frac": vis["vis_frac"],
                                "area_px": vis["area_px"],
                                "has_trunc": int(thr is not None),
                                "thr": 0.0 if thr is None else float(np.clip(thr, -10.0, 10.0)),
                                "detected": int(view_has_det),
                            }
                        )
                obj3d_samples.append(
                    {
                        "seed": seed,
                        "kind": tp["kind"],
                        "is_held": int(tp["is_held"]),
                        "detected_3d": int(best_j is not None),
                        "views": per_view_vis,
                    }
                )

            for j, o in enumerate(cal_objs):
                if not det_matched[j]:
                    fa_samples.append(
                        {
                            "seed": seed,
                            "existence": float(o["existence_probability"]),
                            "n_views": len(o.get("views", ())),
                            "kind": o["object_type"],
                        }
                    )

            held_truths = [tp for tp in truth_parts if tp["is_held"]]
            cmd_open = getattr(sim, "g_cmd", None)
            if held_truths:
                tp = held_truths[0]
                if tp["kind"] in ("bolt", "nut") and perc._held_net is not None:
                    net_out = perc._held_net.infer(wrist_frame.rgb, opening, tp["kind"])
                    feats = wrist_presence_features(
                        tp["verts"],
                        tp["T_h"],
                        H_hand,
                        modes["wrist"],
                        held_maps,
                        pad_centre_h,
                        pad_size,
                        aperture_m,
                        net_out=net_out,
                    )
                    feats_net = wrist_presence_features(
                        tp["verts"],
                        net_out["T_hand_object"],
                        H_hand,
                        modes["wrist"],
                        held_maps,
                        pad_centre_h,
                        pad_size,
                        aperture_m,
                        net_out=net_out,
                    )
                    jaw_samples.append(
                        {
                            "seed": seed,
                            "held": True,
                            "part_id": tp["part_id"],
                            "kind": tp["kind"],
                            "opening": opening,
                            "commanded_opening": float(cmd_open) if cmd_open is not None else None,
                            "aperture_m": aperture_m,
                            "cad_width_m": tp["pad_geom"]["cad_width_m"],
                            "err_m": aperture_m - tp["pad_geom"]["cad_width_m"],
                            "min_dist_xz_m": tp["pad_geom"]["min_dist_xz_m"],
                            "y_off_m": tp["pad_geom"]["y_center_offset_m"],
                        }
                    )
                    presence_samples.append({"seed": seed, "label": 1, "regime": "held_truth_pose", **feats})
                    presence_samples.append(
                        {"seed": seed, "label": 1, "regime": "held_net_pose", **feats_net}
                    )
            else:
                if cmd_open is not None and float(cmd_open) < 0.8 and opening <= float(cmd_open) + 0.005:
                    jaw_samples.append(
                        {
                            "seed": seed,
                            "held": False,
                            "opening": opening,
                            "commanded_opening": float(cmd_open),
                            "aperture_m": aperture_m,
                        }
                    )
                candidates_neg = [tp for tp in truth_parts if tp["kind"] in ("bolt", "nut")]
                if candidates_neg and perc._held_net is not None:
                    tp = candidates_neg[0]
                    net_out = perc._held_net.infer(wrist_frame.rgb, opening, tp["kind"])
                    feats_neg = wrist_presence_features(
                        tp["verts"],
                        net_out["T_hand_object"],
                        H_hand,
                        modes["wrist"],
                        held_maps,
                        pad_centre_h,
                        pad_size,
                        aperture_m,
                        net_out=net_out,
                    )
                    regime = (
                        "empty_closed"
                        if opening <= 0.25
                        else ("empty_preopen" if opening <= 0.80 else "empty_open")
                    )
                    near_table_part = any(
                        p["pad_geom"]["min_dist_xz_m"] < 0.025 and p["pad_geom"]["y_center_offset_m"] < 0.045
                        for p in truth_parts
                    )
                    if not near_table_part:
                        presence_samples.append({"seed": seed, "label": 0, "regime": regime, **feats_neg})
            return record, arrays

        perc.measurement_factors = wrapped_mf
        perc.raw_scene = wrapped_raw_scene

        instruction_text = str(env.spec.instruction)
        instruction_spec = InstructionSpec(instruction=instruction_text)
        parsed = parse_instruction_specification(instruction_spec.instruction)
        goal_specs = expand_quantified_goals(parse_goal_specification(instruction_spec), sim.scene())
        standing = [g for g in goal_specs if g.seat == "tray" and g.pose == "standing"]
        ex = HybridSymbolicExecutor(sim, ordered=bool(parsed["ordered"]), goal_specifications=goal_specs)
        if standing:
            ex._refresh_goal_binding()
            if ex.bindings:
                ex.driver.stand_bolt_in_tray(ex.bindings[0].object_id)
        else:
            ex.run()
        sim.close()
    except Exception as exc:
        print(f"  [warn] {spec_path} seed {seed}: {exc}", flush=True)
    finally:
        env.close()

    return {
        "n_ticks": n_ticks,
        "view_samples": view_samples,
        "obj3d_samples": obj3d_samples,
        "fa_samples": fa_samples,
        "presence_samples": presence_samples,
        "jaw_samples": jaw_samples,
    }


def fit_models(all_data: dict) -> dict:
    from brain.perception.tracker_model import PRESENCE_FEATURE_NAMES

    view_samples = all_data["view_samples"]
    obj3d_samples = all_data["obj3d_samples"]
    fa_samples = all_data["fa_samples"]
    presence_samples = all_data["presence_samples"]
    jaw_samples = all_data["jaw_samples"]
    n_ticks = max(1, int(all_data["n_ticks"]))

    def fit_view_lr(rows):
        X = np.array(
            [[r["vis_frac"], math.log1p(r["area_px"]), r["has_trunc"], r["thr"]] for r in rows],
            dtype=np.float64,
        )
        y = np.array([r["detected"] for r in rows], dtype=int)
        clf = LogisticRegression(C=2.0, max_iter=500)
        clf.fit(X, y)
        probs = clf.predict_proba(X)[:, 1]
        auc = float(roc_auc_score(y, probs)) if len(set(y)) > 1 else 0.5
        return [float(clf.intercept_[0])] + [float(c) for c in clf.coef_[0]], auc, len(rows), float(y.mean())

    pooled_coef, pooled_auc, pooled_n, pooled_rate = fit_view_lr(view_samples)
    per_view_coef = {}
    per_view_stats = {}
    for v in ("left", "right", "wrist"):
        rows_v = [r for r in view_samples if r["view"] == v]
        if len(rows_v) >= 20 and len({r["detected"] for r in rows_v}) > 1:
            c_v, auc_v, n_v, rate_v = fit_view_lr(rows_v)
            per_view_coef[v] = c_v
            per_view_stats[v] = {"n": n_v, "det_rate": round(rate_v, 4), "auc": round(auc_v, 4)}

    table_3d = [r for r in obj3d_samples if not r["is_held"]]

    def raw_p_det(v, rv):
        if rv["area_px"] <= 0 or rv["vis_frac"] <= 0:
            return 0.0
        w = np.asarray(per_view_coef.get(v, pooled_coef), dtype=np.float64)
        x = np.array([1.0, rv["vis_frac"], math.log1p(rv["area_px"]), float(rv["has_trunc"]), rv["thr"]])
        return float(np.clip(expit(float(np.dot(x, w))), 0.0, 0.96))

    p_views_3d = [[raw_p_det(v, rv) for v, rv in r["views"].items()] for r in table_3d]
    y_3d = np.array([r["detected_3d"] for r in table_3d], dtype=np.float64)

    def nll_alpha(a_arr):
        a = float(a_arr[0])
        loss = 0.0
        for ps, y in zip(p_views_3d, y_3d, strict=True):
            p_miss = 1.0
            for p in ps:
                p_miss *= (1.0 - p) ** a
            p_miss = float(np.clip(p_miss, 1e-4, 1.0 - 1e-4))
            loss += -(y * math.log(1.0 - p_miss) + (1.0 - y) * math.log(p_miss))
        return loss / max(len(y_3d), 1)

    res_a = minimize(nll_alpha, x0=[0.5], bounds=[(0.15, 1.0)], method="L-BFGS-B")
    view_tempering = float(res_a.x[0])

    fa_per_tick = float(len(fa_samples) / n_ticks)
    fa_high = [r for r in fa_samples if r["existence"] >= 0.3]
    fa_high_per_tick = float(len(fa_high) / n_ticks)
    workspace_vol = 0.85 * 1.45 * 0.25
    clutter_density = max(0.05, fa_high_per_tick / workspace_vol)

    held_jaw = [r for r in jaw_samples if r.get("held", True)]
    if held_jaw:
        errs = np.array([r["err_m"] for r in held_jaw], dtype=np.float64)
        bias_m = float(np.median(errs))
        mad = float(1.4826 * np.median(np.abs(errs - bias_m)))
        rms = float(np.sqrt(np.mean((errs - bias_m) ** 2)))
        sigma_width_m = float(np.clip(max(mad, rms), 0.0032, 0.012))
    else:
        bias_m = 0.0
        sigma_width_m = 0.006

    feat_names = list(PRESENCE_FEATURE_NAMES)
    X_p = np.array([[float(r[k]) for k in feat_names] for r in presence_samples], dtype=np.float64)
    y_p = np.array([int(r["label"]) for r in presence_samples], dtype=int)
    p_mean = X_p.mean(axis=0)
    p_scale = np.maximum(X_p.std(axis=0), 1e-4)
    X_pz = (X_p - p_mean) / p_scale
    clf_p = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    clf_p.fit(X_pz, y_p)
    probs_p = clf_p.predict_proba(X_pz)[:, 1]
    pres_auc = float(roc_auc_score(y_p, probs_p)) if len(set(y_p)) > 1 else 0.5

    seeds_p = np.array([int(r["seed"]) for r in presence_samples])
    loo_aucs = {}
    for s_val in sorted(set(seeds_p.tolist())):
        tr = seeds_p != s_val
        va = seeds_p == s_val
        if tr.any() and va.any() and len(set(y_p[tr])) > 1 and len(set(y_p[va])) > 1:
            c_loo = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
            c_loo.fit(X_pz[tr], y_p[tr])
            loo_aucs[str(s_val)] = round(
                float(roc_auc_score(y_p[va], c_loo.predict_proba(X_pz[va])[:, 1])), 4
            )

    regime_stats = {}
    for reg in sorted({r["regime"] for r in presence_samples}):
        idx = [i for i, r in enumerate(presence_samples) if r["regime"] == reg]
        ps = probs_p[idx]
        regime_stats[reg] = {
            "n": len(idx),
            "mean_prob": round(float(np.mean(ps)), 4),
            "p10": round(float(np.percentile(ps, 10)), 4),
            "p90": round(float(np.percentile(ps, 90)), 4),
        }

    return {
        "calibration_seeds": sorted(ALLOWED_CALIBRATION_SEEDS),
        "n_ticks": n_ticks,
        "detection": {
            "features": ["1", "vis_frac", "log1p(area_px)", "has_trunc", "thr"],
            "pooled": pooled_coef,
            "per_view": per_view_coef,
            "view_tempering": round(view_tempering, 4),
            "max_view_p_det": 0.96,
            "min_miss_prob": 0.005,
            "stats": {
                "pooled_n": pooled_n,
                "pooled_det_rate": round(pooled_rate, 4),
                "pooled_auc": round(pooled_auc, 4),
                "per_view": per_view_stats,
                "n_table_3d": len(table_3d),
                "table_3d_det_rate": round(float(y_3d.mean()), 4) if len(y_3d) else 0.0,
            },
        },
        "false_alarm": {
            "fa_per_tick": round(fa_per_tick, 4),
            "fa_high_per_tick": round(fa_high_per_tick, 4),
            "p_fa_local": round(float(np.clip(fa_high_per_tick * 0.02, 0.002, 0.05)), 5),
            "clutter_density_m3": round(clutter_density, 4),
        },
        "jaw_width": {
            "width_bias_m": round(bias_m, 5),
            "sigma_width_m": round(sigma_width_m, 5),
            "sigma_empty_m": 0.0025,
            "sigma_pad_dist_m": 0.015,
            "max_aperture_m": 0.130,
            "max_abs_llr": 10.0,
            "n_held_samples": len(jaw_samples),
        },
        "stall_gap": _calibrate_stall_gap_from_jaw_samples(jaw_samples, bias_m, sigma_width_m),
        "wrist_presence": {
            "features": feat_names,
            "mean": [float(v) for v in p_mean],
            "scale": [float(v) for v in p_scale],
            "coef": [float(v) for v in clf_p.coef_[0]],
            "intercept": float(clf_p.intercept_[0]),
            "prior_logit": 0.0,
            "stats": {
                "n_pos": int(np.sum(y_p == 1)),
                "n_neg": int(np.sum(y_p == 0)),
                "auc": round(pres_auc, 4),
                "loo_seed_auc": loo_aucs,
                "regimes": regime_stats,
            },
        },
    }


def _calibrate_stall_gap_from_jaw_samples(
    jaw_samples: list[dict], bias_m: float, sigma_width_m: float
) -> dict:
    """Derive stall-gap model + commanded squeeze from ArmReference aperture curve and held/empty samples."""
    from brain.perception.arm_reference import ArmReference

    cmd_grid = [round(0.025 * i, 3) for i in range(41)]
    q0 = np.zeros(6, dtype=np.float64)
    ap_grid = []
    ref = ArmReference()
    try:
        for c in cmd_grid:
            ref.set_joints(q0, c)
            ap_grid.append(round(float(ref.aperture), 6))
    finally:
        ref.close()
    held_jaw = [r for r in jaw_samples if r.get("held", True)]
    empty_jaw = [r for r in jaw_samples if not r.get("held", True)]
    empty_stalls = [
        float(r["aperture_m"]) - float(np.interp(float(r["commanded_opening"]), cmd_grid, ap_grid))
        for r in empty_jaw
        if r.get("commanded_opening") is not None
    ]
    held_stalls = [
        float(r["aperture_m"]) - float(np.interp(float(r["commanded_opening"]), cmd_grid, ap_grid))
        for r in held_jaw
        if r.get("commanded_opening") is not None
    ]
    if not empty_stalls:
        raise ValueError("no empty-jaw stall samples collected")
    arr_e = np.asarray(empty_stalls, dtype=np.float64)
    mu_e = round(float(np.median(arr_e)), 6)
    mad_e = 1.4826 * float(np.median(np.abs(arr_e - mu_e)))
    rms_e = float(np.sqrt(np.mean((arr_e - mu_e) ** 2)))
    sig_e = round(float(np.clip(max(mad_e, rms_e), 0.0003, 0.003)), 5)
    mu_c = round(max(0.001, -float(bias_m)), 6)
    sig_c = round(max(0.0015, float(sigma_width_m)), 5)
    return {
        "calibration_seeds": sorted(ALLOWED_CALIBRATION_SEEDS),
        "cmd_grid": cmd_grid,
        "aperture_grid_m": ap_grid,
        "empty_stall_mean_m": mu_e,
        "empty_stall_sigma_m": sig_e,
        "held_compression_mean_m": mu_c,
        "held_compression_sigma_m": sig_c,
        "derived_squeeze_m": round(mu_c + 2.0 * sig_c + 6.0 * sig_e, 6),
        "n_empty": len(empty_stalls),
        "n_held": len(held_jaw),
        "held_stall_min_mm": (round(float(min(held_stalls) * 1000.0), 2) if held_stalls else None),
        "empty_stall_max_mm": round(float(max(empty_stalls) * 1000.0), 2),
    }


def _run_job(args):
    name, spec, seed, ep_sec = args
    ts = time.time()
    ep = collect_episode_samples(spec, seed, episode_seconds=ep_sec)
    return name, seed, time.time() - ts, ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[200, 201, 202])
    ap.add_argument("--episode-seconds", type=float, default=45.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(REPO / "brain/perception/tracker_model.json"))
    args = ap.parse_args()

    for s in args.seeds:
        if s not in ALLOWED_CALIBRATION_SEEDS:
            raise SystemExit(
                f"Refusing non-calibration seed {s}; allowed: {sorted(ALLOWED_CALIBRATION_SEEDS)}"
            )

    t0 = time.time()
    jobs = [
        (name, spec, seed, args.episode_seconds) for name, spec in DEFAULT_CAL_SPECS for seed in args.seeds
    ]
    all_data = {
        "n_ticks": 0,
        "view_samples": [],
        "obj3d_samples": [],
        "fa_samples": [],
        "presence_samples": [],
        "jaw_samples": [],
    }
    if args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name, seed, dt, ep in pool.map(_run_job, jobs):
                all_data["n_ticks"] += ep["n_ticks"]
                for k in ("view_samples", "obj3d_samples", "fa_samples", "presence_samples", "jaw_samples"):
                    all_data[k].extend(ep[k])
                print(
                    f"[cal] {name:30s} seed={seed} ticks={ep['n_ticks']:3d} "
                    f"vis={len(ep['view_samples']):4d} held_jaw={len(ep['jaw_samples']):3d} "
                    f"pres={len(ep['presence_samples']):3d} fa={len(ep['fa_samples']):3d} "
                    f"wall={dt:.1f}s",
                    flush=True,
                )
    else:
        for job in jobs:
            name, seed, dt, ep = _run_job(job)
            all_data["n_ticks"] += ep["n_ticks"]
            for k in ("view_samples", "obj3d_samples", "fa_samples", "presence_samples", "jaw_samples"):
                all_data[k].extend(ep[k])
            print(
                f"[cal] {name:30s} seed={seed} ticks={ep['n_ticks']:3d} "
                f"vis={len(ep['view_samples']):4d} held_jaw={len(ep['jaw_samples']):3d} "
                f"pres={len(ep['presence_samples']):3d} fa={len(ep['fa_samples']):3d} "
                f"wall={dt:.1f}s",
                flush=True,
            )

    model = fit_models(all_data)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(model, indent=2) + "\n")
    print(f"\nSaved calibrated tracker model to {out_path} in {time.time() - t0:.1f}s")
    print(json.dumps(model, indent=2))


if __name__ == "__main__":
    main()
