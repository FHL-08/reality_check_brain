"""Generate independent MuJoCo braking holdouts in Modal CPU containers."""

from __future__ import annotations

import json
import os
import sys
from functools import wraps
from hashlib import file_digest
from pathlib import Path
from tempfile import gettempdir

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACK = Path(os.environ["RC_PACK_DIR"])
REMOTE_PACK = "/opt/rc-pack"
DATA = Path("/track-b")
POPULATIONS = {"open": 0.0, "half": 0.5, "closed": 1.0}

FIT_CONTAINER_LIMIT = 2
CONTAINER_LIMIT = 24 - FIT_CONTAINER_LIMIT


def track_b_job(entrypoint, *, pool="replay"):
    """Serialize Track B jobs in each partition of the shared container budget."""
    @wraps(entrypoint)
    def run(*args, **kwargs):
        from fcntl import LOCK_EX, LOCK_NB, flock

        path = Path(gettempdir()) / f"track-b-modal-{os.getuid()}-{pool}.lock"
        with path.open("a") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"another Track B Modal job already holds the {pool} container budget") from exc
            return entrypoint(*args, **kwargs)

    return run

def control_image(torch_platform: str):
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libosmesa6", "libgl1")
        .uv_pip_install("torch==2.7.1", index_url=f"https://download.pytorch.org/whl/{torch_platform}")
        .uv_pip_install("mujoco==4.0.1", "numpy==2.4.6", "scipy==1.17.1", "pillow==13.0.0", "clarabel==0.11.1")
        .env({
            "MUJOCO_GL": "osmesa", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "RC_PACK_DIR": REMOTE_PACK, "PYTHONPATH": "/opt/track-b:/opt/track-b/scripts",
        })
    )
    if modal.is_local():
        image = image.add_local_dir(
            PACK / "engine" / "rc_engine", f"{REMOTE_PACK}/engine/rc_engine", ignore=["**/__pycache__"]
        ).add_local_dir(ROOT / "brain" / "control", "/opt/track-b/brain/control", ignore=["**/__pycache__"])
        for name in ("brain/__init__.py", "brain/types.py", "scripts/eval_control_dynamic.py",
                     "scripts/eval_control_env_labels.py"):
            image = image.add_local_file(ROOT / name, f"/opt/track-b/{name}")
    return image


image = control_image("cpu")
if modal.is_local():
    for kind in ("env", "sca"):
        if model := os.environ.get(f"TRACK_B_{kind.upper()}_MODEL"):
            image = image.add_local_file(model, f"/opt/track-b/{kind}.pt")
app = modal.App("track-b-dynamic-holdout")
volume = modal.Volume.from_name("track-b-dynamic-labels", create_if_missing=True, version=2)



def _stored_shard(target, expected, count, held):
    """Counts of a complete stored shard, or None when it must be labelled.

    A relaunched run keeps a stored shard only when its full protocol
    matches; a mismatch is an error, never a silent relabel. Shards cut off
    by preemption before the atomic rename was introduced lack trailing
    archive members and are labelled again.
    """
    import zipfile

    import numpy as np

    if not target.exists():
        return None
    try:
        with np.load(target) as stored:
            metadata = {"posterior_orientations": False, "boundary_role": ""}
            metadata.update({key: stored[key].item() for key in expected if key in stored})
            if not set(expected) <= metadata.keys() or not {"q", "collision", "self_collision"} <= set(stored.files):
                return None
            if metadata != expected or len(stored["q"]) != count:
                raise ValueError(f"{target} was labelled under a different protocol")
            environment = stored["collision"].any(axis=(1, 2))
            if held:
                environment |= stored["payload_collision"].any(axis=1)
            return len(stored["q"]), int(np.count_nonzero(environment)), int(np.count_nonzero(stored["self_collision"]))
    except (zipfile.BadZipFile, EOFError, OSError):
        return None


@app.function(image=image, cpu=1, memory=2048, max_containers=CONTAINER_LIMIT, timeout=900, volumes={str(DATA): volume})
def label_shard(
    run: str, population: str, index: int, count: int, seed: int, pack_sha: str,
    copies: int, held: bool, hard_boundaries: bool, servoj: bool, posterior_orientations: bool, boundary_role: str,
):
    import mujoco
    import numpy as np
    from eval_control_env_labels import label_scene_block

    from brain.control.engine_limits import engine_limits
    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

    engine_limits()
    # KIT has 3 bolt, 6 nut and 4 washer sizes. Cycling through the largest
    # type's size count includes every size while retaining role indices.
    from rc_engine.tasks.tabletop import KIT

    ranks = max(sum(part.shape == shape for part in KIT.values()) for shape in {p.shape for p in KIT.values()})
    rank = index % ranks
    target = DATA / run / population / f"{index:06d}.npz"
    expected = {
        "pack": pack_sha, "seed": seed, "shard": index, "closure": POPULATIONS[population], "kit_rank": rank,
        "copies_per_type": copies, "held_part": held,
        "sampling": "contact-boundary" if hard_boundaries else "random",
        "brake_policy": SERVOJ_BRAKE_POLICY if servoj else "hold-reference",
        "posterior_orientations": posterior_orientations,
        "boundary_role": boundary_role,
    }
    stored_counts = _stored_shard(target, expected, count, held)
    if stored_counts is not None:
        return (population, index, *stored_counts)
    result = label_scene_block(
        (index, count, seed, None, True, POPULATIONS[population], rank, True, copies, held),
        hard_boundaries=hard_boundaries, servoj=servoj, posterior_orientations=posterior_orientations,
        boundary_role=boundary_role,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a preempted container never leaves a partial shard.
    partial = target.with_name(target.stem + ".partial.npz")
    np.savez_compressed(
        partial,
        **result,
        pack=pack_sha,
        mujoco=mujoco.__version__,
        seed=seed,
        shard=index,
        closure=POPULATIONS[population],
        kit_rank=rank,
        copies_per_type=copies,
        held_part=held,
        sampling="contact-boundary" if hard_boundaries else "random",
        brake_policy=SERVOJ_BRAKE_POLICY if servoj else "hold-reference",
        label_source="dynamic",
        posterior_orientations=posterior_orientations,
        boundary_role=boundary_role,
    )
    partial.replace(target)
    environment = result["collision"].any(axis=(1, 2))
    if held:
        environment |= result["payload_collision"].any(axis=1)
    return (
        population, index, len(result["q"]),
        int(np.count_nonzero(environment)),
        int(np.count_nonzero(result["self_collision"])),
    )


@app.local_entrypoint()
@track_b_job
def main(
    run: str, samples_per_population: int = 3000, seed: int = 419751,
    shard_size: int = 256, copies: int = 1, held_part: bool = False, hard_boundaries: bool = False,
    servoj: bool = False, posterior_orientations: bool = False, boundary_role: str = "",
):
    if not run.replace("-", "").isalnum() or min(samples_per_population, shard_size, seed, copies) <= 0:
        raise ValueError("use a run name containing letters, numbers or hyphens, and positive counts and seed")
    if samples_per_population >= 300_000:
        raise ValueError("large-scale label generation is paused for development")
    if boundary_role and not hard_boundaries:
        raise ValueError("select --hard-boundaries when specifying a boundary role")
    totals = {name: [0, 0, 0] for name in POPULATIONS}
    pack_sha = (PACK / "PUBLISHED_FROM").read_text().strip()
    shards = (samples_per_population + shard_size - 1) // shard_size
    work = [
        (
            run, name, index, min(shard_size, samples_per_population - index * shard_size), seed + pop,
            pack_sha, copies, held_part, hard_boundaries, servoj, posterior_orientations, boundary_role,
        )
        for index in range(shards)
        for pop, name in enumerate(POPULATIONS)
    ]
    for done, (name, _, count, contact, self_contact) in enumerate(label_shard.starmap(work, order_outputs=False), 1):
        for j, value in enumerate((count, contact, self_contact)):
            totals[name][j] += value
        if done % 48 == 0:
            print(f"{done}/{len(work)} shards", file=sys.stderr, flush=True)
    print(json.dumps({"run": run, "pack": pack_sha, "counts": totals}, indent=2))


@app.function(image=image, cpu=1, memory=2048, max_containers=CONTAINER_LIMIT, timeout=900, volumes={str(DATA): volume})
def score_shard(
    run: str, population: str, index: int, thresholds: dict | None, expected_pack: str | None = None,
    protocol: str = "hold-reference",
):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from eval_control_env_labels import environment_arrays

    from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES

    path = DATA / run / population / f"{index:06d}.npz"
    weights = {kind: torch.load(f"/opt/track-b/{kind}.pt", map_location="cpu", weights_only=True)
               for kind in ("env", "sca")}
    with np.load(path) as records:
        held = "payload_collision" in records
        if (
            (expected_pack is not None and str(records["pack"]) != expected_pack)
            or str(records["mujoco"]) != "4.0.1"
            or str(records["label_source"]) != "dynamic"
            or str(records["brake_policy"]) != protocol
            or float(records["closure"]) != POPULATIONS[population]
            or int(records["shard"]) != index
            or str(records.get("sampling", "random")) != "random"
        ):
            raise ValueError(f"{path} does not match the holdout protocol")
        seed = int(records["seed"])
        posterior_orientations = bool(records.get("posterior_orientations", False))
        q = torch.tensor(records["path"], dtype=torch.double)
        aperture = torch.tensor(records["aperture_m" if held else "opening"], dtype=torch.double)
        scene_data, pair_hits = environment_arrays(records, geometry=weights["env"].get("scene_geometry", False))
        scene = torch.tensor(scene_data, dtype=torch.double)
        copies = int(records.get("copies_per_type", 1))
        env_hit = pair_hits.reshape(len(q), -1)
        sca_hit = records["self_collision"]
    n, o, groups = len(q), scene.shape[1], pair_hits.shape[-1]
    if groups != len(ARM_CONTACT_GROUPS) + int(held):
        raise ValueError("invalid labelled robot contact groups")
    kinds = len(SCENE_TYPES)
    type_index = [0, 1] + list(range(2, kinds)) * ((o - 2) // (kinds - 2))
    if len(type_index) != o or o != 2 + copies * (kinds - 2):
        raise ValueError("invalid labelled scene layout")
    role_index = np.repeat(type_index, groups) * groups + np.tile(np.arange(groups), o)
    types = torch.eye(kinds, dtype=q.dtype)[None, type_index, None].expand(n, o, groups, kinds)
    links = torch.eye(groups, dtype=q.dtype)[None, None].expand(n, o, groups, groups)
    features = torch.cat((links, types, scene[:, :, None].expand(-1, -1, groups, -1)), dim=-1).flatten(1, 2)

    def model_scores(kind):
        artifact = weights[kind]
        if artifact.get("brake_policy") != protocol:
            raise ValueError(f"{kind} weights were fitted for a different brake protocol")
        if artifact.get("posterior_orientations", False) != posterior_orientations:
            raise ValueError(f"{kind} weights were fitted for a different orientation-estimate protocol")
        if (artifact.get("held_part", False) != held
                or artifact.get("aperture_units", "normalized") != ("metres" if held else "normalized")):
            raise ValueError(f"{kind} weights were fitted for a different payload or aperture schema")
        if seed in artifact.get("fit_seeds", ()):
            raise ValueError(f"{path} reuses a seed from {kind} training")
        state = {key: value.double() for key, value in artifact["state"].items()}
        first = state["first.weight"]
        context_enabled = kind == "env"
        expected = 12 + (features.shape[-1] if context_enabled else 0) + 1
        if first.shape[1] != expected:
            raise ValueError(f"{kind} artifact requires an aperture-conditioned model with {expected} inputs")
        shape = env_hit.shape if context_enabled else sca_hit.shape
        scores = torch.full(shape, -torch.inf, dtype=q.dtype)
        hit = torch.from_numpy(env_hit if context_enabled else sca_hit)
        with torch.inference_mode():
            for selected in torch.arange(n).split(12):
                if thresholds is None:
                    # A threshold is the maximum score among observed contacts.
                    # Omit every non-contact trajectory or pair from this reduction.
                    if context_enabled:
                        row, pair = hit[selected].nonzero(as_tuple=True)
                        selected = selected[row]
                    else:
                        selected = selected[hit[selected]]
                    if not selected.numel():
                        continue
                qr = q[selected]
                x = torch.cat((qr.sin(), qr.cos()), dim=-1)
                z = F.linear(x, first[:, :12], state["first.bias"])
                z += aperture[selected, :, None] * first[:, -1]
                if context_enabled:
                    if thresholds is None:
                        offset = F.linear(features[selected, pair], first[:, 12:-1])
                        values = F.linear((z + offset[:, None]).tanh(), state["last.weight"], state["last.bias"])
                        scores[selected, pair] = values.squeeze(-1).amin(dim=1)
                        continue
                    offset = F.linear(features[selected], first[:, 12:-1])
                    z = z[:, :, None] + offset[:, None]
                scores[selected] = F.linear(z.tanh(), state["last.weight"], state["last.bias"]).squeeze(-1).amin(dim=1)
        return scores.numpy(), float(artifact["threshold"]), artifact.get("training_support")

    env, env_baseline, scene_support = model_scores("env")
    sca, sca_baseline, tool_support = model_scores("sca")
    if scene_support is not None:
        from brain.control.learned_envelope import interval_margin

        aperture_margin = interval_margin(aperture[..., None], *scene_support["aperture"]).amin(dim=1)
        pose_margin = interval_margin(scene, scene_support["scene"][0][type_index], scene_support["scene"][1][type_index])
        pair_support = np.repeat((pose_margin >= 0).numpy(), groups, axis=1)
        env = np.where(pair_support & (aperture_margin[:, None].numpy() >= 0), env, -np.inf)
    if tool_support is not None:
        from brain.control.learned_envelope import interval_margin

        aperture_margin = interval_margin(aperture[..., None], *tool_support["aperture"]).amin(dim=1)
        sca = np.where(aperture_margin.numpy() >= 0, sca, -np.inf)
    provenance = {"seed": seed, "copies": copies, "held": held}
    if thresholds is None:
        maximum = np.where(env_hit, env, -np.inf).max(axis=0)
        contact_role = np.full(kinds * groups, -np.inf)
        np.maximum.at(contact_role, role_index, maximum)
        sca_max = sca[sca_hit].max(initial=-np.inf)
        return population, n, {
            "role": np.maximum(contact_role, env_baseline).tolist(), "contact_role": contact_role.tolist(),
            "sca": max(sca_baseline, float(sca_max)), **provenance,
        }
    from eval_control_dynamic import NEAR_THRESHOLD_LOGIT

    env_margin = env - np.asarray(thresholds["role"])[role_index]
    sca_margin = sca - thresholds["sca"]
    pairs = env_margin > 0
    sca_accept = sca_margin > 0
    env_accept = pairs.all(axis=1)
    env_near = env_accept & (env_margin.min(axis=1) <= NEAR_THRESHOLD_LOGIT)
    sca_near = sca_accept & (sca_margin <= NEAR_THRESHOLD_LOGIT)
    roles = np.column_stack([pairs[:, role_index == i].any(axis=1) for i in range(kinds * groups)])
    false_pairs = pairs & env_hit
    false_roles = np.column_stack([false_pairs[:, role_index == i].any(axis=1) for i in range(kinds * groups)])
    measured = {
        "role_accepted": roles.sum(axis=0).tolist(),
        "role_false_viable": false_roles.sum(axis=0).tolist(),
        "environment": [int(env_accept.sum()), int((env_accept & env_hit.any(axis=1)).sum())],
        "sca": [int(sca_accept.sum()), int((sca_accept & sca_hit).sum())],
        "near_environment": [int(env_near.sum()), int((env_near & env_hit.any(axis=1)).sum())],
        "near_sca": [int(sca_near.sum()), int((sca_near & sca_hit).sum())],
    }
    # The posterior lower envelope only shrinks acceptance. Evaluate it
    # on the entire set in which a nominal false acceptance is possible.
    lower_misses = np.zeros(kinds * groups, dtype=int)
    lower_global_misses = 0
    diagnostic_lower = {}
    state = {key: value.double() for key, value in weights["env"]["state"].items()}
    for i in np.flatnonzero(false_pairs.any(axis=1)):
        lower = _posterior_trial_margins(
            q[i], aperture[i], scene_data[i], state, np.asarray(thresholds["role"])[role_index],
            features=features[i], object_types=type_index, groups=groups,
        )
        supported = (lower > 0) & pairs[i]
        if thresholds.get("diagnostics"):
            diagnostic_lower[int(i)] = lower
        lower_global_misses += int(supported.all())
        lower_misses[np.unique(role_index[supported & env_hit[i]])] += 1
    measured["posterior_role_false_viable"] = lower_misses.tolist()
    measured["posterior_environment_false_viable"] = lower_global_misses
    if thresholds.get("diagnostics"):
        false_trials, false_pairs = np.nonzero(false_pairs)
        measured["diagnostics"] = {
            "global_environment": [
                [int(i), float(env_margin[i].min())] for i in np.flatnonzero(env_accept & env_hit.any(axis=1))
            ],
            "roles": [
                [int(i), int(role_index[j]), float(env_margin[i, j])]
                for i, j in zip(false_trials, false_pairs, strict=True)
            ],
            "role_pair_indices": false_pairs.tolist(),
            "sca": [
                [int(i), float(sca[i] - thresholds["sca"])] for i in np.flatnonzero(sca_accept & sca_hit)
            ],
            "posterior_role_margins": [
                [int(i), int(role_index[j]), float(diagnostic_lower[i][j])]
                for i, j in zip(false_trials, false_pairs, strict=True)
            ],
            "posterior_global_margins": [
                [int(i), float(diagnostic_lower[i].min())]
                for i in np.flatnonzero(env_accept & env_hit.any(axis=1))
            ],
            "shard": index,
        }
    return population, n, {**measured, **provenance, "shard": index}


def _saved_scene(scene_features, object_types, drift=0.0):
    """Decode the pose and covariance used for physical scene sampling."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from brain.control.env_viability import SCENE_TYPES, SceneObject, TablePlane, ViabilityScene
    from brain.types import PoseSE3

    def covariance(encoded, size):
        row, col = np.triu_indices(size)
        cov = np.zeros((size, size))
        cov[row, col] = cov[col, row] = encoded * np.abs(encoded)
        return cov

    table, *objects = scene_features
    # Undo the sign conversion from survey offset to signed plane height.
    sign = np.array([1, 1, 1, -1])
    plane = TablePlane(table[:3], -table[3], covariance(table[9:19], 4) * np.outer(sign, sign))
    estimates = []
    for i, (kind, obj) in enumerate(zip(object_types[1:], objects, strict=True), 1):
        x, y = obj[3:9].reshape(2, 3)
        rotation = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))
        estimates.append(SceneObject(str(i), SCENE_TYPES[kind], PoseSE3(obj[:3], rotation.as_quat()),
                                     covariance(obj[9:30], 6), drift if kind > 1 else 0.0))
    return ViabilityScene(tuple(estimates), plane)


def _posterior_trial_margins(path, opening, scene_features, state, cuts, *, features=None, object_types=None, groups=None):
    """Apply the runtime hidden-layer pose-support bound to a saved trajectory."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES, _pose_radius

    kinds = len(SCENE_TYPES)
    groups = len(ARM_CONTACT_GROUPS) if groups is None else groups
    object_types = list(range(kinds)) if object_types is None else object_types

    w = state["first.weight"]
    pose_start = 12 + groups + kinds
    pose_weights = w[:, pose_start : pose_start + 9].numpy()
    radii = _pose_radius(pose_weights, _saved_scene(scene_features, object_types))
    radius = torch.from_numpy(np.repeat(radii, groups, axis=0))
    if features is None:
        features = np.column_stack((np.tile(np.eye(groups), (len(object_types), 1)),
                                    np.repeat(np.eye(kinds)[object_types], groups, axis=0),
                                    np.repeat(scene_features, groups, axis=0)))
    context = torch.as_tensor(features, dtype=w.dtype)
    q, aperture = torch.as_tensor(path, dtype=w.dtype), torch.as_tensor(opening, dtype=w.dtype)
    base = F.linear(torch.cat((q.sin(), q.cos()), dim=-1), w[:, :12], state["first.bias"])
    base += aperture[:, None] * w[:, -1]
    hidden = base[:, None] + F.linear(context, w[:, 12:-1])[None]
    hidden -= state["last.weight"][0].sign() * radius
    scores = F.linear(hidden.tanh(), state["last.weight"], state["last.bias"]).squeeze(-1).amin(dim=0)
    return scores.numpy() - cuts


@app.function(image=image, cpu=1, memory=2048, max_containers=CONTAINER_LIMIT, timeout=900, volumes={str(DATA): volume})
def diagnose_shard(run: str, population: str, index: int, thresholds: dict, protocol: str):
    import numpy as np
    from eval_control_env_labels import label_scene_block

    from brain.control.engine_limits import engine_limits
    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

    _, _, result = score_shard.local(run, population, index, {**thresholds, "diagnostics": True}, protocol=protocol)
    details = result["diagnostics"]
    if not any(details[name] for name in ("global_environment", "roles", "sca")):
        return None
    engine_limits()
    with np.load(DATA / run / population / f"{index:06d}.npz") as source:
        count = len(source["q"])
        seed, rank = int(source["seed"]), int(source["kit_rank"])
        held = "payload_collision" in source
        copies = int(source.get("copies_per_type", 1))
        records = label_scene_block(
            (index, count, seed, None, True, POPULATIONS[population], rank, True, copies, held),
            servoj=protocol == SERVOJ_BRAKE_POLICY,
            posterior_orientations=bool(source.get("posterior_orientations", False)),
        )
        labels = ("collision", "self_collision", "payload_collision") if held else ("collision", "self_collision")
        if any(not np.array_equal(source[key], records[key]) for key in labels):
            raise ValueError(f"diagnostic replay differs from labelled shard {population}/{index}")
    depth = records["contact_depth_m"]
    if held:
        depth = np.concatenate((depth, records["payload_depth_m"][..., None]), axis=-1)
    for item, pair in zip(details["roles"], details["role_pair_indices"], strict=True):
        trial, _, _ = item
        item.append(float(depth[trial].ravel()[pair]))
    for item in details["sca"]:
        item.append(float(records["self_depth_m"][item[0]]))
    for item in details["global_environment"]:
        item.append(float(depth[item[0]].max()))
    return {"population": population, "kit_rank": rank, **details}


@app.local_entrypoint()
@track_b_job
def diagnose(run: str, score_report: str, output: str, shards: int = 1172):
    report = json.loads(Path(score_report).read_text())
    if "holdout_run" in report and report["holdout_run"] != run:
        raise ValueError("diagnostic run does not match the holdout score report")
    locations = report.get("false_viable_shards")
    if locations is None:
        locations = [(name, index) for index in range(shards) for name in POPULATIONS]
    work = [
        (run, name, index, report["thresholds"], report.get("brake_policy", "hold-reference"))
        for name, index in locations
    ]
    measured = []
    for done, row in enumerate(diagnose_shard.starmap(work, order_outputs=False), 1):
        if row is not None:
            measured.append(row)
        if done % 192 == 0:
            print(f"{done}/{len(work)} audited shards", file=sys.stderr, flush=True)
    Path(output).write_text(json.dumps(measured, indent=2) + "\n")


@app.local_entrypoint()
@track_b_job
def score(
    calibration_run: str,
    holdout_run: str,
    output: str,
    calibration_per_population: int = 3000,
    holdout_per_population: int = 3000,
    shard_size: int = 256,
    repeated_holdout_run: str = "",
    repeated_per_population: int = 3000,
    servoj: bool = False,
    held_part: bool = False,
    copies: int = 1,
):
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import rel_entr

    from brain.control.env_viability import ARM_CONTACT_GROUPS, SCENE_TYPES
    from brain.control.ur_servo import SERVOJ_BRAKE_POLICY

    if max(calibration_per_population, holdout_per_population, repeated_per_population) >= 300_000:
        raise ValueError("large-scale raw scoring is paused for development")
    if calibration_run in (holdout_run, repeated_holdout_run):
        raise ValueError("calibration and holdout runs must be independent")
    if not all(os.environ.get(f"TRACK_B_{kind.upper()}_MODEL") for kind in ("env", "sca")):
        raise ValueError("set TRACK_B_ENV_MODEL and TRACK_B_SCA_MODEL to the frozen aperture-conditioned weights")
    model_hashes = {}
    for kind in ("env", "sca"):
        with open(os.environ[f"TRACK_B_{kind.upper()}_MODEL"], "rb") as model:
            model_hashes[kind] = file_digest(model, "sha256").hexdigest()
    pack = (PACK / "PUBLISHED_FROM").read_text().strip()
    protocol = SERVOJ_BRAKE_POLICY if servoj else "hold-reference"
    run_seeds = {}

    def observations(run, per_population, copies, thresholds):
        shards = (per_population + shard_size - 1) // shard_size
        work = [
            (run, pop, index, thresholds, pack, protocol)
            for index in range(shards)
            for pop in POPULATIONS
        ]
        seeds = {}
        for done, (pop, count, item) in enumerate(score_shard.starmap(work, order_outputs=False), 1):
            if done % 48 == 0:
                print(f"{run} scores {done}/{len(work)} shards", file=sys.stderr, flush=True)
            seed = item.pop("seed")
            if seed != seeds.setdefault(pop, seed) or item.pop("copies") != copies or item.pop("held") != held_part:
                raise ValueError(f"{run}/{pop} contains mixed seeds or scene populations")
            if any(seed in other.values() for other in run_seeds.values()):
                raise ValueError(f"{run}/{pop} reuses a seed from another data split")
            yield pop, count, item
        if len(set(seeds.values())) != len(POPULATIONS):
            raise ValueError(f"{run} reuses a seed across apertures")
        run_seeds[run] = seeds

    def require_shards(run, per_population):
        n = (per_population + shard_size - 1) // shard_size
        expected = {f"{i:06d}.npz" for i in range(n)}
        for pop in POPULATIONS:
            present = {Path(entry.path).name for entry in volume.listdir(f"/{run}/{pop}")}
            if missing := expected - present:
                raise ValueError(f"{run}/{pop} is missing {len(missing)} shards")

    require_shards(calibration_run, calibration_per_population)
    require_shards(holdout_run, holdout_per_population)
    if repeated_holdout_run:
        require_shards(repeated_holdout_run, repeated_per_population)

    links = (*ARM_CONTACT_GROUPS, "payload") if held_part else ARM_CONTACT_GROUPS
    names = [f"{kind}/{link}" for kind in SCENE_TYPES for link in links]
    calib = dict.fromkeys(POPULATIONS, 0)
    role_cut = np.full(len(names), -np.inf)
    sca_cut = -np.inf
    for pop, count, fitted in observations(calibration_run, calibration_per_population, copies, None):
        calib[pop] += count
        role_cut = np.maximum(role_cut, fitted["role"])
        sca_cut = max(sca_cut, fitted["sca"])
    if any(count != calibration_per_population for count in calib.values()):
        raise ValueError("wrong calibration population sizes")
    cuts = {"role": role_cut.tolist(), "sca": sca_cut}
    def upper(events, n, confidence):
        # Fixed size strata are independent, with potentially different
        # rates. Invert the Bernoulli KL lower-tail bound for their mean.
        if n == 0:
            return None
        if events == n:
            return 1.0
        if events == 0:
            return float(-np.expm1(np.log1p(-confidence) / n))
        p = events / n
        target = -np.log1p(-confidence) / n
        return float(brentq(lambda z: rel_entr(p, z) + rel_entr(1 - p, 1 - z) - target, p, 1.0))

    def summary(accepted, false_viable, n, confidence=0.95):
        return {
            "accepted": int(accepted), "false_viable": int(false_viable),
            "upper_per_trial": upper(false_viable, n, confidence),
            "upper_given_acceptance": upper(false_viable, accepted, confidence),
        }

    role_confidence = 1 - 0.05 / (len(names) * len(POPULATIONS))
    def measure(run, per_population, copies):
        observed = dict.fromkeys(POPULATIONS, 0)
        false_viable_shards = []
        results = {
            pop: {"role_accepted": np.zeros(len(names)), "role_false_viable": np.zeros(len(names)),
                  "environment": np.zeros(2), "sca": np.zeros(2),
                  "near_environment": np.zeros(2), "near_sca": np.zeros(2),
                  "posterior_role_false_viable": np.zeros(len(names)), "posterior_environment_false_viable": 0}
            for pop in POPULATIONS
        }
        for pop, count, measured in observations(run, per_population, copies, cuts):
            observed[pop] += count
            index = measured.pop("shard")
            if measured["sca"][1] or measured["environment"][1] or any(measured["role_false_viable"]):
                false_viable_shards.append((pop, index))
            for key, value in measured.items():
                results[pop][key] += value
        if any(count != per_population for count in observed.values()):
            raise ValueError("wrong holdout population sizes")
        populations = {}
        for pop, items in results.items():
            n = observed[pop]
            populations[pop] = {
                "environment": summary(*items["environment"], n),
                "sca": summary(*items["sca"], n),
                "near_environment": summary(*items["near_environment"], int(items["near_environment"][0])),
                "near_sca": summary(*items["near_sca"], int(items["near_sca"][0])),
                "posterior_environment": {
                    "false_viable": items["posterior_environment_false_viable"],
                    "upper_per_trial": upper(items["posterior_environment_false_viable"], n, 0.95),
                },
                "roles": {
                    key: {
                        **summary(accepted, false, n, role_confidence),
                        "pointwise_upper_per_trial": upper(false, n, 0.95),
                        "pointwise_upper_given_acceptance": upper(false, accepted, 0.95),
                        "posterior_false_viable": int(posterior_false),
                        "posterior_pointwise_upper_per_trial": upper(posterior_false, n, 0.95),
                        "posterior_upper_per_trial": upper(posterior_false, n, role_confidence),
                    }
                    for key, accepted, false, posterior_false in zip(
                        names, items["role_accepted"], items["role_false_viable"],
                        items["posterior_role_false_viable"], strict=True,
                    )
                },
            }
        # At a fixed maximizer of the population risk, its observed miss
        # count is at most the maximum observed count. A single monotone
        # bound on the largest count therefore covers all roles together.
        worst_count = max(int(items["posterior_role_false_viable"].max()) for items in results.values())
        return {
            "holdout_run": run, "holdout": observed, "populations": populations,
            "false_viable_shards": sorted(false_viable_shards),
            "posterior_roles_common_upper_95": upper(worst_count, per_population, 0.95),
        }

    report = {
        "pack": pack, "brake_policy": protocol, "model_sha256": model_hashes, "seeds": run_seeds,
        "calibration": calib, "thresholds": cuts,
        "held_part": held_part, "copies_per_type": copies,
        **measure(holdout_run, holdout_per_population, copies),
    }
    if repeated_holdout_run:
        report["repeated_parts"] = measure(repeated_holdout_run, repeated_per_population, 2)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    print(output)
