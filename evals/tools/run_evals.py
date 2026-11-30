#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "httpx==0.28.1",
#   "huggingface_hub==1.33.0",
#   "mujoco==4.0.1",
#   "numpy==2.4.6",
#   "pillow==13.0.0",
# ]
# ///
"""The one eval runner: any system in evals/systems.json on the unified suite (evals/tasks/packs/).

Each pack folder is mounted like the judged hidden set (4 hidden tasks, wire ids 1-4), one rc_engine per pack,
at the judged settings of the contest pack pinned in evals/tasks/manifest.json: SafetyBox protective stops
always on, RC_SAFETY_STOP=measure (force, momentum and power are measured only), 90 s /act budget, and the
contest runner's judged plan (4 episodes per task: 3 at the public profile, 1 at the eval profile).

    uv run --no-project evals/tools/run_evals.py --system brain-vlm                      # judged plan: 3 public + 1 eval
    uv run --no-project evals/tools/run_evals.py --system brain-no-vlm --tiers a,b --include-public --seeds 0-3
    uv run --no-project evals/tools/run_evals.py --verify-only
    uv run --no-project evals/tools/run_evals.py --system brain-vlm --replay --task a1_washer_over_hole --seed 2

Writes evals/results/<label>/<UTC date>-<commit7>/{results.jsonl,SUMMARY.md,classes.json,coverage.json,BUGS.md}; --replay adds videos/, a trace and
BUGS.md there (docs/EVALS.md).
"""
from __future__ import annotations

import argparse
import base64
import datetime
import fcntl
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling modules: classify_failures, predict_total, variant_replay
DEFAULT_PACK = Path(os.environ.get("RC_PACK", str(REPO_ROOT / "contestant_pack" / "reality-check-practice"))).expanduser()
SUITE_DIR = REPO_ROOT / "evals" / "tasks"
PACKS_DIR = SUITE_DIR / "packs"
MANIFEST_PATH = SUITE_DIR / "manifest.json"
SYSTEMS_PATH = REPO_ROOT / "evals" / "systems.json"
DEEP_SEEDS_PATH = REPO_ROOT / "evals" / "public_deep_seeds.json"
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
SHA_RE = re.compile(r"[0-9a-f]{40}")
EVAL_PROFILES = ("likely", "bound", "harsh", "stress")
CLASSES_START, CLASSES_END = "<!-- failure classes: generated -->", "<!-- end failure classes -->"


def _inject_pack_paths(pack_root: Path) -> None:
    paths = [
        REPO_ROOT,
        pack_root / "engine",
        pack_root / "runner",
        pack_root / "checks" / "rc_checks",
        pack_root / "starter" / "rc_sdk",
    ]
    for p in reversed(paths):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_engine(pack_root: Path, task_packs_dir: Path, task_ids: list[str], safety_stop: str) -> tuple[subprocess.Popen[str], str]:
    port = _free_port()
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    if safety_stop:
        env["RC_SAFETY_STOP"] = safety_stop
    existing_pp = env.get("PYTHONPATH", "")
    engine_dir = str(pack_root / "engine")
    env["PYTHONPATH"] = f"{engine_dir}:{existing_pp}" if existing_pp else engine_dir
    cmd = [
        # The stage probe is the engine with ground-truth stage reads added to /step info (RC_STAGE_PROBE=0: plain engine).
        env.get("RC_ENGINE_PYTHON") or sys.executable,
        *(["-m", "rc_engine"] if env.get("RC_STAGE_PROBE") == "0" else [str(Path(__file__).with_name("rc_engine_probe.py"))]),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--task-packs", str(task_packs_dir),
        "--tasks", ",".join(task_ids),
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc, f"http://127.0.0.1:{port}"


def _wait_ready_or_die(proc: subprocess.Popen[str], engine_url: str, timeout: float = 180.0) -> dict[str, Any]:
    import httpx

    deadline = time.monotonic() + timeout
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise SystemExit(f"rc_engine exited early ({proc.returncode}):\n{out[-2000:]}")
        try:
            r = httpx.get(f"{engine_url}/readyz", timeout=2.0)
            payload = r.json()
            if payload.get("ready"):
                return payload
            if payload.get("error"):
                raise SystemExit(f"rc_engine load error: {payload['error']}")
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(0.4)
    raise SystemExit(f"rc_engine not ready within {timeout:g}s ({last_err})")


def _verify_pack(engine_url: str, task_ids: list[str], seeds: list[int], profile: str) -> int:
    import httpx
    import numpy as np
    from PIL import Image
    from rc_engine.embodiment import HOME_Q

    t0 = time.monotonic()
    tasks_resp = httpx.get(f"{engine_url}/tasks", timeout=60.0).json()
    served = {t["task_id"]: t for t in tasks_resp["tasks"]}
    missing = [tid for tid in task_ids if tid not in served]
    if missing:
        raise SystemExit(f"Engine missing pack tasks: {missing}")

    rows: list[dict[str, Any]] = []
    home_q = [float(x) for x in HOME_Q]
    for tid in task_ids:
        t_info = served[tid]
        nominal_goal = t_info.get("goal") or {}  # /tasks gives no goal for a hidden task
        for cam in ("wrist", "left", "right") if nominal_goal else ():
            raw = base64.b64decode(nominal_goal[cam])
            im = Image.open(io.BytesIO(raw))
            assert im.size == (640, 360), f"{tid} nominal goal.{cam} bad size {im.size}"
        for seed in seeds:
            reset = httpx.post(
                f"{engine_url}/reset",
                json={"task_id": tid, "seed": seed, "camera_configuration": "three_view",
                      **({"options": {"profile": "eval"}} if profile == "eval" else {})},
                timeout=30.0,
            ).json()
            if "error" in reset:
                raise SystemExit(f"Reset failed for {tid} seed={seed}: {reset['error']}")
            gm = reset.get("goal_metadata") or {}
            wrist_q = [float(x) for x in (gm.get("wrist_joint_pos") or [])]
            if len(wrist_q) != 6 or max(abs(a - b) for a, b in zip(wrist_q, home_q)) > 1e-6:
                raise SystemExit(f"{tid} seed={seed}: goal_metadata wrist_joint_pos {wrist_q} != HOME_Q {home_q}")
            obs = reset["observation"]
            stds: dict[str, float] = {}
            for grp in ("images", "goal"):
                for cam in ("wrist", "left", "right"):
                    arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs[grp][cam]))).convert("RGB"))
                    assert arr.shape == (360, 640, 3), f"{tid} seed={seed} {grp}.{cam} shape {arr.shape}"
                    std = float(arr.std())
                    assert std > 2.0, f"{tid} seed={seed} {grp}.{cam} looks blank (std={std:.2f})"
                    stds[f"{grp}.{cam}"] = round(std, 2)
            rows.append({
                "task_id": tid,
                "seed": seed,
                "instruction": obs["instruction"],
                "goal_arm_matches_home_q": True,
                "image_stds": stds,
            })
        print(f"  [OK] {tid:<32s} seeds={seeds}  goal@HOME_Q=True  sample_instr={rows[-1]['instruction']!r}",
              file=sys.stderr, flush=True)

    print(f"VERIFIED {len(task_ids)} tasks x {len(seeds)} seeds (profile {profile}) in {time.monotonic() - t0:.1f}s: live and goal "
          "640x360 frames render, goal wrist at HOME_Q.", file=sys.stderr)
    return len(rows)


def _score_engine_tasks(engine_url: str, policy_url: str, plan: list[tuple[str, int, str]], args: argparse.Namespace,
                        journal_dir: Path | None) -> tuple[list[Any], list[dict[str, Any]]]:
    """Run every (task, seed, profile) of `plan` with the contest runner's own episode loop; returns its results
    and the per-episode step signals."""
    from rc_runner.engine_client import EngineClient
    from rc_runner.episode import EpisodeSettings, run_episode
    from rc_runner.journal import JournalWriter, episode_filename
    from rc_runner.policy_client import PolicyClient
    from rc_runner.practice import (JUDGED_ACT_BUDGET_SECONDS, StartupFailure, _policy_ready, _wait, repetition_details,
                                    repetition_line, require_engine_scorer, startup_and_warmup, task_labels,
                                    wait_for_engine)

    if args.replay:
        from variant_replay import Replay, ReplayEngine, ReplayPolicy

        engine_class, policy_class = ReplayEngine, ReplayPolicy
    else:
        engine_class, policy_class = EngineClient, PolicyClient

    class SignalEngine(engine_class):  # keeps what the runner's EpisodeResult drops (see step_signals)
        def reset(self, task_id, seed, **options):
            if signals and signals[-1]["seed"] == seed and signals[-1]["reset_task"] == task_id:
                signals.pop()  # an infra retry of the same episode
            signals.append({"seed": seed, "reset_task": task_id})
            payload = super().reset(task_id, seed, **options)
            signals[-1]["instruction"] = (payload.get("observation") or {}).get("instruction")  # the wording this episode got
            if run_recorder is not None:
                run_recorder.begin(payload["observation"])
            return payload

        def step(self, episode_id, step, action, **options):
            payload = super().step(episode_id, step, action, **options)
            step_signals(signals[-1], payload)
            if run_recorder is not None and payload.get("observation"):
                run_recorder.frame(payload["observation"])
            return payload

    signals: list[dict[str, Any]] = []
    run_recorder = None  # set after the warmup: videos of failed episodes and proof stills (variant_replay.RunRecorder)
    engine = SignalEngine(engine_url)
    policy = policy_class(policy_url, act_timeout=args.act_timeout, connect_timeout=5.0, retries=0)
    settings = EpisodeSettings(episode_timeout=args.scenario_seconds, judged=True, max_steps=args.max_steps,
                               camera_configuration="three_view")
    try:
        wait_for_engine(engine, args.ready_timeout, engine_url)
        _wait("policy", _policy_ready(policy), args.ready_timeout)
        if args.warmup_acts > 0:
            try:
                startup_and_warmup(engine, policy, task_id=plan[0][0], acts=args.warmup_acts, ready_timeout=args.ready_timeout)
            except StartupFailure as exc:
                raise SystemExit(f"Policy warmup failed ({exc.code}): {exc.message}") from exc
        signals.clear()  # the warmup reset is not an episode
        if (args.record_failures or args.record_all or args.proof_stills) and not args.replay:
            from variant_replay import RunRecorder

            run_recorder = RunRecorder(args.replay_dir, 20.0, args.record_failures or args.record_all, args.proof_stills,
                                       keep_all=args.record_all)
        require_engine_scorer(engine.readyz())
        schema_version, engine_tasks = engine.tasks()
        by_id = {t["task_id"]: t for t in engine_tasks}
        missing = sorted({tid for tid, _seed, _profile in plan} - set(by_id))
        if missing:
            raise SystemExit(f"engine does not serve: {', '.join(missing)} (has: {', '.join(sorted(by_id))})")
        labels = task_labels(list(by_id.values()), alias_hidden=False)
        width = max(len(labels[tid]) for tid, _seed, _profile in plan)

        dump_root = Path(args.dump_step0).expanduser() if args.dump_step0 else None
        current: dict[str, Any] = {}

        class Step0Dump:
            """Passes every call through to the policy; saves the first request of each episode as the policy gets it."""

            def __getattr__(self, name: str) -> Any:
                return getattr(policy, name)

            def act(self, body: bytes, **kwargs: Any) -> Any:
                if kwargs.get("step") == 0 and dump_root is not None and current:
                    folder = dump_root / f"{current['profile']}-{current['seed']}"
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "obs.json").write_bytes(body)
                    obs = json.loads(body)
                    for group in ("images", "goal", "depth"):
                        for name, value in (obs.get(group) or {}).items():
                            data = value.get("data") if isinstance(value, dict) else value
                            if isinstance(data, str):
                                raw = base64.b64decode(data.split(",", 1)[-1])
                                ext = "jpg" if raw[:2] == b"\xff\xd8" else "png" if raw[:4] == b"\x89PNG" else "bin"
                                (folder / f"{group}-{name}.{ext}").write_bytes(raw)
                    truth = Path(os.environ.get("RC_STEP0_DUMP", "")) / "truth-latest.json"
                    if truth.is_file():
                        shutil.copy(truth, folder / "truth.json")
                    (folder / "episode.json").write_text(json.dumps(current, indent=1), encoding="utf-8")
                return policy.act(body, **kwargs)

        def run() -> tuple[None, list[Any], None]:
            results = []
            for ordinal, (tid, seed, profile) in enumerate(plan, start=1):
                filename = episode_filename(ordinal)
                options = {"profile": "eval"} if profile == "eval" else {"room": args.room} if args.room else None
                for attempt in (1, 2):  # a rep lost to a failed /act connect is a harness fault: run it once more
                    journal = JournalWriter(journal_dir / filename) if journal_dir else None
                    current.update(task=tid, seed=seed, profile=profile, eval_profile=getattr(args, 'eval_scene', ''))
                    try:
                        result = run_episode(engine=engine, policy=Step0Dump() if dump_root else policy, task=by_id[tid], label=labels[tid], seed=seed,
                                             ordinal=ordinal, settings=settings, journal=journal,
                                             journal_file=filename if journal else None, schema_version=schema_version,
                                             episode_options=options)
                    finally:
                        if journal:
                            journal.close()
                    if attempt == 2 or result.failure_code != "policy_timeout" or getattr(result, "policy_pending", False):
                        break
                    print(f"{labels[tid]} {seed}: /act connect failure at step {result.steps}, rerunning the rep",
                          file=sys.stderr, flush=True)
                results.append(result)
                if run_recorder is not None:
                    label = profile if profile == "public" else f"eval-{args.eval_scene}"
                    signals[-1].update(run_recorder.finish(
                        f"{args.label}-{args.commit[:7]}-{tid}-{seed}-{label}", bool(result.success),
                        float(result.score or 0.0), signals[-1].get("stages") or {}, int(result.steps)))
                line = repetition_line(result, label=labels[tid], width=width,
                                       act_budget=min(settings.episode_timeout, JUDGED_ACT_BUDGET_SECONDS))
                print(f"{line}  [{profile}]", file=sys.stderr, flush=True)
                for detail in repetition_details(result):
                    print(f"      {detail}", file=sys.stderr, flush=True)
            return None, results, None

        if args.replay:
            task = by_id[plan[0][0]]
            recorder = Replay(args.replay_dir, args.label, args.commit, plan[0][0], plan[0][1], task["control_hz"], policy)
            engine.recorder = recorder
            policy.recording = True
            _, results, _ = recorder.record(run)
            recorder.bug_stub(args, results[0], args.pack_commit)
            print(f"Replay saved to {args.replay_dir / 'videos' / (recorder.stem + '.mp4')}", file=sys.stderr)
            return results, signals
        return run()[1], signals
    finally:
        engine.close()
        policy.close()


def episode_plan(task_ids: list[str], seeds: list[int] | None, profile: str, secret: int, reps: int,
                 blocks: int = 1) -> list[tuple[str, int, str]]:
    """(task, seed, profile) per episode. Without seeds: the contest runner's judged plan, `reps` episodes per
    task with one at the eval profile (3 public + 1 eval for 4). With seeds: those seeds at `profile`."""
    if seeds is not None:  # a seed may carry its own profile: (seed, "public" or "eval")
        return [(tid, *(seed if isinstance(seed, tuple) else (seed, profile))) for tid in task_ids for seed in seeds]
    from rc_runner.judged_plan import task_plan

    # `blocks` judged plans of `reps` episodes each (secret, secret + 1, ...): 5 blocks of 4 give 20 episodes with
    # the official 1-in-4 eval share. One plan of 20 (--reps 20) has 1 eval episode in 20; it stays for old rows.
    return [(tid, seed, options["profile"]) for tid in task_ids for block in range(blocks)
            for seed, options in task_plan(secret + block, tid, episodes=reps)]


def load_suite(tiers: str = "", packs: str = "", tasks: str = "", category: str = "", core: bool = False) -> list[dict[str, Any]]:
    """Manifest entries of the selected tasks, in pack order. Filters combine with AND. `core`: the 14 tasks
    tagged core in the manifest, about one per task family, for a fast signal."""
    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["tasks"]
    if core:
        entries = [e for e in entries if e.get("core")]
    for name, arg, key in (("tiers", tiers.upper(), "tier"), ("packs", packs, "pack"), ("tasks", tasks, "task_id"),
                           ("categories", category, "category")):
        want = {x.strip() for x in arg.split(",") if x.strip()}
        unknown = sorted(want - {e.get(key) for e in entries})
        if unknown:
            raise SystemExit(f"Unknown {name}: {', '.join(unknown)}")
        if want:
            entries = [e for e in entries if e.get(key) in want]
    if not entries:
        raise SystemExit("No tasks selected.")
    return entries


def load_system(label: str, pinned: str = "") -> dict[str, Any]:
    """The evals/systems.json entry for `label`; commit and hf_revision must be full SHAs. `<label>@<branch>` is
    that entry with the commit read from the branch head now (git ls-remote), so a new version needs no edit of
    systems.json; the result rows record both the branch and the SHA. `pinned` is that SHA when the caller
    already resolved it (the Modal sandbox has no network)."""
    base, _, branch = label.partition("@")
    systems = {s["label"]: s for s in json.loads(SYSTEMS_PATH.read_text(encoding="utf-8"))}
    if base not in systems:
        raise SystemExit(f"Unknown system {base!r}; evals/systems.json has: {', '.join(sorted(systems))}")
    system = dict(systems[base], branch=branch)
    if branch:
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", branch):
            raise SystemExit(f"{label}: not a branch name")
        found = [pinned] if pinned else subprocess.run(
            ["git", "ls-remote", f"https://github.com/{system['repo']}.git", f"refs/heads/{branch}"],
            capture_output=True, text=True, timeout=60).stdout.split()
        if not found:
            raise SystemExit(f"{label}: {system['repo']} has no branch {branch}")
        system.update(label=label.replace("/", "-"), commit=found[0])
    if system.get("inject_commit", True):  # the policy log names the commit; a build run "as submitted" gets no env at all
        system["policy_env"] = {"BRAIN_COMMIT": system["commit"], **(system.get("policy_env") or {})}
    for key in ("commit",) + (("hf_revision",) if system.get("hf_model") else ()):
        if not SHA_RE.fullmatch(str(system.get(key, ""))):
            raise SystemExit(f"{label}: {key} must be a full 40-character SHA in evals/systems.json, got {system.get(key)!r}")
    return system


def _start_system(system: dict[str, Any], pack_root: Path, cache: Path, python: str) -> tuple[subprocess.Popen[str], str]:
    """Check out the system's pinned commit and weights under `cache` and serve its manifest entry point."""
    from huggingface_hub import snapshot_download

    src = cache / f"{system['label']}-{system['commit'][:7]}"
    if not (src / ".git").is_dir():
        subprocess.run(["git", "clone", "--quiet", f"https://github.com/{system['repo']}.git", str(src)], check=True)
    subprocess.run(["git", "-C", str(src), "fetch", "--quiet", "origin", system["commit"]], check=False)
    subprocess.run(["git", "-C", str(src), "checkout", "--quiet", "--detach", system["commit"]], check=True)
    env = {**os.environ, **{k: str(v) for k, v in (system.get("policy_env") or {}).items()}}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(src), str(pack_root / "starter" / "rc_sdk"), env.get("PYTHONPATH", "")]))
    if system.get("hf_model"):
        env["RC_WEIGHTS_DIR"] = snapshot_download(system["hf_model"], revision=system["hf_revision"])
    port = _free_port()
    proc = subprocess.Popen([python, "-m", "rc_sdk", "--manifest", "manifest.json", "--port", str(port)],
                            cwd=str(src), env=env, text=True, start_new_session=True)
    return proc, f"http://127.0.0.1:{port}"


def _stage_pack(pack: str, task_ids: list[str], eval_profile: str = "likely") -> Path:
    """A temporary mount directory: the pack's selected tasks plus profiles/eval.json. The description is made
    generic because the engine shows it in /tasks, and the judged hidden tasks do not describe themselves."""
    tmp = Path(tempfile.mkdtemp(prefix=f"rc_{pack}_"))
    for tid in task_ids:  # none for --public-deep: the engine's own public tasks need no task file
        doc = json.loads((PACKS_DIR / pack / f"{tid}.json").read_text(encoding="utf-8"))
        doc["description"] = "Hidden tabletop task"
        (tmp / f"{tid}.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp / "profiles").mkdir()  # the engine mounts only profiles/eval.json, so the chosen file takes that name
    shutil.copy(SUITE_DIR / "profiles" / f"eval_{eval_profile}.json", tmp / "profiles" / "eval.json")
    return tmp


PROBE_KEYS = ("stages", "events", "peaks", "fixture_contact", "fixture_contact_links", "fixture_contact_first_step",
              "fixture_contact_phase", "fixture", "decoy_seated")  # evals/tools/rc_engine_probe.py summary keys
SIGNAL_KEYS = ("doneness", "peak_score", "peak_step", "peak_doneness", "stop_limit", *PROBE_KEYS)


def step_signals(signals: dict[str, Any], payload: dict[str, Any]) -> None:
    """Fold one /step payload into an episode's signals: the engine reports score and doneness on every step,
    the runner keeps only the last. The peaks tell a part knocked out at the end from one never placed."""
    score, doneness = payload.get("score"), payload.get("doneness")
    if isinstance(score, (int, float)) and score > signals.get("peak_score", -1.0):
        signals["peak_score"], signals["peak_step"] = float(score), payload.get("step")
    if isinstance(doneness, (int, float)):
        signals["doneness"] = float(doneness)
        signals["peak_doneness"] = max(float(doneness), signals.get("peak_doneness", 0.0))
    stop = (payload.get("info") or {}).get("protective_stop")
    if isinstance(stop, dict):
        signals["stop_limit"] = stop.get("limit")
    probe = (payload.get("info") or {}).get("stage_probe")  # evals/tools/rc_engine_probe.py: cumulative, keep the last
    if isinstance(probe, dict):
        signals.update({k: probe[k] for k in PROBE_KEYS if k in probe})


def act_latency(act_ms: list[float]) -> dict[str, Any]:
    """/act latency of one episode: a slow step risks the judged per-step timeout, the sum the 90 s budget."""
    ms = sorted(float(x) for x in act_ms)
    if not ms:
        return {}
    return {"act_max_ms": round(ms[-1], 1), "act_p99_ms": round(ms[min(len(ms) - 1, int(0.99 * len(ms)))], 1),
            "act_total_s": round(sum(ms) / 1000.0, 2)}


def with_signals(rows: list[dict[str, Any]], signals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Episode rows with their signals, matched by order and seed; unchanged when the two do not line up."""
    if len(rows) != len(signals) or any(r["seed"] != s["seed"] for r, s in zip(rows, signals)):
        return rows
    return [{**r, **{k: s[k] for k in (*SIGNAL_KEYS, "instruction", "video", "proof") if k in s}} for r, s in zip(rows, signals)]


def episode_record(row: dict[str, Any], entry: dict[str, Any], context: dict[str, Any], profile: str) -> dict[str, Any]:
    """The one results format: one JSONL row per episode."""
    stopped = row.get("end_reason") == "protective_stop"
    return {
        **context, "profile": profile,
        "task": row["task"], "tier": entry.get("tier", "public"), "pack": entry.get("pack", ""),
        "category": entry.get("category", ""), "seed": row["seed"],
        "success": bool(row["success"]), "score": float(row["score"] or 0.0), "steps": int(row["steps"]),
        "quality": row["quality"], "limited_by": row.get("quality_limit"), "end_reason": row.get("end_reason"),
        "protective_stop": int(stopped),
        "failure_type": row.get("failure_code") or (None if row["success"] else row.get("end_reason") or "no_success"),
        **{k: row[k] for k in (*SIGNAL_KEYS, "act_max_ms", "act_p99_ms", "act_total_s", "instruction", "video", "proof") if k in row},
        # each goal part against its seated pose at the last step: dx, dy in the seat frame, height, tilt
        "final_offsets": {part: state.get("final_offset") for part, state in (row.get("stages") or {}).items()},
        # success with no decoy down in a seat it must not be in, by our underside test (None: no probe ran)
        "success_strict": (bool(row["success"]) and not any(e["in_not_in"] for e in row["decoy_seated"])
                           if "decoy_seated" in row else None),
    }


def _mean(values: list[float]) -> float:
    return round(sum(values) / max(len(values), 1), 2)


CONFIG_KEYS = ("suite_version", "hf_revision", "pack_commit", "safety_stop", "max_steps", "act_budget_s", "room",
               "policy_restart")


def main_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows of the main number: the public episodes plus one eval scene (likely when present). A further
    eval scene (bound, harsh) reruns the same eval episodes, so it is reported beside the number, not in it."""
    extra = list(dict.fromkeys(r["profile"] for r in rows if r["profile"] != "public"))
    primary = "eval:likely" if "eval:likely" in extra else extra[0] if extra else ""
    return [r for r in rows if r["profile"] in ("public", primary)]


def summary_md(records: list[dict[str, Any]], title: str) -> str:
    """Per configuration, then per task and per tier: successes of n and mean score over the main rows, the mean
    per profile, protective stops. Plain means; nothing matches our tasks to the real hidden tasks."""
    lines = [f"# {title}"]
    for config in dict.fromkeys(tuple(r.get(k) for k in CONFIG_KEYS) for r in records):
        chosen = [r for r in records if tuple(r.get(k) for k in CONFIG_KEYS) == config]
        profiles = list(dict.fromkeys(["public", *(r["profile"] for r in chosen)]))
        lines += ["", "## " + ", ".join(f"{k} {str(v)[:12]}" for k, v in zip(CONFIG_KEYS, config) if v != ""), "",
                  "| Tier | Task | Successes | Strict | Mean score | " + " | ".join(profiles) + " | Stops |",
                  "|---|---|---:|---:|---:|" + "---:|" * (len(profiles) + 1)]
        tiers: dict[str, list[float]] = {}
        for task in dict.fromkeys(r["task"] for r in chosen):
            rows = [r for r in chosen if r["task"] == task]
            main = main_rows(rows)
            mean = _mean([r["score"] for r in main])
            by_profile = [[r["score"] for r in rows if r["profile"] == p] for p in profiles]
            tiers.setdefault(rows[0]["tier"], []).append(mean)
            strict = [r["success_strict"] for r in main if r.get("success_strict") is not None]
            lines.append(f"| {rows[0]['tier']} | {task} | {sum(r['success'] for r in main)} of {len(main)} | "
                         f"{f'{sum(strict)} of {len(strict)}' if strict else ''} | {mean:.2f} | "
                         + " | ".join(f"{_mean(p):.2f}" if p else "" for p in by_profile)
                         + f" | {sum(r['protective_stop'] for r in rows)} |")
        lines += ["", "| Tier | Tasks | Mean of task means |", "|---|---:|---:|"]
        lines += [f"| {tier} | {len(means)} | {_mean(means):.2f} |" for tier, means in sorted(tiers.items())]
        other = [r for r in chosen if r["profile"] != "public"]
        if other:  # the profile map: compare two runs per (seed, profile), never as totals
            lines += ["", "Seeds not at the public profile (every other seed is public):", ""]
            for task in dict.fromkeys(r["task"] for r in other):
                lines.append(f"- {task}: " + ", ".join(f"{r['seed']} ({r['profile']})" for r in other if r["task"] == task))
        failures = [r for r in chosen if not r["success"]]
        if failures:
            lines += ["", "Failed episodes by failure type (replay one with `evals/tools/run_evals.py --system <label> "
                      "--replay --task <task> --seed <seed> --profile public|eval --eval-profile <scene>`):", ""]
            for kind in sorted({r["failure_type"] for r in failures}):
                lines.append(f"- `{kind}`: " + "; ".join(f"{r['task']} seed {r['seed']} ({r['profile']})"
                                                           for r in failures if r["failure_type"] == kind))
    return "\n".join(lines) + "\n"


def _replace(path: Path, text: str) -> None:
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    scratch.replace(path)


def coverage_json(records: list[dict[str, Any]], label: str, config: dict[str, Any], path: Path) -> None:
    """The coverage estimate (scripts/predict_total.py) over the tasks of this run: every task family counts
    equally, for the rows of one configuration (`config`, written into the file). Needs tasks from at least 4 families (a public task not run counts as 0); otherwise it says why and writes nothing."""
    import predict_total

    per_task: dict[str, dict[str, Any]] = {}
    for task in dict.fromkeys(r["task"] for r in records):
        rows = main_rows([r for r in records if r["task"] == task])
        public, evaluated = ([r["score"] for r in rows if (r["profile"] == "public") == flag] for flag in (True, False))
        per_task[task] = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
                          "mean_score": _mean([r["score"] for r in rows]),
                          "public_mean": _mean(public) if public else None,
                          "eval_score": _mean(evaluated) if evaluated else None,
                          "protective_stops": sum(r["protective_stop"] for r in rows)}
    try:
        estimate = predict_total.estimate({"per_task": per_task, "label": label, "protective_stops": sum(
            r["protective_stop"] for r in records)}, json.loads(predict_total.MAP_PATH.read_text()), list(per_task), label)
    except (KeyError, ValueError) as exc:
        print(f"No coverage estimate: {exc}", file=sys.stderr)
        path.unlink(missing_ok=True)  # an estimate of another configuration must not stay
        return
    _replace(path, json.dumps({"configuration": config, **estimate}, indent=2) + "\n")


def public_deep_md(records: list[dict[str, Any]], frequency: dict[str, Any]) -> str:
    """Public tasks by start case: finish rate and mean score per case, and the mean weighted by how often the
    engine draws each case (evals/public_deep_seeds.json)."""
    lines = ["# Public tasks by start case", "", "| Task | Scene | Case | Share | Finished | Mean score |", "|---|---|---|---:|---:|---:|"]
    for task in PUBLIC_TASKS:
        for profile, scene in (("public", "public"), ("eval:likely", "eval_likely")):
            rows = [r for r in records if r["task"] == task and r["profile"] == profile and r.get("case")]
            weighted = 0.0
            for case, share in frequency[task][scene].items():
                mine = [r for r in rows if r["case"] == case]
                if mine:
                    weighted += share * _mean([r["score"] for r in mine])
                    lines.append(f"| {task} | {scene} | {case} | {share:.3f} | {sum(r['success'] for r in mine)} of {len(mine)} "
                                 f"| {_mean([r['score'] for r in mine]):.2f} |")
            if rows:
                lines.append(f"| {task} | {scene} | frequency-weighted mean | | {sum(r['success'] for r in rows)} of {len(rows)} | {weighted:.2f} |")
    return "\n".join(lines) + "\n"


def write_results(out: Path, new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge `new` rows into out/results.jsonl and rewrite the files derived from it; returns every row. A rerun
    of the same episode in the same configuration replaces its earlier row. One writer at a time: two runs of
    one system may finish together."""
    import classify_failures as cf

    out.mkdir(parents=True, exist_ok=True)
    config = tuple(new[0].get(k) for k in CONFIG_KEYS)
    title = f"{new[0]['system']} @ {new[0]['commit'][:7]}"
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = out / "results.jsonl"
        earlier = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
        records = list({(r["task"], r["seed"], r["profile"], *(r.get(k) for k in CONFIG_KEYS)): r
                        for r in earlier + new}.values())
        _replace(path, "".join(json.dumps(r) + "\n" for r in records))
        classified = cf.classify_all(records, cf.suite_goals(PACKS_DIR))
        import stage_funnel as sf

        probed = [r for r in records if r.get("stages")]  # rows from the stage probe (evals/tools/rc_engine_probe.py)
        funnel = "\n## Stage funnel: how far each goal part got, by task family\n\n" + sf.report(sf.funnel(probed)) if probed else ""
        _replace(out / "SUMMARY.md", summary_md(records, title) + "\n## " + cf.report(classified) + funnel)
        _replace(out / "classes.json", json.dumps(cf.dashboard_rows(classified), indent=1) + "\n")
        current = [r for r in records if tuple(r.get(k) for k in CONFIG_KEYS) == config]  # never blend configurations
        coverage_json(current, new[0]["system"], dict(zip(CONFIG_KEYS, config)), out / "coverage.json")
        bugs, block = out / "BUGS.md", f"{CLASSES_START}\n{cf.bugs_md(classified)}{CLASSES_END}\n"
        kept = bugs.read_text(encoding="utf-8") if bugs.is_file() else ""  # replay entries stay; only the block is replaced
        if CLASSES_START in kept:
            kept = kept[:kept.index(CLASSES_START)] + kept[kept.index(CLASSES_END) + len(CLASSES_END) + 1:]
        _replace(bugs, block + kept)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a system from evals/systems.json on the unified eval suite.")
    parser.add_argument("--system", default="", help="Label in evals/systems.json; everything about the system comes from there")
    parser.add_argument("--pin-commit", default="", help="For <label>@<branch>: the branch head, already resolved")
    parser.add_argument("--policy-url", default="", help="Use an already-running server of that system instead of starting it")
    parser.add_argument("--policy-cmd", default="",
                        help="Command that serves the system at --policy-url; the runner starts it, and restarts it "
                             "before each task as the judged run does")
    parser.add_argument("--no-restart", action="store_true", help="Keep one policy process for the whole run")
    parser.add_argument("--policy-python", default=sys.executable, help="Python that has the system's dependencies")
    parser.add_argument("--replay", action="store_true",
                        help="Record one episode (--task, --seed): video, per-step trace and a BUGS.md entry")
    parser.add_argument("--task", default="", help="Task ID to replay")
    parser.add_argument("--seed", type=int, default=None, help="Episode seed to replay")
    parser.add_argument("--record-failures", action="store_true",
                        help="In the scoring pass, save videos/<label>-<commit7>-<task>-<seed>-<profile>.mp4 for every "
                             "failed episode: left | wrist | right | goal, the prompt as caption (needs ffmpeg)")
    parser.add_argument("--record-all", action="store_true", help="As --record-failures, but keep the video of every episode")
    parser.add_argument("--proof-stills", action="store_true",
                        help="In the scoring pass, save proofs/<same name>.jpg for every episode: goal views above the "
                             "final views, with each goal part's end state")
    parser.add_argument("--verify-only", action="store_true", help="Only mount every pack and check resets and goal renders")
    parser.add_argument("--contract", action="store_true",
                        help="First run scripts/contract_eval.py against the policy and save contract.json; a FAIL is printed, the run goes on")
    parser.add_argument("--no-checks", action="store_true",
                        help="--verify-only: skip the goal-pose (check_completable) and reach (check_reachable) checks")
    parser.add_argument("--pack-root", default=str(DEFAULT_PACK), help="Contest pack root (default: $RC_PACK)")
    parser.add_argument("--tiers", default="", help="Comma-separated tiers: a,b,c,v (default: all)")
    parser.add_argument("--packs", default="", help="Comma-separated pack folders, e.g. tier_a,tier_v1")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs")
    parser.add_argument("--category", default="", help="Comma-separated categories (tier V only)")
    parser.add_argument("--core", action="store_true", help="The 14 core tasks (one per task family) plus the 2 public tasks")
    parser.add_argument("--include-public", action="store_true", help="Also run the 2 public tasks")
    parser.add_argument("--public-deep", action="store_true",
                        help="Only the 2 public tasks, on the seeds of evals/public_deep_seeds.json (several per start "
                             "case, public and likely eval scene); writes under <label>-public-deep with PUBLIC_DEEP.md")
    parser.add_argument("--seeds", default="", help="Fixed seeds, e.g. 0-3 or 0,1, at --profile, or 7@public,9@eval (default: the judged plan)")
    parser.add_argument("--reps", type=int, default=4, help="Judged plan: episodes per task, one of them at the eval profile")
    parser.add_argument("--blocks", type=int, default=1,
                        help="Judged plan: this many plans of --reps episodes per task (5 gives 20 episodes, 5 of them eval)")
    parser.add_argument("--plan-secret", type=int, default=20261128, help="Judged plan: our stand-in for the event's secret seed")
    parser.add_argument("--profile", choices=("public", "eval"), default="public",
                        help="Scene variation for --seeds, --replay and --verify-only: public, or our mock of the "
                             "judged eval profile (evals/tasks/profiles)")
    parser.add_argument("--eval-profile", default="likely,bound",
                        help="Scene file(s) for the eval-profile episodes, of likely, bound, harsh, stress (comma list). "
                             "The first gives the main number; each further one reruns only the eval episodes. "
                             "stress stands alone and writes under <label>-stress")
    parser.add_argument("--dump-step0", default=None,
                        help="Save each episode's first observation as the policy gets it (obs.json, images) and the "
                             "simulator truth at reset under <dir>/<profile>-<seed>/; use with --max-steps 2")
    parser.add_argument("--max-steps", type=int, default=None, help="Max control steps per episode (default: 1200)")
    parser.add_argument("--scenario-seconds", type=float, default=90.0, help="Judged /act budget in seconds")
    parser.add_argument("--act-timeout", type=float, default=30.0, help="Per-/act HTTP timeout in seconds")
    parser.add_argument("--ready-timeout", type=float, default=600.0, help="Startup readiness timeout in seconds")
    parser.add_argument("--warmup-acts", type=int, default=3, help="Untimed warmup /act calls")
    parser.add_argument("--room", default=None, help="Room override (public profile only), e.g. real_cell")
    parser.add_argument("--safety-stop", choices=("measure", "enforce"), default="measure",
                        help="RC_SAFETY_STOP: measure is the judged setting; SafetyBox stops are on in both")
    parser.add_argument("--journal-dir", default="", help="Root for the contest runner's journals: <root>/<UTC time>/<pack>/episode-*.jsonl")
    parser.add_argument("--out-root", default=str(REPO_ROOT / "evals" / "results"), help="Results root")
    parser.add_argument("--cache", default=os.environ.get("RC_EVALS_CACHE", "~/.cache/rc_evals"), help="Checkout cache")
    cli_args = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(cli_args)
    if args.public_deep and (args.core or args.tiers or args.packs or args.tasks or args.category):
        # the whole picture in one command: the selected coverage tasks first, then the public tasks by start case
        valued = ("--tiers", "--packs", "--tasks", "--category")
        deep = [a for i, a in enumerate(cli_args) if a not in ("--core", "--include-public", "--contract", *valued)
                and (i == 0 or cli_args[i - 1] not in valued) and not a.startswith(tuple(v + "=" for v in valued))]
        return main([a for a in cli_args if a != "--public-deep"]) or main(deep)
    args.include_public = args.include_public or args.core
    if not args.verify_only and not args.system:
        parser.error("Provide --system <label> or --verify-only")
    if args.replay:
        if not args.task or args.seed is None or not 0 <= args.seed < 2**31:
            parser.error("--replay requires --task and --seed in [0, 2**31)")
        if args.tasks or args.tiers or args.packs or args.category or args.include_public or args.verify_only or args.seeds:
            parser.error("--replay selects one episode via --task and --seed")
    if (args.replay or args.record_failures or args.record_all) and not shutil.which("ffmpeg"):
        parser.error("--replay and --record-failures require ffmpeg on PATH")
    if args.dump_step0:  # the engine (started below) writes the truth at reset here; the runner files it per seed
        os.environ["RC_STEP0_DUMP"] = tempfile.mkdtemp(prefix="rc_step0_")
    eval_profiles = [x.strip() for x in args.eval_profile.split(",") if x.strip()]
    if not eval_profiles or set(eval_profiles) - set(EVAL_PROFILES) or ("stress" in eval_profiles and len(eval_profiles) > 1):
        parser.error(f"--eval-profile takes {', '.join(EVAL_PROFILES)}; stress stands alone")
    if args.replay:
        eval_profiles = eval_profiles[:1]
    if not args.replay and (args.task or args.seed is not None):
        parser.error("--task and --seed require --replay (use --tasks or --seeds for scoring)")

    pack_root = Path(args.pack_root).expanduser().resolve()
    if not (pack_root / "engine" / "rc_engine").is_dir():
        raise SystemExit(f"Contest pack engine not found at {pack_root / 'engine'}")
    pinned = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["contest_pack_commit"]
    published = pack_root / "PUBLISHED_FROM"
    pack_commit = published.read_text().strip() if published.is_file() else ""
    if pack_commit != pinned:
        raise SystemExit(f"Contest pack at {pack_root} is {pack_commit or 'unknown'}; the suite is pinned to {pinned}")
    _inject_pack_paths(pack_root)
    from rc_runner.practice import episode_rows, parse_seeds

    if args.replay:
        seeds = [args.seed]
    elif "@" in args.seeds:  # "955805409@public,523776403@eval": each seed at its own profile
        seeds = [(int(seed), profile) for seed, _, profile in (item.partition("@") for item in args.seeds.split(","))]
        if any(profile not in ("public", "eval") for _seed, profile in seeds):
            parser.error("--seeds <seed>@<profile> takes public or eval")
    elif args.seeds or args.verify_only:
        seeds = parse_seeds(args.seeds or "0-3")
    else:
        seeds = None  # the judged plan
    named = [t.strip() for t in (args.task or args.tasks).split(",") if t.strip()]
    public_ids = list(PUBLIC_TASKS) if args.include_public else [t for t in PUBLIC_TASKS if t in named]  # --tasks may name them
    named = ",".join(t for t in named if t not in PUBLIC_TASKS)
    public_only = bool(public_ids) and not named and bool(args.task or args.tasks)
    entries = [] if args.public_deep or public_only else load_suite(args.tiers, args.packs, named, args.category, args.core)
    deep = json.loads(DEEP_SEEDS_PATH.read_text(encoding="utf-8")) if args.public_deep else {}
    if args.public_deep:
        eval_profiles = ["likely"]
    by_id = {e["task_id"]: e for e in entries}
    system = load_system(args.system, args.pin_commit) if args.system else None
    if system:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        out = (Path(args.out_root).expanduser() / (system["label"] + ("-stress" if eval_profiles == ["stress"] else "-public-deep" if args.public_deep else ""))
               / f"{stamp}-{system['commit'][:7]}")
        args.label, args.commit, args.hf_revision = system["label"], system["commit"], system.get("hf_revision", "")
        args.replay_dir, args.pack_commit = out, pack_commit
        args.reproduce = ["uv", "run", "--no-project", "evals/tools/run_evals.py", *cli_args]
    policy_proc, policy_url, rows, failed_checks, aborted = None, args.policy_url.rstrip("/"), [], [], None
    owned = bool(system) and bool(args.policy_cmd or not policy_url)  # the runner starts the policy, so it can restart it
    restart = owned and not args.no_restart and not args.replay

    def stop_policy() -> None:
        if policy_proc is not None and policy_proc.poll() is None:
            os.killpg(policy_proc.pid, signal.SIGTERM)
            try:
                policy_proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(policy_proc.pid, signal.SIGKILL)

    def start_policy() -> None:
        nonlocal policy_proc, policy_url
        stop_policy()
        if args.policy_cmd:
            policy_proc = subprocess.Popen(shlex.split(args.policy_cmd), start_new_session=True)
        else:
            policy_proc, policy_url = _start_system(system, pack_root, Path(args.cache).expanduser(), args.policy_python)

    journals = Path(args.journal_dir).expanduser() / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") if args.journal_dir else None
    try:
        if owned:
            start_policy()
        if args.contract and system:
            import contract_eval

            from rc_runner.policy_client import PolicyClient
            from rc_runner.practice import _policy_ready, _wait

            probe = PolicyClient(policy_url, act_timeout=args.act_timeout, connect_timeout=5.0, retries=0)
            try:
                _wait("policy", _policy_ready(probe), args.ready_timeout)  # the contract cases need a loaded policy
            finally:
                probe.close()
            out.mkdir(parents=True, exist_ok=True)
            if contract_eval.main(["--url", policy_url, "--json", str(out / "contract.json")]):
                print("CONTRACT CHECK FAILED (contract.json); the episodes run anyway", file=sys.stderr, flush=True)
            if owned:
                start_policy()  # the scored episodes start from a fresh process
        for n, pack in enumerate(dict.fromkeys(e["pack"] for e in entries) if entries else ["public"]):
            ids = [e["task_id"] for e in entries if e["pack"] == pack]
            run_ids = (public_ids if n == 0 else []) + ids  # public scores first
            plan = [] if args.verify_only else episode_plan(run_ids, seeds, args.profile, args.plan_secret, args.reps, args.blocks)
            if args.public_deep:
                run_ids = list(PUBLIC_TASKS)
                plan = [(task, seed, "eval" if scene == "eval_likely" else "public") for task in run_ids
                        for scene in ("public", "eval_likely") for case_seeds in deep["seeds"][task][scene].values()
                        for seed in case_seeds]
            for m, eval_profile in enumerate(eval_profiles):
                if m and not args.verify_only:  # a further eval scene file: only the eval-profile episodes run again
                    plan = [episode for episode in plan if episode[2] == "eval"]
                    run_ids = list(dict.fromkeys(tid for tid, _seed, _profile in plan))
                    if not plan:
                        break
                args.eval_scene = eval_profile
                mount = _stage_pack(pack, ids, eval_profile)
                engine_proc, engine_url = _start_engine(pack_root, mount, run_ids, args.safety_stop)
                try:
                    _wait_ready_or_die(engine_proc, engine_url, timeout=args.ready_timeout)
                    if args.verify_only:
                        _verify_pack(engine_url, run_ids, seeds, args.profile)
                        for check in () if args.no_checks or m else ("check_completable.py", "check_reachable.py"):
                            # the engine's own goal pose must succeed, and every grasp and place must be in reach
                            done = subprocess.run([sys.executable, str(Path(__file__).with_name(check)), "--pack", str(mount),
                                                   "--seeds", "0,1"], env={**os.environ, "RC_PACK": str(pack_root)})
                            if done.returncode:
                                failed_checks.append(f"{check} on {pack}")
                        continue
                    for tid in dict.fromkeys(tid for tid, _seed, _profile in plan):  # one policy process per task when owned
                        part = [episode for episode in plan if episode[0] == tid] if restart else plan
                        if restart and rows:
                            start_policy()
                        journal_dir = journals / f"{pack}-{eval_profile}" / (tid if restart else "") if journals else None
                        if journal_dir:
                            journal_dir.mkdir(parents=True, exist_ok=True)
                        for attempt in (1, 2):
                            try:
                                results, signals = _score_engine_tasks(engine_url, policy_url, part, args, journal_dir)
                                break
                            except SystemExit as exc:  # a cold policy that misses the warmup gets one fresh start
                                if attempt == 2 or not owned or "warmup" not in str(exc):
                                    raise
                                print(f"{tid}: {exc}; restarting the policy once", file=sys.stderr, flush=True)
                                start_policy()
                        labels = (f"eval:{eval_profile}" if profile == "eval" else profile for _tid, _seed, profile in part)
                        timed = [{**row, **act_latency(result.act_ms),
                                  # a policy_timeout with every /act answered is a lost connect in the harness, even after the rerun
                                  **({"failure_code": "harness_lost_request"} if result.failure_code == "policy_timeout"
                                     and not getattr(result, "policy_pending", False) else {})}
                                 for row, result in zip(episode_rows(results), results)]
                        rows.extend(zip(with_signals(timed, signals), labels))
                        if not restart:
                            break
                finally:
                    engine_proc.terminate()
                    engine_proc.wait(timeout=10)
                    shutil.rmtree(mount, ignore_errors=True)
    except (SystemExit, Exception) as exc:  # keep the episodes already scored: write them, then fail
        if not rows or args.verify_only or args.replay:
            raise
        aborted = exc
        print(f"RUN ABORTED after {len(rows)} episodes: {exc}; writing the rows scored so far", file=sys.stderr, flush=True)
    finally:
        stop_policy()
    if failed_checks:
        raise SystemExit("FAILED: " + "; ".join(failed_checks))
    if args.verify_only or args.replay:
        return 0

    suite_version = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["suite_version"]
    context = {"system": system["label"], "commit": system["commit"], "branch": system["branch"], "suite_version": suite_version, "hf_revision": system.get("hf_revision", ""),
               "pack_commit": pack_commit, "safety_stop": args.safety_stop, "max_steps": args.max_steps or 1200,
               "act_budget_s": args.scenario_seconds, "room": args.room or "",
               "policy_restart": "per_task" if restart else "none",
               "gpu": os.environ.get("RC_GPU_TYPE", "")}
    records = [episode_record(r, by_id.get(r["task"], {}), context, profile) for r, profile in rows]
    if args.public_deep:
        cases = {(task, scene, seed): case for task, scenes in deep["seeds"].items() for scene, by_case in scenes.items()
                 for case, case_seeds in by_case.items() for seed in case_seeds}
        for r in records:
            r["case"] = cases[r["task"], "eval_likely" if r["profile"] == "eval:likely" else "public", r["seed"]]
    records = write_results(out, records)
    if args.public_deep:
        _replace(out / "PUBLIC_DEEP.md", public_deep_md(records, deep["frequency"]))
        print(public_deep_md(records, deep["frequency"]), file=sys.stderr)
    title = f"{system['label']} @ {system['commit'][:7]}"
    print(summary_md(records, title), file=sys.stderr)
    print(out)
    if aborted is not None:
        raise SystemExit(f"run aborted after {len(rows)} episodes: {aborted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
