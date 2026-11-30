"""Record evidence from one official-engine episode without changing policy inputs."""
from __future__ import annotations

import base64
import io
import json
import re
import shlex
import subprocess
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from rc_runner.engine_client import EngineClient
from rc_runner.policy_client import PolicyClient

CAMERAS = ("left", "wrist", "right")


class ReplayPolicy(PolicyClient):
    debug = None
    recording = False

    def act(self, body, *, record=None, **kwargs):
        if not self.recording:
            return super().act(body, record=record, **kwargs)
        self.debug = None

        def capture(response):
            if record is not None:
                record(response)
            if response.get("status") != 200:
                return
            try:
                payload = json.loads(base64.b64decode(response["body_base64"]))
            except (ValueError, KeyError):
                return  # PolicyClient reports the malformed reply using its existing validation.
            if not isinstance(payload, dict):
                return
            action = payload.get("action")
            action = action if isinstance(action, dict) else {}
            data = {key: payload.get(key, action.get(key)) for key in ("debug", "blackboard")}
            debug = {key: value for key, value in data.items() if value is not None}
            try:
                json.dumps(debug, allow_nan=False)
            except ValueError:
                return
            self.debug = debug or None

        return super().act(body, record=capture, **kwargs)


class ReplayEngine(EngineClient):
    recorder = None

    def reset(self, task_id, seed, **options):
        result = super().reset(task_id, seed, **options)
        if self.recorder is not None:
            self.recorder.observation = result["observation"]
            self.recorder.frame(result["observation"])
        return result

    def step(self, episode_id, step, action, **options):
        result = super().step(episode_id, step, action, **options)
        if self.recorder is not None and result["info"]["applied"]:
            self.recorder.step(step, action, result["observation"])
        return result


class Replay:
    def __init__(self, folder, label, commit, task, seed, hz, policy):
        self.folder = folder
        self.label = label
        self.stem = f"{label}-{commit[:7]}-{task}-{seed}"
        self.hz = hz
        self.policy = policy
        self.last = None
        self.observation = None
        self.inputs = None
        self.encoder = None

    def record(self, run):
        self.folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.folder) as scratch:
            temp = Path(scratch)
            video = temp / f"{self.stem}.mp4"
            trace = temp / f"{self.stem}.jsonl"
            with trace.open("w", encoding="utf-8") as self.trace:
                self.video = video
                try:
                    result = run()
                finally:
                    if self.encoder is not None:
                        with suppress(BrokenPipeError):
                            self.encoder.stdin.close()
                        try:
                            status = self.encoder.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            self.encoder.kill()
                            self.encoder.wait()
                            raise
                        if status:
                            raise RuntimeError(f"ffmpeg exited with status {status}")
            if not video.is_file():
                raise RuntimeError("The engine did not return any replay camera frames.")
            frames = self.folder / "frames" / self.stem
            clips = self.folder / "videos"
            frames.mkdir(parents=True, exist_ok=True)
            clips.mkdir(exist_ok=True)
            images = (self.inputs or self.observation)["images"]
            for camera in CAMERAS:
                (frames / f"{camera}.jpg").write_bytes(base64.b64decode(images[camera]))
            video.replace(clips / video.name)
            trace.replace(self.folder / trace.name)
            return result

    def frame(self, observation):
        images = []
        for camera in CAMERAS:
            jpeg = base64.b64decode(observation["images"][camera])
            with Image.open(io.BytesIO(jpeg)) as image:
                images.append(image.convert("RGB"))
        width = sum(image.width for image in images)
        height = max(image.height for image in images)
        strip = Image.new("RGB", (width, height))
        x = 0
        for image in images:
            strip.paste(image, (x, 0))
            x += image.width
        if self.encoder is None:
            self.encoder = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(self.hz), "-i", "pipe:0", "-an",
                 "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.video)],
                stdin=subprocess.PIPE,
            )
        self.encoder.stdin.write(strip.tobytes())

    def step(self, step, action, next_observation):
        self.inputs = self.observation
        self.last = {
            "step": step,
            "sim_time_seconds": step / self.hz,
            "instruction": self.inputs["instruction"],
            "joint_state": self.inputs["proprio"],
            "action": action,
            "policy_debug": self.policy.debug,
        }
        self.trace.write(json.dumps(self.last) + "\n")
        self.observation = next_observation
        self.frame(next_observation)

    def bug_stub(self, args, result, pack_commit):
        bugs = self.folder / "BUGS.md"
        content = bugs.read_text(encoding="utf-8") if bugs.is_file() else ""
        seq = [int(i) for i in re.findall(rf"^## {re.escape(self.label)}-(\d+)$", content, re.MULTILINE)]
        number = max(seq, default=0) + 1
        last = self.last or {
            "instruction": self.observation["instruction"], "step": 0, "sim_time_seconds": 0,
        }
        instruction = json.dumps(last["instruction"], ensure_ascii=False)
        debug = last.get("policy_debug") or {}
        state = debug.get("blackboard") or debug.get("debug")
        phase = None
        if isinstance(state, dict):
            phase = state.get("current_skill") or state.get("skill") or state.get("phase")
        phase_text = f"Policy phase {json.dumps(phase)}." if phase is not None else "Policy phase unknown."
        end = result.end_reason or result.failure_code
        if end is None and result.success:
            end = "success"
        if end is None and args.max_steps is not None and result.steps >= args.max_steps:
            end = "step_limit"
        trace_link = f"[{self.stem}.jsonl]({self.stem}.jsonl)"
        frames = ", ".join(f"[{cam}](frames/{self.stem}/{cam}.jpg)" for cam in CAMERAS)
        with bugs.open("a", encoding="utf-8") as handle:
            if not content:
                handle.write("# Replay findings\n")
            handle.write(f"""
## {self.label}-{number}

1. **ID and system** — {self.label}-{number}. Repo commit `{args.commit}`, HF revision `{args.hf_revision or "unspecified"}`, pack commit `{pack_commit}`.
2. **Where** — `{result.task_id}`, seed {result.seed}, profile `{args.profile}`. Instruction {instruction}
3. **When** — Last recorded input at step {last["step"]} ({last["sim_time_seconds"]:.2f} s). {phase_text}
4. **What happened and expected** — Fill in the observed and expected behavior. End reason `{end or "unknown"}`. Score {result.score}.
5. **Inputs** — Instruction and joint state in {trace_link}. Last input views {frames}.
6. **Outputs** — Actual action sent and exposed policy debug or blackboard in {trace_link}.
7. **Video** — [{self.stem}.mp4](videos/{self.stem}.mp4). Drive file link pending upload.
8. **Reproduce** — `{shlex.join(args.reproduce)}`.
9. **Suspected cause** — Unknown.
""")


def replay_identity(args, repo_root: Path):
    policy_name = args.policy.rsplit(":", 1)[-1]
    args.label = args.label or re.sub(r"[^a-zA-Z0-9_-]+", "-", policy_name).lower().strip("-")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.label):
        raise ValueError("--label must be a filename-safe system label")
    if not args.commit:
        args.commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True, timeout=5,
        ).strip()
        args.reproduce.extend(["--commit", args.commit])
    if not re.fullmatch(r"[0-9a-fA-F]{7,64}", args.commit):
        raise ValueError("--commit must be the policy Git SHA")
    if args.replay_dir is None:
        date = datetime.now(timezone.utc).date().isoformat()
        args.replay_dir = Path("evals/results") / args.label / f"{date}-{args.commit[:7]}"


class RunRecorder:
    """In the scoring pass: a video of every failed episode (left | wrist | right | goal, the prompt as caption)
    and a proof still of every episode (goal views above the final views, with each goal part's end state)."""

    PANEL = (320, 180)

    def __init__(self, folder: Path, hz: float, videos: bool, stills: bool, keep_all: bool = False):
        self.folder, self.hz, self.videos, self.stills, self.keep_all = folder, hz, videos, stills, keep_all
        self.encoder = self.video = self.last = self.caption = None

    @staticmethod
    def _view(jpeg_b64: str, size: tuple[int, int]) -> Image.Image:
        with Image.open(io.BytesIO(base64.b64decode(jpeg_b64))) as image:
            return image.convert("RGB").resize(size)

    @staticmethod
    def _strip(images: list[Image.Image], lines: list[str]) -> Image.Image:
        from PIL import ImageDraw

        width, height = sum(i.width for i in images), max(i.height for i in images)
        sheet = Image.new("RGB", (width, height + 12 * len(lines) + 12 - (12 * len(lines)) % 2))
        x = 0
        for image in images:
            sheet.paste(image, (x, 0))
            x += image.width
        draw = ImageDraw.Draw(sheet)
        for n, line in enumerate(lines):
            draw.text((4, height + 2 + 12 * n), line[: width // 6], fill=(255, 255, 255))
        return sheet

    def begin(self, observation: dict) -> None:
        self._stop(keep=False)  # an infra retry starts the episode again
        self.caption = str(observation.get("instruction", ""))
        self.goal = observation.get("goal") or {}
        self.video = self.folder / "videos" / "recording.mp4"
        self.frame(observation)

    def frame(self, observation: dict) -> None:
        self.last = observation
        if not self.videos:
            return
        panels = [self._view(observation["images"][cam], self.PANEL) for cam in CAMERAS]
        if self.goal.get("left"):
            panels.append(self._view(self.goal["left"], self.PANEL))
        sheet = self._strip(panels, [self.caption])
        if self.encoder is None:
            self.video.parent.mkdir(parents=True, exist_ok=True)
            self.encoder = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{sheet.width}x{sheet.height}", "-r", str(self.hz), "-i", "pipe:0", "-an", "-c:v", "libx264",
                 "-threads", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.video)],
                stdin=subprocess.PIPE)
        with suppress(BrokenPipeError):
            self.encoder.stdin.write(sheet.tobytes())

    def _stop(self, keep: bool) -> None:
        if self.encoder is not None:
            with suppress(BrokenPipeError):
                self.encoder.stdin.close()
            self.encoder.wait(timeout=60)
            self.encoder = None
        if not keep and self.video is not None and self.video.is_file():
            self.video.unlink()

    def finish(self, stem: str, success: bool, score: float, parts: dict, steps: int) -> dict:
        """Name the files by the row's identity; keep the video only when the episode failed. Returns the
        row's `video` and `proof` paths, relative to the run directory."""
        self._stop(keep=self.keep_all or not success)
        saved = {"video": None, "proof": None}
        if (self.keep_all or not success) and self.video is not None and self.video.is_file():
            self.video.replace(self.video.with_name(f"{stem}.mp4"))
            saved["video"] = f"videos/{stem}.mp4"
        if self.stills and self.last is not None:
            size = (480, 270)
            goal = self._strip([self._view(self.goal[cam], size) for cam in CAMERAS if self.goal.get(cam)], ["goal"])
            lines = [f"final, step {steps}", self.caption, f"{'PASS' if success else 'FAIL'} {score:.2f} pts, {stem}"]
            lines += [f"{part}: {'seated' if state.get('end_met') else 'at pose, not counted' if state.get('end_at_pose') else 'not seated'}"
                      f" (furthest stage: {state.get('furthest')})" for part, state in parts.items()]
            final = self._strip([self._view(self.last["images"][cam], size) for cam in CAMERAS], lines)
            sheet = Image.new("RGB", (final.width, goal.height + final.height))
            sheet.paste(goal, (0, 0))
            sheet.paste(final, (0, goal.height))
            (self.folder / "proofs").mkdir(parents=True, exist_ok=True)
            sheet.save(self.folder / "proofs" / f"{stem}.jpg", quality=85)
            saved["proof"] = f"proofs/{stem}.jpg"
        self.last = None
        return saved
