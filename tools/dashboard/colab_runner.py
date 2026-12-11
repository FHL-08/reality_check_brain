"""Colab GPU remote episode runner for RoboView."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SESSION = "roboview_gpu"
VALID_GPUS = ("L4", "A100", "H100", "T4")

_COLAB_LOCK = threading.Lock()
_SESSION_STATE: dict[str, object] = {
    "session_name": DEFAULT_SESSION,
    "gpu": None,
    "synced_sig": None,
    "deps_ready": False,
}

_INCLUDE_PATHS = (
    "brain",
    "scripts/record_episode.py",
    "scripts/episode_health.py",
    "scripts/submission_weights_revision.txt",
    "evals",
    "pyproject.toml",
)

_EXCLUDE_PARTS = {"__pycache__", ".git", ".venv", "node_modules", "out", ".pytest_cache", ".ruff_cache"}


def colab_available() -> bool:
    return shutil.which("colab") is not None


def _run_cmd(cmd: list[str], timeout: float | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def is_session_active(session_name: str = DEFAULT_SESSION) -> bool:
    if not colab_available():
        return False
    rc, out, _ = _run_cmd(["colab", "sessions"], timeout=20)
    if rc != 0:
        return False
    return session_name in out


def colab_status(session_name: str = DEFAULT_SESSION) -> dict:
    avail = colab_available()
    active = is_session_active(session_name) if avail else False
    if not active:
        _SESSION_STATE["gpu"] = None
        _SESSION_STATE["synced_sig"] = None
        _SESSION_STATE["deps_ready"] = False
    return {
        "available": avail,
        "session_name": session_name,
        "active": active,
        "gpu": _SESSION_STATE.get("gpu"),
    }


def stop_colab_session(session_name: str = DEFAULT_SESSION) -> dict:
    if not colab_available():
        return {"ok": False, "error": "colab CLI not found"}
    with _COLAB_LOCK:
        rc, out, err = _run_cmd(["colab", "stop", "--session", session_name], timeout=30)
        _SESSION_STATE["gpu"] = None
        _SESSION_STATE["synced_sig"] = None
        _SESSION_STATE["deps_ready"] = False
        return {"ok": rc == 0, "output": (out or err).strip()}


def _compute_code_signature() -> str:
    h = hashlib.sha256()
    for rel in _INCLUDE_PATHS:
        p = REPO_ROOT / rel
        if p.is_file():
            st = p.stat()
            h.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}\n".encode())
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and not any(part in _EXCLUDE_PARTS for part in fp.parts):
                    if fp.suffix in {".py", ".json", ".toml", ".txt", ".xml", ".stl", ".obj", ".yaml", ".yml"}:
                        st = fp.stat()
                        h.update(f"{fp.relative_to(REPO_ROOT)}:{st.st_size}:{int(st.st_mtime)}\n".encode())
    return h.hexdigest()[:16]


def _pack_repo_tarball(dst_tar: Path) -> None:
    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(ti.name).parts
        if any(part in _EXCLUDE_PARTS for part in parts):
            return None
        if ti.name.endswith((".pyc", ".pyo")):
            return None
        return ti

    with tarfile.open(dst_tar, "w:gz") as tf:
        for rel in _INCLUDE_PATHS:
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=_filter)
        assets_dir = REPO_ROOT / "assets"
        if assets_dir.exists():
            for child in sorted(assets_dir.iterdir()):
                if child.name in {"generated", "robot"}:
                    continue
                tf.add(child, arcname=f"assets/{child.name}", filter=_filter)


def _colab_exec_py(session_name: str, code: str, timeout: float = 0.0) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp_path = f.name
    try:
        return _run_cmd(
            ["colab", "exec", "--session", session_name, "--timeout", str(timeout), "--file", tmp_path],
            timeout=(timeout + 30.0) if timeout > 0 else None,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _ensure_session_ready(
    session_name: str,
    gpu: str,
    progress_cb: Callable[[str], None],
) -> None:
    gpu = gpu.upper() if gpu else "L4"
    if gpu not in VALID_GPUS:
        gpu = "L4"

    active = is_session_active(session_name)
    if active and _SESSION_STATE.get("gpu") and _SESSION_STATE.get("gpu") != gpu:
        progress_cb(f"Switching Colab to {gpu}…")
        _run_cmd(["colab", "stop", "--session", session_name], timeout=30)
        active = False
        _SESSION_STATE["synced_sig"] = None
        _SESSION_STATE["deps_ready"] = False

    if not active:
        progress_cb(f"Starting Colab {gpu}…")
        cmd = ["colab", "new", "--session", session_name, "--gpu", gpu]
        if gpu in ("A100", "H100"):
            cmd.append("--high-mem")
        rc, out, err = _run_cmd(cmd, timeout=180)
        if rc != 0:
            raise RuntimeError(f"colab new failed: {(err or out).strip()[:240]}")
        _SESSION_STATE["gpu"] = gpu
        _SESSION_STATE["synced_sig"] = None
        _SESSION_STATE["deps_ready"] = False

    sig = _compute_code_signature()
    if _SESSION_STATE.get("synced_sig") != sig:
        progress_cb("Syncing code to Colab…")
        with tempfile.TemporaryDirectory(prefix="rv_colab_sync_") as td:
            tar_path = Path(td) / "rc_code.tar.gz"
            _pack_repo_tarball(tar_path)
            rc, out, err = _run_cmd(
                ["colab", "upload", "--session", session_name, str(tar_path), "/content/rc_code.tar.gz"],
                timeout=180,
            )
            if rc != 0:
                raise RuntimeError(f"colab upload failed: {(err or out).strip()[:240]}")
        extract_code = (
            "import os, tarfile\n"
            "os.makedirs('/content/rc_brain', exist_ok=True)\n"
            "with tarfile.open('/content/rc_code.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall('/content/rc_brain')\n"
            "print('SYNC_OK')\n"
        )
        rc, out, err = _colab_exec_py(session_name, extract_code, timeout=120)
        if rc != 0 or "SYNC_OK" not in out:
            raise RuntimeError(f"colab extract failed: {(err or out).strip()[:240]}")
        _SESSION_STATE["synced_sig"] = sig

    if not _SESSION_STATE.get("deps_ready"):
        progress_cb("Checking Colab packages…")
        setup_code = (
            "import os, subprocess, sys\n"
            "marker = '/content/rc_brain/.rv_deps_ok'\n"
            "if not os.path.exists(marker):\n"
            "    pkgs = ['mujoco', 'trimesh', 'scipy', 'Pillow', 'huggingface_hub', 'transformers', 'timm', 'safetensors', 'einops']\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])\n"
            "    open(marker, 'w').write('ok')\n"
            "print('DEPS_OK')\n"
        )
        rc, out, err = _colab_exec_py(session_name, setup_code, timeout=300)
        if rc != 0 or "DEPS_OK" not in out:
            raise RuntimeError(f"colab deps failed: {(err or out).strip()[:240]}")
        _SESSION_STATE["deps_ready"] = True


def run_episode_on_colab(
    *,
    episodes_dir: Path,
    task: str,
    seed: int,
    perturb_cameras: bool,
    episode_seconds: int,
    gpu: str = "L4",
    session_name: str = DEFAULT_SESSION,
    progress_cb: Callable[[str], None] = lambda _s: None,
) -> tuple[int, str, str]:
    """Run scripts/record_episode.py on a Colab GPU VM and download the recorded episode."""
    if not colab_available():
        return 1, "", "colab CLI not found"

    ep_id = f"{task}_seed{int(seed)}"
    with _COLAB_LOCK:
        _ensure_session_ready(session_name, gpu, progress_cb)
        progress_cb(f"Recording {task} on {gpu}…")

        perturb_flag = "'--perturb-cameras'," if perturb_cameras else ""
        run_code = f"""
import os, subprocess, sys, tarfile
from pathlib import Path

os.chdir('/content/rc_brain')
env = dict(os.environ)
env['MUJOCO_GL'] = 'egl'
env['PYTHONPATH'] = '/content/rc_brain'
cmd = [
    sys.executable,
    'scripts/record_episode.py',
    '--spec', {task!r},
    '--seed', {str(int(seed))!r},
    '--episode-seconds', {str(int(episode_seconds))!r},
    '--overwrite',
    '--out', '/content/rc_out',
    {perturb_flag}
]
res = subprocess.run(cmd, env=env)
if res.returncode != 0:
    sys.exit(res.returncode)

out_root = Path('/content/rc_out')
ep_dir = out_root / {ep_id!r}
tar_out = Path('/content/rc_ep.tar.gz')
with tarfile.open(tar_out, 'w:gz') as tf:
    if ep_dir.exists():
        tf.add(ep_dir, arcname=ep_dir.name)
    meshes_dir = out_root / '_meshes'
    if meshes_dir.exists():
        tf.add(meshes_dir, arcname='_meshes')
print('RECORD_COLAB_OK')
"""
        rc, out, err = _colab_exec_py(session_name, run_code, timeout=0)
        if rc != 0 or "RECORD_COLAB_OK" not in out:
            return rc or 1, out, err or out

        progress_cb(f"Downloading {ep_id}…")
        episodes_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rv_colab_dl_") as td:
            local_tar = Path(td) / "rc_ep.tar.gz"
            rc_dl, out_dl, err_dl = _run_cmd(
                ["colab", "download", "--session", session_name, "/content/rc_ep.tar.gz", str(local_tar)],
                timeout=180,
            )
            if rc_dl != 0 or not local_tar.exists():
                return rc_dl or 1, out_dl, err_dl or "download failed"
            target_ep = episodes_dir / ep_id
            if target_ep.exists():
                shutil.rmtree(target_ep)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(episodes_dir)
        return 0, out, err
