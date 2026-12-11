"""Colab GPU remote episode runner for RoboView."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import tomllib
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SESSION = "roboview_gpu"
VALID_GPUS = ("L4", "A100", "H100", "T4")
HF_WEIGHTS_REPO = "azarath-faisal/reality-check-brain-weights"

_EXEC_LOCK = threading.Lock()
_META_LOCK = threading.Lock()
_ACTIVE_PROCS: dict[str, subprocess.Popen] = {}
_ACTIVE_RUN_IDS: set[str] = set()
_CANCELLED_RUNS: set[str] = set()

_SESSION_STATE: dict[str, object] = {
    "session_name": DEFAULT_SESSION,
    "gpu": None,
    "synced_sig": None,
    "pack_ready": False,
    "deps_ready": False,
    "weights_ready": False,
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


def _run_tracked(
    cmd: list[str],
    *,
    run_id: str | None = None,
    timeout: float | None = None,
) -> tuple[int, str, str]:
    if run_id is not None:
        with _META_LOCK:
            if run_id in _CANCELLED_RUNS:
                return -15, "", "cancelled"
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if run_id is not None:
        with _META_LOCK:
            if run_id in _CANCELLED_RUNS:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return -15, "", "cancelled"
            _ACTIVE_PROCS[run_id] = proc
    try:
        out, err = proc.communicate(timeout=timeout)
        return int(proc.returncode or 0), out, err
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return -9, out, err or "timed out"
    finally:
        if run_id is not None:
            with _META_LOCK:
                if _ACTIVE_PROCS.get(run_id) is proc:
                    _ACTIVE_PROCS.pop(run_id, None)


def cancel_colab_run(run_id: str) -> bool:
    """Immediately cancel an in-flight Colab run without waiting for _EXEC_LOCK."""
    with _META_LOCK:
        _CANCELLED_RUNS.add(run_id)
        proc = _ACTIVE_PROCS.pop(run_id, None)
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
        return True
    return False


def is_session_active(session_name: str = DEFAULT_SESSION) -> bool:
    if not colab_available():
        return False
    rc, out, _ = _run_tracked(["colab", "sessions"], timeout=20)
    if rc != 0:
        return False
    return bool(re.search(rf"(?<!\S){re.escape(session_name)}(?!\S)", out))


def colab_status(session_name: str = DEFAULT_SESSION) -> dict:
    avail = colab_available()
    active = is_session_active(session_name) if avail else False
    with _META_LOCK:
        if not active:
            _SESSION_STATE["gpu"] = None
            _SESSION_STATE["synced_sig"] = None
            _SESSION_STATE["pack_ready"] = False
            _SESSION_STATE["deps_ready"] = False
            _SESSION_STATE["weights_ready"] = False
        gpu = _SESSION_STATE.get("gpu")
    return {
        "available": avail,
        "session_name": session_name,
        "active": active,
        "gpu": gpu,
    }


def stop_colab_session(session_name: str = DEFAULT_SESSION) -> dict:
    """Terminate any running local colab subprocesses immediately, then stop the VM."""
    if not colab_available():
        return {"ok": False, "error": "colab CLI not found"}
    with _META_LOCK:
        active_items = list(_ACTIVE_PROCS.items())
        for rid, _ in active_items:
            _CANCELLED_RUNS.add(rid)
        _CANCELLED_RUNS.update(_ACTIVE_RUN_IDS)
        _ACTIVE_PROCS.clear()
    for _, proc in active_items:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()

    rc, out, err = _run_tracked(["colab", "stop", "--session", session_name], timeout=30)
    with _META_LOCK:
        _SESSION_STATE["gpu"] = None
        _SESSION_STATE["synced_sig"] = None
        _SESSION_STATE["pack_ready"] = False
        _SESSION_STATE["deps_ready"] = False
        _SESSION_STATE["weights_ready"] = False
    return {"ok": rc == 0, "output": (out or err).strip()}


def _compute_code_signature() -> str:
    h = hashlib.sha256()

    def _hash_tree(root_path: Path) -> None:
        if root_path.is_file():
            st = root_path.stat()
            h.update(f"{root_path.relative_to(REPO_ROOT)}:{st.st_size}:{st.st_mtime_ns}\n".encode())
        elif root_path.is_dir():
            for fp in sorted(root_path.rglob("*")):
                if fp.is_file() and not any(part in _EXCLUDE_PARTS for part in fp.parts):
                    if fp.suffix in (".pyc", ".pyo"):
                        continue
                    st = fp.stat()
                    h.update(f"{fp.relative_to(REPO_ROOT)}:{st.st_size}:{st.st_mtime_ns}\n".encode())

    for rel in _INCLUDE_PATHS:
        _hash_tree(REPO_ROOT / rel)
    assets_dir = REPO_ROOT / "assets"
    if assets_dir.exists():
        for child in sorted(assets_dir.iterdir()):
            if child.name not in {"generated", "robot"}:
                _hash_tree(child)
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


def _find_engine_pack() -> Path | None:
    try:
        from brain.symskill.cell import pack_dir

        return pack_dir()
    except Exception:
        return None


def _read_colab_pip_deps() -> list[str]:
    """Read pinned dependencies from pyproject.toml, keeping Colab's preinstalled CUDA torch."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    proj = data.get("project", {})
    raw = list(proj.get("dependencies", [])) + list(proj.get("optional-dependencies", {}).get("policy", []))
    out: list[str] = []
    seen_names: set[str] = set()
    for spec in raw:
        name = re.split(r"[<>=!~;\[]", spec, maxsplit=1)[0].strip().lower()
        if name in {"torch", "torchvision", "bitsandbytes"}:
            continue
        if name in seen_names:
            continue
        seen_names.add(name)
        out.append(spec)
    return out


def _read_weights_revision() -> str:
    rev_file = REPO_ROOT / "scripts" / "submission_weights_revision.txt"
    return rev_file.read_text().strip() if rev_file.exists() else "main"


def _colab_exec_py(
    session_name: str,
    code: str,
    *,
    run_id: str | None = None,
    idle_timeout: float = 0.0,
    env_vars: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp_path = f.name
    try:
        cmd = [
            "colab",
            "exec",
            "--session",
            session_name,
            "--timeout",
            str(idle_timeout),
            "--file",
            tmp_path,
        ]
        for k, v in (env_vars or {}).items():
            cmd.extend(["--env", f"{k}={v}"])
        return _run_tracked(cmd, run_id=run_id, timeout=None)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _ensure_session_ready(
    session_name: str,
    gpu: str,
    run_id: str,
    progress_cb: Callable[[str], None],
) -> None:
    if gpu not in VALID_GPUS:
        raise ValueError(f"Unsupported GPU: {gpu}")

    active = is_session_active(session_name)
    with _META_LOCK:
        cur_gpu = _SESSION_STATE.get("gpu")
    if active and cur_gpu and cur_gpu != gpu:
        progress_cb(f"Switching Colab to {gpu}…")
        _run_tracked(["colab", "stop", "--session", session_name], run_id=run_id, timeout=30)
        active = False
        with _META_LOCK:
            _SESSION_STATE.update(
                {"gpu": None, "synced_sig": None, "pack_ready": False, "deps_ready": False, "weights_ready": False}
            )

    if not active:
        progress_cb(f"Starting Colab {gpu}…")
        cmd = ["colab", "new", "--session", session_name, "--gpu", gpu]
        if gpu in ("A100", "H100"):
            cmd.append("--high-mem")
        rc, out, err = _run_tracked(cmd, run_id=run_id, timeout=180)
        if rc != 0:
            raise RuntimeError(f"colab new failed: {(err or out).strip()[:240]}")
        with _META_LOCK:
            _SESSION_STATE.update(
                {"gpu": gpu, "synced_sig": None, "pack_ready": False, "deps_ready": False, "weights_ready": False}
            )

    sig = _compute_code_signature()
    with _META_LOCK:
        need_sync = _SESSION_STATE.get("synced_sig") != sig
        need_pack = not _SESSION_STATE.get("pack_ready")
        need_deps = not _SESSION_STATE.get("deps_ready")
        need_weights = not _SESSION_STATE.get("weights_ready")

    if need_sync:
        progress_cb("Syncing code to Colab…")
        with tempfile.TemporaryDirectory(prefix="rv_colab_sync_") as td:
            tar_path = Path(td) / "rc_code.tar.gz"
            _pack_repo_tarball(tar_path)
            rc, out, err = _run_tracked(
                ["colab", "upload", "--session", session_name, str(tar_path), "/content/rc_code.tar.gz"],
                run_id=run_id,
                timeout=180,
            )
            if rc != 0:
                raise RuntimeError(f"colab upload failed: {(err or out).strip()[:240]}")
        extract_code = (
            "import os, shutil, tarfile\n"
            "root = '/content/rc_brain'\n"
            "if os.path.exists(root):\n"
            "    shutil.rmtree(root)\n"
            "os.makedirs(root, exist_ok=True)\n"
            "with tarfile.open('/content/rc_code.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall(root, filter='data')\n"
            "print('SYNC_OK')\n"
        )
        rc, out, err = _colab_exec_py(session_name, extract_code, run_id=run_id, idle_timeout=120)
        if rc != 0 or "SYNC_OK" not in out:
            raise RuntimeError(f"colab extract failed: {(err or out).strip()[:240]}")
        with _META_LOCK:
            _SESSION_STATE["synced_sig"] = sig

    if need_pack:
        pack_dir = _find_engine_pack()
        if pack_dir is None:
            raise FileNotFoundError("rc_engine pack not found locally (expected out/contestant_pack_latest)")
        progress_cb("Uploading engine pack…")
        with tempfile.TemporaryDirectory(prefix="rv_colab_pack_") as td:
            pack_tar = Path(td) / "rc_pack.tar.gz"
            with tarfile.open(pack_tar, "w:gz") as tf:
                tf.add(pack_dir, arcname=".")
            rc, out, err = _run_tracked(
                ["colab", "upload", "--session", session_name, str(pack_tar), "/content/rc_pack.tar.gz"],
                run_id=run_id,
                timeout=300,
            )
            if rc != 0:
                raise RuntimeError(f"engine pack upload failed: {(err or out).strip()[:240]}")
        pack_code = (
            "import os, shutil, tarfile\n"
            "dst = '/content/rc_pack'\n"
            "if os.path.exists(dst): shutil.rmtree(dst)\n"
            "os.makedirs(dst, exist_ok=True)\n"
            "with tarfile.open('/content/rc_pack.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall(dst, filter='data')\n"
            "print('PACK_OK')\n"
        )
        rc, out, err = _colab_exec_py(session_name, pack_code, run_id=run_id, idle_timeout=120)
        if rc != 0 or "PACK_OK" not in out:
            raise RuntimeError(f"engine pack extract failed: {(err or out).strip()[:240]}")
        with _META_LOCK:
            _SESSION_STATE["pack_ready"] = True

    if need_deps:
        progress_cb("Installing dependencies…")
        deps = _read_colab_pip_deps()
        setup_code = (
            "import os, subprocess, sys\n"
            "marker = '/content/.rv_deps_ok'\n"
            "if not os.path.exists(marker):\n"
            f"    pkgs = {deps!r}\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])\n"
            "    open(marker, 'w').write('ok')\n"
            "print('DEPS_OK')\n"
        )
        rc, out, err = _colab_exec_py(session_name, setup_code, run_id=run_id, idle_timeout=300)
        if rc != 0 or "DEPS_OK" not in out:
            raise RuntimeError(f"colab deps failed: {(err or out).strip()[:240]}")
        with _META_LOCK:
            _SESSION_STATE["deps_ready"] = True

    if need_weights:
        progress_cb("Downloading model weights…")
        rev = _read_weights_revision()
        hf_env = {}
        if os.environ.get("HF_TOKEN"):
            hf_env["HF_TOKEN"] = os.environ["HF_TOKEN"]
        weights_code = (
            "import os\n"
            "from huggingface_hub import snapshot_download\n"
            f"p = snapshot_download({HF_WEIGHTS_REPO!r}, revision={rev!r})\n"
            "print('WEIGHTS_OK', p)\n"
        )
        rc, out, err = _colab_exec_py(
            session_name, weights_code, run_id=run_id, idle_timeout=300, env_vars=hf_env
        )
        if rc != 0 or "WEIGHTS_OK" not in out:
            raise RuntimeError(f"weights download failed: {(err or out).strip()[:240]}")
        with _META_LOCK:
            _SESSION_STATE["weights_ready"] = True


def run_episode_on_colab(
    *,
    run_id: str,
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
    if gpu not in VALID_GPUS:
        return 1, "", f"Unsupported GPU: {gpu}"

    ep_id = f"{task}_seed{int(seed)}"
    with _META_LOCK:
        _ACTIVE_RUN_IDS.add(run_id)
    try:
      with _EXEC_LOCK:
        with _META_LOCK:
            if run_id in _CANCELLED_RUNS:
                return -15, "", "cancelled"
        _ensure_session_ready(session_name, gpu, run_id, progress_cb)
        progress_cb(f"Recording {task} on {gpu}…")

        perturb_flag = "'--perturb-cameras'," if perturb_cameras else ""
        run_code = f"""
import os, subprocess, sys, tarfile
from pathlib import Path

os.chdir('/content/rc_brain')
env = dict(os.environ)
env['MUJOCO_GL'] = 'egl'
env['PYTHONPATH'] = '/content/rc_brain'
env['RC_PACK_DIR'] = '/content/rc_pack'
env['RC_TASK_PACKS_DIR'] = '/content/rc_brain/evals/tasks/packs'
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
        rc, out, err = _colab_exec_py(session_name, run_code, run_id=run_id, idle_timeout=0)
        with _META_LOCK:
            if run_id in _CANCELLED_RUNS:
                return -15, "", "cancelled"
        if rc != 0 or "RECORD_COLAB_OK" not in out:
            return rc or 1, out, err or out

        progress_cb(f"Downloading {ep_id}…")
        episodes_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rv_colab_dl_") as td:
            local_tar = Path(td) / "rc_ep.tar.gz"
            rc_dl, out_dl, err_dl = _run_tracked(
                ["colab", "download", "--session", session_name, "/content/rc_ep.tar.gz", str(local_tar)],
                run_id=run_id,
                timeout=180,
            )
            with _META_LOCK:
                if run_id in _CANCELLED_RUNS:
                    return -15, "", "cancelled"
            if rc_dl != 0 or not local_tar.exists():
                return rc_dl or 1, out_dl, err_dl or "download failed"
            target_ep = episodes_dir / ep_id
            if target_ep.exists():
                shutil.rmtree(target_ep)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(episodes_dir, filter="data")
        return 0, out, err
    finally:
        with _META_LOCK:
            _ACTIVE_RUN_IDS.discard(run_id)
