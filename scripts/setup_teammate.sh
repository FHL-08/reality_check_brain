#!/usr/bin/env bash
# One-command reproducible teammate setup for Reality Check Brain (VPP-VC + V_eca + Qwen3-VL-4B + DepthAnythingV2).
# Usage:
#   ./scripts/setup_teammate.sh [--pack-zip /path/to/reality-check-contestant-pack.zip] [--no-vlm]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

HF_REPO="azarath-faisal/reality-check-brain-weights"
HF_REV="$(cat scripts/submission_weights_revision.txt)"
WEIGHTS_DIR="${RC_WEIGHTS_DIR:-$REPO_ROOT/out/submission_weights}"
PACK_ZIP=""
SKIP_VLM=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pack-zip)
      PACK_ZIP="$2"
      shift 2
      ;;
    --weights-dir)
      WEIGHTS_DIR="$2"
      shift 2
      ;;
    --no-vlm)
      SKIP_VLM=1
      shift
      ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

echo "==> [1/4] Setting up Python environment (.venv)"
if command -v uv >/dev/null 2>&1; then
  if [[ ! -d .venv ]]; then
    uv venv --python 3.12 .venv
  fi
  uv pip install --python .venv/bin/python -e ".[policy,dev]"
else
  if [[ ! -d .venv ]]; then
    python3 -m venv .venv
  fi
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[policy,dev]"
fi

echo "==> [2/4] Downloading pinned offline weights ($HF_REPO @ ${HF_REV:0:12}) -> $WEIGHTS_DIR"
mkdir -p "$WEIGHTS_DIR"
.venv/bin/python - "$HF_REPO" "$HF_REV" "$WEIGHTS_DIR" "$SKIP_VLM" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id, rev, local_dir, skip_vlm = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
ignore = ["qwen3_vl/**"] if skip_vlm else None
path = snapshot_download(
    repo_id=repo_id,
    revision=rev,
    local_dir=local_dir,
    ignore_patterns=ignore,
)
keypoints = Path(path) / "keypoint_net"
for detector in ("astro_keypoint_detector", "astro_realcell_detector"):
    for ext in ("json", "safetensors"):
        if not (keypoints / f"{detector}.{ext}").is_file():
            raise SystemExit(f"Missing {detector}.{ext} in the weights snapshot")
for old in ("keypoint_net.safetensors", "config.json", "domain_cls.safetensors", "domain.json"):
    (keypoints / old).unlink(missing_ok=True)
print(f"Downloaded weights snapshot to: {path}")
PY

if [[ -n "$PACK_ZIP" ]]; then
  echo "==> [3/4] Extracting updated contestant pack: $PACK_ZIP -> out/contestant_pack_latest"
  rm -rf out/contestant_pack_latest
  mkdir -p out/contestant_pack_latest
  unzip -q "$PACK_ZIP" -d out/contestant_pack_latest
else
  echo "==> [3/4] Skipping contestant pack extraction (pass --pack-zip /path/to/reality-check-contestant-pack.zip if needed)"
fi

echo "==> [4/4] Running unit tests and rc_checks (if contestant pack is present)"
PYTHONPATH="$REPO_ROOT" .venv/bin/pytest -q tests/test_isaac_adapter.py

PACK_DIR="${RC_PACK_DIR:-$REPO_ROOT/out/contestant_pack_latest/reality-check-practice}"
if [[ -d "$PACK_DIR/checks/rc_checks" ]]; then
  find submission -name "__pycache__" -type d -exec rm -rf {} +
  PYTHONPATH="$REPO_ROOT:$REPO_ROOT/submission:$PACK_DIR/checks/rc_checks" .venv/bin/python - "$WEIGHTS_DIR" <<'PY'
import sys
from pathlib import Path
from rc_checks.repo import check_repo
from rc_checks.snapshot import check_snapshot

r_repo = check_repo(Path("submission"))
r_snap = check_snapshot(Path(sys.argv[1]))
print("rc_checks.check_repo:", r_repo.ok, r_repo.findings)
print("rc_checks.check_snapshot:", r_snap.ok, r_snap.findings)
assert r_repo.ok and not r_repo.findings
assert r_snap.ok and not r_snap.findings
PY
else
  echo "Note: Contestant pack not found at $PACK_DIR; pass --pack-zip or set RC_PACK_DIR to run rc_engine eval & rc_checks."
fi

echo ""
echo "Setup complete! Next commands:"
echo "  # Fast geometric + DepthAnythingV2 + V_sca + V_eca + SafetyBox check (~35s):"
echo "  .venv/bin/python scripts/eval_rc_engine.py --mode no-vlm --seeds 0,1,2,3,4,5"
echo "  # Full A/B comparison (NO_VLM vs live Qwen3-VL-4B):"
echo "  .venv/bin/python scripts/eval_rc_engine.py --mode ab --seeds 0,1,2,3,4,5"
