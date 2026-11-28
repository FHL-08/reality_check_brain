#!/usr/bin/env bash
# Cleanly validate `submission/` with rc_checks and publish the root-layout `submit` branch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WEIGHTS_DIR="${RC_WEIGHTS_DIR:-$REPO_ROOT/out/submission_weights}"
PACK_DIR="${RC_PACK_DIR:-$REPO_ROOT/out/contestant_pack_latest/reality-check-practice}"

echo "==> Cleaning Python bytecode under submission/"
find submission -name "__pycache__" -type d -exec rm -rf {} +

if [[ -d "$PACK_DIR/checks/rc_checks" ]]; then
  echo "==> Running rc_checks on submission/ and $WEIGHTS_DIR"
  PYTHONPATH="$REPO_ROOT:$REPO_ROOT/submission:$PACK_DIR/checks/rc_checks" .venv/bin/python - "$WEIGHTS_DIR" <<'PY'
import sys
from pathlib import Path
from rc_checks.repo import check_repo
from rc_checks.snapshot import check_snapshot

r_repo = check_repo(Path("submission"))
r_snap = check_snapshot(Path(sys.argv[1]))
print("check_repo:", r_repo.ok, r_repo.findings)
print("check_snapshot:", r_snap.ok, r_snap.findings)
assert r_repo.ok and not r_repo.findings, f"check_repo findings: {r_repo.findings}"
assert r_snap.ok and not r_snap.findings, f"check_snapshot findings: {r_snap.findings}"
PY
fi

if [[ -n "$(git status --porcelain submission/)" ]]; then
  echo "ERROR: Uncommitted changes in submission/. Commit on main first before publishing submit." >&2
  exit 1
fi

echo "==> Pushing main and splitting submission/ -> submit branch"
git push origin main
SUBMIT_SHA="$(git subtree split --prefix=submission HEAD)"
git push -f origin "${SUBMIT_SHA}:refs/heads/submit"

HF_SHA=""
if [[ -x .venv/bin/python ]]; then
  HF_SHA="$(.venv/bin/python -c 'from huggingface_hub import HfApi; print(HfApi().repo_info("azarath-faisal/reality-check-brain-weights", repo_type="model").sha)' 2>/dev/null || true)"
fi

echo ""
echo "Ready to submit on EngineExchange:"
echo "  GitHub repository:  https://github.com/FHL-08/reality_check_brain"
echo "  Ref:                ${SUBMIT_SHA}"
echo "  Hugging Face model: https://huggingface.co/azarath-faisal/reality-check-brain-weights"
echo "  Model revision:     ${HF_SHA:-e24793ca654dcdf438e7cbb9663d5508fd64081e}"
