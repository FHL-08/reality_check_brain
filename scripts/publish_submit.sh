#!/usr/bin/env bash
# Cleanly validate `submission/` with rc_checks and publish ALL root-layout submit branches:
#   - `submit-vlm` (and default `submit`): Full Qwen3-VL-4B + DepthAnythingV2 + VPP-VC (V_jnt + V_box + V_sca + V_eca)
#   - `submit-novlm`:                      Fast 3D CV + DepthAnythingV2 + VPP-VC (skips loading Qwen3-VL-4B)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WEIGHTS_DIR="${RC_WEIGHTS_DIR:-$REPO_ROOT/out/submission_weights}"
PACK_DIR="${RC_PACK_DIR:-$REPO_ROOT/out/contestant_pack_latest/reality-check-practice}"

echo "==> Cleaning Python bytecode under submission/"
find submission -name "__pycache__" -type d -exec rm -rf {} +

if [[ -d "$PACK_DIR/checks/rc_checks" ]]; then
  echo "==> Running rc_checks on submission/ and $WEIGHTS_DIR"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO_ROOT:$REPO_ROOT/submission:$PACK_DIR/checks/rc_checks" .venv/bin/python - "$WEIGHTS_DIR" <<'PY'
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
  echo "ERROR: Uncommitted changes in submission/. Commit on main first before publishing submit branches." >&2
  exit 1
fi

echo "==> Pushing main and splitting submission/ -> submit & submit-vlm"
git push origin main
SUBMIT_VLM_SHA="$(git subtree split --prefix=submission HEAD)"
git branch -f submit "$SUBMIT_VLM_SHA"
git branch -f submit-vlm "$SUBMIT_VLM_SHA"

echo "==> Building submit-novlm from $SUBMIT_VLM_SHA"
WT_DIR="$(mktemp -d /tmp/rc_submit_novlm.XXXXXX)"
trap 'git worktree remove --force "$WT_DIR" >/dev/null 2>&1 || rm -rf "$WT_DIR"' EXIT
git worktree add --detach "$WT_DIR" "$SUBMIT_VLM_SHA" >/dev/null
.venv/bin/python - "$WT_DIR/policy/local_vlm.py" <<'PY'
import sys
from pathlib import Path

p = Path(sys.argv[1])
src = p.read_text(encoding="utf-8")
old = '        if os.environ.get("RC_DISABLE_VLM", "").strip().lower() in ("1", "true", "yes"):'
new = '        if os.environ.get("RC_ENABLE_VLM", "").strip().lower() not in ("1", "true", "yes"):'
assert old in src, "Expected RC_DISABLE_VLM guard in policy/local_vlm.py"
src = src.replace(old, new, 1).replace(
    'disabled via RC_DISABLE_VLM=1; using multi-view geometric goal composer',
    'disabled on submit-novlm branch; using multi-view geometric goal composer',
    1,
)
p.write_text(src, encoding="utf-8")
PY
find "$WT_DIR" -name "__pycache__" -type d -exec rm -rf {} +
git -C "$WT_DIR" add policy/local_vlm.py
git -C "$WT_DIR" commit -m "submit-novlm: disable Qwen3-VL by default (pure 3D CV + DepthAnythingV2 + VPP-VC V_sca/V_eca/SafetyBox)" >/dev/null
SUBMIT_NOVLM_SHA="$(git -C "$WT_DIR" rev-parse HEAD)"
git branch -f submit-novlm "$SUBMIT_NOVLM_SHA"

git push -f origin \
  "${SUBMIT_VLM_SHA}:refs/heads/submit" \
  "${SUBMIT_VLM_SHA}:refs/heads/submit-vlm" \
  "${SUBMIT_NOVLM_SHA}:refs/heads/submit-novlm"

HF_SHA=""
if [[ -x .venv/bin/python ]]; then
  HF_SHA="$(.venv/bin/python -c 'from huggingface_hub import HfApi; print(HfApi().repo_info("azarath-faisal/reality-check-brain-weights", repo_type="model").sha)' 2>/dev/null || true)"
fi

echo ""
echo "Ready to submit on EngineExchange (all branches share the same HF repo/revision):"
echo "  GitHub repository:  https://github.com/FHL-08/reality_check_brain"
echo "  Hugging Face model: https://huggingface.co/azarath-faisal/reality-check-brain-weights"
echo "  Model revision:     ${HF_SHA:-e24793ca654dcdf438e7cbb9663d5508fd64081e}"
echo ""
echo "  Branch `submit-vlm`   (default `submit`): ${SUBMIT_VLM_SHA}"
echo "  Branch `submit-novlm` (fast no-VLM):      ${SUBMIT_NOVLM_SHA}"
