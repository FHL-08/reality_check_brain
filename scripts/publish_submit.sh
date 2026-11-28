#!/usr/bin/env bash
# Cleanly validate `submission/` with rc_checks and publish ALL root-layout submit branches:
#   - `submit-vlm`:      Live Qwen3-VL-4B + DepthAnythingV2 + 3D CV + skills.py + VPP-VC (V_jnt + V_box + V_sca + V_eca)
#   - `submit-symskill`: Live Qwen3-VL-4B + DepthAnythingV2 + 3D CV + real SymSkill (16 Lyapunov SE(3) LPV-DS + 21 STRIPS ops + A* TAMP) + VPP-VC
#   - `submit-novlm`:    Fast 3D CV + DepthAnythingV2 + skills.py + VPP-VC (skips loading Qwen3-VL-4B)
#   - `submit`:          Default alias pointing to `${RC_DEFAULT_SUBMIT_BRANCH:-submit-symskill}`
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WEIGHTS_DIR="${RC_WEIGHTS_DIR:-$REPO_ROOT/out/submission_weights}"
PACK_DIR="${RC_PACK_DIR:-$REPO_ROOT/out/contestant_pack_latest/reality-check-practice}"
DEFAULT_BRANCH="${RC_DEFAULT_SUBMIT_BRANCH:-submit-symskill}"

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

echo "==> Pushing main and splitting submission/ -> submit-vlm"
git push origin main
SUBMIT_VLM_SHA="$(git subtree split --prefix=submission HEAD)"
git branch -f submit-vlm "$SUBMIT_VLM_SHA"

WT_ROOT="$(mktemp -d /tmp/rc_submit_branches.XXXXXX)"
trap 'git worktree remove --force "$WT_ROOT/symskill" >/dev/null 2>&1 || true; git worktree remove --force "$WT_ROOT/novlm" >/dev/null 2>&1 || true; rm -rf "$WT_ROOT"' EXIT

echo "==> Building submit-symskill from $SUBMIT_VLM_SHA"
git worktree add --detach "$WT_ROOT/symskill" "$SUBMIT_VLM_SHA" >/dev/null
.venv/bin/python - "$WT_ROOT/symskill/policy/reality_check_policy.py" <<'PY'
import sys
from pathlib import Path

p = Path(sys.argv[1])
src = p.read_text(encoding="utf-8")
old = '        self.use_symskill = os.environ.get("RC_USE_SYMSKILL", "0").strip().lower() in ("1", "true", "yes")'
new = '        self.use_symskill = os.environ.get("RC_USE_SYMSKILL", "1").strip().lower() in ("1", "true", "yes")'
assert old in src, "Expected RC_USE_SYMSKILL flag in policy/reality_check_policy.py"
p.write_text(src.replace(old, new, 1), encoding="utf-8")
PY
find "$WT_ROOT/symskill" -name "__pycache__" -type d -exec rm -rf {} +
git -C "$WT_ROOT/symskill" add policy/reality_check_policy.py
git -C "$WT_ROOT/symskill" commit -m "submit-symskill: enable real SymSkill (16 Lyapunov SE(3) LPV-DS + 21 STRIPS ops + A* TAMP) + Qwen3-VL-4B + VPP-VC" >/dev/null
SUBMIT_SYMSKILL_SHA="$(git -C "$WT_ROOT/symskill" rev-parse HEAD)"
git branch -f submit-symskill "$SUBMIT_SYMSKILL_SHA"

echo "==> Building submit-novlm from $SUBMIT_VLM_SHA"
git worktree add --detach "$WT_ROOT/novlm" "$SUBMIT_VLM_SHA" >/dev/null
.venv/bin/python - "$WT_ROOT/novlm/policy/local_vlm.py" <<'PY'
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
find "$WT_ROOT/novlm" -name "__pycache__" -type d -exec rm -rf {} +
git -C "$WT_ROOT/novlm" add policy/local_vlm.py
git -C "$WT_ROOT/novlm" commit -m "submit-novlm: disable Qwen3-VL by default (pure 3D CV + DepthAnythingV2 + VPP-VC V_sca/V_eca/SafetyBox)" >/dev/null
SUBMIT_NOVLM_SHA="$(git -C "$WT_ROOT/novlm" rev-parse HEAD)"
git branch -f submit-novlm "$SUBMIT_NOVLM_SHA"

case "$DEFAULT_BRANCH" in
  submit-symskill) SUBMIT_DEFAULT_SHA="$SUBMIT_SYMSKILL_SHA" ;;
  submit-novlm)    SUBMIT_DEFAULT_SHA="$SUBMIT_NOVLM_SHA" ;;
  *)               SUBMIT_DEFAULT_SHA="$SUBMIT_VLM_SHA" ;;
esac
git branch -f submit "$SUBMIT_DEFAULT_SHA"

git push -f origin \
  "${SUBMIT_DEFAULT_SHA}:refs/heads/submit" \
  "${SUBMIT_VLM_SHA}:refs/heads/submit-vlm" \
  "${SUBMIT_SYMSKILL_SHA}:refs/heads/submit-symskill" \
  "${SUBMIT_NOVLM_SHA}:refs/heads/submit-novlm"

HF_SHA=""
if [[ -x .venv/bin/python ]]; then
  HF_SHA="$(.venv/bin/python -c 'from huggingface_hub import HfApi; print(HfApi().repo_info("azarath-faisal/reality-check-brain-weights", repo_type="model").sha)' 2>/dev/null || true)"
fi

echo ""
echo "Ready to submit on EngineExchange (all branches share the same HF repo/revision):"
echo "  GitHub repository:  https://github.com/FHL-08/reality_check_brain"
echo "  Hugging Face model: https://huggingface.co/azarath-faisal/reality-check-brain-weights"
echo "  Model revision:     ${HF_SHA:-8241484dc63134940610f8f1aa59c95c864ca595}"
echo ""
echo "  Branch \`submit\`          (alias -> ${DEFAULT_BRANCH}): ${SUBMIT_DEFAULT_SHA}"
echo "  Branch \`submit-vlm\`      (Qwen3-VL + skills.py):      ${SUBMIT_VLM_SHA}"
echo "  Branch \`submit-symskill\` (Qwen3-VL + SymSkill LPV-DS): ${SUBMIT_SYMSKILL_SHA}"
echo "  Branch \`submit-novlm\`    (fast no-VLM):               ${SUBMIT_NOVLM_SHA}"
