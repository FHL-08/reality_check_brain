# Track B handoff — 2026-12-02

## Exact state

- Worktree: `/home/j30695fl/.t3/worktrees/reality_check_brain/t3-c339e08a-0d2a34a10e4454be`
- Branch: `t3/kinematics-safety-controller`; HEAD at task start: `551b413 certify servo reachability and rest recovery`
- No source edits yet in this session.
- Local untracked symlink `contestant_pack -> /home/j30695fl/Desktop/reality_check_brain/contestant_pack` was created only for engine discovery. It is gitignored. Do not commit it.
- The direct practice pack at that symlink is stale for this project: `engine/rc_engine/arm_limits.py` has no `SafetyBox.check`, so `brain.control.engine_limits.engine_limits()` raises `TypeError`.
- Updated engine copies with `SafetyBox.check` exist at:
  - `/home/j30695fl/Desktop/reality_check_brain/out/contestant_pack_latest/reality-check-practice`
  - `/home/j30695fl/Desktop/reality_check_learn/out/contestant_pack/reality-check-practice`
  - `/home/j30695fl/Desktop/reality_check_learn/out/contestant_pack_v2/reality-check-practice`
- Use the first unless inspection shows it is stale. Required command prefix:
  `RC_PACK_DIR=$PWD/out_pack uv run python -m ...`
  after linking `out_pack` to the chosen updated pack, or use the absolute pack path directly.

## Verified task facts

- `uv run pytest` alone fails to import `brain`; use `uv run python -m pytest`.
- Without a valid `RC_PACK_DIR`, control tests fail with `ModuleNotFoundError: rc_engine` or the `SafetyBox` `TypeError` above.
- Existing smoke harness is structurally noncompliant with acceptance:
  `scripts/eval_control_development.py:319-397` performs sinusoidal identification and direct receiver lead-in motion before controller admission, then resets the controller. Acceptance requires rest at tick 0, wide Θ₀, and controller commands from tick 0.
- Round-9 design says neither smoke admits. Nominal blocker: `cartesian-speed` at entry step zero, conservative nominal speed 1.24314 > 0.6 with tube contribution zero. Soft/underdamped/delay stops in lead-in at `plane:back` before admission.
- Independent review counterexamples in `/tmp/rc_review_B8_logs/counter.py`:
  1. dense coupled payload displacement 1.8e-7 rad vs zero radius because mass inverse nonlinear interior not bounded;
  2. 1 rad/s entry velocity reaches 0.750 vs 0.729 radius because entry propagation uses only nominal `|A₀ᵏ|`;
  3. recovery certificate checks only latest-clearing vertex, not every vertex; counterexample interior point fails monotonic recovery after box certificate accepts.
- Mutant logs show old mutants survived: `no-queue-force`, `no-braking`, `best-vertex`.

## Required acceptance

(a) both smokes admitted and completed, zero violations/protective stops, rest at tick 0, controller commands every command from tick 0:
- `nominal-held-boundary`
- `soft-underdamped-delay-held-boundary`
(b) regression tests contain three P1 counterexamples
(c) kill mutants: no queue force, no stopping distance, best vertex
(d) pilot closed-loop false-viable screen, about 300 episodes, observed rate reported
(e) 100k-tick RT run: p99/p99.9 tick time and deadline drops

## Architecture trace so far

- `brain/control/vpp_controller.py` owns asynchronous chart compilation, receipt validation, admission, QP solve, and command issue.
- `brain/control/servo_chart.py` owns finite-horizon hard rows, speed enclosure, chart matrices, witness, and anchor-hold certification.
- `brain/control/servo_energy.py` owns homogeneous servo energy proof and lifted impulse tube. P1-1 belongs here.
- `brain/control/servo_recovery.py` owns scalar relative-degree-two recovery proof. P1-2 vertex/interior proof belongs here and in QP construction.
- `brain/control/servo_safety.py` + `env_viability.py` own posterior/environment margins. P1-3 washer quotient belongs there.
- `scripts/eval_control_development.py` owns closed-loop episodes and must be changed for rest-from-tick-0 acceptance.
- `scripts/eval_control_combined_replay.py` runs the two named smoke cases.
- `scripts/eval_control_load_timing.py` owns the 100k RT probe.

## Next commands

```sh
cd /home/j30695fl/.t3/worktrees/reality_check_brain/t3-c339e08a-0d2a34a10e4454be
ln -sfn /home/j30695fl/Desktop/reality_check_brain/out/contestant_pack_latest/reality-check-practice out_pack
RC_PACK_DIR=$PWD/out_pack uv run python - <<'PY'
from brain.control.engine_limits import engine_limits
print(engine_limits())
PY
RC_PACK_DIR=$PWD/out_pack uv run python -m pytest -q \
  tests/control/test_servo_energy.py tests/control/test_servo_recovery.py \
  tests/control/test_servoj_controller.py tests/control/test_servo_safety.py
RC_PACK_DIR=$PWD/out_pack uv run python -m scripts.eval_control_combined_replay \
  --count 1 --output /tmp/trackB_baseline_combined.json
```

## Implementation order

1. Fix tube root cause in `servo_energy.py`: entrywise interval inverse for `C=M+dtD` with certified remainder; propagate entry uncertainty over all allowed parameter sequences, not nominal only; include queue/input/disturbance componentwise. Do not use hand-tuned inflations.
2. Add exact regression tests copied from `/tmp/rc_review_B8_logs/counter.py` before judging the fix.
3. Fix recovery in `servo_recovery.py`: every vertex and interior/representative parameter draw must certify; reject if any fails. Then encode actual robust recovery constraints in the same QP from measured state/pending targets/braking bound. Remove fallback witness substitution on receiver fault/malformed solver output; surface defects.
4. Restore full rotational bound for washer quotient in `servo_safety.py`/`env_viability.py`; document invariant-encoding retrain as later work in `control_design.md`.
5. Rebuild smoke harness to start at rest with consistent receiver queue and wide Θ₀. Controller must issue every command from tick 0; delete identification/lead-in as certificate path.
6. Use signed `J(q)q̇` speed enclosure; keep speed cap hard.
7. Run acceptance commands, measure, iterate. Do not report until (a)-(e) or two substantively different measured approaches fail.

## Git rules

- Repo owner is FHL-08. Commit as `Faisal Lawan <faisallawan08@gmail.com>`.
- Use `/usr/bin/git commit`, never the shell `git` wrapper.
- No Devin/AI co-author lines, no Devin mention, no logs committed.
- Before any push, check `/usr/bin/git log --format=%B origin/t3/kinematics-safety-controller..HEAD | grep -i devin` is empty. Do not push unless asked.
