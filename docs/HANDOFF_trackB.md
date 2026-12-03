# Track B handoff — exact perceived-scene geometry & 3/3 Track C integration (session addendum 5)

## Summary

Per owner decision, the learned environment model (\(\Gamma_{\text{env}}\),
`env.pt`) has been removed from the 500 Hz runtime control path and replaced by
exact convex CAD signed-distance geometry on a standalone perceived-scene MuJoCo
model (`brain/control/scene_geometry.py`), while retaining the certified learned
SCA (`sca.pt` + `cuts.json`) model for fixed arm self-collision.

- **Single unified row form (no mode switches, no fallbacks, no task/primitive
  branches):** Every robot–scene pair uses
  `d(q) - m_pose(q) - m_servo(q, u) >= -p_allow(pair)` in
  `BoundSceneGeometry.evaluate_postures()` / `qp_rows()`. `p_allow` is `0.0` for
  all unintended pairs and `F_allow * (g^T K_{q,max}^{-1} g)` for plan-declared
  intended contacts via in-place `update_pair_force_limits()`.
- **Chance-constrained uncertainty (`ε = 1e-3`):** Union-bounded normal-projected
  Gaussian variance across perceived table (`4x4`), rigid object (`6x6`), and
  held-payload (`6x6`) covariances, plus 2nd-order rotational remainder, passive
  drift, and exact directional 4-bar finger sweep in `gripper/base_mount` frame
  updated live via `update_aperture()`.
- **Zero learned env in runtime path:** Removed `env.pt`, `per_role_env`, and
  `DEFAULT_ENV_ENVELOPE_PATH` from `brain/control/servo_safety.py` and
  `brain/control/vpp_controller.py`. Training scripts are untouched and
  unimported.
- **Additional soundness & integration fixes:**
  - Quadratic affine-vs-independent certificate selection in `learned_envelope.py`
    and `fastpath.py` (Numba parity tested).
  - Exact quadratic Hessian terms for `speed_residual_slope` in `hard_barrier.py`.
  - Continuous `refresh()` preserving 500 Hz servo filter state, trust-region
    halving with sub-mm facet-jitter QP feasibility preservation in
    `vpp_controller.py`, and `sca_jets` `np.unique` row-order fix in
    `servo_safety.py`.
  - Fixed gravity-lag positive-feedback runaway in `scripts/symskill_control_eval.py`
    by computing desired rate relative to `state.servo_reference` instead of `state.q`.

## Acceptance results

### 3-case Track C oracle integration (`scripts/symskill_control_eval.py`, seed `1000`, 3 workers)

| Case | Success | Symbolic | Admissions / Refusals | α mean / p10 | Unintended / Stops | Time (vs C alone) | `env_query_ms` mean / p50 / p90 / max | `qp_ms` mean / max | `tick_ms` mean / p50 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hv_05_nut_m36_pocket` | True | True | 16 / 0 | 0.919 / 0.830 | 0 / 0 | 37.40 s (29.6 s) | 2.04 / 0.71 / 6.32 / 39.0 ms | 0.037 / 0.44 ms | 4.14 / 2.19 / 45.5 ms |
| `w_07_n36_on_edge_pocket` | True | True | 16 / 0 | 0.915 / 0.801 | 0 / 0 | 37.65 s (29.8 s) | 2.01 / 0.75 / 6.39 / 37.6 ms | 0.036 / 0.31 ms | 4.11 / 2.24 / 44.2 ms |
| `b3_two_nuts_to_pockets` | True | True | 19 / 0 | 0.915 / 0.802 | 0 / 0 | 59.20 s (46.8 s) | 1.96 / 0.55 / 3.98 / 44.4 ms | 0.034 / 0.96 ms | 3.86 / 1.96 / 52.0 ms |

- Peak TCP force across all 3 episodes: `1.90–2.06 N` (limit `150 N`); peak
  declared contact force `15.8–17.2 N`, penetration `0.68–0.84 mm`.
- Control unit suite: `pytest tests/control -q` -> **116 passed** (`12.09 s`).
- Learned SCA (`unladen/sca.pt`, `held/sca.pt` + `cuts.json`) remains intact and
  SHA-256 verified against its frozen calibration cuts.

## Notes for next work

- `env_query_ms` p50 is `0.55–0.75 ms` and mean is `1.96–2.04 ms` under 3-worker
  CPU contention, with `38–44 ms` worst-case spikes when the gripper is adjacent
  to the 294-geom fixture during wide braking tails. If hard 2 ms (500 Hz)
  worst-case RT budget is later needed on hardware, moving the Pass 1/2
  `mj_geomDistance` loop over fixture geoms into a small C/Cython/Numba CFFI
  wrapper or bounding-volume hierarchy over the fixture's 294 geoms will cut the
  Python loop overhead (`~7 ms` of the spike) to `< 0.5 ms`.

# Track B handoff — thin payload + sharpening program start (session addendum 4)

## RT: identification serialization root-caused and fixed

- Measured: the update clone carried the UNBOUNDED `_seen_ticks` set across
  the process boundary — 71KB at 20k ticks, growing linearly; pickle round
  trip 0.55ms at 20k ticks and rising, all GIL-holding, at exact 500-tick
  completion cadence. This is why p99.9 degraded with run length.
- Fix: `_slim_identification` copies only the LP inputs (strips, current,
  config arrays) — 11KB fixed, 0.04ms round trip, bounded. Dispatch-thread
  deserialization and atomic swap already existed in the architecture.
- Anatomy probe: observe() is only 0.1-0.5ms of the 2.6-3.3ms spike ticks;
  the rest was the serialization GIL stall now removed. Spikes also cluster
  in consecutive-tick bursts (e.g. 1729-1766) — unresolved residual;
  re-measure quiet after pilot300 finishes.
- fork()+join of control process measured 15-16ms — persistent workers
  already avoid per-event fork.

## Rare defects: diagnostics enhanced, reproduction blocked

- ep10 aperture: repro attempt diverged (episode stream changed — ep10 now
  refused at admission instead; the original pilot ran before the
  dedupe-cut-ordering fix). Physics analysis: pads are position-controlled
  and cannot undershoot commanded aperture; termination implies either
  measurement semantics or slip logic not yet evidenced. SceneSupportError
  now carries measured/center/radius/excess values for the next occurrence.
- ep16 QP: exitflag -1 residual 47052 — diagnostics now include rows,
  finiteness, zero-row count, warm-start flag, b range. Retry-cold-on-warm-
  failure is a candidate fix once warm= evidence arrives.
- aperture_trace capture widened to 200 entries + closure_command logged.

## Network sharpening program (in progress)

- Production models: brake servoj-2ms-hold-reference, train_count 36000,
  fit_seeds 393323-5; original training npz NOT in /tmp — full regeneration
  impractical. Plan: fine-tune production weights with near-boundary
  augmentation (hard-boundaries + active-model) plus fresh random base,
  recalibrate posterior on held-out near-boundary, measure false-viable.
- Data-gen cost being benchmarked; pilot300 still running.
# Track B handoff — RT spike attribution (session addendum 3)

## RT measured state (pinned cores 10-11, continuous motion, zero stops)

100k ticks: mean 1.63 ms, p50 1.62, p99 2.14, p99.9 3.28, max 17.5,
deadline drops 3291 (previous best: mean 1.86 / p99.9 4.03 / max 183 /
drops 20508). NOTE: a 300-episode pilot was running concurrently on other
cores; a fully quiet rerun should be somewhat better.

Spike attribution, measured:
- Spikes cluster at 500-tick boundaries (X499/X999), exactly the
  identification min_new_samples=500 LP completion cadence.
- Probe with identification window disabled (min_new_samples=1e9): spikes
  collapse from ~30/20k ticks to 4 (one is tick-0 warmup), p99.9 2.61 -> 2.2.
  CONCLUSION: identification update completion handling in the control
  process — not the LP itself (already async in a persistent fork worker)
  is the residual spike source: clone serialization through the dispatch
  pipe plus .result() unpickling on the control thread.
- fork()+join of a torch+numba control process measured at 15-16 ms — the
  persistent ProcessPoolExecutor workers avoid this per event; do not
  regress to per-event fork.
- Fix direction: move result deserialization into the dispatch thread so
  the control thread only swaps a reference; or shrink the clone payload
  (strips dicts are the bulk). Then re-measure quiet (nothing else running).

## Width verdict final

Zero-width counterfactual identical episode-for-episode -> servo width does
not bind admissions at all. Refusals are raw network vetoes at certified
braking states. Training-side boundary sharpening is the only remaining
admission lever. Along-tail excess artifact stays as the sound construction.
# Track B handoff — decisive sensitivity evidence (session addendum 2)

HEAD: post cache-fix commits. Tests 101/101.

## SETTLED: servo width does not bind admissions — refusals are raw-network-honest

Decisive counterfactual: full 30+30 persistent-controller pilot with
RC_WIDTH_SCALE=0.0 (all servo width zeroed in row construction) vs the same
pilot with production width, same seed 62091, both on the regenerated
five-level along-tail artifact:

- Admitted episode sets IDENTICAL episode-for-episode in both cases
  (nominal [1,3,5,6,8,10,12,15,16,18,21,22,23,28], soft 15/30 same set).
- Same refusal rows, same residuals, same completions (12+15, zero stops,
  zero contacts).

Interpretation, with the earlier capture instrumentation now known-bogus
(widthloss numbers were an artifact): at rest admissions the width is honestly
tiny — initial error settled, level0 tail excess 0.0009-0.0026 rad — so the
zonotope inflation contributes nothing measurable, and every refusal is the
raw network vetoing the certified braking tail. The raw-positive-at-rest
refusals (ep2/9/25 nominal, ep7/13/25 soft) go negative along the tail at
braking rates — same honest category: the network's viability boundary is the
binding constraint, exactly the owner's "honest network refusals; do not
force". No row-construction lever remains. The along-tail excess calibration
is still the physically correct construction (cumsum growth was unsound
over-conservatism in principle) and stays, but it cannot flip admissions.

Raw-negative honest refusals (nominal): ep0 env -2.23, ep7 sca -4.89,
ep11 env -1.84, ep13 sca -3.82, ep14 env -0.15, ep17 env -0.27, ep19 sca
-7.72, ep24 env -4.2, ep26 env -0.72, ep29 sca -1.09. Soft: ep0 env -4.23,
ep3 sca -0.1, ep4 env -2.37, ep8 env -2.52, ep14 sca -2.63, ep15 env -4.74,
ep19 sca -3.27, ep21 sca -0.9. Tail-negative at rate: the remainder.

The lever that remains is training-side: viability-boundary sharpening /
boundary-near labels — outside this session's scope per owner instruction.

## Two rare completion-path defects found in pilots (1/30 each, open)

- ep10 nominal: SceneSupportError aperture left admitted support at tick 88 —
  measured aperture drifted 0.131 -> 0.102 inside the admitted interval
  [0.132, 0.064]; check whether the support test uses the commanded target
  rather than the measured drift. Rare.
- ep16 nominal: joint-rate QP failed exitflag=-1 residual 47052 at tick 40 —
  numerical infeasibility escape. Rare.

## Bugs fixed this session

- servo_safety.jets dedupe: margin cuts must be subtracted on evaluation rows
  BEFORE expansion (was after, shape-mismatched or misaligned whenever dedupe
  collapsed rows — masked in production because per-row width profiles rarely
  dedupe; zero-width sensitivity exposed it).
- tile cache keyed on id(compiled) could alias recycled ids across episodes;
  entries now hold a strong reference to their compiled scene.
- scenario artifact loader backward-compatible with pre-rate_excess artifacts.

## Running at handoff time

- 300-episode persistent pilot (count 150 both cases): /tmp/trackB_stat/pilot300.json
- quiet pinned 100k RT: /tmp/trackB_stat/rt100k_v3.log
# Track B handoff — session addendum (along-tail calibration + aperture + RT tail)

HEAD: ace666e + two follow-ups. Tests 101/101.

## Along-tail excess calibration — implemented, first pilot negative

- `servo_scenarios.py` now measures direct braking-tail envelopes per scenario:
  all joints brake simultaneously (mixed signs) from settled tracking at
  TAIL_LEVELS, references clamped inside joint range exactly like runtime
  commands (unclamped references drove joints into end stops and measured
  limit contact as tracking error). Excess = error beyond homogeneous decay
  of initial position AND velocity error; order statistics unchanged.
- Runtime bins by certified braking-entry speed: witness rate + one slew tick
  (certificate re-solves every tick; sustained acceleration recharged at the
  higher witness next tick). Per-initial-level indexing is required because
  tail error is history-dependent: rate-conditioned rebinning was tried and
  is wrong — slow states late in a fast tail carry the fast tail's error.
- Profile shape: excess rises transiently under hard braking then decays to
  ~0 after stop (vs cumsum monotone growth). level0 max 0.008-0.014 rad vs
  cumsum 0.016-0.04 at k=100. High-speed levels honest but large (torque
  saturation with weak servo ratios is real physics, not artifact).
- FIRST PILOT (30+30 share, seed 62091): nominal 14/30, soft 16/30 admitted —
  UNCHANGED vs baseline. Refusal rows: env[0] dominant (9/30 across cases,
  table-plane context), sca[0] 8/30. Decomposition: several refused rows have
  raw-negative network values (env -2.23, sca -4.89) — honest per owner.
  widthloss still 0.9-1.6 in capture, but capture widthmax field is broken
  (prints 0); treat exact magnitudes as unreliable.
- DECISIVE TEST RUNNING: pilot with RC_WIDTH_SCALE=0.0 (temporary sensitivity
  switch in vpp_controller, offline only). If admissions do not improve with
  width zeroed, refusals are dominated by raw network values and the fix is
  training-side (boundary-near labels), not row construction. Analyze at
  /tmp/trackB_stat/pilot_zerowidth.json when done.
- Artifact currently 4 levels [0.4,0.8,1.6,2.1]; TAIL_LEVELS now extended
  with 0.1 — REGENERATION PENDING (needs machine-quiet-ish, few minutes on
  14 workers) before the next pilot.

## Aperture — implemented per owner decision

- refresh() certifies the aperture trajectory of the current command:
  radius = base + |commanded - measured|, monotone convergence covers every
  intermediate/contact-shortened settling value. Held: meters with the 0.14 m
  stroke linear map; unheld: normalized. Regression test in
  test_servoj_controller.py::test_admission_support_covers_commanded_aperture_trajectory
  (passes): 0.7 -> 0.1 commanded span fully inside admitted support.
- Note: command changes mid-episode beyond the admitted span still terminate
  by design.

## RT tail — partial

- gc.freeze()+gc.disable() in VPPController constructor.
- numba kernels warmed at construction (JIT compile off the deadline clock).
- margin worker spawn -> fork; jets weight extraction cached on tensor versions.
- Identification LP confirmed ALREADY async (fork worker); not the spike source.
- 100k quiet pinned measurement not yet rerun after these changes.

## Open

1. Analyze zero-width pilot -> decide training-side vs row-side.
2. Regenerate artifact with 5 levels; rerun pilot.
3. RT 100k measurement; then ~300-episode pilot.
# Track B handoff — session addendum (numba RT + refusal decomposition)

## This session's measured state

HEAD: `1245deb compile jets and box-row hot paths with numba`. Tests 100/100.

### RT hot path (item 2) — improved, target not met

- numba nopython kernels in `brain/control/fastpath.py`: `box_geometry` (42x faster
  than numpy, max diff 2.2e-16), `box_rows_kernel` (5.7x, exact), `jets_kernel`
  (exact to ~1e-16 on value/grad/Hessian for both independent and affine-covariance
  paths). Integrated transparently: `MarginEnvelope.jets` and `hard_barrier.box_rows`
  take the compiled path when numba imports and shapes fit, numpy reference otherwise.
- IMPORTANT: weights are re-extracted per call in `_compiled_jets` because tests
  mutate network weights after construction; caching them breaks
  `test_envelope_max_preserves_exact_independent_when_it_is_tighter`.
- Quiet pinned 20k-tick continuous-motion probe (`/tmp/trackB_stat/rt_quiet.py`):
  mean 1.98 ms, p50 1.90, p99 2.60, p99.9 3.14 ms (baseline before numba:
  mean 2.38, p50 2.41, p99 2.89, p99.9 3.45). p99.9 < 2 ms NOT met.
- max_ms 1454 is the one-time numba JIT compile on tick 0; warm up before measuring.
- Post-numba profile: cost is now Python glue spread thin — `_solve_qp` bytecode,
  `_compiled_jets` glue (0.1 ms/call in checks/extraction), np.unique x3/step,
  dq fast_chain, table_lookup. Further gains need whole-step compilation, not
  kernel work. Env note: `uv sync --all-extras` required (numba+pytest+mujoco).

### 100k-tick quiet pinned RT result (numba integrated)

`/tmp/trackB_stat/rt100k_quiet.log`: 100k ticks, zero stops/errors.
mean 1.86 ms, p50 1.84, p99 2.57, p99.9 4.03, max 183 ms, deadline drops
20508/100000. Baseline before numba (20k): mean 2.38, p50 2.41, p99 2.89,
p99.9 3.45. Steady-state improved ~25% but the tail got worse, not better.
p99.9 < 2 ms NOT met. Evidence on the spike sources:
- recalibration is NOT inline: `_margin_worker` ProcessPoolExecutor already
  recalibrates in a background process when Theta escapes the active cover.
- prime suspects for the 3-180 ms tail: the identification LP solve inside
  `ServoIdentification.observe` runs in the control process (22 updates over
  the run), spawn-context pool IPC, and Python GC. Verify by timing
  `identification.observe` per call; fix by moving the LP onto the existing
  worker or a dedicated solver thread with handoff queues.
- the numba JIT compile (tick-0 ~1.4 s in the 20k probe, 183 ms here after
  cache warmup) must be precompiled/warmed before the deadline clock starts.
- note: Theta widths never shrink in the triangle-motion probe (22 updates,
  width stays 1.0) — repeated collinear motion lacks directional diversity;
  expected, not a defect.

### Row-label inversion — FIXED and committed earlier (`49fd436`)

`ServoSafety.bind` compiles rows ordered sca then env; controller had them swapped.
Safety unaffected (union enforced); all historical refusal labels inverted:
the 9 false refusals are ENV rows, not sca.

### Refusal decomposition (item 1) — evidence gathered, redesign not landed

- Capture with decomposition: `/tmp/trackB_stat/cap/noshare2.json` (seed 62091).
  CAUTION: capture mixes `margins_at` single-pose evaluations with admission-solve
  rows in one list; width_max=0 rows are margins_at, not solve rows. Treat exact
  per-episode attribution as unreliable; only these facts are solid:
- Posterior/covariance deduction is negligible (~0.00) at refused configs.
  Recalibrating the posterior would change nothing.
- The affine width-box deduction is 1.3-2.0 margin units on env rows — dominant
  certificate loss. Several refused rows also have negative RAW network values
  (-1.8, -2.7): the learned boundary itself is conservative there; row-construction
  fixes cannot flip those.
- Width model evidence (`/tmp/trackB_stat/probe_tail_envelope.py`, npz saved):
  measured braking-tail error envelope over 12 randomized servo scenarios vs the
  controller's cumsum-growth prediction: at tail tick 120 measured total 0.072 rad
  (INCLUDING initial tracking lag) vs cumsum-growth-alone 0.096 — the compounding
  overestimates late-tail error even before subtracting initial-error decay.
  Mid-tail the initial tracking lag dominates everything. Position table at
  (1.0 rad/s, slew) is 0.0787 rad — cumsum exceeds it from ~k=99.
  Direction confirmed for owner's option 1: direct along-tail measurement will
  shrink widths late-tail where the affine loss hurts most. The calibration
  pipeline (`servo_scenarios.py`) currently has no braking-tail rollout;
  adding it means new artifact + runtime profile lookup + order statistics.
- Sound cheap cap not yet implemented: width[k] = min(decayed initial + cumsum,
  position_table) — both are valid upper bounds so the min is valid; late-tail
  cut ~18%. Insufficient alone to flip the false refusals (loss is 1.3-2.0).

- DECISIVE tail-dynamics probe (`/tmp/trackB_stat/probe_tail_ratio.py`): across
  16 servo scenarios (stiffness/damping 0.5-1.5, delay 0-2) x v0 0.4/0.8 rad/s,
  braking-tail error NEVER exceeds its initial value — per-scenario
  max_k err[k]/err[0] = 1.0 exactly, argmax at tick 0-1, error monotone-decaying
  (e.g. 0.073 -> 0.039 over 100+ ticks). The cumsum-growth width term is
  physically unwarranted for pure braking. CAVEAT: probe covers only braking
  from settled tracking, joint0-dominated motion, no payload; the certificate
  must also cover acceleration-then-brake maneuvers where growth may be real.
  This evidence directly motivates owner option 1 (direct along-tail envelope
  calibration) — replacing cumsum with a measured envelope would remove most
  of the spurious late-tail width.

- CONSEQUENCE for the redesign: the chart rows represent braking-starting-now
  tails (the single non-braking tick of action freedom is already charged in
  q_slope/q_radius), so the growth term models error accumulation during pure
  braking — exactly what the probe shows does not happen. The cheapest sound
  redesign needs NO new calibration artifact: validate statistically that
  err[k] <= position_decay[k]*err[0] + velocity_decay[k]*err_rate[0] holds
  along braking tails across the full uncertainty draw set (same order
  statistics as existing tables, hundreds of draws incl payload, multi-joint
  motion, speeds up to rate cap), then DELETE the cumulative growth term from
  full_position_profile in vpp_controller._solve_qp. Expected effect: late-tail
  width drops from ~0.05-0.10 rad to near zero, removing most of the 1.3-2.0
  affine width loss that drives the false env-row refusals. Validation must
  cover accel-then-brake maneuvers, not just settled braking, before deletion.

- CONTRACTION VALIDATION RESULT (`/tmp/trackB_stat/probe_contraction.py`, 24
  tails, multi-joint motion): err[k] <= position_decay[k]*err[0] FAILS
  per-joint — cross-joint coupling induces error in joints with near-zero
  initial error (worst ratio huge because joint5 err0 ~ 0 while braking of
  joints 0/2 injects error later). The simple growth-deletion path is DEAD.
  Direct along-tail per-joint envelope calibration (owner option 1) is the
  required construction: it captures cross-coupling magnitudes exactly where
  cumsum overshoots. Note decay is slow: position_decay[100] ~ 0.5.

### Aperture termination — root-caused earlier, correct-by-design

Episode admitted at aperture 0.132 m (gripper unsettled/open) vs settled 0.0605 m;
closure moved measured aperture outside admitted support within 2 ticks.
Regression tests in tests/control/test_servo_safety.py. Open decision: settle
gripper before admission or defer admission on unsettled grasp.

### a2 persistent controller — validated earlier this session

Θ shrink chains across episodes (j1 stiffness halfwidth 0.5 -> 0.18), 32/33
admitted episodes complete, zero stops/contacts. Admission rate does not improve
with shrink — refusals are not Θ-driven.

## Ordered remaining work

1. Rows: implement direct along-tail error calibration (owner option 1) replacing
   cumsum growth; then re-measure the 9 false refusals; then ~300-episode pilot.
   Raw-negative env margins may additionally need boundary-near training labels —
   measure how much of the refusal set remains after the width fix first.
2. RT: compile whole-step path or trim glue (jets extraction caching with
   torch._version invalidation, dedupe np.unique calls) toward p99.9 < 2 ms.
   Verify numba presence in the judged image before relying on it.
3. Gripper-settle admission decision.
4. Then the 300-episode persistent-controller pilot with Clopper-Pearson.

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

## Update after checkpoint d36d7dc

Committed checkpoint `d36d7dc repair rest-start safety certification path` as Faisal Lawan. It contains:
- rest-at-tick-0 smoke harness with consistent receiver queue and wide prior;
- malformed solver output and receiver-fault witness fallback removal;
- hard-row residual validation before target issue;
- every-vertex recovery validation and braking-depth-dependent recovery command law;
- dense inverse Neumann-interval first impulse plus energy-projection entry containment;
- full raw washer rotational posterior bound;
- focused 49-test pass.

Measured local smoke state after checkpoint:
- nominal starts rest and reaches chart compilation. Original speed blocker gone.
- width zero defect found: compiler selected zero-width chart, then demanded nonzero recovery rate. Requiring at least one sample exposed actuator-torque tube failure.
- actuator-torque failure was present with old and new tube unchanged: row 107 step 904, tube 40.9301, limit 30.3934.
- correcting a real double count in `ServoJChart.tracking_width` (`tracking_width = joint_width`) raised limit to 31.9642 but did not admit.
- tube decomposition at the nominal initial posture with unit disturbance:
  input uncertainty dominates; zeroing input width leaves position radius about 0.0015-0.0046 at tick 300, while zeroing torque leaves about 0.0066-0.021.
- high recovery rate causes input-driven tube/margin failure; low rate clears tube but fails recovery clearance.
- measured rate-fraction probes by temporary patch:
  - 10% physical direction cap: torque passed after tracking-width fix, but scene-margin row 174 failed: tube 0.039373 vs limit 0.0202652;
  - 1%: margin rows passed, but recovery did not clear (`final_h -2.6399`);
  - 3%: recovery closer but still did not clear (`final_h -0.539854`).
  - 5% measurement was running at handoff time; inspect `/tmp/rate_005.log`.
These fractions are measurements only, not acceptable final constants. The correct design is an algorithmic recovery-rate interval search: lower bound from clearance horizon, upper bound from robust tube/hard-row feasibility. Do not commit a hand-picked fraction.

Important uncommitted fix in working tree: `brain/control/servo_chart.py` now has `tracking_width = joint_width`. `docs/control_design.md` documents washer retraining debt.

Next command:
```sh
RC_PACK_DIR=/home/j30695fl/Desktop/reality_check_brain/out/contestant_pack_latest/reality-check-practice \
PYTHONPATH=$PWD:$PWD/scripts uv run python /tmp/test_rate_fraction.py 0.05
```
Then implement principled rate interval search rather than fractions. Also finish signed `J(q)qdot` speed enclosure, mutant tests, soft smoke, false-viable pilot and RT benchmark.

## Update after monotone-input/QP repair round (uncommitted at first)

Current working-tree repairs beyond `69eee79`:
- signed local Jacobian rows added to speed enclosure in `servo_chart.py`; nonlinear lever-sign rows remain as the joint-width enclosure;
- regression tests added for dense interior payload impulse and parameter-dependent entry propagation in `tests/control/test_servo_energy.py`;
- recovery QP now constrains every joint rate to the certified recovery direction sign; this is intended to make the target sequence one-sided rather than allowing high-frequency reversal;
- `certify_lifted_impulse_tube(..., monotone_target=True)` now uses positive/negative cumulative impulse parts for monotone inputs instead of independent sign flipping;
- `_ChartCompiler` passes `monotone_target` when recovery is active;
- solver RHS bug fixed: recovery witness clearance is no longer substituted as absolute QP RHS. Correct form is currently `(b + _NUMERIC_TOL) / scale`;
- smoke harness no longer passes catalogue payload gravity as external torque. Actual admitted payload gravity is already added inside `ServoJChart`; previous configuration double-counted it and used worst-object gravity even after identification.

Important probe-race warning: several earlier signed-convolution measurements were invalid because concurrent temporary probe scripts overwrote one another. Do not trust `/tmp/signed_*.log` exact numbers except as qualitative evidence.

Measured state:
- before payload double-count removal, monotone target tube still failed nominal at entry: tail scene row 192 tube 0.0297403 vs limit 0.0220013;
- after payload single-charge, nominal ADMITTED at rest with 4.5% probe rate, but first target issue failed hard-row residual 0.141372 before solver RHS fix;
- solver debug showed witness itself satisfied rows within ~1e-9, while solver proposal/blend produced the violation;
- after solver RHS correction, unit QP test passes but first solve reports `PrimalInfeasible` because witness sits exactly on multiple rate/box boundaries;
- with restored derived `1.1 * needed` recovery rate, nominal is not admitted: scene row 192 step 904 tube 0.0991504 vs limit 0.0020263;
- with 4.5% temporary fraction and corrected payload/solver code, nominal admits but first solve reports `PrimalInfeasible`; no completed episode yet.

Two measured blocking approaches now exist:
1. fast derived recovery rate clears recovery but input/monotone tube violates positive margin rows;
2. slow recovery rate reduces tube enough for admission but creates a degenerate boundary QP that Clarabel reports primal infeasible.
This is progress evidence only. Acceptance is NOT met.

Next technical move:
- Do not tune the 4.5% constant further.
- Fix QP feasibility architecture. The witness is exactly at chart width/rate boundary because width is constructed as one or several samples of rate travel. Need a strict-interior feasible recovery witness or a solver formulation that handles boundary-only polytopes robustly. Inspect `vpp_controller.py:_solve_chart`, especially scaling, `fixed`, and epigraph reconstruction. Verify with `/tmp/debug_solve_residual.py`.
- Then replace scalar-rate selection with an algorithmic interval search: lower bound from certified recovery clearing, upper bound from hard-row/tube feasibility. No fixed fractions.
- Only after nominal completes, run soft case and reviewer/mutant/pilot/RT acceptance.

Reproduce one smoke:
```sh
RC_PACK_DIR=/home/j30695fl/Desktop/reality_check_brain/out/contestant_pack_latest/reality-check-practice \
PYTHONPATH=$PWD:$PWD/scripts uv run python /tmp/run_one_smoke.py nominal-held-boundary
```

## Update after strict-QP/realistic-flow round (working tree, not yet committed)

Owner re-scoped acceptance:
- (a1) cold boundary start only requires zero violations/protective stops; hold/creep allowed.
- (a2) realistic flow: wide-prior free-space ordinary task motion shrinks Θ through normal control, then nominal and soft/delay held-boundary approaches must admit/complete. Report Θ widths and tube/limit at boundary entry.
- strict certified witness margin must derive from solver tolerance; absence of strict witness means α must reflect that in same QP, not fallback.

Implemented in current working tree:
- strict solver tolerance `_SOLVER_TOL = sqrt(eps)`, `_STRICT_ROW_MARGIN = 2*_SOLVER_TOL`;
- strict tightening now applies only to physical certificate rows. Final rate-box rows and one-sided command-sign rows are exact command constraints, not approximate plant/safety residuals;
- runtime QP witness/proposal/final residuals now use consistent scaled units;
- admission prewarms cached box solver before tick 0;
- recovery minimum-rate floor removed (owner P1 explicitly forbade reference-rate floor); negative margin rows are no longer deleted when a recovery certificate exists; one-sided sign rows remain, zero-direction rows omitted;
- receiver ordered-overwrite/drop inference fixed: newer acknowledgement discharges older FIFO targets; if newest outstanding target expires while old target repeats, outstanding commands are inferred dropped/overwritten; later appearance is uncertified. Regression tests updated;
- realistic harness support: controller/estimator can persist across task phases with `share_controller`; ordinary episode can start at `HOME_Q`; aperture reset settles slow gripper transient before episode, fixing previous `gripper aperture left admitted support` defect;
- exact dead convolution work removed (`impulse_horizon=horizon` rather than horizon+120/240; outputs only use `:horizon`);
- torque impulse recurrence halved algebraically because torque impulse equals target impulse right-scaled by inverse stiffness and the relation is preserved by the shared linear transition;
- unverified working-tree experiment: ordinary positive-margin task motion uses one-sided target sign constraints based on current preferred direction, and tube uses monotone convolution. Measure before trusting.

Measured facts:
- ordinary free-space episode now completes 81/81 and 481/481 ticks with zero protective stop/violation, but travel only about 0.008-0.009 rad and estimator updates remain 0. It creeps, so a2 identification does not happen;
- boundary after that remains wide-prior rejected: scene margin initial about -3.951 logit, tube about 0.088-0.099 vs positive-row limit about 0.002 in earlier geometry;
- control QP warm compute is typically 0.4-0.8 ms and QP itself 0.04-0.08 ms in simple 12x6 rows; first tick previously 2.0 ms before prewarm;
- real blocker is chart compilation: initial bootstrap horizon is `refresh_ticks + ceil(-lookahead*log(sqrt(eps))/dt)`, about 940 actuator ticks. Tube compilation takes about 4-11 s per width candidate because it enumerates 4096 gain vertices × 3 inertia cases for ~900 steps. Handoffs therefore never occur (`handoffs 0`) and motion stops at initial reference-box width;
- IPC is only ~1 ms. PyTorch bmm benchmark suggests 8-thread batching can be about 7x faster than numpy for the same 4096-batch recurrence, but even ~0.7 s/chart is far too slow for a reference box consumed in tens of ms. Structural vertex/interval mathematics or a fundamentally different certified input representation is required;
- width chosen in one free-space probe: joint0 reference width 0.0090467 rad, reference rate 1.13084 rad/s. Larger candidate failed. Travel approximately equals width because no handoff completes;
- 110 control tests passed before latest monotone experiment; 39 focused tests passed after it. Full root test collection is broken by pre-existing missing legacy policy/cvxpy imports, unrelated to this diff.

Important correction to earlier belief: strict interior cannot literally include the artificial recovery minimum-rate floor; that floor makes witness boundary-only by construction. Owner had already forbidden that floor. Strictness is therefore applied to physical certificate rows; command rows remain exact constraints.

Next exact moves:
1. Finish measuring `/tmp/monotone_probe.log` (shell may still be running). Determine whether one-sided ordinary input increases certified width or is unsound/useless.
2. If monotone width does not increase materially, revert that experiment before commit. If it does, add regression evidence and examine pending-queue soundness carefully.
3. Profile tube candidate count and then redesign input reachability. Brute-force exact vertex convolution cannot meet RT even with threading. Need sound matrix-zonotope/interval-energy input bound or another proof that avoids 4096×3×900 dense recurrence.
4. Commit verified harness/receiver/QP/compile-algebra fixes once monotone decision made.

Reproduce ordinary probe:
```sh
RC_PACK_DIR=/home/j30695fl/Desktop/reality_check_brain/out/contestant_pack_latest/reality-check-practice \
PYTHONPATH=$PWD:$PWD/scripts uv run python /tmp/aperture_probe.py
```

Monotone ordinary-direction experiment measured and reverted: free-space selected reference width was bit-identical (`0.009046702577411928` in joint 0), travel remained ~2.8e-5 rad, refresh took 6.77 s, no handoff. Therefore input-sign convolution is not the current width-limiting term, and the experiment is unsound for queued reversals. Do not reuse it without a pending-queue proof.

## Update after exact grouped vertex convolution (uncommitted until tests pass)

Implemented exact structural optimization in `brain/control/servo_energy.py`:
- vertex rows now use damping-major order with 64 contiguous stiffness vertices per damping vertex; ordering does not change componentwise maxima;
- servo transition multiplication uses exact block algebra: if `W=G(K X1+(D/dt)X2)`, then `Y2=X2-W` and `Y1=X1+Y2`;
- grouped layout evaluates the same 4096 gain vertices as large GEMMs instead of 4096 tiny dense `12x12` multiplications;
- per-step maxima collapse only stiffness vertices, then damping groups once after horizon. Same mathematical maximum, less work;
- monotone/nonmonotone coefficient semantics unchanged; explicit roundoff inflation remains;
- regression `test_grouped_impulse_layout_matches_flat_backend` compares grouped output with independent flat fallback.

Measured exact results:
- grouped vs flat coefficient max differences at horizon 24: target `1.19e-7`, torque `4.66e-10`, nominal `5.96e-8`; these are float32 operation-order roundoff, inside existing 1% roundoff inflation;
- production-like 938-tick tube: about `0.80 s` with 4 threads, versus `4-11 s` before;
- free-space probe bootstrap refresh: `614.7 ms`; episode completed 101 ticks rather than receiver-faulting;
- focused energy tests `9 passed` before adding layout regression.

New measured scheduler issue: control QP itself is only `0.05-0.08 ms` and total solve step about `0.6-0.8 ms`, yet harness commands start `2.5-3.5 ms` after target actuator boundaries under 4 compile threads. MuJoCo physics/catchup runs in the same busy-wait Python thread, so compile contention creates backlog. With 2 threads compile rises to `1.09 s` and backlog worsens. This is harness/control-core scheduling, not proof cost or QP cost.

Next decision: either isolate compile threads/control core correctly or treat wall-clock scheduling separately from logical plant/receiver correctness. Do not weaken certificate deadlines. First measure whether first handoff at roughly logical tick 308 succeeds in `/tmp/handoff_probe.log`.

## Exact compile/handoff progress checkpoint

Measured after worker warmup and width-superset coefficient reuse:

- One-time torch JIT warmup moved to refresh-worker initialization. Bootstrap chart latency fell from about 2.9 s to 0.35-0.44 s.
- Width-search candidates previously recomputed the full 4096-vertex convolution because the dense mass interval depends on candidate width. `ServoJChart` now accepts a search-width superset for mass uncertainty; smaller candidates use the same conservative mass interval and hit the coefficient cache. First refresh now returns: three width candidates in 0.467 s.
- The handoff compile path is therefore no longer the first blocker.
- New measured certificate blocker: actuator-torque rows reject every handoff width. Bootstrap tube position radius is 0.0141 rad with zero entry radius. A handoff entry radius of 0.0209 rad becomes tube radius 0.1057 rad and torque uncertainty width about 656 Nm. Nominal exact homogeneous propagation of the same entry box peaks at only 0.0231 rad. The energy-projection conversion is 4-5x more conservative and is the next proof-level repair.
- The required sound repair is short-prefix vertex-exact homogeneous propagation, then componentwise minimum with the existing energy projection. Do not replace the robust proof by nominal propagation.
- A separate tiny solver residual (`2.7e-08`) can still terminate an episode before target issue. Do not solve it by widening `_NUMERIC_TOL`; enforce/projective backoff in the same QP witness logic.
- Debug timing prints are opt-in through `RC_CHART_TIMING=1` and have no default cost.

## Vertex-exact entry and torque proof checkpoint

Measured decisive proof facts:

1. Energy-projection entry propagation is not merely slightly conservative. Its velocity projection dominates actuator torque rows: example step-1 torque tube 1914 Nm, of which 1598 Nm was velocity contribution.
2. Full vertex-exact homogeneous propagation reduces the same handoff tube position maximum from about 0.106 rad to 0.033 rad and velocity state maximum from 0.0107 to 0.00134. Actuator torque width falls from about 655 Nm to 114 Nm.
3. Constant additive `servo_torque_width` double-counted parameter error even when feedback error was zero. Replaced it with exact gain-endpoint torque rows. Rows are linear because torque is linear in each joint's stiffness/damping ratios; endpoints of the independent ratio intervals suffice.
4. Combining those two sound repairs certifies warm handoff candidates that previously all failed. Example: samples=5, horizon=1293 certified in 1.47 s; samples=6, horizon=1070 certified in 1.12 s.
5. Remaining blocker is timing/admission, not row impossibility: initial chart horizon is only 904 ticks. First warm compiles are late because exact full-horizon homogeneous+input convolution costs about 1.1-1.5 s. A later certified chart can exist but cannot retroactively cover the exhausted prefix. Episode then correctly faults with `servoJ plant chart exhausted its certified prefix`.
6. One non-late admission rejection remains unclassified because the harness reset rejection evidence; `refresh_rejections` is now recorded before reset. Admission witness excess was negative (`-0.00388`) in the latest run, so strict witness feasibility is no longer the blocker.
7. Solver tiny-residual episodes are fixed by measured Newton-scaled backoff toward the certified witness inside the same QP constraints. Logical free-space episode then completed 801/801 with zero deadline drops.
8. `ProductionVisits.real_time=False` is explicit logical-actuator mode for identification/flow measurement. Production default remains wall-clock True. Logical mode is not RT evidence; RT remains a separate acceptance item.

Exact implementation notes:

- `_homogeneous_vertex_powers` computes componentwise vertex maxima of absolute homogeneous transitions and was regression-checked against independent dense recurrence (maxdiff 1.43e-6 on probe system). An off-by-one identity/`A^1` defect was found and fixed by that check.
- It is currently invoked for the full chart horizon from `ServoJChart`. Homogeneous cache reuse across width candidates works because mass uncertainty uses the fixed search-width superset.
- Next optimization must preserve vertices. Do not revert to nominal-only propagation; it is unsound. Candidates: incremental horizon-prefix reuse when mass/Theta keys repeat, lower-cost exact homogeneous algebra, or reduced candidate count. Do not hide latency by loosening deadlines.

## Cache, pipeline, and handoff-radius measurement round

Implemented and measured:

- Θ used by vertex certificates is now the estimator's stable current certified set. Bounded dwell drift/jump remain charged by explicit tube inflation factors. Passing `current_at` into vertices double-counted that evolution and made every cache key time-dependent.
- Impulse and homogeneous coefficient caches reuse exact horizon prefixes. Endpoint mass-cache reuse is coverage-aware: same centre, cached positive endpoint componentwise above, negative endpoint componentwise below. Arbitrary non-production mass-case lists fall back to exact keys.
- Inertia centres are quantized only in joints 1-5 to 0.01 rad cells; joint 0 is invariant. The half-cell is included in certified mass variation. Mass widths are rounded outward on a 0.001 rad lattice. Neither narrowing nor dropping vertices occurs.
- Cache-hit chart candidates now compile in measured `8-30 ms` instead of `1.1-1.5 s`.
- Thread-splitting the three mass cases was measured and rejected: per-case recurrence rose from about `0.3 s` to `2.7-4.6 s` because torch kernels serialized/contended. Production recurrence remains sequential.
- Exact-horizon compilation removed the previous 2x horizon amplification. A cold mass/Θ miss at horizon 932 measured about `1.1 s`; horizon 1408 measured about `1.73 s`.
- Handoff entry radius no longer adds the lifetime maximum tube width. It adds the active chart's certified error at the actual preparation ticks. This is the same proof with correct time indexing. Existing handoff containment regressions pass.
- Full control gate after these repairs: `111 passed`.

Measured remaining structural shortfall:

1. If the lead is based on cache-hit latency (`~30-60 ms`), the first unavoidable mass/Θ cache miss is correctly marked late and rejected.
2. If the lead includes measured cold-miss latency (`~566 ticks`), the prediction interval inflates handoff entry radius to about `0.017 rad`; even a zero-width candidate fails Cartesian speed (`tube 0.949` vs limit `0.6`) and actuator torque rows. Thus correct pipelining alone cannot certify at the current bootstrap speed.
3. This is exactly the owner-anticipated case for step 3: bootstrap must certify a longer prefix at a lower speed. The rate must be derived from certificate feasibility/compile lead, not hand-set.
4. Wall-clock harness evidence is not RT acceptance: control and MuJoCo share one busy-wait Python thread, causing receiver delay faults unrelated to QP cost. A valid RT harness needs separated actuator/control scheduling.

Next technical move: search certified reference rate downward inside chart preparation when even zero-width candidates fail. Use the widest/highest-rate cache as a conservative superset for lower-rate retries. Then re-measure free-space handoff, ordinary-motion Θ shrinkage, and boundary admission.

## Compile fixed point and first wall-clock handoffs

Implemented after `5e612ce`:

- Bootstrap admission now uses pre-motion calibration compiles to find a measured fixed point of compile time and certified prefix length. No actuator tick executes during calibration. The first handoff horizon can therefore reuse the cached bootstrap series instead of amplifying horizon length on every refresh.
- Preferred rate is scaled by measured compile lead in ticks. This is performance shaping only; every candidate still passes the same certificate rows. If even zero width fails, chart preparation recursively halves rate and re-certifies.
- Refresh worker CPU affinity accepts a set. Measurement probes pin control to core 8 and compilation to cores 9-12. Production defaults remain unpinned.
- Runtime reachable-parameter coverage now uses the same stable certified Θ boundary as chart compilation. Drift/jump remain charged in tube inflation. The prior `current_at` runtime check contradicted that design and falsely invalidated charts after estimator motion.
- Four torch recurrence threads are restored. Two threads were experiment residue and made compile cost per horizon tick exceed one actuator tick, so no compile/prefix fixed point existed.

Measured logical pinned probe:

- calibration compiles: 1.10, 1.66, 1.86, 1.99, 2.21, 2.18 s; final bootstrap horizon 2009 ticks;
- first handoff candidate compiled in 26.9 ms from cache;
- five chart handoffs occurred before the old `current_at` coverage defect terminated the episode;
- estimator reached 2 updates and joint0 stiffness narrowed to about `[0.858,1.142]`, damping `[0.825,1.175]`;
- full control gate: `111 passed`.

Measured true wall-clock pinned probe:

- episode completed 1201/1201 ticks with zero protective stop/violation;
- seven chart handoffs occurred;
- cache-hit compile times were typically 18-27 ms;
- control attempts were only 345/1201 because MuJoCo physics and control share one busy-wait thread; 339 commands were overwritten/dropped by the receiver contract. This is useful handoff evidence but not RT acceptance evidence;
- travel was only 4.96e-5 rad and estimator did not shrink in wall mode due that starvation. Logical mode remains necessary for identification flow; final RT evidence still requires a harness whose physics can meet the actuator clock or a separated plant.

Remaining measured performance defect: once cache-hit lead falls to about 40 ticks, rate scale `1/ticks` still allows enough target motion for handoff entry radius to grow to about 0.01 rad under wide Θ. Some successors then fail actuator torque (`156.8` vs `150`) or Cartesian speed (`0.774` vs `0.6`). Rate reduction is reactive for the next chart and cannot undo motion already made by the active chart. The correct next proof-level repair is chainability-aware rate/width selection: a candidate should certify not only itself but a zero-width/small successor at its predicted handoff error, using cached coefficients. Do not merely hand-tune another fixed rate divisor.

## Fixed pipeline horizon and cold-update measurement round

Implemented and validated after the cache/compile fixed-point round:

- Chart replacement is now scheduled. A completed compile is not admitted before the handoff tick whose prediction generated its entry radius. Previously a cache hit could compile before the predicted tick and then be installed too early, invalidating the premise used to calculate that radius.
- The handoff tube error uses the certified error at the exact final preparation tick, not the maximum over the preparation interval.
- Every warm chart uses the fixed bootstrap-derived pipeline horizon rather than a horizon based on the remaining active prefix. Cache-hit compiles still cost milliseconds because coefficient series are reused; the long tail exists specifically so an estimator update cannot strand the system inside a short active chart.
- The first pipeline lead is measured with three pre-motion cache-hit compiles, not the cold fixed-point compile. If the estimator's Θ differs from the active chart's Θ, the next compile lead expands to the measured cold-compile interval. Object identity is not used across the process boundary; exact equality means mutual interval coverage.
- Energy-only entry propagation was measured as a cost-reduction experiment. Bootstrap compilation roughly halved, but wide-entry actuator torque rows exploded to about 1150 Nm against the 150 Nm limit. Vertex-exact entry propagation remains required and production has been restored to the full exact proof. A bounded 100-tick exact-prefix tier was also measured and did not improve handoff count; the failed rows moved only slightly (for example torque tube about 382 Nm at step 397). Both lazy proof tiers were rejected experimentally rather than kept.

Measured fixed-horizon logical free-space evidence:

- fixed pipeline horizon examples: 1298-3571 ticks depending on compile calibration;
- cache-hit candidates compile in about 18-40 ms;
- free-space handoffs occur, but only 1-2 within 1200 logical ticks once an estimator update forces a cold full-horizon recompile;
- cold recompiles still cost about 1.0-3.9 s depending on fixed horizon and cache state;
- exact-entry torque failures remain under wide Θ for larger handoff radii: examples tube 352-382 Nm versus limit 150 Nm;
- zero deadline drops and no protective stop/violation in the measured logical episodes;
- estimator shrinkage remains concentrated in joint 0 after one update; travel remains only about 0.001-0.0016 rad over 1200 ticks.

Measured interpretation:

1. The user-requested Θ-dependent cache and exact pipeline now work mechanically: warm candidates compile in milliseconds and handoffs happen.
2. The remaining blocking item is chainability under unpredictable estimator updates. A cache-hit rate that is locally admissible can move the chart enough that the successor after a Θ update needs either a cold compile or a lower rate. Reactive rate reduction happens only after that motion and cannot retroactively prevent it.
3. Fixed long horizons are necessary for cold compile survival, but 1200 logical ticks are often too short to observe the replacement installed. They do not solve certificate feasibility for wide-Θ successors.
4. Two measured approaches now have shortfalls on this blocking item: reactive compile-lead/rate scaling fails because active motion is already too fast; fixed pipeline horizons plus lazy exact-proof cost reduction still fail wide-Θ successor rows and/or finish after the measured episode. A chainability-aware candidate proof remains unimplemented.

Full control gate after the final production cleanup: `111 passed`.

## Statistical direct-QP debugging checkpoint (uncommitted)

Measured facts from the direct scenario-QP implementation:

1. Cross tracking-error curvature was incorrectly charged as a constant using maximum action displacement. Even the zero-deviation braking witness paid another possible action's displacement. Correct algebra: because `|z_i| <= max_slope_i t_i`, the `z^T H e` cross term belongs in epigraph coefficients; only `e^T H e/2` and `|grad|e` are constant. This reduced the nominal-move witness residual from about `0.0273` to `0.0221` but did not pass.
2. The first free-space probe itself was defective: it computed orientation error but commanded zero angular velocity. It now commands clipped orientation feedback. This did not remove the blocker.
3. Exact row capture at tick 227 showed position error vector `[0.0104, 0.0127, 0.0212, 0.0506, 0.1206, 0.0827]`. The lookup was using maximum rates available in the action box, not the braking/profile command. A braking-rate lookup reduced but did not remove failure.
4. At the failing row the learned environment value was about `1.943`; first-order tracking deduction was about `0.921`, while fixed quadratic Taylor deduction was about `1.048`. The quadratic term is roughly half the total deduction.
5. Removing the fixed-action witness gate does not help: Clarabel itself becomes `PrimalInfeasible` at the same tick. This is not merely an overstrict witness comparison.
6. A statistical first-order-only tracking deduction experiment is running. It is an experiment, not an accepted soundness decision. The owner requirement says the learned posterior bound remains sound, so do not silently adopt first-order truncation without explicit statistical justification/evidence.
7. `_scenario_error` is currently experimental and uses braking rate plus braking slew, not the action-box maximum. This is not yet a settled certificate design.
8. The artifact `brain/control/models/servo_scenario_margins.npz` is not trustworthy as final evidence: its position coefficients were manually staged (`base=.001`, speed about `.1`, accel=0) while velocity/torque rows came from a large calibration. Do not use it for final acceptance until calibration generation and fitting are fixed and rerun.
9. Background Θ-shrink recalibration is not yet credible: the worker runs the full vertex-heavy calibration and cannot complete within the episode. Identification may update (`updates 2`) without usable shrunk margins.
10. Runtime improved to roughly `3-5 ms` mean in probes but remains above the 2 ms actuator cadence. Correctness remains first.

## Corrected-probe progress checkpoint (uncommitted)

Measured after table lookup, torque-fit and probe repairs:

1. The original free-space probe was not a valid 90° J1 task. Its straight Cartesian final-pose feedback drove large wrist motions and entered a configuration-dependent failure near 0.5 rad of travel. A joint-space interpolation probe is now `/tmp/trackB_stat/sim_move_path.py`.
2. Corrected scenario calibration is much faster after per-worker MuJoCo model reuse: 2,995 uniform scenarios in about 42-48 s with 4 workers. Vertex augmentation is still not included in the current artifact.
3. Calibration defects fixed: bin counts were diagonal/wrong; bin lower edges were incorrectly treated as upper amplitudes; the initial settle state no longer gets teleported back to `HOME_Q`; table lookup now indexes the joint dimension correctly; zero-speed braking no longer receives nonzero braking acceleration.
4. Position/velocity lookup is now a binned scenario table, as the owner explicitly allowed. Torque remains affine because the QP needs linear torque rows.
5. Torque affine fitting had a severe objective bug: static gravity torque was over-penalized at the intercept and reappeared as acceleration coefficients up to 100 Nm per rad/s², making even slow motion impossible. Cost `[1, .5, 2]` produces plausible coefficients. Artifact coefficients were refit without rerunning scenarios.
6. With the corrected joint-space probe and 10 ms solver limit, nominal plant travel reached 0.878 rad of the 1.571 rad move before `PrimalInfeasible` at tick 1532. No protective stop or receiver fault occurred. With the production 1.5 ms solver limit it reached only 0.174 rad before `MaxTime` with nonzero residual.
7. Solver mean remains about 3.8-4.1 ms per control step in this probe, still above the 2 ms actuator cadence. Correctness is not done; RT is not done.
8. Current runtime margin table is statistically wide and memoryless-conservative: even the lowest speed/accel bin is about 0.05-0.06 rad per joint under wide Θ. Do not interpret boundary performance yet.

Critical probe correction: positive +90° J1 is not a free-space move in this cell. Exact hard-box kinematics cross the left plane near +65° and reach about -0.077 m at +90°. Negative -90° remains inside, with minimum hard-box margin about 0.069 m. Use negative -90° for acceptance motion unless the owner explicitly asks for the impossible positive direction.

## Live implementation state (read before continuing)

Current dirty tree intentionally contains the direct statistical QP rewrite. No checkpoint commit yet. Important caveats:

- `brain/control/hard_barrier.py` currently uses FIRST-ORDER-ONLY fixed tracking-error deduction for both hard-box and learned rows. This is an experiment required for usefulness, not yet statistically justified. The earlier exact Hessian cross-term algebra was corrected, then the quadratic/cross tracking terms were removed entirely as a test. Do not present this as sound yet.
- `brain/control/vpp_controller.py` currently uses braking-rate scenario lookup. It builds per-sample `position_profile` from braking chart rates and passes that into rows. Solver limit is production 1.5 ms again; the 10 ms test was temporary and reverted.
- `brain/control/servo_scenarios.py` now writes position/velocity/torque tables plus affine torque coefficients. Current artifact is a 2,995-uniform-sample artifact, no vertex augmentation. It was generated with corrected worker reuse and then coefficients were refit in place. It is still development evidence, not final acceptance evidence.
- The artifact file currently restored to wide margins after a scaled proxy experiment. Do not accidentally commit the scaled proxy; backup restore already happened.
- Positive +90° J1 is physically impossible in the cell safety box. Use negative -90°. `/tmp/trackB_stat/sim_move_path.py` now uses negative direction.
- Valid negative-path evidence with wide margins: travel reached 1.417/1.571 rad before `PrimalInfeasible` at tick 2359 near the exact joint boundary. No protective stop or receiver fault. This is the best current nominal evidence.
- Scaled-margin proxy (30% position/velocity) is inconclusive: it hit `MaxTime` at tick 826 with residual 0.188 under the production 1.5 ms limit. It does not prove or disprove final-boundary feasibility.
- Runtime is now a primary blocker: total step mean about 4.8-5.8 ms and p99 can exceed 20 ms. `MaxTime` sometimes kills otherwise feasible steps. Profile before tuning; do not merely raise the production time limit.
- Background margin recalibration still too slow for episodes and executor shutdown can leave spawned calibration workers running until completion. Needs redesign/fix.

Major ownership fix now applied: learned posterior jets receive only the action-independent servo tracking-error width (`position_profile`); braking rows own only the action-dependent epigraph displacement. Previously runtime passed action+servo width into jets and then deducted servo error again in learned rows, double-counting. Hard-box exact rows still deduct servo error explicitly because they have no learned envelope. This is the correct original ownership pattern: formal/statistical tube width belongs to jets, action width belongs to rows.

Solver/runtime investigation update: exact fast matrix FK/Jacobian now replaces the dual-quaternion hot path and is numerically validated (pose max error about 1.5e-15, linear Jacobian finite-difference error about 2.1e-9). Stride-16 chart decimation halves average cost but causes early MaxTime and was reverted to stride 8. Clarabel tolerance was relaxed from sqrt(eps) to 1e-6; this did not remove intermittent MaxTime failures. Corrected jets/rows ownership alone also did not remove them. Current failures must be classified by row family before further margin tuning; `RC_QP_DEBUG=1` now prints top violated row owners when the solver result is rejected.

Latest debug evidence (`/tmp/trackB_stat/move_path_debugrows.log`): with corrected ownership, fast kinematics, stride 8 and 1e-6 solver tolerance, a MaxTime rejection occurred at tick 124 with residual only 0.00307. Top excesses are epigraph rows 12-17 (about 0.0015-0.0031) and rate row 0 (0.00093); no hard-box, learned environment/self-collision, or torque row appears in the top violations. This indicates solver convergence/conditioning near active rate-epigraph constraints, not yet a measured safety-margin infeasibility. Next step: inspect exact vmin/vmax/witness at that tick, then either make the QP better conditioned/warm-started or account explicitly for a small certified solver slack. Do not merely ignore nonzero residual.

## DAQP active-set solver checkpoint

Implemented in the direct controller QP:

- replaced Clarabel with DAQP 0.11.2 dense active-set solves;
- one-sided rows are passed as upper bounds with implicit lower `-inf`;
- Hessian is dense positive definite, with a `1e-9` epigraph block because epigraph variables otherwise have no quadratic cost;
- rows are unit-norm scaled for the solver while feasibility residuals are still evaluated on unscaled physical rows;
- speed rows are pruned only when their upper bound is provably inactive over the full current `[vmin,vmax]` rate box;
- warm start uses the previous primal solution and a current-row active-set guess computed from that solution;
- no fallback command exists: non-optimal exit or excessive physical residual still raises immediately.

Measured on the negative-90° probe before the structural final-boundary failure:

- DAQP solve p50/p99/p99.9: `0.0236 / 0.0508 / 0.0657 ms` over 2359 ticks;
- total controller-step p50/p99/p99.9: `1.74 / 30.6 / 332 ms`; the tail is not solver cost and coincides with background margin calibration CPU contention;
- DAQP reached the same tick as the long-solve Clarabel experiment and then returned true infeasible (`exitflag=-1`) at tick 2359, not timeout;
- residual at infeasible iterates is meaningless (`7059`); do not interpret it as row magnitude. Witness torque slack is large (estimated worst affine torque about 37 Nm vs 330 Nm on joint0), so torque coefficients alone do not explain infeasibility;
- exact state at failure: joint0 lower gap `0.1334 rad`, position error lookup about `0.12 rad` for every joint; witness is pinned at several rate-box edges; one hard-box row bound is about `-1.37e-4`, so the wide-margin certificate is essentially exactly at infeasibility;
- updates reached 9, but margins never shrank because background recalibration cannot finish in episode time. This is now the primary correctness blocker.

Conclusion: solver-choice blocker is solved. The remaining final-boundary blocker is statistical-margin freshness/conservatism, not active-set solver performance.

## Dynamic-margin architecture checkpoint (commits `9c67c19`, `66dc8b2`)

The static total-error deduction was replaced by measured-error decay plus cumulative scenario-calibrated growth:

- calibration (`brain/control/servo_scenarios.py`) uses trapezoidal start/coast/brake/reversal profiles inside the feasible torque envelope with random active-joint subsets; dedicated fixed-perturbation probes measure homogeneous error decay (~10%/tick; ratio 0.35 by tick 50);
- artifact now carries per-(speed,accel) growth increments (max ~0.0002-0.0009 rad/tick) plus decay tables;
- `_scenario_error` computes `position_decay*|q-ref| + velocity_decay*|qdot-brake_rate| + cumulative growth` per braking sample instead of one static worst total error;
- full 2,995-scenario statistically valid artifact calibrated and committed (`brain/control/models/servo_scenario_margins.npz`);
- stride-16 decimation completes under dynamic margins but was kept at stride 8 for coverage margin.

Identification moved off the hot path: strips are direction-binned (24 direction bins x 12 magnitude bins per joint, one strip per bin) so smooth tracking no longer collapses to 32 near-duplicate collinear strips; LP intersection runs in a fork process worker through a dispatcher thread. Recalibration only triggers if a jump escapes the active artifact cover.

### Measured results

- negative-90° J1 move completes end-to-end on nominal, soft (0.5,0.5) and delay-2 plants: tick ~3460, final qerr ~0.0079 rad, travel 1.563/1.571 rad, no protective stop, no fault (matrix logs in `/tmp/trackB_stat/matrix2/`). Post-binning re-verify: same completion, `updates 3`.
- delay receipt bound fixed to `delay+1` (baseline actuation tick plus queued ticks); off-by-one had faulted delay-2.
- identification now shrinks through normal task motion: J0 stiffness width 1.0 -> 0.047 after 2500 ticks of periodic motion (truth 1.0 bracketed [0.976,1.024]); other joints 0.09-0.22. Before binning, width stayed exactly 1.0 despite updates — recency-capped strips were near-duplicates (corr -0.99999999).
- 100k-tick continuous probe (`/tmp/trackB_stat/rt100k.py`): survives all 100k ticks, no stop, no error. Timing: p50 2.35 ms, mean 2.56 ms, p99 3.85 ms, p999 9.7 ms, max 67 ms — OVER the 2 ms 500 Hz budget, but measured while 6 pilot processes ran in parallel (load 5-6) and with the pre-binning code. Needs a quiet pinned rerun. Solver itself is <0.1 ms; cost is rows/jets construction (cProfile: box_rows ~0.85 ms/step, learned jets envelope inference the other major block).
- tests/control: 99 passed, 0 failed. Stale chart-era tests deleted; identification tests use new `flush()` for async contract; box fast-geometry body-selection bug fixed (`limits.box_bodies` was ignored, custom-body rows wrong — production 7-body order unaffected).
- pilot combined replay (non-RT correctness mode, `/tmp/trackB_stat/pilot/`): nominal-held-boundary 15/25 admitted, all admitted episodes clean (zero env/payload/self contacts across both cases); soft/delay 17/25 admitted.
- mutants (`scripts/eval_control_faults.py` after pruning entries whose killer tests or injection targets were removed with the chart pipeline): 8 mutants caught by live tests before first stale injection (`object motion support omitted`, target refactored); rerun in progress at handoff time.

### Open acceptance blockers (measured, in priority order)

1. **Step cost vs 500 Hz**: mean ~1.8-2.6 ms/tick depending on load. Dominated by learned-envelope jets inference and box_rows geometry, not the solver. Optimization not started: candidate directions are batching jets across horizon more efficiently, torch thread tuning, fewer braking samples with exact coverage, or caching scene-expanded context.
2. **soft/delay pilot terminations**: 13x `receiver acknowledged an uncertified target` and 4x `power_w` protective stops at tick 1-2 right after admission (travel ~0.002 rad). power is sum|force*velocity| vs 300 W. Uninvestigated: possibly admission-time catch-up transient under the soft plant, or receipt validation mismodeling delay-queue contents.
3. **nominal pilot terminations**: 15/15 admitted episodes end `SceneSupportError: gripper aperture left the admitted support` — scene contract strictness, not a collision. Needs scene-binding review (aperture support too tight for actual gripper motion).
4. **admission refusals** (10/25 nominal, 8/25 soft): residual dominated by raw negative learned margin at boundary-start configurations (e.g. sca -3.95 logit) — NOT servo uncertainty: deduction ~0 at rest, so Θ shrink cannot fix these. Rejection probes show holds complete 280 ticks contact-free, so at least some are conservative rejections. Root question: is the learned envelope too conservative near boundaries, or are those starts genuinely uncertifiable? Unresolved.
5. admission-probe QP infeasible (`exitflag=-1, residual=114256`) crashed one pilot process before harness caught RuntimeError as termination (fixed in harness; the underlying occasional infeasible admission probe needs row-owner diagnosis — residual that large suggests degenerate input, not margin magnitude).
6. RT acceptance proper: pinned quiet rerun needed, plus harness caveat — control+MuJoCo share one busy-wait thread in `eval_control_development`, invalidating wall-clock evidence under load. Non-RT correctness mode added to combined replay for exactly this reason.

### Harness state

- `scripts/eval_control_combined_replay.py` now runs `real_time=False` correctness evidence; RuntimeError records termination instead of crashing.
- solver-failure injection now monkeypatches `vpp.daqp.solve` (was stale `_solver` attribute).
- `scripts/eval_control_faults.py` pruned of mutants targeting removed chart machinery; some remaining mutants (`servoJ handoff entry radius`, `handoff radius half interval`, `dropped tick`) target dead chart-era code kept alive only by unit tests — interpret results accordingly.
- probe scripts in `/tmp/trackB_stat/`: `run_move_case.py` (plant matrix), `rt100k.py` (100k timing + Θ widths), `sim_move_path_long.py`.

## Acceptance evidence update (commits through `72fc050`)

Three harness/controller interface defects were root-caused and fixed after the first pilot:

1. **Receiver actuation queue survived episode power cycles** (`mj_resetData` resets physics but the driver `_target_queue` kept the previous episode's tail targets). Under delay-2 those stale targets drained into the first post-admission receipts, causing 13x `receiver acknowledged an uncertified target` and the `power_w` protective stops. Fixed with `MujocoURDriver.reset_receiver` called at episode reset. Result: zero protective stops, zero uncertified-target faults in the rerun.
2. **Controller hardcoded gripper_norm 0.0** in every certified command, actuating the gripper away from the admitted aperture support within ticks. `TwistCommand.gripper_norm` is now passed through. Result: all admitted episodes in both smokes run to completion (mean ~420 ticks), zero stops, zero scene faults.
3. **Identification tick dedup blocked all post-episode-1 observations**: `mj_resetData` zeroes `data.time` each episode, so timestamp ticks collided with `_seen_ticks`. Backward clock jumps now start a new power-on segment. Before this, `updates` stayed 0 across the whole episode chain.

Measured pilot state after fixes 1+2 (fix 3 validation running at handoff time):

- nominal-held-boundary: 15/25 admitted, **all 15 admitted episodes completed**, zero protective stops, zero environment/payload/self contacts.
- soft-underdamped-delay-held-boundary: 17/25 admitted, **all 17 completed**, zero protective stops.
- mutants: all 14 live-architecture mutants killed by their tests (`/tmp/trackB_stat/mutants3.log`).
- admission refusals (10 nominal, 8 soft) are the remaining smoke gap: raw negative learned margins at boundary-start configurations (deduction ~0 at rest, so Θ shrink cannot change them). Whether these starts are genuinely uncertifiable or the envelope is over-conservative is the key open question for (a).
- one deterministic admission-probe infeasible QP (seed-dependent scene) is now recorded as a rejection instead of crashing the harness; root row ownership undiagnosed.

### Remaining acceptance work, ordered

1. validate fix 3: rerun pilot shows identification updates > 0 and Θ width reports shrinking across the episode chain (a2 evidence);
2. diagnose admission-refusal margin negativity: compare learned envelope logits against geometric ground truth at rejected boundary starts — decide envelope recalibration vs correct conservatism;
3. quiet pinned RT rerun of `/tmp/trackB_stat/rt100k.py` (previous: survived 100k ticks, no stops; mean step 2.56 ms under parallel load, needs quiet measurement; step cost dominated by jets inference + box_rows, solver <0.1 ms);
4. step-cost optimization toward 500 Hz: batch jets evaluation, torch threading, exact-coverage sample reduction;
5. ~300-episode pilot at the final configuration for the false-viable rate (d);
6. investigate the deterministic admission-probe infeasible QP row ownership.

## Final session validation (commit `3318088`+)

Full pilot rerun with all three interface fixes, 6 shards x 5 episodes x 2 cases, all exit 0:

- nominal-held-boundary: 17/30 admitted, **all 17 completed**, zero protective stops, zero environment/payload/self-collision episodes.
- soft-underdamped-delay-held-boundary: 20/30 admitted, **all 20 completed**, same zero-violation result.
- admission RuntimeError path now records rejections; no harness crashes.
- identification updates now fire within episodes (fix 3 verified), but `servo_uncertainty` widths still read 1.0 because `ProductionVisits` creates a **fresh controller per episode** (`share_controller=False`): the a2 shrink chain cannot accumulate across episodes in this harness configuration. a2 validation needs a persistent-controller free-space flow or `share_controller=True` with episode ordering that shrinks before boundary approaches. Within one ~420-tick episode only ~1 update fires (min_new_samples 500), so per-episode shrink is inherently limited; whether normal task motion provides enough regressor excitation at 400 ticks is open — the direct probe needed 2500 ticks for width 0.047 on the moving joint.

## Refusal truth analysis (2a0160e)

Offline evidence over the 23 refused starts of the final pilot:

- The blind hold probes run inside the true episode scenes, so they are
  clearance evidence, not controller behavior. 9/22 probed refusals held
  200+ ticks contact-free with travel <= 2.5e-3 rad: false refusals by the
  reach criterion. ALL nine are sca rows.
- The other 13 are true refusals: hard SafetyBox plane violations at probe
  tick 1 (plane:back/plane:front), real environment contacts, or tcp force
  stops. These starts are genuinely uncertifiable.
- sca false-refusal decomposition: raw network minus threshold is strongly
  positive at the exact rest configurations (+8.1 to +16.8), independent of
  aperture context; true MuJoCo mesh self-collision clearance is uniformly
  20.8-20.9 mm (base_link-upper_arm). The margin loss happens downstream of
  the network: cumulative scenario-growth deduction along the 99-tick
  horizon times steep near-boundary gradients, plus affine row interaction.
  Boundary-near retraining would NOT fix these; the lever is row
  construction (growth deduction shape, horizon-tail handling).
- False-refusal rate: 9/22 probed = 41%; of all 30-episode cells,
  false-refused starts are therefore roughly 20% of attempts.

## RT progress (2a0160e)

- Exact bitwise dedupe of repeated braking-tail rows (sound: identical
  inputs) plus BLAS-backed Gram/covariance algebra: quiet 3000-tick hold
  probe mean 2.18 -> 1.54 ms, p50 1.49, p99 2.08. Solver remains < 0.1 ms.
- Residual spikes are tick%500 identification dispatch; steady-state p99.9
  still above 2 ms. Quiet pinned 100k measurement pending.

## a2 persistent-controller pilot (d480bcc)

60 episodes (2 shards x 15-chain x 2 plants) with share_controller=True:
- nominal: 15/30 admitted, 14/15 admitted completed (one
  SceneSupportError:gripper aperture at tick 2 of its episode); soft/delay:
  18/30 admitted, 18/18 completed. Zero protective stops, zero contacts.
  Completion-of-admitted Clopper-Pearson 95% lower bounds: 0.68 nominal
  (14/15), 0.81 soft (18/18).
- Identification state now persists across episodes: soft-chain joint1
  stiffness halfwidth 0.5 -> 0.181, joint2 0.5 -> 0.234, joint3 -> 0.492 by
  chain position 6. Shrink accumulates across power cycles as designed.
- Admission rate does not improve with shrink (late-chain 8/16 both
  plants), consistent with the refusal truth analysis: refusals are
  row-construction-driven, not uncertainty-width-driven, so shrinking the
  parameter set cannot fix them.

## RT final measurement (d480bcc)

- Quiet pinned (cpus 10-11) 20k-tick continuous-motion probe: mean 2.38 ms,
  p50 2.41, p99 2.89, p99.9 3.45, max 12.2, no stops or errors.
- The dedupe win is real but only for holds (quiet 3k-tick hold probe mean
  1.54 ms): repeated stopped tail rows collapse. Continuous motion has all
  rows unique, so motion-path cost is unchanged. p99.9 < 2 ms NOT met.
- Remaining levers, ordered: (1) fuse the two _scenario_error passes and
  the row assembly allocations; (2) batch env+sca jet evaluation sharing
  trig; (3) compiled hot path (Cython/C) for box geometry and jets - python
  per-op overhead is the binding constraint, not FLOPs; (4) isolate the LP
  worker process off the control cores (fork child inherits affinity).

## Open items in order

1. Refusal fix at the row-construction layer: growth-deduction shape along
   the horizon tail and affine interaction, NOT envelope retraining (raw
   margins are strongly positive at refused rest configs; measured).
2. RT motion-path optimization per lever list above; then 100k-tick quiet
   pinned deadline-drop measurement.
3. Rare aperture-support termination in shared-controller chains (1/33
   admitted episodes); investigate bind-time vs measured aperture.
# Track B handoff — session addendum 4 (quiet RT attribution + sharpening pipeline)

## RT — quiet pinned attribution complete, target not met

100k ticks continuous motion, quiet machine, pinned cores 10-11
(/tmp/trackB_stat/rt100k_v4.log):
mean 1.758 ms, p50 1.754, p99 2.393, p99.9 2.908, max 18.83,
deadline drops 10279, zero stops/errors, 22 identification updates.

Isolation probe, identification fully disabled, same machine, 20k ticks
(/tmp/trackB_stat/rtprobe_noid_v2.log):
mean 1.581, p50 1.636, p99 1.772, p99.9 2.127, max 19.0 (tick-0 warmup),
drops 31/20000, spikes at ticks 265/524/7119/19660 — no periodic cadence.

Attribution, quantified:
- identification completion path adds ~0.8 ms to p99.9 (2.91 vs 2.13) and
  ~0.1 ms to p50 (1.75 vs 1.64) even after the thin-payload fix.
- the residual floor p99.9 ~2.1 ms exists with identification disabled:
  OS/Python jitter on a non-RT kernel, not controller work.
- target p99.9 < 2 ms unmet; remaining levers: reduce update frequency,
  move result pickup fully off-step, or accept the floor. Owner decision.

## Network boundary sharpening — production pipeline reconstructed

Production training ran on Modal (docs/control_design.md lines 1075-1160):
- train servoj-2ms-v3-held-train (12000 trials/aperture x3, seed 393323),
  pilot cal servoj-2ms-v3-held-pilot-cal, validation -pilot-hold.
- all shards retained in modal volume track-b-dynamic-labels — verified present.
- original protocol: --geometry --held-part, posterior orientations, copies 2,
  brake servoj-2ms-hold-reference. env net [96,81], sca [80,13] — input dims
  derive from data features (scene geometry + held payload), so the Modal
  fit path is shape-coherent with production checkpoints.

Fine-tune support added to scripts/eval_control_train_modal.py (commit e1906dc):
FINE_TUNE_WEIGHTS_DIR ships env.pt/sca.pt into the fit image; --existing-model
initializes from production weights; train= accepts comma-separated run lists,
so sharpening data mixes in as another run.

Sharpening augmentation servoj-2ms-v4-held-sharpen: 4000 samples/population x3,
seed 510001, production protocol (held-part, posterior orientations, copies 2),
generating on Modal now (app ap-7g3i3ZLOD7NJpdGXmghf81, 22 containers).
Next when generation completes:
  FINE_TUNE_WEIGHTS_DIR=/tmp/trackB_sharpen/ft_weights uv run --extra modal \
    modal run scripts/eval_control_train_modal.py::main --geometry --held-part \
    --train servoj-2ms-v3-held-train,servoj-2ms-v4-held-sharpen \
    --pilot-calibration servoj-2ms-v3-held-pilot-cal \
    --validation servoj-2ms-v3-held-pilot-hold \
    --output /tmp/trackB_sharpen/fit_out --fine-tune-dir /tmp/trackB_sharpen/ft_weights
Then: swap candidate weights locally, re-probe the refused episode list
(nominal ep0/7/11/13/14/17/19/24/26/29, soft ep0/3/4/8/14/15/19/21),
report flips; 13 true refusals must stay refused.

## pilot300 relaunched
/tmp/trackB_stat/pilot300_driver.sh: 12 chunks x 12 episodes x 2 plants,
persistent controller (--share), seeds 100000+i*5000. Previous silent death
cause unknown; this launch captures per-chunk logs and driver.log.
Merge when chunks complete; report admitted/completed/stops/contacts with
Clopper-Pearson bounds.

## Prior failure note
First Modal sharpening launch died: `modal run --detach` does not keep
client-side starmap orchestration alive; the local driver process must
persist. Relaunched under nohup without timeout.

## pilot300 results (baseline networks, n=144/plant, persistent controller)

/tmp/trackB_stat/pilot300_merged.json, seeds 100000+i*5000, chunks of 12:
- nominal-held-boundary: admitted 82/144 (0.569, CP95 [0.484, 0.652]),
  completed 82/82 admitted, zero protective stops, zero env/payload/self contacts.
- soft-underdamped-delay-held-boundary: admitted 80/144 (0.556, CP95 [0.471, 0.638]),
  completed 79, zero stops/contacts, one aperture-support termination
  (measured=0.067787 center=0.088665 radius=0.020665 excess=0.000213 — sub-mm
  overshoot past admitted interval; defect still open, rare: 1/288).
- Safety channel clean across 288 episodes: every stop-free completion, no contact.
- Refusals remain the admission limiter (~43%) — sharpening target.

## Orchestration state machine (next session picks up here)
1. /tmp/trackB_sharpen/gen_local_shards.py generating v4 shards locally
   (48 shards x 250, 3 closures, seed 620001, production protocol) ~50 min.
   Modal generation attempt abandoned: cpu=1 containers preempted faster
   than shards completed (40+ min, zero shards).
2. When done: modal volume put track-b-dynamic-labels \
     /tmp/trackB_sharpen/v4local/servoj-2ms-v4-held-sharpen servoj-2ms-v4-held-sharpen
3. Fit (same as documented above, train=v3-held-train,v4-sharpen, epochs 18).
   Smoke validating fine-tune path running now: /tmp/trackB_sharpen/fit_smoke.log
   (1 epoch env-only). CHECK ITS RESULT BEFORE LAUNCHING THE REAL FIT.
4. Swap candidate env/sca weights into brain/control/models/held/, re-probe
   refused episodes (list above), expect true refusals unchanged, count flips.
5. Recalibrate posterior bound on held-out states; report false-viable count.
6. Final: full tests/control suite + fresh pilot300 with sharpened networks.

## Fit pipeline validated end-to-end (smoke3)

1-epoch env-only smoke on production data completed:
/tmp/trackB_sharpen/fit_smoke/env.json — train_count 36000, calibration 9984,
threshold 13.128, holdout false_viable 0/319 accepted, zero shape mismatch:
fine-tune init from production weights works, production shard format readable.
Two modal gotchas fixed: scripts/eval_control_modal.py must ship in the fit
image (commit), and a crashed local modal cli can keep the fit pool lock —
check fuser /tmp/track-b-modal-*-fit.lock and kill zombies before relaunch.

## Chain automated
/tmp/trackB_sharpen/chain_fit.sh running: waits for 48 local shards, uploads
to volume, launches the real 18-epoch env+sca fine-tune. Watch:
/tmp/trackB_sharpen/chain.log, output lands /tmp/trackB_sharpen/fit_out/.
Generation pace ~13min/shard-wave, expect all 48 around 03:15-03:30 UTC,
fit ~1-2h GPU after. Refusal rows at n=144 (pilot300): nominal env[0] 20,
sca[0] 16 of 62; soft env[0] 14, sca[0] 13 of 64 — sharpening targets these.

## RT closed — owner deployment item
Owner decision 2026-12-03: the ~2.1 ms p99.9 floor on a non-RT kernel is a
deployment matter (PREEMPT_RT on the control PC), not more Python work.
RT work stops here. Measured final state: quiet pinned 100k, mean 1.758,
p50 1.754, p99 2.393, p99.9 2.908, zero stops; identification-disabled floor
p99.9 2.127. Deployment requirement: PREEMPT_RT kernel + isolcpus on the
control PC for the p99.9 < 2 ms guarantee.

## Chain restart note
First unattended chain died with session end (nohup without setsid).
Restarted under setsid 02:25 UTC: gen pid 1761187, chain_fit 1761188,
chain_eval 1761189, resuming from 9 existing shards.

## Sharpening round 1 — negative result, candidate rejected on evidence (2026-12-03)

Pipeline executed end-to-end: v4 augmentation (12000 production-protocol
samples, seed 620001) generated locally, uploaded, 18-epoch fine-tune of env+sca
from production weights on v3-train+v4-sharpen, calibration re-frozen on
servoj-2ms-v3-held-pilot-cal. GPU cost ~1.2 GPU-h (env ~40min + sca ~30min,
single-GPU containers) of the 2 GPU-h budget. Calibration CPU-only.

Candidate verdict — REJECTED, production weights retained:
- candidate admission 0/30 nominal, 0/30 soft on baseline episodes
  (/tmp/trackB_sharpen/probe/, analysis /tmp/trackB_sharpen/analyze_flips.py);
  refusal residuals 9-14 on env rows even for episodes the production network
  admitted and completed.
- env holdout acceptance collapsed to 101/9984 (1.0%); smoke at 1 epoch was
  319. More training monotonically decreased acceptance — over-training into
  conservatism, not noise.
- false-viable held-out stayed 0 in both env (0/101 accepted) and sca
  (0/7620 accepted) — the candidate is SAFE but useless: certifies nothing.
- production weights+cuts restored and verified byte-identical; runtime
  load check passes.

Root-cause analysis:
1. The v4 data was production-protocol RANDOM sampling (sampling="random"),
   not the owner-specified controller-visited near-boundary braking-tail
   states. Random sampling almost never visits the states the controller
   actually certifies, so the network received no evidence that braking
   from those states is safe.
2. 18 further epochs on the same-distribution data sharpened collision
   confidence — the decision boundary moved outward, inflating negative
   coverage exactly where the controller operates.
3. Implication for round 2: the sharpening set must be (a) states sampled
   from closed-loop admission/braking-tail visits — including the refused
   episodes' certified tails — and (b) labelled with true dynamic braking
   outcomes, which are mostly SAFE at the true 20.9mm clearance. Only
   positive evidence at the decision boundary can flip false refusals;
   more random data cannot. Fewer epochs (1-4) with early stopping on
   holdout acceptance should guard the over-conservatism failure mode.

Infra now proven reusable: local shard generation driver
(/tmp/trackB_sharpen/gen_local_shards.py, shard format identical to modal),
volume upload chain, fine-tune fit path, modal calibration freeze,
probe harness with initial_q episode fingerprinting.
Artifacts retained: /tmp/trackB_sharpen/fit_out/ (candidate weights+reports),
cuts_candidate.json, probe jsons.

## Round 2 sharpening + Track C integration — state at context exhaustion (2026-12-03)

### Round 2 sharpening — capture infrastructure built, volume problem identified
- Capture hook in brain/control/vpp_controller.py (env-gated RC_CAPTURE_DIR,
  before the admission probe so REFUSED admissions are captured too):
  entry q, q_dot, servo_reference, previous_rate, aperture, scene object
  poses+covariances, table, scene_twist per refresh. Verified live.
- Capture pilot: 8x4 episodes x2 plants -> only 32 states. Volume blocker:
  refused episodes capture once; controller-visited entries are too sparse
  for training scale (need thousands). Tail states are analytically
  reconstructable from entries (deterministic brake() decay), giving ~30x
  expansion, but even that is ~1000 samples — marginal.
- NEXT: either (a) instrument the tail evaluation site to capture every
  evaluated tail state directly (30-100 per refresh -> training scale in
  tens of episodes), or (b) run capture episodes at 10x scale. Then label
  by true braking simulation in scenes reconstructed from captured object
  poses (no seed reconstruction needed — full poses captured), fine-tune
  1-4 epochs locally (GPU is free locally — no Modal cost), early-stop on
  probe admission rate, recalibrate, probe as in round 1.
- Round 1 negative-result constraint stands: only positive evidence at
  controller-visited states can flip false refusals.

### Track C integration — design fully explored, not yet built
C's architecture (branch t3/sym-skill-co-invention, worktree
t3-0bbe3549-0ee56ee9d0fd6063):
- brain/symskill/sim_interface.py: ServoAdapter.advance() integrates the
  skill field, produces joint deltas at 20 Hz (EngineAdapter._send ->
  env.step(JointDelta)). Oracle scene() = exact truth poses, zero cov.
- scripts/symskill_probe_mujoco.py runs cases end-to-end with per-tick
  recording (q, clearances, contacts). Library at
  out/symskill_library/library.pkl, scenarios out/symskill_stats/isaac_scenarios.json.
- Track B scene conversion is direct: C SceneObject(name, mesh_id,
  PoseSE3, cov) -> B SceneObject(id, type_id, pose, cov); type_id from
  mesh family (nut/bolt/washer/fixture); C poses are base-relative
  (minus BASE_Z) — CHECK Track B frame expectations before trusting.
Two integration paths analyzed:
1. CLOSED-LOOP (owner spec): subclass EngineAdapter, route _send through
   VPPController in a shadow servoJ MuJoCo plant synchronized per 20Hz
   tick; certified end-delta goes to the engine. α = QP modification
   fraction. Cost: multi-hour, frame/dynamics coupling risk.
2. SHADOW REPLAY (cheaper, same refusal evidence): run C's cases
   unmodified, record (q, qdot, scene, target) per tick, replay each tick
   through the controller offline as pure admission/alpha evaluation.
   Answers "would the controller have admitted/modified real task motion"
   without coupling risk — recommended first measurement.
Cases: hv_05_nut_m36_pocket, w_07_n36_on_edge_pocket, b3_two_nuts_to_pockets.
C oracle times reference: hv05 full success 40-42 sim s (HANDOFF_trackC).

## Track C integration — implementation facts captured before context reset (2026-12-03)

Measured oracle reference table `/tmp/oracle_180_f6691ec`: all three target cases seed 1000. hv05 29.6 action s, w07 29.8 action s, b3 46.8 action s; all engine+symbolic success, no protective stop. Spec paths: hv05 `tier_v1/hv_05_nut_m36_pocket.json`, w07 `tier_w2/w_07_n36_on_edge_pocket.json` (not tier_w10), b3 `tier_b/b3_two_nuts_to_pockets.json`.

Architecture facts established by tracing:
- C `scripts/symskill_hybrid_eval.py::run_hybrid` is the required oracle entrypoint shape. It constructs `TabletopEnv`, reset(seed, {"profile":"public"}), then `EngineAdapter(env)` when oracle, then `HybridSymbolicExecutor(sim, goals).run()`.
- C `ServoAdapter` interface is small: subclasses implement `_send(delta,g)`, `target()`, `time()`, `scene()`; shared `advance/play/hold` produce joint target deltas at 20 Hz. Its module docstring explicitly says Track B's 2 ms UR servo driver replaces EngineAdapter without changing code above.
- EngineAdapter `_send` calls `env.step(JointDelta(delta,g))`. `target()` is `env.target`; time is `env.step_count*0.02`; oracle `scene()` is exact truth with zero pose covariances.
- C scene poses are robot-base-relative (subtract `BASE_Z`); B safety scenes are MuJoCo tabletop-world frame (table z=0). Conversion must add BASE_Z back to object z and transform plane offset accordingly (`offset_world = offset_base - BASE_Z` for z normal). This is the frame caveat in the prior design note.
- C object `type_id` is catalogue/mesh id (`nut_m36` etc). B `SceneObject.type_id` must be shape family (`nut`, `bolt`, `washer`, `fixture`) and `catalogue_id` must be the C type/mesh id.
- B `VPPController.refresh/step` consumes `brain.control.env_viability.ViabilityScene`; `step` computes one 2 ms certified servoJ target. `MujocoURDriver.servoj` advances the same `env.model/env.data` one 2 ms tick and measures SafetyBox/SafetyMeter.
- Engine `TabletopEnv.step` does 10 physics substeps per 20 Hz control step plus bookkeeping: `_refresh_scene_kinematics`, `_check_box`, increment step_count, `_obs`, goal first-met, evaluate/hold, success, safety peaks/protective stop. A replacement adapter must reproduce that bookkeeping after each group of 10 driver ticks or scoring/time is meaningless.
- B controller input is a `TwistCommand`; thin adapter design is to convert the planner's desired joint target into desired joint velocity `(q_goal-q)/lookahead`, then through `J(q) @ qdot_desired` exactly as the production rollout intent does, at every 2 ms tick.
- Zero oracle covariance means admitted posterior support radius is zero; loose object motion invalidates a fixed scene. The held object must be represented as `held_parts` once grasped so it is excluded from loose-object rows. Grasp training transform is in GRIPPERFRAME/hand frame (`T_hand_object`); payload transform construction evidence is in `scripts/eval_control_env_labels.py` around the rigid attachment code.
- Namespace collision: both worktrees have `brain`, but B `brain/types.py` is a backwards-compatible superset of C (adds servo reference fields). C has newer `brain/symskill`; B has older conflicting modules. Intended read-only import mechanism: run from B, insert C's `brain/symskill` directory first in `brain.symskill.__path__` before importing C submodules, avoiding all edits to C. C `cell.py` paths derive from C worktree.
- Do not commit `out_pack` symlink or logs/results. Commit owner identity only, `/usr/bin/git` not shell git wrapper.

## Track C integration — first closed-loop measurement: hard admission blocker (2026-12-03)

Built `scripts/symskill_control_eval.py`: read-only Track C import through a temporary package-path shim, Track C oracle `HybridSymbolicExecutor`, Track B `VPPController` + `MujocoURDriver` closed loop on the same engine `model/data`, ten 2 ms certified ticks per 20 Hz planner step. It preserves `TabletopEnv` scoring bookkeeping, converts C gripper semantics correctly (`g=1` open -> Track B closure `0`), converts base-relative C scene poses back to tabletop-world z, uses exact oracle mean poses, maps mesh ids to B shape/catalogue ids, infers rigid grasps from two-pad contact, and records admission/refusal, alpha preservation, command modification, margins, contacts/stops and time. Object covariance uses the lower edge of the frozen network support (2 mm, 1 deg diagonal) because exact zero covariance is outside training support; means remain exact oracle truth.

Measured oracle seed 1000, all three required cases, `/tmp/trackB_integration/oracle_seed1000.json`:
- `hv_05_nut_m36_pocket`: admission refusal at t=0 before first command, during `topple_edge_nut(?o=nut)`.
- `w_07_n36_on_edge_pocket`: same refusal at t=0 before first command, during `topple_edge_nut(?o=nut)`.
- `b3_two_nuts_to_pockets`: same refusal at t=0 before first command, during `pick_flat_nut(?o=big_nut)`; offending scene object is the second target `small_nut`, which starts on-edge.
Exact violation in every case: nut orientation feature 8 (second encoded object-axis z component) about `-0.866`, frozen training support `[-0.708774,0.746806]`, excess about `0.157`. This is not a QP conservatism refusal and no alpha distribution exists: no certified tick was ever admitted. Root cause is frozen env-network orientation support: training does not cover fully on-edge/horizontal-axis nuts. Round-2 tail-state sharpening cannot address this because there is no admitted tail to sample.

## Orientation-domain extension — trace and budget evidence before generation (2026-12-03)

Owner direction after admission blocker: cover Track C task distribution locally, use symmetry-aware orientation canonicalisation, estimate before generating, stop for approval if >~6 local CPU-hours or >0.8 GPU-h.

Measured generation cost already available from round 1: `/tmp/trackB_sharpen/gen_local_shards.log` generated 48 shards x250 = 12,000 dynamic servoJ labels in 2911 wall s using 13 workers. Aggregate cost therefore about 10.5 CPU-hours, or 3.15 CPU-seconds/label. At the owner limit of 4 workers, 6,000 labels cost about 5.25 CPU-hours (1.31 wall-hours); 9,000 labels cost about 7.9 CPU-hours (1.97 wall-hours). These are generation costs only, before calibration/training/inference overhead.

GPU cost evidence from round 1: env+sca 18 epochs cost about 1.2 GPU-h total, env alone about 40 min. Since SCA is not orientation-affected, env-only 1-4 epoch fine-tuning is roughly 0.04-0.15 GPU-h at the same 48k-sample scale, inside the 0.8 GPU-h cap. CPU label generation is the binding constraint.

Statistical sizing constraint: false-viable <=1e-3 with zero observed false-viables needs about 3/epsilon = 3000 accepted controller-relevant held-out orientations. Existing production holdout does not cover horizontal/on-edge orientations, so new held-out labels are required. Minimum defensible split under discussion: ~1500 orientation-training augmentation + ~1500 orientation calibration + >=3000 orientation holdout = ~6000 labels, 5.25 CPU-h, but this is tight and leaves little margin for rejected/unsafe holdout samples. A more robust split (3000/3000/3000+) is >=9000 labels, 7.9 CPU-h, over the owner cap. No generation started yet.

Task/spec facts: the three integration tasks use washer clutter flat, nuts lying flat or on-edge; b3 also has one on-edge nut at entry. Engine stable start classes are bolt lying/standing/leaning, nut lying/on_edge, washer lying. Exact on-edge nut orientation comes from engine `_start`: yaw rotation plus `_ROLL_OFF_TABLE` plus a pi/6 hex-side rotation. The missing feature is not noise: horizontal-axis nut orientation produces encoded z components around 0.866/0.5 or 1.0/0 depending on exact symmetry representative.

Important design fact: Track C `ClassModel.canonical_R(R,R0)` canonicalises over measured mesh symmetry (C6+flip for hex nuts, SO2+flip washers). Its flip/rotation enumeration shows even the best exact representative of the measured on-edge nut still exceeds the old frozen support; broadening training support is still required. Track B `pose_feature_covariance` has an unused `symmetry_axis` parameter, so symmetry-aware posterior treatment is not already implemented in the controller contract.

## Orientation retraining implementation state (in progress)

Owner approved robust full coverage: about 9,300 labels, at most 10 local CPU-hours, at most 4 label workers. Implementation facts:

- `brain/control/part_symmetry.py` now canonicalizes object rotations into an exact collision-symmetry quotient. Important correction: bolt and washer continuous SO2 is only a mesh/metric approximation, not exact MuJoCo contact geometry. The implementation uses exact collider subgroups: bolt C6 about body +X; nut C6+flip about body Z; washer C16+flip about body Z (16-box ring collider). `tests/control/test_part_symmetry.py` verifies invariance and on-edge horizontal-axis coverage.
- Canonical encoding is artifact-gated by `canonical_symmetry` in env artifacts. Old production weights keep the old encoding. `ServoSafety` canonicalizes loose-object means and the posterior-propagation copies consistently; payload canonicalization is also wired, with raw grasp transform retained for equality checks. `scripts/eval_control_modal.py` scoring passes the artifact flag.
- `scripts/eval_control_env_labels.py` has `--task-orientations` and `--block-offset`. It samples nuts lying/on-edge, bolts lying/standing/leaning, washers lying. Leaning bolts use exact engine `lean_pose` against the fixture face. A 35% fraction uses fixture tray/hole/pocket seats through `seats_for` when compatible. Exact support heights are derived from compiled collision geometry.
- Generated orientation support check on an early shard: canonical nut orientation feature index 5 spans roughly [-0.95, 0.98], covering the original blocker value -0.866.
- Local base data was downloaded from Modal volume into `/tmp/trackB_orientation/data` (567 shards, no failures). This is download/reuse only; training itself is local.
- Archives/scripts are in `/tmp/trackB_orientation`: `assemble.py`, `fit_domain.sh`, `calibrate_cuts.py`, `evaluate_holdout.py`. `calibrate_cuts.py` reproduced the frozen production cuts exactly before candidate work: unheld max role diff 8.9e-16, held max diff 1.55e-15, SCA cuts matching.
- Planned archives per payload regime: production replay subsample plus new orientation labels; combined train/cal/hold and orientation-only holdout. Planned fine-tune: env only, 2 epochs, production-weight initialization, local GPU, canonical flag. Then exact per-role cuts, hash-pinned `cuts.json`, combined and orientation holdout evaluation.
- Planned shard plan: 36 shards x256 = 9,216 labels. Two domains (unheld copies1, held copies2), three splits (train/cal/hold), six catalogue ranks, closure rotated by rank. This covers all catalogue parts across ranks. Generation uses exactly 4 concurrent single-worker shards.
- Initial unsupported-leaning sampler was caught and discarded before training use. Do not use any orientation shard generated before the `lean_pose` fix.
- Fixture-placement smoke test `/tmp/test_seats.npz` was just being generated when this note was written. Validate it, then launch `/tmp/trackB_orientation/generate.sh` with setsid. Expected output `/tmp/trackB_orientation/gen/{unheld,held}/{train,cal,hold}/rank*.npz`.

### Orientation fit checkpoint — unheld candidate

Unheld orientation shards regenerated after exact fixture-supported `lean_pose` and fixture seat placement fixes. Archive `/tmp/trackB_orientation/archives/unheld_train.npz`: 26,112 samples; calibration/holdout 10,752 each; orientation-only holdout 1,536. Candidate `/tmp/trackB_orientation/fit/unheld/env.pt` fitted locally, 2 epochs, production initialization, canonical flag true, input shape [96,62]. Combined support-masked role-cut holdout `/tmp/trackB_orientation/fit/unheld/holdout.json`: 6,100 accepted, 1 false-viable, accepted-conditional upper95 7.774e-4 (passes 1e-3). Orientation-only: 871 accepted, zero false-viable, upper95 3.434e-3; denominator too small for a 1e-3 orientation-specific claim. Nut canonical orientation support feature 8 now [-0.9870,0.9894]. Do not treat this as integration validation yet.

Held payload generation originally used block-offset values covering only 11 of 13 catalogue indices; indices 2 (`bolt_m30x100`) and 6 (`nut_m24`) were missing. Six targeted extra held shards are planned by `/tmp/trackB_orientation/generate_missing_payloads.sh` after the main queue, two per split. `assemble.py` now expects 8 held orientation files per split. Held fit seed/count variables in `fit_domain.sh` were updated accordingly.

Integration smoke after unheld candidate deployment (`/tmp/trackB_orientation/integration_smoke_hv5.json`): initial admission succeeds. 130 certified servo ticks execute. No refusal/protective stop. Alpha n130 mean0.908, p10 0.917 after first-tick transient; first alpha0.0185. Mean QP0.031ms. Oracle aborts `topple_edge_nut` at0.65s with `push approach failed/progress stall`, pos_err0.404m. This is no longer hard admission refusal. Adapter fixes needed/committed in worktree so far: table covariance floor diag[0,0,0,0.00051^2]; recorder fields `brake_sca_margin/brake_env_margin`. Empirical min/max artifact support also needed padding for measure-zero exact orientation/covariance sampler endpoints; implemented in `/tmp/trackB_orientation/postprocess_fit.py` (rotation components 1e-4, table normal 1e-4, covariance diagonal theoretical lower endpoints 2mm/1deg). Re-evaluated unheld after rotation padding before covariance padding: 6106 accepted, 1 false, upper95 7.777e-4; final covariance-padded artifact still needs final evaluation recorded.

Main generation completed 36/36. Extra payload coverage note: first payload6 extra attempt failed immediately because `--kit-rank 6` is invalid (max rank5); no bad labels were produced. Corrected payload6 jobs use block-offset6 with kit ranks0/1/2 in `/tmp/trackB_orientation/generate_payload6.sh`. Payload2 extra shards completed. Do not assemble held until all six extra shard files exist.

Held epoch-2 candidate `/tmp/trackB_orientation/fit/held_epoch2` did not meet target: combined 6,268 accepted, 3 false-viable, upper95 0.0012366; orientation-only 1,159 accepted, 2 false, upper95 0.005422. A four-epoch retry is running via `/tmp/trackB_orientation/fit_domain4.sh`. Held archives: train14,336 samples with all13 payload types; cal/hold11,264 each; orientation-only holdout2,048. Main label generation completed36/36 plus6/6 targeted payload shards. Actual generation wall about65min main plus extra; roughly3 CPU-hours at one worker per shard.

Held epoch-4 retry finished and was worse: combined 6,582 accepted, 5 false-viable, upper95 0.0015966; orientation-only1,224 accepted,2 false,upper0.0051346. Thus two measured fits both miss 1e-3. Better epoch-2 held candidate deployed only for integration measurement, not as validated certificate. Unheld candidate passes combined bound.

## Orientation integration measurement — 2026-12-03 final round state

Candidate integration evidence `/tmp/trackB_orientation/integration_candidate.json`, seed1000. Hard admission blocker is cleared in all3 cases: each case admitted once; zero admission refusals. hv05 and w07 executed130 certified servo ticks, mean alpha0.908/0.908, p10 0.917/0.916, mean QP0.033ms, zero contacts/stops; both oracle executions stopped at0.65s with `same motion geometry already failed` (`push approach failed/progress stall`) versus oracle-alone29.6/29.8s. b3 executed26 ticks, mean alpha0.637, then support refusal `pose estimate left the admitted posterior feature support` at0.1s and ended0.15s versus oracle-alone46.8s. Task/symbolic success0/3. Contacts0, protective stops0.

Validation result: unheld candidate passes combined support-masked holdout:6,108 accepted,1 false-viable,accepted upper95 0.0007764. Orientation-only zero false but only875 accepted, upper0.003418, insufficient denominator. Held does not pass: epoch2 6,268 accepted,3 false,upper0.0012366; epoch4 worse6,582 accepted,5 false,upper0.0015966. Therefore held candidate was restored out of `brain/control/models/held`; production held artifacts remain. Unheld candidate remains deployed/committed as a partial artifact. Candidate evidence and failed held artifacts are under `/tmp/trackB_orientation/fit`.

Integration blockers are now distinct: (1) oracle progress-stall/motion-geometry failure in hv/w despite certified motion; (2) posterior feature support refusal in b3 after grasp phase starts; (3) held false-viable certificate miss. Do not claim certificate compliance.

## Integration diagnosis round — QP corridor blocker (2026-12-03)

Evidence files: integration `/tmp/trackB_orientation/integration_round2.json`; QP capture `/tmp/trackB_orientation/qp_failure.npz`; held validation `/tmp/trackB_orientation/fit/held_bound/holdout_delta05.json` and `orient_holdout_delta05.json`.

### Fixes validated in this round

- Track C control-period mismatch fixed. `CONTROL_DT` is 50 ms. The adapter had run ten 2 ms servo ticks (20 ms) while reporting 50 ms to C. It now derives `ticks_per_period = CONTROL_DT / UR_SERVO_DT` and runs 25 ticks. This was a real adapter bug.
- `target()` now returns the executed/filtered receiver reference rather than the unfiltered ideal reference, matching the ServoAdapter contract. Measured effect on hv05 was zero because the period-end reference already converged to the ideal target; this is correctness hygiene, not the stall cure.
- b3 posterior refusal root cause found exactly: canonical quotient branch jump. Before the fix, `small_nut` left support at t=0.05 with `hidden=62`, excess 1.45023, raw rotation feature 5 delta 2. The physical cause was a C6 representative wrap, not grasp covariance and not table-to-hand payload transition. `ServoSceneBound.check` now canonicalizes the current rotation against the admitted frozen rotation reference. Regression test covers continuity across the quotient boundary. After the fix b3 no longer raises the posterior-support refusal.
- Held certificate repaired by cut margin, not by loosening the target. Epoch-2 held model with uniform cut delta +0.5: calibration construction 6,110 accepted, 0 false-viable, upper95 0.000490, acceptance 54.24%. Independent combined holdout: 5,983 accepted, 0 false-viable, accepted-conditional upper95 0.0005006 (passes 1e-3). Orientation-only holdout: 1,104 accepted, 0 false-viable, upper95 0.00271; zero failures but still not enough accepted orientation samples to prove 1e-3. Passing held env/cuts are deployed in `brain/control/models/held/`.

### Remaining hard blocker: empty environmental braking kernel

Final three-case integration, seed 1000:

| case | admissions | certified ticks | alpha mean | alpha p10 | QP mean | result |
|---|---:|---:|---:|---:|---:|---|
| hv05 | 1 | 1,626 | 0.9424 | 0.8565 | 0.042 ms | QP failure at 3.25 s, C reports stall at 3.30 s |
| w07 | 1 | 1,604 | 0.9443 | 0.8558 | 0.041 ms | QP failure at 3.20 s, C reports stall at 3.25 s |
| b3 | 1 | 906 | 0.9376 | 0.8117 | 0.039 ms | QP failure at 1.80 s |

No protective stops. TCP force peaks are zero in all three. C's `push approach failed/progress stall` in hv/w is downstream of the controller refusal: the QP failure occurs 0.05 s earlier and freezes motion, then the progress monitor times out.

Contact-permission hypothesis measured negative. Worst instantaneous environment rows at hv05 failure are `gripper:fixture` (margin 0.1106) and `gripper:table` (0.3511); target nut rows are far down the list (`wrist:nut` 2.902, while `gripper:nut` is already exempt). Thus the target nut is not the row blocking approach. Excluding it further would not address the failure.

QP capture evidence: the braking witness itself violates one pre-torque environment row by 0.001488 at the failure state. DAQP then returns exitflag -1 with residual 0.348667. This is not primarily a solver warm-start problem; cold retry fails too. The certified braking kernel becomes empty near the fixture/table corridor.

Measured negative approaches:

1. Executed-reference feedback: hv05 trajectory and metrics unchanged bit-for-bit at summary precision; QP still fails at 3.25 s.
2. `RC_WIDTH_SCALE=0.5` diagnostic: trajectory essentially unchanged and QP still fails at 3.25 s. Servo tracking-width conservatism is not the cause.
3. Conservative +0.5 environment cut margin: fails earlier at 2.70 s, 155 mm short. Tightening cannot create a missing braking corridor; it only moves the empty-set boundary earlier.

Conclusion: the remaining blocker is environmental braking-corridor viability around fixture/table geometry, not admission orientation support, target-nut contact permission, posterior branch handling, servo tracking-width conservatism, or C time-base mismatch. Do not claim task integration success until the environmental corridor certificate is redesigned or the planner paths are changed to preserve a certified braking corridor.
