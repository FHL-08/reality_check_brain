# Track C handoff

Branch `t3/sym-skill-co-invention`. HEAD `4c6039a Use observed continuous upright verification`.

Commits since exposure checkpoint:
- `2b7b886` exposure-synchronized grasp verification; 52-test baseline.
- `47b6bac` missing camera objects no longer KeyError; executor waits for observation.
- `ff3fea5` chance-constrained swept collision predicate, correlated covariance propagation, cross-covariance plumbing, Hermite-E quadrature fix, SAT multi-axis positive-clearance fix, vertical-then-horizontal nut transport.
- `4c6039a` observed continuous-upright bolt verification; no engine goal/success read in standing runtime; no fixed 3-iteration cap, 3.5 degree cutoff, or 2 mm release grid.

Tests now: `59 passed` in `tests/symskill/test_hybrid.py`; GT/leak guard plus evaluation tests passed (`3 passed` selected guard/evaluation tests). `inspect.getsource(hybrid)` still contains no `.truth(`.

## Important measured state

Oracle hv05 after chance constraint is currently a measured no-go, not success: topple/pick succeed, seat descent is rejected because first-order collision probability is about 0.426 at nominal clearance 0.669 mm. This follows the oracle stand-in covariance. It is evidence that the uncertainty model is too wide for ε=1e-3 insertion, not a license to loosen ε. Do not report it as a regression hidden behind the old deterministic check.

Old complete camera-fed table at commit `2b7b886`: 0/14 engine and symbolic success, oracle 14/14. Markdown `/tmp/camera_lean_table.md`; results `/tmp/camera_lean_results`. Leading causes: fixture pose bias seed-dependent, pick approach stalls, physical misses correctly rejected by co-motion, missing object detections, topple failures.

New camera-fed table at HEAD `4c6039a` is complete: still 0/14. Results `/tmp/camera_lean_results_ff3`, log `/tmp/camera_lean_runner_ff3.log`. Dominant new pattern: freshness waits consume the 60 s budget before the verification lift (sentinel lift error 1e9 means the move loop never ran), while several cases still fail approach/topple/chance. The table is honest but reflects the unoptimized 8-12 s perception latency.
When done, summarize with:
```bash
python3 - <<'PY'
import json,glob,os
for p in sorted(glob.glob('/tmp/camera_lean_results_ff3/*.json')):
 if os.path.getsize(p):
  d=json.load(open(p)); ev=d.get('events') or []
  print(os.path.basename(p)[:-5],d.get('success'),d.get('seconds'),d.get('failure'),[(a['action'].split('(')[0],a['result']) for a in d.get('actions',[])],(ev[-1] if ev else None))
PY
```

## Incomplete/known concerns

1. Chance implementation is first-order active-constraint Gaussian propagation, not exact nonlinear swept-volume integration. It preserves off-diagonal covariance and uses ε=1e-3, but nonlinear/nonconvex collision probability is approximate.
2. Runtime still uses deterministic per-joint swept CAD as a hard safety stop after the pre-motion chance gate. This is deliberate collision protection, but not yet a full chance re-evaluation at every joint increment.
3. Fresh observation is explicitly requested for contact-critical descent/push motions. Other free-space motions use the newest posterior.
4. Fixture camera bias remains unaddressed. Seed 1000 hv05 bias is roughly [-3.8,-9.9] mm at the seat while covariance sigma is only about 1.5 mm.
5. Continuous upright observation depends on posterior sample rate. If camera posteriors are many seconds apart, it cannot honestly certify continuous upright support.
6. `docs/HANDOFF_trackC.md` is intentionally untracked working state; decide whether owner wants it committed. Do not commit logs/results.


## Immediate investigation state after table

Next high-value fix is perception latency/class restriction, before rerunning the table. `raw_scene` takes about 10.8 s even once; publish is only 0.02 s. The provider estimates every fastener class even though the task manifest declares expected classes. Inspect `JointPose.estimate/associate` and add task-class restriction carefully: clutter classes must be included. Then rerun hv05 camera and measure `provider.last_update_wall_s`.

Fixture residual probe `/tmp/fixres_hv05_zfix.json` was just generated. Compare truth projections after z correction before changing fixture fitting.

## Compressed continuation note

HEAD still `4c6039a`; chance/standing commits are clean. Do not overwrite Track E commits. `/tmp/camera_lean_table_ff3.md` is the complete table at HEAD and is the baseline for the next improvement. It is 0/14. Important detail: lift `progress stall` with sentinel `1e9` in hv05/w07/w26/nc_f1 is usually budget exhaustion before the lift loop, because each forced fresh observation costs most of the 60 s budget. It is not yet evidence of a new physical lift regression.

Immediate approved direction: reduce camera posterior latency without reducing measurement honesty. First candidate: restrict expensive object fitting to task-declared part classes. `gp04/hv18` declare decoy nuts in `parts`; washers are clutter and not manipulated, but they may occupy seats, so decide whether clutter must remain observable before filtering. `ObservationSceneProvider` currently receives only `env.task.parts`, not `env.active_clutter`. Also diagnose w46 KeyError with a traceback; the missing-object fix did not prevent that crash in the table.

Fixture probe correction: `/tmp/fixres_hv05.json` compared projections in the wrong z frame. `/tmp/fixres_hv05_zfix.json` is the valid output. Read it before changing `track_fixture`.

## ec36b41 checkpoint

Committed `ec36b41 Calibrate camera extrinsics for observed manipulation` with owner identity. Changes:
- one-shot RGB/FK online calibration at reset, falling back to nominal only if arm weights/observations unavailable;
- local arm-surface weight fallback from `out/perception_models/arm_surface`;
- task/clutter class restriction in object fitting;
- skip held-object multi-mode fitting when normalized gripper opening > 0.8;
- missing camera objects no longer crash grasp tracking/verification;
- lift co-motion samples are no longer discarded by `after_time=lift_end`.

Measured validation:
- hybrid tests 60 passed.
- hv05 fixture seat error after calibration: `[0.145, 0.042] mm`; before nominal side cameras: about 10 mm lateral.
- hv05 camera run `/tmp/hv05_ec36.json`: topple done, pick descent error 1.95 mm, one fresh co-motion sample, but physical lift failed. z 15.5 mm -> 22.9 mm; support separation negative; translation co-motion 3.0 mm but rotation estimate 2.90 rad. Failure is now physical grasp/object perception, not budget exhaustion.
- diagnostic probe running: `/tmp/probe_hv05_grasp.json` (shell may be finished; read before next change). It records camera-vs-truth object error at the fresh pick descent.

w46 root cause: object disappeared between planning and `start_grasp_tracking`; fixed in ec36b41. nc_a2 root planner cause: full-plan planner saw small nut pose but z too high for `AtTable`; likely same camera calibration bias. Validate both after probe.

## Post-probe correction (uncommitted at time of writing)

`/tmp/probe_hv05_held.json` showed truth z 183.9 mm while camera z 22.8 mm. This was initially misread as held-pose publication failure. Correct interpretation: the accepted co-motion sample came from too early in the lift because ec36b41 removed the `after_time=lift_end` endpoint requirement. That change was wrong. Requirement is both:
- fuse valid post-motion-start samples, including during-lift samples;
- require at least one exposure after `lift_end`, so the part is verifiably lifted.

Code now restores `after_time=lift_end` in nut and bolt verification. `verify_grasp_co_motion` still fuses all post-motion-start samples. Also added uncommitted symmetry-correct `quotient_part_error` for grasp rotation evidence; raw rotation angle is wrong for C6/D6 nuts. Tests: 61 passed.

Next exact command:
```bash
MUJOCO_GL=egl PYTHONPATH=. uv run python scripts/symskill_hybrid_eval.py \
  --spec out/symskill_evals/evals/tasks/packs/tier_v1/hv_05_nut_m36_pocket.json \
  --seed 1000 --perception-fed > /tmp/hv05_endpoint.json 2>/tmp/hv05_endpoint.err
```
Then inspect whether camera z/support follows truth after lift. If yes but seat fails, inspect held world transform and seating covariance. If no fresh endpoint sample arrives, reduce 7 s measurement latency; do not weaken endpoint freshness.

## Endpoint validation state

Endpoint freshness restoration exposed real progress: hv05 now passes far enough to attempt `seat_nut_pocket`. First endpoint run `/tmp/hv05_endpoint.json` failed with crash:
`ValueError: carried-part sweep requires the measured part-in-tool transform`.

Root cause: `move_pinch_checked` reconstructed carriage from the camera object scene. Held object can disappear there. Fix now uses measured `grasp_tracking/grasp_evidence rel` transform first; scene pose is fallback. Missing transform returns MoveResult failure instead of raising. Hybrid tests 61 passed.

Additional latency change now uncommitted: keypoint CNN camera inputs are batched in `Keypoints.maps_batch`; batch output equals sequential within float noise (score max diff 6.1e-8, offset max diff 6.2e-6). Random-input benchmark: 3 frames sequential 2.338 s, batched 1.554 s, 1.50x speedup.

Current validation command:
```bash
MUJOCO_GL=egl PYTHONPATH=. uv run python scripts/symskill_hybrid_eval.py \
  --spec out/symskill_evals/evals/tasks/packs/tier_v1/hv_05_nut_m36_pocket.json \
  --seed 1000 --perception-fed > /tmp/hv05_seatfix.json 2>/tmp/hv05_seatfix.err
```
Read result before further edits. If seat transport starts, next likely blockers are held-object posterior world pose, chance sweep rejection, or release verification.

## a004ff2 checkpoint and post-checkpoint state

Commit `a004ff2 Verify lifted grasps from endpoint observations` includes endpoint freshness, symmetry-quotient grasp rotation error, measured carried-part transform in swept carriage, CNN batching, eval traceback, and seat diagnostics. Tests were 61 passed at commit; after nearest-hex pick-yaw regression test, 62 passed.

Measured after a004ff2:
- `/tmp/hv05_seatfix.json`: physical engine success true. Camera pipeline toppled, picked, verified lift (z 197 mm, 3 co-motion samples), descended to pocket. Symbolic controller false because post-release seat test false, then budget ended. This proves endpoint freshness fix works.
- `/tmp/hv05_seatdiag.json`: nondeterministic rerun failed earlier: co-motion rotation error 1.55 rad. Intermittent in-hand rotation/perception orientation instability remains.
- `/tmp/w46_focus.json`: large progress. Grasp verified with sub-mm translation and 0.005 rad rotation. Seat started only at 58.2/60 s, then transport could not finish. Primary blocker there is perception latency.
- `/tmp/nca2_focus.json`: large nut lift still failed physically/perceptually; z only 38.7 mm, support negative.
- `/tmp/hv18_focus.json`: topple still failed silently; atoms show on_edge. Need primitive failure events.

Uncommitted now:
1. `nearest_hex_yaw` uses measured nut yaw in pick alignment. Prior code aligned only to fixture sector, allowing up to 30° off-flat gripper contact. This is a substantive suspected cause of intermittent in-hand rotation.
2. Experimental parallel seed fitting did not improve raw latency (still about 5.9-6.2 s); likely revert unless further evidence appears.
3. Experimental fast Rodrigues/log map is numerically correct (max retract error 8e-16) but also did not materially reduce raw latency.
4. `/tmp/probe_fit_budget.py` is running to measure max_nfev 24/12/8/5 accuracy-speed tradeoff.

Next commands:
```bash
cat /tmp/fit_budget.json
PYTHONPATH=. uv run pytest tests/symskill/test_hybrid.py -q
```
Then choose principled latency reduction, validate hv05/w46, commit. Do not weaken endpoint freshness.

## Latency measurement and current validation

Controlled probe on hv05 initial bundle:
- all task+clutter classes, max_nfev24: raw_scene 5.54 s;
- target nut only, max_nfev24: 4.22 s;
- target nut only, max_nfev12: 2.77 s.
Cap 12 versus 24 changes initial orientation little (~2 deg relative); cap 8 is worse and cap 5 wrong. Therefore code now uses max_nfev12 and fits only env.task.parts, not active clutter exact poses. Clutter remains a competing keypoint class but is not control evidence. Tests 62 passed.

Also uncommitted: pick yaw now uses nearest measured hex-flat normal rather than only fixture sector. This should reduce intermittent in-hand nut rotation.

Current validation jobs:
```bash
# hv05 -> /tmp/hv05_fast.json
# w46  -> /tmp/w46_fast.json
```
Inspect actions/events. If w46 reaches seat with enough budget, commit latency+grasp alignment, then run full lean table using `/tmp/run_camera_lean.py` (max4 workers). If grasp rotation still fails intermittently, inspect held pose mode selection; do not loosen rotation check without evidence.

## Immediate state before possible context reset

Uncommitted changes beyond a004ff2:
- max_nfev 12;
- target-only perception fitting in `sim_interface.py`;
- nearest measured hex yaw in `pick_flat_nut`;
- topple movement failure events;
- this handoff.
Tests 62 passed after these changes.

Warning: `/tmp/w46_fast.json` regressed versus `/tmp/w46_focus.json`: topple failed silently at 13.05 s. Failure events were added afterward. `/tmp/w46_diag.json` is running with those events. `/tmp/hv05_fast.json` is running with pre-event code. `/tmp/w46_initial.json` probe rerunning to compare initial camera pose versus truth under max_nfev12.

Do not commit yet. First read those three files. If cap12 corrupts initial pose enough to explain topple failure, try max_nfev16 or revert to24 while keeping target-only fitting. Target-only fitting alone already saves 1.3 s (5.54 -> 4.22 in probe); cap12 saves another 1.45 s but may be too inaccurate.

## cap12 rejected

w46 initial calibrated camera probe with cap12: xy error only 1.2 mm but z error -187.6 mm and rotation badly wrong. Thus cap12 is rejected. Code reverted to max_nfev24. Target-only fitting remains (probe saving 5.54 -> 4.22 s without changing hv05 target fit). Post-release missing object now returns failure event instead of KeyError.

## 1ecdd79 validation in progress

Committed `1ecdd79 Align nut grasps with measured hex yaw`. Contains target-only fitting, max_nfev restored 24, nearest-hex grasp yaw, topple failure events, post-release missing-object clean failure. Tests 62 passed.

Now running:
- hv05 `/tmp/hv05_1ecdd.json`
- w46 `/tmp/w46_1ecdd.json`
Read both. If both reach seat or succeed, run `/tmp/run_camera_lean.py`. If w46 topple push stroke still stalls, compare initial camera orientation at max_nfev24 using `/tmp/probe_initial_cam.py`.

If context resets while jobs run: shell ids were eca599 hv05 and fd1fec w46, but output files are authoritative. Do not start duplicates until checking `/tmp/hv05_1ecdd.json` and `/tmp/w46_1ecdd.json` nonempty.

## 1ecdd79 validation result

Neither focused case succeeded:
- hv05 `/tmp/hv05_1ecdd.json`: physical/camera lift reached z194mm and separation63mm, but co-motion rotation fused .672 rad > .5. Translation 6mm. 3 samples.
- w46 `/tmp/w46_1ecdd.json`: topple fixed again; lift z191mm, separation65mm, but only 1 endpoint sample and its translation error176mm. `grasp_rel_translation` was [-37,-172,-7]mm, clearly inconsistent with a correct small-nut grasp. Suspect initial closure-time held/object association or wrong duplicate object hypothesis, not motor lift.

Next highest-value diagnosis: inspect raw ViabilityScene at closure and endpoint for w46/hv05. Determine whether network held candidate exists but `_convert` chooses table/static or wrong duplicate. Capture `objects`, `pose_modes`, `held_parts`, exposure times. Do not loosen thresholds yet. Also consider requiring minimum 2 endpoint samples or rejecting implausibly large closure rel before lift; user requires uncertainty reflect sample count.

## Held-object integration fix validation

Root cause confirmed by `/tmp/probe_w46_transform.json`: tool FK was correct at closure (about 1 mm xy from truth), while the camera posterior's closure-time small-nut position was 166 mm away. The bad closure hypothesis, not hand/flange/TCP math, produced the impossible 176 mm part-in-tool transform.

Runtime-vs-Track-E diff:
- wrist crop: held network itself crops `CROP_XYWH`; runtime class selection previously used global wrist heat, so clutter outside the network crop could choose the wrong class/CAD geometry;
- opening: engine `obs.gripper` is measured normalized opening, same units as acceptance;
- occlusion depth: runtime captured depth is robot FK depth, equivalent to acceptance's rendered reference depth for wrist;
- closure gate: both use normalized opening <= 0.8;
- hand frame: MuJoCo `gripperframe` and `ur_ik.fk_tcp` rotations match; positions match after BASE_Z/pinch offset;
- rotation comparison already uses the stricter nut D6 quotient, so C6/flip aliases are not the failure.

Current code changes:
1. held class selection uses only keypoint heat inside the network crop;
2. initial part-in-tool transform is measured before jaw closure, while the table-supported part is still visible. Closure-time occlusion hypotheses no longer define that transform;
3. post-release seat checking now requires an exposure after retreat, not merely after release.

Regression proof: `tests/symskill/test_camera_association.py`; hybrid focused tests 63 passed.

Focused validation:
- hv05 `/tmp/hv05_preclose.json`: grasp verified. rel [-2.1,1.9,4.5] mm, fused translation 6.86 mm, rotation 0.426 rad (<0.5 but marginal), 4 samples. Engine success true after physical seating, but post-release object unobserved in the pre-post-retreat-fix run.
- w46 `/tmp/w46_preclose.json`: grasp verified. rel [0.9,3.3,-0.4] mm, fused translation 1.16 mm, rotation 0.185 rad, 3 samples. Seat starts at 43.25/60 s and exhausts budget mid-approach (`approach_err` 67.9 mm because motion did not finish).

Next blocker is latency, not grasp association. Validate hv05 with post-retreat freshness, then reduce measurement latency without weakening endpoint freshness or fit accuracy.

## Current uncommitted validation checkpoint (after 958152c)

Implemented and unit-tested:
- CUDA keypoint inference: 3-camera CNN batch 2.06 s CPU -> 0.052 s GPU, output score maxdiff about 7e-5.
- faint single-view duplicate pruning when same class already has multiview evidence: hv05 raw fit about 2.5-3.9 s -> 1.63 s with main object evidence unchanged.
- horizontal bore-yaw seed sweep for lying nuts. w46 previously had no correct orientation mode (best 52.85 deg because camera-ray seed was 52 deg off). With 45 deg yaw seeds, top mode is correct: rotation 2.71 deg, bore axis 2.54 deg, position 1.31 mm, weight 0.689.
- w46 full camera-fed run with yaw sweep physically succeeded. Grasp verification: 7 samples, translation 1.55 mm, rotation 0.0024 rad. It reached seating. Post-release object was invisible.
- exact seated-pose probe shows the static table-object CNN does not detect a nut inside the cyan pocket. Forcing task-class relabeling was tested and rejected: it locked onto clutter 355 mm away with unconverged fits. That change was reverted.
- occlusion-aware release inference implemented: direct post-release vision remains preferred; if the part is unobserved, accept only when measured encoder-propagated release pose is inside pocket capture geometry and measured gripper opening is >=0.8 after retreat.
- tests: 63 passed.

Validation currently running: hv05 `/tmp/hv05_releaseinf.json`, w46 `/tmp/w46_releaseinf.json`.
Do not commit until those two are read. Then commit CUDA/prune/yaw/release inference with owner identity and update this handoff.

## w46 camera-fed success checkpoint

`/tmp/w46_symbolic.json`: w46 seed1001 camera-fed is engine success true and symbolic success true in 48.1 s. Primitive sequence: topple done, pick done, seat done. Grasp evidence in the prior release-inference run was strong; seat completion uses occluded release capture. Final successful run release diagnostics: centre error 1.43 mm vs 3.5 mm limit, tilt 0.019 rad vs 0.175 limit, yaw error 0.156 rad vs 0.375 limit. Symbolic inferred-seat belief is now retained even when pocket occlusion hides the part; inferred occupants also count against SeatEmpty.

hv05 remains under validation. Before median part-in-tool translation fusion it was chance-blocked at descent: nominal clearance about 0.08-0.10 mm and collision probability 0.169-0.441. Grasp translation error was 3-6 mm against 2.5 mm radial pocket clearance, so xy centering is the suspected mean error. Median co-motion transform fusion is now implemented and `/tmp/hv05_fuserel.json` is running.

## fd71960 post-table findings

Focused hv05 `/tmp/hv05_fuserel.json` is full success: engine true, symbolic true, 54.65 s. Median co-motion part-in-tool translation fusion fixed the prior chance-blocked centering error. w46 `/tmp/w46_symbolic.json` is also full success: engine true, symbolic true, 48.1 s.

Baseline 14-case table `/tmp/camera_lean_fd71960` is running at fd71960 plus diagnostics. Partial pattern: single-part cases often physically succeed, but several symbolic failures ended at `no fresh post-retreat observation` because the occlusion release inference was incorrectly placed after a fresh-camera wait. That ordering has been fixed: high-confidence measured release capture plus measured jaw opening now accepts immediately; camera wait remains fallback when capture geometry is not valid. Tests 63 passed. `jac="3-point"` was tested and rejected: same 5700 residual evaluations and no latency reduction.

## c0b923e active continuation state

HEAD `c0b923e Use release capture before camera occlusion fallback`. Worktree has unrelated pre-existing user changes in README/scripts/uv.lock; do not touch. `brain/perception/joint_pose.py` adaptive-seed experiment was rejected and fully reverted. `jac="3-point"` also rejected: profile still 5700 residual evaluations, no latency win.

Validated before c0b923e: hv05 `/tmp/hv05_fuserel.json` engine+symbolic true in 54.65 s; w46 `/tmp/w46_symbolic.json` engine+symbolic true in 48.1 s. c0b923e itself has 63 focused tests green but still needs clean episode validation.

Baseline table `/tmp/camera_lean_fd71960` uses fd71960 plus diagnostics, not c0b923e release-order fix. Near-complete result: 5 full engine+symbolic successes among first 12 completed: w07, gp04, nc_f1, hv05, nc_f2. Several engine-true symbolic-false cases failed only at `no fresh post-retreat observation`; c0b923e specifically fixes that ordering. Other measured blockers: b3 budget after first nut seated; nc_a2/w26 seat approach/retreat physical stalls; w50 retry geometry; nc_f3 no hybrid plan. Read `/tmp/camera_lean_fd71960/*.json` exact events.

Do not run more than 3 camera episodes concurrently. GPU is 7.53 GiB and each episode uses about 1.65 GiB. `/tmp/w46_releasefix_clean.json` crashed at model initialization with CUDA OOM only because it was a fifth concurrent camera process; this is not a code regression. Rerun after table slots free:
```bash
cd /home/j30695fl/.t3/worktrees/reality_check_brain/t3-0bbe3549-0ee56ee9d0fd6063
MUJOCO_GL=egl PYTHONPATH=. uv run python scripts/symskill_hybrid_eval.py \
 --spec out/symskill_evals/evals/tasks/packs/tier_w10/w_46_near_tray_nut_pocket.json \
 --seed 1001 --perception-fed > /tmp/w46_c0.json 2>/tmp/w46_c0.err
```
Then run final c0 table in a new `/tmp/camera_lean_c0` directory. Chance constraint and standing dwell remain acceptance verification items after table. Chance implementation is ff3fea5; standing implementation is 4c6039a. Do not loosen CHANCE_COLLISION_EPS.

## c0 live acceptance state

w46 clean c0 validation `/tmp/w46_diag.json`: engine true, symbolic true, 44.05 simulated seconds. One initial topple freshness wait timed out, planner retried and recovered. This confirms c0 can succeed, but freshness remains nondeterministic.

Final c0 oracle table `/tmp/oracle_lean_c0/summary.json`: 14/14 engine and symbolic success. Individual wall times 16.2-40.4 s in the one-worker runner; action seconds are in each JSON.

Final c0 camera table `/tmp/camera_lean_c0` is still running with exactly 3 camera workers. Partial after 9/14: full successes w07, gp04, nc_f1, hv05. Failures: b3/nc_a2 budget after first nut; w26 wrong held co-motion hypothesis after stale topple observation; on02 co-motion translation 13.7 mm versus 10 mm tolerance; w46 no fresh observation before closure in this table instance. Treat these as measured c0 failures, not code crashes.

Standing oracle probe at c0: `stand_bolt_in_tray` physically picks and reorients, then descent is rejected as `swept collision chance violation`. Continuous upright observation is not reached. Instrumented probe `/tmp/probe_standing_chance.py` is running to capture exact witness geometry. Do not loosen collision or upright thresholds.

Latency root evidence: numerical Jacobians dominate CAD fitting. Current profile: 800 Jacobian updates, about 5159/5700 residual evaluations from numerical differentiation. `jac="3-point"` did not reduce evaluations. An analytic Gauss-Newton Jacobian prototype is `/tmp/joint_pose_fast.py`; helper rotation/projection derivatives validate numerically, but end-to-end fit validation is still required before any source edit.

## c0 final table result

Camera c0 complete: 6/14 engine+symbolic successes: w07, gp04, nc_f1, hv05, nc_f2, w50. Oracle c0: 14/14. Camera failures: b3/nc_a2 budget after first nut; w26 wrong held hypothesis after stale topple; on02 grasp translation 13.7 mm; w46/nc_f3/hv17/hv18 no hybrid plan, commonly freshness/association. Detailed JSON `/tmp/camera_lean_c0`, oracle `/tmp/oracle_lean_c0`.

Standing chance probe: release-height bracket 0-18 mm has clearance about -30 mm everywhere, while high corridor +51 mm. Gradient zero because collision is not fixture xy/yaw-sensitive. Likely gripper/camera envelope cannot enter tray in current vertical-release strategy; bracket cap is geometrically unjustified. Next approach must use collision-aware release/reorientation geometry, not loosen epsilon or dwell requirements.

## Posterior/grasp recovery checkpoint in progress

Uncommitted working tree after `27a9106` contains posterior-preserving grasp tracking:
- `SceneObject.pose_modes` now carries table and hand alternatives through the Symskill conversion.
- pre-grasp means remain table-dominated; after lift motion starts, grasp tracking temporally associates hand-supported modes with the rigid part-in-tool prediction.
- co-motion verification uses the selected measurement covariance rather than stale table-ghost covariance.
- rotation fusion uses a symmetry-aware medoid, but pass/fail still compares against the pre-closure attachment. This strict check is deliberate: hv17 truth probing showed an empty-hand false positive can be self-consistent while the real object remains on the table.
- aperture evidence is recorded and checked, but it is weak in this gripper because compliant-pad closure can reach the same position target whether empty or blocked. Do not treat aperture alone as decisive.
- failed pick verification now opens until measured opening exceeds the wrist-held tracker gate and waits for a fresh exposure. This fixes the previous immediate `no hybrid plan` state.

Validation so far:
- 69 focused tests pass.
- w46 `/tmp/w46_post_aperture.json`: engine+symbolic success, 41.7 s.
- on02 `/tmp/on02_held_truth.json`: engine+symbolic success, 43.55 s. Truth probe shows the selected hand mode is accurate after the real lift: median error about 6.0 mm total, 3.9 mm xy, +4.8 mm z bias, 0.056 rad rotation. Before closure it is a false positive and must not be trusted.
- hv17 `/tmp/hv17_regrasp.json`: recovery now replans and retries, but all grasp attempts fail verification and the episode consumes the full budget. Final posture becomes on_edge. This is no longer a planner deadlock; it is a physical grasp/perception verification failure.
- hv17 truth probe `/tmp/hv17_held_truth.json`: in that run the real small nut never left the table (z stayed 12.7 mm) while the wrist network hallucinated lifted poses. Strict pre-closure co-motion comparison correctly rejected it. Static pregrasp position was accurate to about 1-2 mm; best orientation error was about 0.05-0.18 rad depending exposure.

Monte-Carlo yaw note: `/tmp/mc_yaw_chance.out` shows the nominal successful on02 descent has +4.38 mm swept clearance and zero yaw sensitivity because the active constraint is not a pocket wall. A deeper scan `/tmp/scan_yaw_depth.out` is being used to find a yaw-sensitive swept-CAD regime before judging the linearized chance model.

Next: verification failure now earns exactly one recovery retry per part, even if perception jitter changes the quantized retry geometry. Run the same 14-case camera table with exactly 3 workers. Do not edit source while that table is starting processes.

## Pre-occlusion reference and holding-belief checkpoint

Frozen `9f124f4` camera table finished before this fix: 5/14 full success. Oracle same commit: 14/14.
- Camera successes: gp04, nc_f1, w07, w46, hv17.
- hv17 improved and succeeded after posterior-mode recovery.
- hv05, on02, w50 and hv18 still ended in `no hybrid plan` even when `pick_flat_nut` returned done. Root measured: `_holding_state` compared the part centre directly with the pinch point and rejected the intentional millimetre-scale part-in-tool offset.
- nc_a2, nc_f2 and w26 still showed large first-attempt co-motion errors. Root measured in `/tmp/hv17_held_truth.json`: the final pre-closure table fit is already occluded. It can have existence 0 and roughly 30 mm position error. The held network itself is accurate modulo hex symmetry after the real lift; the attachment capture, not the wrist measurement, was the largest error source.

Current uncommitted fix:
- capture the best confidence-weighted table mode before the approach occludes the object;
- compute the part-in-tool transform at the descended pose from that static visible reference plus encoder FK;
- use the same reference for grasp centre/yaw/covariance in `pick_flat_nut`;
- use the verified part-in-tool offset in `_holding_state` instead of requiring the part centre to coincide with the pinch point;
- use the same pre-occlusion reference for bolt picks.

Validation:
- 69/69 focused hybrid tests pass.
- hv05 `/tmp/camera_focus_refhold/hv_05_nut_m36_pocket.json`: full camera-fed success, 42.05 sim s.
- on02 `/tmp/camera_focus_refhold/on_02_far_nut_to_pocket.json`: full camera-fed success, 42.20 sim s.
- hv18 focused rerun failed before grasp in `topple_edge_nut` with a progress stall at 11.55 s. This is a separate intermittent topple/perception failure, not evidence against the grasp-reference fix.

Monte-Carlo yaw check so far (`/tmp/mc_yaw_sensitive.out`): at a yaw-sensitive descent plane the linearized chance probability is close at sigma 0.01 rad (0.0079 linear vs 0.0042 MC) but underestimates at sigma 0.022 rad (0.140 vs 0.204) and 0.032 rad (0.223 vs 0.367). First-order yaw propagation misses nonlinear clearance saturation/bias. Do not treat the current yaw chance model as verified.

Next: commit this checkpoint, rerun all 14 camera cases with exactly 3 workers, then attack residual budget latency and the standing-bolt release strategy.

## Post-8e59c32 transport feedback checkpoint

The first 8e59c32 table was stopped early because it was not improving: verified picks still lost `Holding`. Diagnosis showed two asynchronous-camera defects rather than physical grasp loss:
- `_holding_state` revalidated a verified grasp by comparing an old camera exposure with the current encoder pose during motion.
- `tracked_part_pose_world` propagated the newest raw sample while `_holding_state` compared against the fused attachment transform.
- seat transport collected a camera sample but never fused it into the attachment; it also accepted an exposure captured while the wrist was still rotating.

Current source fix:
- latch a grasp only after support separation plus rigid co-motion verification; do not clear it from asynchronous camera revalidation;
- propagate the verified fused part-in-tool transform;
- wait for a post-transport stationary exposure and fuse that transform before final seat yaw alignment.

Validation before commit:
- 71 focused tests pass (`test_hybrid.py` plus `test_joint_pose_jacobian.py`).
- `/tmp/transrot_val/hv_05_nut_m36_pocket.json`: full camera-fed success, 40.40 sim s.
- `/tmp/transrot_val/on_02_far_nut_to_pocket.json`: full camera-fed success, 40.10 sim s.
- `/tmp/transrot_val/w_07_n36_on_edge_pocket.json`: full camera-fed success, 51.45 sim s.
These three had failed or regressed in the stopped 8e59c32 table. The exact successful runs used transport-sample fusion from `transport_start`; the committed code tightens that filter to `transport_end`, which is the intended stationary-exposure invariant and is covered by the same feedback path.

Parallel seed fitting was tried and rejected with measurement: exact same poses/covariances, but serial analytic fit 0.655 s versus threaded 1.010 s. Python solver callbacks hold the GIL, so threads add overhead without parallelizing the fit. Source was reverted to serial analytic fitting.

## 018990e validation and rejected latency probes

Commit `018990e Fuse post-transport grasp feedback before seating` contains the validated asynchronous-holding and post-transport-feedback fixes. Focused camera-fed successes before commit: hv05 40.40 s, on02 40.10 s, w07 51.45 s (`/tmp/transrot_val`). Focused tests: 71/71.

A frozen 14-case table at 018990e was started in `/tmp/camera_lean_018990e` and `/tmp/oracle_lean_018990e`, then stopped when the pre-closure freshness gate was diagnosed as a latency candidate. Partial camera results before stopping: w07, gp04 and nc_f1 succeeded; b3, nc_a2 and w26 seated at least one nut but hit the 60 s budget; w46 failed before closure from stale freshness. Oracle remained 11/11 in completed cases. Treat table as partial, not final.

Two substantively different latency approaches measured shortfalls:
- Threading seed fits: exact same pose/covariance, but slower (serial analytic 0.655 s versus threaded 1.010 s) because Python solver callbacks hold the GIL. Fully reverted.
- Removing the pre-closure fresh-observation wait: hv05, w07 and w46 all degraded to repeated grasp verification failures, with consistent translation errors near 40 mm (`/tmp/freshgate_val`). The wait is not merely unused camera latency; it also provides post-descent settling before closure. Fully reverted. A shorter explicit mechanical settle may be tested, but must beat the same focused episodes before integration.

Remaining top blocker is latency/verification robustness in multi-part episodes. Even oracle b3/nc_a2/w26 consume 46.75-49.45 s of the 60 s budget, so camera-fed success requires cutting real perception/control time rather than only marginal scheduling.

## 180 s conservative-chance checkpoint in progress

Uncommitted working tree after `964b88d` now contains:
- evaluation-only episode cap wiring: `--episode-seconds` sets `TabletopEnv.max_steps`, and adapter budget follows that cap without rewriting task specs;
- exact-vectorized SAT cross-axis evaluation and fixture-local collider reuse. Swept CAD cost on the on02 probe fell from about 1.01 s to 0.109-0.160 s per path evaluation. Negative penetration values are rotation-invariant; positive separating-plane surrogate magnitudes can differ by coordinate frame but collision sign was validated unchanged on overlapping test shapes;
- fork-parallel independent CAD seed fits. Controlled hv05 initial-fit validation: outputs bitwise identical (translation diff 0, covariance rel diff 0), steady estimate time about 0.79 s serial versus 0.41-0.48 s with 4 fork workers. Two workers are inconsistent because fork-pool creation dominates;
- importance-sampled nonlinear chance predicate. It uses a stratified nominal+dominating-point Gaussian mixture, exact likelihood ratios, antithetic pairs, parallel swept-CAD samples, and probability = estimate + 4 standard errors. Pure dominating-point sampling measurably failed (sigma 0.022: estimate 0.0007 versus MC 0.204), so it was replaced. Mixture validation at the yaw-sensitive plane: sigma 0.022 estimate 0.280 versus MC 0.204; sigma 0.032 estimate 0.426 versus MC 0.367. Predicate upper bounds are 0.629/0.822 and epsilon remains 0.001;
- negative eigenvalues in object/fixture relative covariance are now spectrally shifted to PSD by inflation rather than crashing or discarding variance;
- standing-bolt release planning now chooses a lateral retreat direction using the same swept-CAD chance predicate after place/open, instead of an unexamined vertical first retreat. Descent still must reach that release pose;
- the hybrid eval harness accepts one tray-standing bolt goal as well as hex-pocket nut goals.

Validation now:
- focused regression 71/71 passes.
- oracle hv05 at the working tree: topple and pick succeed, but seating is rejected with collision probability 0.979. Relative xy covariance is about (3.7 mm)^2; this is the intended conservative direction of the sampled chance predicate, not evidence of a crash.
- camera hv05 currently fails earlier in toppling (`progress stall`) in both fork-fit and serial-fit modes. Forking is therefore not the cause. This appears to be perception/targeting or nondeterministic physical contact, and remains under investigation.
- standing hv09 oracle still fails before release: descent chance rejection at target pinch z about 33 mm, clearance about -24 mm. The lateral retreat planner is implemented but unreachable until descent geometry is solved.

Do not loosen epsilon or hide uncertainty. Next required measurement: full 180 s table on this exact commit, then decide whether chance-conservative infeasibility or camera targeting is the dominant table blocker.

## Final-posterior/standing attack checkpoint

Uncommitted working tree after `e11d380` now contains:
- fork-fit seed-label fix. Duplicate `side_±` labels had collapsed four yaw seeds in the parallel path; controlled hv05 initial fit dropped from 10 modes/0.066 rad quotient error to 4 modes/0.716 rad. With unique labels the fork path exactly matches the serial pose, mass and 10-mode set. Clean comparison on the hv05 bundle: old serial 0.736 s versus fork-parallel 0.521 s for an identical estimate (measurement while another CPU-heavy validation was active; use as a conservative bound, not a benchmark commit).
- repeated rigid-attachment exposures now update held-part covariance. The covariance is mean measurement covariance divided by independent sample count plus empirical transform spread, then PSD-projected. Transport samples update both attachment pose and covariance before final descent.
- oracle adapter covariance is exactly zero. `oracle_truth_mean` means exact truth; NoisyPoseEngineAdapter remains the posterior-width oracle and ObservedEngineAdapter remains camera-fed. This avoids the contradiction of exact mean plus irreducible perception covariance.
- clearance covariance now uses full object-minus-fixture yaw covariance, not fixture yaw alone. Shared object/fixture yaw error cancels through cross-covariance; independent object and fixture yaw variances add.
- standing reorientation acceptance tightened from 0.025 rad to 0.005 rad because the oracle covariance-exact upright tolerance is 0.5 deg.
- standing tray yaw now follows fixture-local tray yaw rather than world +Y.
- standing release search now includes tray-local XY positions inside containment margins, endpoint analytic-IK reachability under robot safety limits, chance-feasible swept CAD clearance, release-height clearance maximization, and robot-side preference. The already existing place/open/lateral-retreat release planner remains the release strategy.
- collision-checked motion has a measured fallback: after repeated task-space progress stalls it servos toward the nearest safety-valid analytic IK branch. The swept-collision candidate gate is unchanged.

Validation:
- focused regression 72/72 passes.
- oracle hv05 before the last motion/planner changes: success, 29.55 action s, 30.9 wall s (`/tmp/hv05_oracle_exactcov.json`).
- camera hv05 with full relative-yaw covariance: success, 40.95 action s, 118.3 wall s (`/tmp/hv05_camera_yawcov.json`). Fit regression fixed; topple/pick/seat all complete.
- standing hv09 remains unsolved. Measured attacks and shortfalls:
  1. fixture-aware yaw changed descent from immediate swept rejection (-25 mm) to a chance-feasible corridor, but lowest-release bisection selected ~0 clearance and stalled;
  2. clearance-maximizing release chose 9 mm/5.8 mm clearance but still stalled at 144 mm position error;
  3. forced highest release (18 mm) also stalled at 144 mm;
  4. robot-side tray XY reduced stall error to 63 mm;
  5. analytic-IK fallback further reduced it to 41 mm, with tcp force peak 37 N, but did not reach release (`/tmp/stand_hv09_finalgeom.json`).
This satisfies the directive's stopping condition of two substantively different measured attacks on the standing blocker. Do not keep tuning blindly. The next real attack needs collision/kinematic path evidence: actual joint branch, safety-plane constraint and contact witness at the stall; current diagnostics now record actual pinch/q and target rotation in the standing descent event.

## Persistent CAD-fit worker checkpoint

Ephemeral per-estimate fork parallelism was measured cleanly and rejected: serial hv05 initial fits were 0.385/0.402/0.713 s while forked fits were 0.736/0.614/0.657 s, with identical output. Process startup dominated the small seed fits.

The replacement uses persistent forked workers plus one shared-memory segment per camera bundle. The static estimator is pickled once at pool creation; variable mode arrays are zero-copy shared memory. Clean controlled validation on the same hv05 initial bundle gives exact serial/parallel equality (translation, rotation and covariance differences all zero) with persistent-worker times 0.394/0.227/0.234 s versus serial 0.492/0.811/0.786 s. The first parallel fit includes worker startup; steady fits are about 0.23 s. Regression: 72/72 passes.

Focused camera validation with three concurrent episodes:
- hv05: success, 39.45 action s, 105.2 wall s.
- w07: success, 50.35 action s, 128.3 wall s.
- b3: failure at 25.3 action s, 69.8 wall s. The verified pick succeeds, but swept seating chance is 0.546 (epsilon 0.001) because fused held yaw variance is 0.146 rad^2. The same motion is not retried; final state loses Holding/GripperOpen and has no hybrid plan. This is a posterior-conservatism/evidence blocker, not a fit-latency blocker.

The first full camera attempt at a0276bb was stopped and discarded as methodologically contaminated because oracle workers were still saturating CPU. Oracle outputs from that run are valid and complete: 14/14 nut cases success; all 3 standing cases fail descent. The clean final camera table must run without concurrent oracle workers.

## Frozen 180 s table checkpoint

Evaluation commit: `edd2e54` for camera. Oracle was run at `a0276bb`; the subsequent commit changed only camera perception fitting (`joint_pose.py` and `joint_multicam_fusion.py`), so the oracle control/collision path is unchanged. Camera ran clean with exactly three evaluation workers, `JOINT_POSE_FIT_WORKERS=3`, `CHANCE_SAMPLE_WORKERS=3`, and no concurrent oracle jobs.

Oracle: 14/17 successes. All 14 nut cases succeed in 28.2-55.35 action s. All three standing-bolt cases fail descent after a chance-feasible CAD corridor: hv09 error 41.1 mm, a4 error 40.0 mm, jm07 error 9.6 mm.

Camera: 8 successes, 8 failures, 1 incomplete outlier. Successes: hv05, on02, gp04, w46, w50, hv17, w07, nc_f2. Failures: w26 and hv18 no hybrid plan; b3, nc_a2 and nc_f3 hit the 180 s cap after slow multi-part progress; all three standing cases fail pick. nc_f1 was still live CPU after 985 wall s for a 180 s episode and was stopped under the measured-blocker rule. This incomplete row is direct evidence that camera latency remains the top blocker.

Latency attacks measured:
1. Python threads: exact output but slower, 1.010 s versus 0.655 s serial; rejected.
2. Removing pre-closure freshness wait: hv05/w07/w46 all degraded to grasp verification slips near 40 mm; rejected.
3. Ephemeral fork pool per estimate: exact output but slower, 0.614-0.736 s versus 0.385-0.713 s serial; rejected.
4. Persistent shared-memory workers: exact output and faster steady fits, 0.227-0.234 s versus 0.492-0.811 s serial; kept. End-to-end camera latency improved but remains too high for some multi-part cases.

Standing attacks measured: fixture-aware yaw, clearance-maximizing release, highest release, robot-side tray XY, analytic-IK fallback. Best remaining descent errors are 41 mm (hv09/a4) and 9.6 mm (jm07). Do not tune blindly; next attack needs the recorded actual joint configuration, target rotation, safety plane and contact witness at the stall.

Full result table is in `/tmp/final_table.md`; raw outputs are `/tmp/camera_180_edd2e54` and `/tmp/oracle_180_a0276bb`.

## Parent-fix checkpoint: latency, planner cleanup and standing witness

Measured/fixture results after `5fe427f`:

- nc_f1 nontermination was pipeline latency, not deadlock. Exact duplicate wrist-DINO and held-LM image-evidence removal reduced held LM refinement from 281 ms to 16 ms and held tracker update from 233 ms to 87 ms. nc_f1 then completed successfully in 37.35 action s / 108.7 wall s.
- hv18/w26 exact missing planner predicate was `GripperOpen`. Failed topple/seating paths could return with the gripper still commanded closed. Failure cleanup now reopens; regression passes. hv18 camera validation then succeeded in 34.05 action s / 106.7 wall s.
- w26 held covariance frame fix validated: relative covariance diagonal fell from approximately `[0.474, 0.608, 0, 0, 0, 13.61]` to `[3.63e-6, 1.41e-6, 0, 0, 0, 0.000486]`. w26 seated its first nut and progressed to the second; remaining failure was budget/latency.
- Multi-part b3 profile at 180 s cap: perception measurement mean 576 ms, table CAD fit mean 277 ms / 90 s total, freshness waiting 166.6 action s of 180.3. Main DINO is already batched across three views on CUDA at about 60 ms; symbolic planning is negligible (<1 ms). Top stage is repeated table CAD fitting.
- Vectorizing small per-vertex fixture-SDF calls was measured and rejected: scalar sweep 22.5 ms, vectorized small-batch version 28.9 ms, batched-pad variant 25.0 ms. The residual collision cost is SAT/broadphase, not scalar SDF evaluation. No vectorized SDF code kept.
- Redundant geometric held-CAD removal was measured as an end-to-end regression (hv05 success but 57.95 action s with repeated picks) and reverted. The independent geometric held hypothesis is not redundant for control quality.
- Standing stall witness captured: fixture geometry penetrated Robotiq articulated gripper follower/coupler collision meshes, worst measured target-branch penetration about 3.49 mm and contact force up to 39 N. The analytic planner model covered pads/part/camera/gripper sphere but not those links. This was the missing collision geometry, not a vague kinematic stall.
- Standing fix now uses copied-state MuJoCo collision queries as an endpoint oracle for robot/gripper-link versus fixture contact, includes that constraint in tray XY/yaw/height candidate selection and IK-branch preference, and releases with CAD head width + 8 mm instead of full 127 mm jaw opening. Oracle hv09 now succeeds in 25.8 action s / 67.8 wall s; a4 succeeds in 21.0 action s / 81.1 wall s. jm07 still stops before descent on the conservative swept chance predicate.
- Standing regression proof added: `test_fixture_robot_penetration_detects_gripper_link_witness` reproduces fixture penetration in the gripper-link witness.
- Camera latency attack under validation: conservative static-table cache. The safe invariant is cache only open-jaw free-space frames; closed-jaw contact frames and one second of post-contact settling always refit. Earlier closed-jaw/class-selective variants were shown incorrect because they could freeze the manipulated object as `AtTable` and block `Holding`/pick planning. Do not reintroduce closed-contact caching without object-level contact evidence.
- Freshness timeout now uses the rolling maximum of recent camera measurement latencies. Using only the last fast cached measurement made the timeout too short when the in-flight open-jaw refit was slow.
- Topple verification requires a strictly post-settle exposure; equality can reuse a closed-jaw/stale-cache exposure at the same 20 Hz timestamp.

Focused regression before commit: 76 passed (`test_hybrid.py`, `test_camera_association.py`, and the fixture-robot penetration regression).

## 8125680 frozen-table continuation

HEAD `8125680 Preserve exact oracle covariance in standing placement`. Prior commits in this round:
- `5fe427f` held-perception duplicate-work removal and attachment-frame covariance fusion;
- `e9e11d9` reopen gripper after failed topple;
- `ee4f40e` conservative static-table cache, rolling freshness timeout, exact MuJoCo robot/fixture endpoint filtering, reduced release opening.
- `8125680` exact oracle covariance is no longer replaced by empirical attachment covariance; release-candidate ordering puts chance feasibility/probability before endpoint height.

Measured focused proofs before the final table:
- camera-fed hv05 conservative cache: success, 37.0 action s / 107.6 wall s;
- oracle hv09: success, 25.8 action s / 67.8 wall s;
- oracle a4: success, 21.0 action s / 81.1 wall s;
- oracle jm07 before exact-covariance fix: descent rejected at collision probability 0.252, yaw variance 0.000601;
- oracle jm07 after exact-covariance fix: success, 21.1 action s / 85.6 wall s, settled tilt 0.048 deg.

Frozen oracle table at `8125680`: **17/17 success**. All 14 nut cases succeed and all 3 standing-bolt cases succeed. Raw artifacts `/tmp/oracle_180_8125680`; driver `/tmp/oracle_180_8125680.driver`. Wall times are machine-load dependent because other project jobs share the host.

The `8125680` camera table was superseded by later recovery, collision-performance and held-transform fixes. Do not use it as the final result.

## Final f6691ec table checkpoint

Final source commit: `f6691ec Propagate verified grasp through wrist occlusion`. Relevant final-chain commits:
- `2fddfd8` exact swept-collision acceleration;
- `6effe38` measured grasp-verification retry;
- `f6691ec` stale-table rejection and occlusion-tolerant rigid attachment propagation.

Focused validation before the frozen table:
- full focused regression: 81 passed;
- oracle hv05 after the oracle/camera fallback split: success, 29.6 action s / 12.9 wall s;
- camera nc_a2 after the occlusion fix: physical and symbolic success, 125.7 action s / 156.5 wall s (`/tmp/nca2_occlusion.json`). The earlier same-seed run without occlusion-tolerant propagation hit the budget after `no fresh observation during seat transport`; the still earlier fallback version produced impossible low-Z held-part collision witnesses because the tracker accepted the stale table mean.

Frozen oracle table at `f6691ec`: **17/17 success**, total wall 92.0 s. All 14 nut cases and all 3 standing-bolt cases pass. Raw artifacts `/tmp/oracle_180_f6691ec`; driver `/tmp/oracle_180_f6691ec.driver`.

Frozen camera table at `f6691ec`: **12/17 physical success**, **13/17 symbolic success**, total wall 442.9 s, exactly 3 concurrent camera workers. Raw artifacts `/tmp/camera_180_f6691ec`; driver `/tmp/camera_180_f6691ec.driver`; markdown table `/tmp/final_table_f6691ec.md`.

Camera successes: b3, w26, nc_f3, hv05, hv17, w07, gp04, nc_f1, nc_f2, on02, w46, w50. Every single-nut case passes physically. Two of three multi-nut cases pass physically.

Remaining camera failures:
1. Standing bolts hv09/a4/jm07, 0/3. Oracle standing is 3/3, so this is camera-posterior/grasp evidence rather than missing nominal geometry. Final-row evidence is heterogeneous: hv09 physically slipped during lift (`co_motion_verified=False`, bolt displacement -35.7 mm); a4 was conservatively rejected by swept chance (`p=0.292`, epsilon 0.001, gripper-body witness, nominal clearance 7.31 mm); jm07 had no clearance-feasible grasp yaw at final descent. Next root attack is temporal covariance fusion/calibration decomposition for static fixture and bolt observations, not tolerance relaxation.
2. nc_a2 hit the 180 s budget after large-nut seat alignment stalled. In that concurrent row the wrist was occluded and the verified attachment was propagated. Focused nc_a2 succeeded with the same source, so this is a robustness/latency flake rather than a deterministic planner absence. The previous hard blocker—stale table fallback corrupting the held transform—is fixed.
3. hv18 is a verification/ground-truth mismatch: symbolic success and occluded release capture pass (`centre_error=0.165 mm`, tilt 0.053 rad), but engine physical success is false. Treat this as release-transform truth error or an intermittent physical drop defect; do not count it as a clean camera success.

Latency evidence and state:
- nc_f1 nontermination is fixed. It now completes in 37.1 action s / 60.4 wall s in the final concurrent camera table.
- Main DINO is batched across three views on CUDA at roughly 60 ms. Symbolic planning is negligible. Table CAD fitting and freshness waiting were the multi-part bottleneck.
- Persistent shared-memory fit workers remain the validated fit optimization: exact output, steady fit about 0.23 s versus about 0.49-0.81 s serial.
- Exact swept-collision acceleration reduced oracle table wall from 234.7 s at `2fddfd8` to 92.0 s at `f6691ec` (also benefiting from exact-zero covariance fast paths). Collision semantics were not relaxed.
- Static table-object caching remains conservative: open-jaw free-space frames may reuse cached fits; closed/contact and post-contact settling frames refit.

Do not loosen collision epsilon, seat capture tolerances or grasp verification to improve the table. The correct next attacks are temporal posterior fusion for static objects/fixture, release-transform validation against physical truth, and the remaining concurrent-camera latency/stall flake in nc_a2.

## Post-f6691ec blocker audit (2025-12-03)

The independent audit was correct: `mujoco_fixture_robot_penetration` copied live `env.data`, including true fixture and object state. The endpoint query now starts from clean `MjData` and inserts only candidate arm joints, aperture-derived gripper linkage kinematics and the measured fixture pose. The regression test now also proves that shifting the explicit measured fixture input changes the query result; hidden simulator state no longer controls it.

Measured standing-blocker evidence after the leak fix:

1. Temporal static fusion was implemented for camera-fed table objects. It fuses only the independent CAD-fit covariance component and preserves shared rig/calibration covariance plus cross-covariance. A static probe on a4 showed covariance shrinking over five exposures, e.g. bolt yaw variance `1.085 -> 0.219`; truth error did not shrink in a fixed-view probe, so this is uncertainty calibration, not proof of mean convergence.
2. The larger a4/jm07 planning defect was covariance scope: unloaded gripper-versus-fixture collision queries included bolt-pose uncertainty. Bolt uncertainty affects target quality, not robot/fixture collision geometry. Pick yaw/descent queries now use fixture covariance only. a4's first rejection fell from about `p=0.292` to progress past the former approach/descent gates.
3. A verification-lift query still used relative part covariance even when the decisive witness was gripper body versus fixture. It now uses fixture covariance for that vertical verification lift. This is scoped to that lift; a complete future fix should evaluate robot-only and held-part collision uncertainty as separate chance terms and union them honestly.
4. Closure starvation was fixed: a missing/slow closed-jaw exposure no longer prevents the verification lift. The pre-closure visible reference plus encoder-propagated tool motion forms the initial attachment hypothesis; wrist co-motion remains the verification evidence.
5. hv09 camera evidence after these fixes: physical lift reached `z=0.231 m`, support separation `+57 mm`, aperture evidence consistent (`gap=42.5 mm`, projected width `54.6 mm`, slack `23.9 mm`), but rigid verification still failed (`translation error 23.0 mm vs 17.8 mm`, rotation error `2.14 rad`). This is no longer simple "bolt never leaves table" slip. It is either partial slip/reseat or biased pre-closure attachment evidence. The next correct attack is held-pose-reference validation/repair, not blind epsilon relaxation.
6. A shaft-centred grasp experiment was measured and rejected for now: oracle hv09 physically lifted the bolt (`+164 mm`) but rigid co-motion verification failed, so the experiment did not preserve the oracle control. It was reverted.
7. jm07 still reports `no clearance-feasible grasp yaw at final descent` in camera mode. This is covariance/perception-driven, not the oracle endpoint leak: oracle jm07 remains successful.
8. hv05 camera regression control passed after the cache/fusion changes: physical+symbolic success, `76.3 action s / 115.2 wall s` under concurrent load.

hv18 mismatch evidence: a dedicated probe completed with engine `success_now=true`, `pose_ok/released/at_rest/met=true`, quality `0.884`. Therefore the final-table hv18 physical failure is intermittent physical/settling behaviour or a timing-sensitive truth-capture mismatch, not a deterministic disagreement between the engine criterion and the release estimate.

Camera-extrinsics note: runtime uses nominal side-camera survey extrinsics from the cell model unless online arm-based calibration succeeds; the nominal values come from the simulator/cell survey. That is a real sim-to-real gap under the owner's rule that left/right camera poses are unknown. Track E's arm-localisation path is therefore needed for the real cell. Required work: persist/fit the online calibration from arm keypoints before contact-critical motion, validate its covariance coverage, and fall back honestly when insufficiently constrained. Do not assume simulator left/right extrinsics on hardware.

Not completed in this pass: nc_a2 5x load study, full 17-case oracle/camera rerun, and final repair of standing rigid-grasp verification.

## perception-owned discovery checkpoint (uncommitted until measurements finish)

Session branch `t3/sym-skill-co-invention`, base HEAD `3b63102`. Architectural work in progress in the same worktree.

Implemented but not yet committed:
- `brain/perception/part_catalog.py` owns the checkpoint's canonical 13-class catalogue; `keypoint_observations.PARTS` aliases it.
- `ObservationSceneProvider()` no longer takes task parts. `ObservedEngineAdapter` now constructs it without `env.task.parts` or goal names. The exact leak at former `sim_interface.py:293` is removed.
- Provider conversion keeps detector instances as opaque stable IDs (`perceived_001`, ...), carries per-instance MAP class, full class distribution, pose modes/covariance, and existence in `SceneObject.existence_probability`. Table/hand duplicate detections merge only by perceived pose/class/support evidence. Missed tracks persist at most five frames with decayed existence and inflated covariance; predictions are not fused as fresh static measurements.
- Temporal instance association uses spatial/class/support evidence. Class evidence is exponentially filtered so one contact/occlusion frame cannot rename a nut as a bolt.
- New `brain/symskill/goal_binding.py` parses public instruction/seat specification without accessing goal `.part`. Hex pocket references infer exact nut classes; standing tray bolts use explicit instruction class evidence. `bind_goal_instances` injectively assigns goals to perceived instances by target-class posterior (existence × class probability), keeps alternatives/uncertainty, and uses expected manipulation cost only inside a factor-two posterior ambiguity band.
- `HybridSymbolicExecutor` accepts `goal_specifications`, binds perceived IDs before control, locks the injective assignment once all goals bind, stores binding uncertainty/evidence in `binding_history`, and builds goal atoms only after binding. A pre-binding empty-goal auto-success bug was found by oracle smoke and fixed.
- `scripts/symskill_hybrid_eval.py` now uses goal specifications rather than `{g.part: g.seat}` for runtime control. New scorer-only module `brain/symskill/perception_scoring.py` is the sole layer joining perceived IDs to truth names for discovery/binding metrics.
- Guard `test_camera_runtime_never_reads_task_inventory_or_engine_object_state` AST-scans the camera control path. It self-poisons with the exact former `env.task.parts` line and fails. It exempts oracle/scorer modules and permits static `env.model` embodiment geometry while rejecting live `env.data` and task inventory in runtime modules.
- Oracle smoke results after binding integration: hv05 seed 1000 success in 29.6 s with actions topple/pick/seat; b3 seed 1000 success in 46.8 s with correct class-to-instance binding (`nut_m24→small_nut`, `nut_m36→big_nut`). These oracle runs use truth scene IDs as perceived IDs only because oracle is the sensor stand-in; binding logic does not read their names.

Camera hv05 seed 1000 after first fixes:
- initial discovery: truth 2, perceived 2 above existence 0.5, matched 2, recall 1.0, precision 1.0; nut position error 1.51 mm, washer clutter error 0.66 mm;
- binding correctness: 1/1, target `nut_m36` bound to correct perceived instance;
- task success false. Actions: edge topple done at t=0, pick failed at t=17.7 due co-motion verification (`support_separation` 19 mm, translation error up to 67.8 mm, rotation error up to 1.50 rad, aperture consistent). Final atoms had object `on_edge` and no `AtTable`; planner ended `no hybrid plan` at 44.4 s / wall 74.3 s.
- binding evidence also showed several very-low-existence transient false-positive tracks (`perceived_003` etc.), correctly below the discovery scoring threshold and not selected.

Important interpretation: discovery/binding architecture is now measurable and correct on hv05 initial scene; remaining hv05 task failure is manipulation/perception tracking, not task-inventory injection. Do not reintroduce class or task-name whitelisting to solve it.

Currently running in parallel at the 3-worker cap (seed 1000, camera-fed, episode cap 75 s): b3, gp04, hv17. hv18 remains. Outputs are `/tmp/binding_camera_{b3,gp04,hv17}.json`; do not commit logs.

Parallel camera measurements completed for seed 1000, episode cap 75 s:
- b3: discovery 3 truth / 3 perceived / 3 matched, recall 1.0 precision 1.0; binding 2/2 correct. Task false. Big nut pick verified, then seat failed because exact swept held-part clearance had collision probability 1.0 (clearance -47.8 mm, witness held_part at path end). Ended `no hybrid plan` at 39.85 s.
- gp04: discovery 4/4/4, recall 1.0 precision 1.0; binding 1/1 correct (`nut_m30` mid target). Task false. Topple reported flat, pick failed co-motion: support separation only 1.75 mm despite low instantaneous pose error; fused translation error 59.5 mm. Ended `no hybrid plan` at 43.65 s.
- hv17: discovery 3/3/3, recall 1.0 precision 1.0; binding 1/1 correct (`nut_m30` smaller target). Task false. Initial edge topple failed (`posture_after=on_edge`) and same-motion retry policy stopped progress at 19.6 s.
No measured case showed wrong instance binding or discovery loss as the cause. Failures are downstream contact/clearance perception-control problems. hv18 running. `tests/symskill/test_hybrid.py + test_goal_binding.py + test_observed_scene.py`: 89+ passed before the last tracking additions; observed-scene focused tests currently 5/5. `test_hybrid_mujoco.py` running as nearest integration gate.

hv18 seed 1000 completed: discovery 4 truth / 4 perceived / 4 matched, recall 1.0 precision 1.0; binding 1/1 correct (`nut_m24` smallest target). Task false. Topple done, first pick failed verification, one same-geometry verification retry also failed, episode ended `budget or protective stop` at 81.75 s / wall 119.0 s.

Final measured matrix (seed 1000, camera-fed): hv05 discovery 2/2 recall+precision 1.0 binding 1/1 task 0; b3 3/3 binding 2/2 task 0; gp04 4/4 binding 1/1 task 0; hv17 3/3 binding 1/1 task 0; hv18 4/4 binding 1/1 task 0. Thus the new discovery/binding layer meets the measured instance-binding contract on these seeds, while downstream camera manipulation remains unsuccessful on all five. Failure modes are heterogeneous contact problems: grasp co-motion verification (hv05/gp04/hv18), ineffective topple (hv17), and exact swept held-part clearance (b3).

Final focused gates before commit: `tests/symskill/test_hybrid.py tests/symskill/test_goal_binding.py tests/symskill/test_observed_scene.py` = 91 passed; `tests/symskill/test_hybrid_mujoco.py` = 5 passed. `git diff --check` clean. Camera JSON logs remain only in `/tmp` and must not be committed.

## regression trace before repair (uncommitted)

Probe `/tmp/probe_hv05_trace.json` instrumented hv05 without source edits. Evidence for the first suspect:
- unrestricted held-network class selection is unstable and wrong during contact: `nut_m30` at t=1.6 while the actual target is `nut_m36`, then washer classes in several closed/partly closed frames;
- tracker first initializes as `nut_m30`, switches to correct `nut_m36` only at t=29.75 immediately before lift verification;
- first grasp samples use `held_net` source `nut_m36:2` under the bound `perceived_001`, so instance association did reach the bound object in those samples;
- nevertheless translation error is 157-168 mm and the median part-in-tool z becomes 167 mm, physically impossible for a grasped flat nut; verification correctly rejects it;
- scene tails also show separate low-existence hand tracks (`perceived_034`) in some frames, so ID continuity is not yet guaranteed in every frame, but the measured first failure already occurs when the hand mode is associated with the bound ID.
Conclusion before edit: unrestricted/wrong-CAD held tracking is a measured regression input. ID merging also needs hardening after the class prior is fixed. Do not loosen co-motion thresholds.

## regression repair evidence (uncommitted)

Two independent regression mechanisms are now measured and patched in the working tree:

1. Held-tracker class evidence. Before repair the unrestricted tracker initialized as `nut_m30` and washer classes while the actual/bound target was `nut_m36`; verification translation error was 157-168 mm. A grasp-time camera-evidence prior now passes the bound instance's class posterior to the held tracker through `set_held_class_prior`. With that patch, the same hv05 probe selected `nut_m36`, translation error fell to 7.8 mm, support separation was +68 mm, and pick verification passed. This is not task inventory: the input is the posterior carried by the perceived instance.
2. Occlusion persistence masquerading as measurement. After the first successful pick, transport samples reused the exact same world part pose at t=38.85 through later exposures. Those modes were retained `tracked_prediction` modes, but grasp tracking treated them as fresh hand measurements. Median attachment correction then absorbed stale evidence and swept clearance aimed at an impossible target (`0.486,0.196,0.133`) far from the measured seat (`0.599,-0.073,0.115`), with nominal clearance -48.5 mm. `_posterior_part_measurement` now rejects `tracked_prediction` hand modes when preferring hand evidence. Occlusion remains absence of evidence and propagates the verified encoder attachment, restoring the f6691ec semantics.

Regression proofs added locally: posterior class prior beats misleading heat; pick passes the per-instance distribution; tracked-prediction hand modes are rejected while fresh hand modes remain valid. Next measurement: repeat hv05 probe, then required matrix.

## instance-continuity evidence and repair (uncommitted)

Instrumented hv17 showed correct `nut_m30` held-network output through the lift (`z` 0.020 -> 0.195) but zero grasp samples. The bound `perceived_002` was later stolen by false static fits near the old table pose (`nut_m16`, then `nut_m36` sources), while the real lifted hand evidence spawned/competed as another detection. Cause: temporal association charged the legal 180 mm lift as ordinary 3D motion, so a zero-displacement table ghost always won the Hungarian assignment. Repair: hand-supported candidates use mostly xy continuity plus a small vertical penalty, and strong hand evidence receives a support-continuity bonus. Regression test proves the lifted candidate keeps `perceived_001` against an exact static ghost. `tracked_prediction` modes remain rejected as measurements.

## held-estimator activation repair (uncommitted)

The gp04 trace showed the topple track itself being stolen before any pick: with jaws closed for the push, the unrestricted wrist network hallucinated a `nut_m20` hand object, association merged it into `perceived_003`, and retention then propagated that ghost as a high `tracked_prediction` hand mode. The target consequently lost `AtTable` even when physical toppling succeeded. Held estimation is action-contextual, not always-on: no network or geometric held candidate is produced until a grasp class prior is set; `topple_edge_nut` explicitly clears that context. This uses robot action intent/proprioception, not task inventory or truth. Unit tests cover disabled default and clear/reset semantics.

## grasp attachment baseline repair (uncommitted)

r3 gp04 reached lift with translation co-motion 7 mm, correct aperture width/gap, and 66 mm support separation, but failed rotation co-motion (fused 0.624 rad, max 1.248 rad). Code inspection exposed the causal defect: `start_grasp_tracking` captures the part-in-tool transform before closure, while closure can rotate or seat the nut in the pads. Samples before closure are already time-filtered, but all valid post-closure samples were still compared against that pre-contact transform. Repair: after closure and before lift, require one fresh closed-grasp exposure; rebase the rigid attachment to that measurement; use later lift exposures as independent co-motion evidence. Regression test proves a 0.8 rad preclosure error is discarded while two rigid post-closure exposures produce zero error.

## camera wait budget repair (uncommitted)

r4 showed pick verification passing hv05 seeds 1000/1001, but seating consumed the rest of the 180 s budget before alignment. The apparent `progress stall` values were exactly `1e9`, meaning no control iteration ran. Cause: transport refinement looped whenever fresh scenes arrived without a valid hand mode, so the documented occluded-attachment fallback was never reached. `collect_grasp_observations` is now bounded to three exposures by default and one exposure during transport; absence of hand evidence falls back to the verified encoder-propagated attachment instead of eating the episode budget.

## seat chance-covariance repair (uncommitted at note time)

r5 hv05 seed 1001 reached real seating evidence. Grasp passed with correct aperture, but descent was rejected by the chance constraint: nominal clearance only 0.13 mm and collision probability 0.720. Relative yaw variance was 0.038 rad² (about 11° sigma), versus 0.0115 rad² in the successful r3 hv05 insertion. Cause: repeated wrist-orientation measurement spread was added at full strength to the fused attachment covariance. That spread is measurement noise; the fused attachment centre has standard error scaled by the number of independent exposures. Empirical dispersion is now divided by sample count. Regression proof shows duplicated independent exposure pairs reduce the fused yaw variance accordingly.

## opportunistic baseline, covariance-aware rotation, ghost persistence

r6 exposed two remaining measured defects. hv05 seeds failed at the strict pre-lift closed-observation gate even though closure can be temporarily occluded; gp04 reached four post-closure samples but its 0.67 rad rotation error must be interpreted against held-measurement covariance rather than a fixed 0.5 rad threshold. Repairs: the pre-lift baseline exposure is opportunistic (first valid post-closure measurement still rebases whenever it arrives); rotation tolerance scales with fused measurement covariance; hand-only detections that never had table support are not persisted, preventing empty-hand wrist hallucinations such as `perceived_006` from surviving reopening as false discoveries. Focused suite 96 passed; MuJoCo integration 5 passed.

## r7 matrix and concurrency latency repair

r7 with bounded waits and covariance-aware rotation: hv05 seeds 1000/1001/1002 all succeeded camera-fed; hv18 seed 1000 succeeded; gp04 seed 1001 succeeded. Remaining measured blocks: gp04 seed 1000 left the nut on edge but lost `AtTable`, so recovery never retried; gp04 seed 1002 and hv17 repeated `no fresh observation while lifted` under three-way concurrency; b3 still has a seat-occupancy planning block. A single-worker instrumented hv17 run then succeeded fully, proving the identity/held path can work and isolating pipeline latency/concurrency as the remaining dominant factor. Repairs now under validation: topple schema no longer requires table-plane support for edge recovery; static table fits are cached during intentional closed-grasp frames and refit after reopening; scorer records perceived instance positions/classes for duplicate/missed-discovery diagnosis.

## hv17/grasp concurrency evidence after f3297aa

Focused three-way concurrency after static-table caching: gp04 seed 1002 succeeded in 25.75s; gp04 seed 1000 later succeeded in 38.05s after edge retry. hv17 grasp verification became measurement-visible rather than observation-starved. Rotation evidence showed per-sample orientation sigma about 0.62rad and heavy-tailed hex-alias noise; the gate is now 3sigma while translation, support separation and aperture remain decisive. Three concurrent hv17 replicas then produced 3/3 successful picks and one full success; remaining variance moved to toppling/seating/perception-state continuity. Push direction now alternates after measured failure because the camera bracket changes side with push sign. Seat-release experiment measured 18mm versus 10mm pinch clearance: both produced one full success in three concurrent replicas, so 10mm is retained only as a physically lower-release candidate, not as proven acceptance. Exact sufficient atoms plan in the planner seam, so intermittent `no hybrid plan` after successful topple is perception/class-grounding continuity, not operator schema logic. Evaluator JSON now records camera update timing and scorer-only perceived positions/classes for the required discovery diagnosis. Acceptance is still incomplete: full 9-episode matrix has not been rerun after these latest patches; hv17 is not yet deterministic; b3 occupancy and two discovery imperfections remain open.

Additional race fix: symbolic grounding previously re-read the asynchronous scene after `perceive()`, so a one-frame class flicker could make exact sufficient atoms ungroundable. Goal instances now ground with their instruction-bound target class, with measured class cache only as fallback.

## Track C recovery & Track E camera localisation port (`5aa1a3f` -> `565b1a1` -> `9701154`)

### 1. Recovery of hv17, b3, discovery, and unperturbed 17×3 baseline (`5aa1a3f`)
- **hv17 seating & tall-nut release height**: `c6723a6` (`seat_release_motion`) stabilized hv17 seed 1000. On `hv_05` seed 1001, `z_above = 0.010 m` drove tall `nut_m36` (`0.5 * thickness = 0.0155 m`) into the pocket wall (`progress stall`); derived `min_z_above = max(0.010, round(0.5 * PARTS[part_class]["thickness"], 4))` from CAD geometry.
- **b3 seat-occupancy & multi-nut tracking**: Verified `f8c2799` fixed seat-occupancy blocking; resolved three downstream multi-nut tracking defects: prevented clutter-dominated detections (`existence < 0.1`, unheld) from stealing established table tracks (`ever_table=True`, `prior_existence >= 0.5`), added log-odds temporal smoothing of `existence_posterior`, scoped `_fuse_static_table_objects` closure clearing to objects within 0.15 m of the closed pinch point (returning retained static posteriors on `tracked_prediction`), and cleared `held_class_prior` on `occluded_release_capture`.
- **Discovery**: `hv_05` seed 1001 FP was resolved in `ec22758`. Fixed Laplace Hessian normalization mismatch in `brain/perception/joint_pose.py:associate()` (dividing each view's `J` rows by calibration-inflated `view_noise(X, v).sigma_px` instead of un-inflated `self.center.sigma_px`), raising `gp_04` seed 1002 `large_nut` from `ex=0.317` to `1.000`.
- **9-episode unperturbed camera matrix at `5aa1a3f`** (`/tmp/matrix9_5aa1a3f`, 180 s cap): **9/9 (100%)** full engine+symbolic successes (`hv_05` 3/3, `gp_04` 3/3, `b3` 1/1, `hv_17` 1/1, `hv_18` 1/1), 10/10 binding, 29/30 discovery recall (96.7%), 29/29 precision (100%, 0 FP). Only missed object was `gp_04` seed 1001 `clutter2` (outside right/wrist FOV, 5th peak in `left` with calibrated `peak_budget=4`).
- **Pre-Track-E unperturbed 17×3 table at `5aa1a3f`** (`/tmp/full17_5aa1a3f`, 180 s cap):
  - Oracle: **47/51 (92.2%)**, **17/17** cases ≥ 1/3 (`42/42` nuts, `5/9` standing bolts).
  - Camera (unperturbed, pre-Track-E): **33/51 (64.7%)**, **14/17** cases ≥ 1/3 (`33/42 = 78.6%` nuts, `0/9` standing bolts); discovery **158/161 (98.1%) recall, 158/158 (100.0%) precision (0 FP)**; nut binding **54/54 (100.0%)**.

### 2. Track E online camera localisation port & 3D table/fixture geometry (`565b1a1` -> `9701154`)
- Ported Track E's `brain/perception/camera_localization.py` (commit `9f941ad`), `brain/perception/arm_reference.py`, and `tests/symskill/test_camera_localization.py`.
- Removed nominal side-camera poses (`self.perception.ref.nominal`), `calibration_systematic.json`, and offline `solve_rgb` from `brain/symskill/observed_scene.py`. `ObservedEngineAdapter._localize_cameras()` drives 5 limit-checked joint offsets around `q0` (7.85 s sim time, 51 frames at Track E's calibrated 10-step stride), feeding `SideCameraLocalizer` on the control thread (avoiding cross-thread EGL errors) and raising `RuntimeError` if localisation fails to initialise (no nominal fallback).
- Extended `brain/symskill/hybrid.py` to propagate the measured 3D `fixture_pose` and `table_plane` through `seat_world_pos`, `fixture_sdf_batch`, `swept_fixture_clearance`, `chance_swept_fixture_clearance` (keeping `CHANCE_COLLISION_EPS = 1e-3`), `topple_edge_nut`, `pick_flat_nut`, `seat_nut_pocket`, `_standing_bolt_target`, and symbolic perception.
- Added scorer-only `perturb_cameras_and_table(env, seed)` (±3 cm, 1–3° left/right cameras; ±2 cm Z, ±1° tilt rigid table/fixture/parts with synchronized `env.seats`) and `score_camera_localization` in `brain/symskill/perception_scoring.py`, wired to `--perturb-cameras` in `scripts/symskill_hybrid_eval.py`.
- Extended the AST truth-leak guard in `tests/symskill/test_hybrid.py` to scan `camera_localization` and forbid `.nominal` / `solve_rgb` in `observed_scene`.
- Fixed four defects surfaced by the initial `565b1a1` perturbed 17×3 run in `9701154`:
  1. `_standing_bolt_target` calling module-level `fixture_pose_world(poses)` instead of `self.fixture_pose_world(poses)`.
  2. Tempered Bayesian log-pooling for tracked class distributions in `observed_scene.py` + bound-class propagation into `topple_edge_nut`/`pick_flat_nut`/`seat_nut_pocket` (eliminating single-frame class flicker crashes like `KeyError: 'across_flats'` and negative pocket tolerances).
  3. Keeping verified encoder-propagated held parts as `Holding` through wrist occlusion and not deadlocking on other occluded table parts while holding a nut.
  4. Re-evaluating Bayesian `bind_goal_instances` (`_rebind_missing_goals`) for unseated, unheld tracks that vanish after motion (e.g., toppled > 9 cm) across 3 fresh exposures, preserving already-seated and still-observed bindings.

### 3. Final 17-case × 3-seed evaluation at `9701154` (180 s cap, `/tmp/full17_9701154`)
Camera column runs `--perception-fed --perturb-cameras` (left/right cameras perturbed ±3 cm, 1–3°; table/fixture/parts rigidly perturbed ±2 cm Z, ±1° tilt; online Track E localisation only).

| Case | Oracle (3 seeds) | Oracle mean sim / wall (s) | Perturbed Camera (3 seeds) | Cam mean sim / wall (s) | Left err (mm) | Right err (mm) | Plane err (mm) | Discovery (FP) | Binding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hv_05_nut_m36_pocket` | 3/3 (100%) | 25.1 / 23.9 | 2/3 (67%) | 35.1 / 100.6 | 1.74 | 2.05 | 0.32 | 7/7 (0) | 3/3 |
| `on_02_far_nut_to_pocket` | 3/3 (100%) | 24.7 / 24.5 | 3/3 (100%) | 46.8 / 118.0 | 1.80 | 2.38 | 0.37 | 10/10 (0) | 3/3 |
| `gp_04_mid_nut_pocket_2decoys` | 3/3 (100%) | 24.7 / 24.9 | 3/3 (100%) | 36.0 / 117.6 | 2.13 | 2.92 | 0.52 | 13/13 (0) | 3/3 |
| `a4_bolt_standing_in_tray` | 1/3 (33%) | 14.3 / 9.0 | 0/3 (0%) | 21.9 / 75.0 | 1.72 | 1.49 | 0.22 | 7/7 (0) | 3/3 |
| `w_26_ord_two_nuts_pockets` | 3/3 (100%) | 50.9 / 52.3 | 3/3 (100%) | 77.0 / 158.8 | 1.51 | 1.97 | 0.23 | 12/13 (1) | 6/6 |
| `nc_f3_two_nuts_on_edge_pockets` | 3/3 (100%) | 55.8 / 45.1 | 1/3 (33%) | 73.6 / 149.0 | 2.36 | 3.06 | 0.55 | 9/10 (2) | 5/6 |
| `nc_a2_large_nut_then_small_nut` | 3/3 (100%) | 42.8 / 44.9 | 2/3 (67%) | 77.2 / 164.1 | 1.72 | 2.20 | 0.29 | 9/10 (1) | 6/6 |
| `jm_07_short_bolt_stand_tray` | 2/3 (67%) | 17.5 / 12.7 | 0/3 (0%) | 31.2 / 113.0 | 1.86 | 1.93 | 0.39 | 10/10 (0) | 3/3 |
| `nc_f1_nut_m24_on_edge_pocket` | 3/3 (100%) | 30.2 / 24.4 | 3/3 (100%) | 76.6 / 191.9 | 1.80 | 1.95 | 0.34 | 7/7 (0) | 3/3 |
| `w_46_near_tray_nut_pocket` | 3/3 (100%) | 31.3 / 28.8 | 3/3 (100%) | 84.8 / 201.3 | 1.50 | 2.08 | 0.23 | 10/10 (0) | 3/3 |
| `hv_09_bolt_m30_stand_tray` | 2/3 (67%) | 20.9 / 10.4 | 0/3 (0%) | 37.0 / 111.4 | 1.76 | 1.57 | 0.20 | 6/7 (1) | 3/3 |
| `w_50_near_robot_nut_pocket` | 3/3 (100%) | 30.1 / 18.3 | 1/3 (33%) | 73.6 / 179.5 | 1.27 | 1.93 | 0.15 | 8/10 (1) | 3/3 |
| `hv_17_nut_m30_pocket_decoy` | 3/3 (100%) | 24.7 / 18.4 | 3/3 (100%) | 46.5 / 147.5 | 2.32 | 2.92 | 0.64 | 10/10 (0) | 3/3 |
| `hv_18_nut_m24_pocket_2decoys` | 3/3 (100%) | 25.3 / 19.5 | 3/3 (100%) | 40.2 / 138.7 | 2.37 | 2.66 | 0.56 | 13/13 (0) | 3/3 |
| `w_07_n36_on_edge_pocket` | 3/3 (100%) | 31.3 / 19.7 | 2/3 (67%) | 58.9 / 159.7 | 1.53 | 1.66 | 0.22 | 7/7 (1) | 3/3 |
| `b3_two_nuts_to_pockets` | 3/3 (100%) | 42.8 / 32.2 | 2/3 (67%) | 73.8 / 175.7 | 1.28 | 1.82 | 0.34 | 10/10 (0) | 6/6 |
| `nc_f2_nut_m30_on_edge_pocket` | 3/3 (100%) | 32.9 / 22.1 | 3/3 (100%) | 49.1 / 138.1 | 1.41 | 2.15 | 0.32 | 7/7 (0) | 3/3 |
| **Total** | **47/51 (92.2%), 17/17** | — | **34/51 (66.7%), 14/17** | — | **1.68 med / 3.19 max** | **2.11 med / 4.38 max** | **0.28 med / 1.02 max** | **155/161 (96.3%), 7 FP (95.7% prec)** | **62/63 (98.4%)** |

- **Nuts only**: Oracle **42/42 (100.0%)**; Perturbed Camera **34/42 (81.0%), 14/14 nut cases ≥ 1/3** (8/14 cases at 3/3).
- **Safety / stability**: 0 crashes, 0 timeouts, 0 protective stops across all 102 episodes.
- **Tests**: `PYTHONPATH=. RC_SAFETY_STOP=enforce uv run pytest -q tests/symskill` -> **175 passed** (including extended AST leak guards and `test_camera_localization.py`).
- **Localisation (51/51 initialized, 7.85 s sim time)**: Left median 1.68 mm / 0.131° (max 3.19 mm / 0.266°); Right median 2.11 mm / 0.112° (max 4.38 mm / 0.221°); Table plane median 0.28 mm height / 0.098° tilt (max 1.02 mm / 0.262°).

### 4. What remains (at `9701154` — superseded by `c98113f` below)
1. **Camera-fed standing bolts (`a4`, `jm_07`, `hv_09`: 0/9 camera, 5/9 oracle)**: camera-fed standing bolts currently fail at `pick_flat_bolt_head` (`pick failed`), while oracle seeds 1001/1002 fail `vertical axis not measured` during the in-place 95° reorientation.
2. **Remaining 8/42 perturbed-camera nut failures**: `same motion geometry already failed` (5 episodes: `hv_05` 1002, `nc_f3` 1000, `nc_a2` 1002, `w_50` 1002, `w_07` 1001), `no hybrid plan` (2 episodes: `nc_f3` 1002, `b3` 1002), and 1 symbolic-only seat miss (`w_50` 1000).
3. **Perturbed-camera discovery tail**: 7 false positives / 6 misses across 51 perturbed scenes (vs 0 FP / 3 misses unperturbed) driven by small residual side-camera error (~2–4 mm) on multi-nut/clutter scenes (`nc_f3`, `w_26`, `w_50`, `nc_a2`, `w_07`, `hv_09`).
4. **Online refinement during manipulation**: `SideCameraLocalizer` currently runs during the initial 7.85 s scan; feeding later open-arm frames into it could tighten right-camera max error further without adding scan time.

---

## Leak-audit closure, standing bolts, belief-updating replanning, and continuous localisation (`978d9f7` -> `94e3397` -> `c98113f`)

### 1. Leak-audit closure (all 5 items from `acf26cf` audit closed in `978d9f7`)
1. **Standalone perceived-scene MuJoCo endpoint query (`brain/symskill/hybrid.py`)**: replaced live `env.model` in `mujoco_fixture_robot_penetration` with a standalone compiled robot+gripper+perceived-fixture+perceived-table model (`_perceived_scene_query_model`) updated solely from estimated fixture pose and estimated table plane, counting only robot-vs-perceived contacts. Regression test shifts the true table by ±20 mm with estimates fixed (identical query result) and shifts the estimated plane (changed query result).
2. **Encoder init via sensor interface (`brain/symskill/sim_interface.py`)**: `EngineAdapter` / `ObservedEngineAdapter` initialize `q_meas` and `g_meas` from `obs.joint_pos` / `obs.gripper` instead of `env.data.qpos[:6]`.
3. **No surveyed fixture prior (`brain/perception/joint_multicam_fusion.py`)**: removed the `cell.json["fixture"]["nominal"]` prior in favor of an uninformative / online-localised fixture estimate.
4. **Full `brain/` AST truth-leak guard (`tests/symskill/test_hybrid.py`)**: extended static truth-leak checks to every runtime module under `brain/` (both `brain/perception` and `brain/symskill`), proven by temporary truth-read injection in `brain/perception/joint_pose.py`.
5. **Sim-time deterministic perception cadence & `w_26 1001` reproducibility (`brain/symskill/sim_interface.py`)**: `ObservedEngineAdapter` triggers renders and synchronous `provider.update(..., block=True)` strictly every `PERCEPTION_STRIDE_STEPS = 10` (0.5 s sim time) with zero wall-clock sleeps.
   - **Verified on `w_26_ord_two_nuts_pockets` seed 1001** (`--perception-fed --perturb-cameras --episode-seconds 180`):
     - GPU table run (under 3-worker contention, `239.5 s` wall) vs GPU solo repeat (`155.3 s` wall): **exact bit-for-bit sim-time match** (`57.65 s` == `57.65 s`, `sym=True`, `ok=False`, `loc0=2.205 → locF=2.211 mm`, identical 14 events) despite an 84 s wall-clock speed difference.
     - CPU replay (`CUDA_VISIBLE_DEVICES=""`): **no 180 s timeout** — completes in `54.9 s` sim time (`622.1 s` wall, ~4× slower than GPU) with `ok=True, sym=True` (`loc0=1.213 → locF=0.913 mm`). The small GPU-vs-CPU trajectory divergence starts already at initial localization from PyTorch CUDA-vs-CPU floating-point reduction differences, not wall-clock perception latency.

### 2. Manipulation & perception upgrades (`94e3397` -> `c98113f`)
- **Standing bolts (`a4`, `jm_07`, `hv_09`)**:
  - Joint-space chance-constrained execution (`move_to_q_checked` + `_joint_path_chance_clearance`, rate-limited to `min(0.035, 0.5*CLAMP)` rad/step) eliminating Cartesian wrist singularities and inertial `tcp_force_n` stops.
  - Closed-loop information-gain reorientation (`expected_axis_information_gain` with exact perspective foreshortening over wrist + online-localised side cameras, continuing correction when a new viewpoint reveals tilt).
  - CAD-verified pitched bolt picks (`pitch_deg in (0, 20, 30, 35)`, table-plane-projected tray clearance check, physical hex-head floor clamp `table_z + 0.5*across_flats`), one-time geometric tabletop staging regrasp when fixture proximity forces `pitch = 0°`, 4-segment `<= 90°` Z-rotation transit, full $SO(2)$ tray yaw + CAD pad-height release search (`release_hi = rim + 0.035 m`) including jaw-opening chance clearance, joint-space retreat fallback, and bolt head-occlusion 180° flip continuity + `min(||head_err||, ||center_err||)` co-motion.
- **Belief-updating replanning (5 prior `"same motion geometry"` failures)**: added `observe_held_part`, `observe_table_part`, `release_held_for_regrasp`, candidate exclusion (`excluded_candidates` in `seat_release_motion`/`seat_nut_pocket`, `excluded_yaws` in `pick_flat_nut`), and clean high retreats before active observation/re-grasp.
- **`"no hybrid plan"` predicate hygiene (2 prior cases)**: `pick_flat_nut` always reopens jaws (`>= 0.8`) and clears `held_class_prior` on failed approach/descent and picks the lowest chance-feasible pinch height above the tilted table; `open_gripper_for_regrasp` holds `0.6 s` after opening so dropped parts settle before fresh observation.
- **Continuous localisation during manipulation (`brain/symskill/sim_interface.py`, `scripts/symskill_hybrid_eval.py`)**: `ObservedEngineAdapter._observe_step()` feeds open-arm manipulation frames (`gripper >= 0.8`, `||q - _last_loc_q|| >= 0.15 rad`) into `SideCameraLocalizer` on the control thread before `provider.update(...)`, and `symskill_hybrid_eval.py` logs `camera_localization_final`.

### 3. Full 17-case × 3-seed evaluation at `c98113f` (180 s cap, `/tmp/full17_c98113f`)
Camera column runs `--perception-fed --perturb-cameras` (`RC_SAFETY_STOP=enforce`, max 3 concurrent workers, online Track E localisation only, zero simulator truth at runtime).

| Case | Oracle (3 seeds) | Oracle mean sim / wall (s) | Perturbed Camera (3 seeds) | Cam mean sim / wall (s) | Left err 0→F (mm) | Right err 0→F (mm) | Plane err 0→F (mm) | Discovery (FP) | Binding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hv_05_nut_m36_pocket` | 3/3 (100%) | 25.1 / 27.4 | 3/3 phys, 3/3 sym | 32.8 / 123.8 | 1.74→1.11 | 2.05→0.93 | 0.32→0.12 | 7/7 (0) | 3/3 |
| `on_02_far_nut_to_pocket` | 3/3 (100%) | 24.7 / 27.2 | 3/3 phys, 3/3 sym | 35.2 / 159.4 | 1.80→1.38 | 2.38→1.52 | 0.37→0.28 | 10/10 (0) | 3/3 |
| `gp_04_mid_nut_pocket_2decoys` | 3/3 (100%) | 24.7 / 18.9 | 3/3 phys, 3/3 sym | 26.3 / 160.5 | 2.13→1.31 | 2.92→1.30 | 0.52→0.25 | 13/13 (0) | 3/3 |
| `a4_bolt_standing_in_tray` | 3/3 (100%) | 33.7 / 36.2 | 2/3 phys, 0/3 sym | 25.7 / 159.6 | 1.72→0.93 | 1.49→1.12 | 0.22→0.27 | 7/7 (0) | 3/3 |
| `w_26_ord_two_nuts_pockets` | 3/3 (100%) | 50.9 / 40.5 | 2/3 phys, 3/3 sym | 60.4 / 280.6 | 1.51→1.29 | 1.97→1.18 | 0.23→0.13 | 12/13 (1) | 6/6 |
| `nc_f3_two_nuts_on_edge_pockets` | 3/3 (100%) | 55.8 / 35.3 | 1/3 phys, 1/3 sym | 37.1 / 167.5 | 2.36→1.70 | 3.06→0.83 | 0.55→0.33 | 9/10 (2) | 5/6 |
| `nc_a2_large_nut_then_small_nut` | 3/3 (100%) | 42.8 / 29.5 | 3/3 phys, 3/3 sym | 64.0 / 228.8 | 1.72→1.27 | 2.20→1.00 | 0.29→0.22 | 9/10 (1) | 6/6 |
| `jm_07_short_bolt_stand_tray` | 3/3 (100%) | 30.2 / 22.1 | 1/3 phys, 0/3 sym | 35.5 / 135.2 | 1.86→1.51 | 1.93→1.58 | 0.39→0.30 | 10/10 (0) | 3/3 |
| `nc_f1_nut_m24_on_edge_pocket` | 3/3 (100%) | 30.2 / 15.8 | 3/3 phys, 3/3 sym | 51.7 / 340.8 | 1.80→1.15 | 1.95→1.00 | 0.34→0.04 | 7/7 (0) | 3/3 |
| `w_46_near_tray_nut_pocket` | 3/3 (100%) | 31.3 / 16.4 | 2/3 phys, 2/3 sym | 30.6 / 212.7 | 1.50→1.28 | 2.08→1.47 | 0.23→0.10 | 10/10 (0) | 3/3 |
| `hv_09_bolt_m30_stand_tray` | 3/3 (100%) | 31.8 / 23.2 | 0/3 phys, 0/3 sym | 24.4 / 158.9 | 1.76→1.52 | 1.57→1.23 | 0.20→0.20 | 6/7 (1) | 3/3 |
| `w_50_near_robot_nut_pocket` | 3/3 (100%) | 30.1 / 15.1 | 2/3 phys, 1/3 sym | 40.8 / 266.9 | 1.27→1.00 | 1.93→1.06 | 0.15→0.16 | 8/10 (1) | 3/3 |
| `hv_17_nut_m30_pocket_decoy` | 3/3 (100%) | 24.7 / 16.9 | 3/3 phys, 3/3 sym | 41.1 / 298.4 | 2.32→1.62 | 2.92→1.12 | 0.64→0.26 | 10/10 (0) | 3/3 |
| `hv_18_nut_m24_pocket_2decoys` | 3/3 (100%) | 25.3 / 21.6 | 3/3 phys, 3/3 sym | 27.1 / 158.7 | 2.37→1.65 | 2.66→1.52 | 0.56→0.13 | 13/13 (0) | 3/3 |
| `w_07_n36_on_edge_pocket` | 3/3 (100%) | 31.3 / 20.2 | 3/3 phys, 3/3 sym | 39.5 / 249.6 | 1.53→1.11 | 1.66→1.00 | 0.22→0.21 | 7/7 (1) | 3/3 |
| `b3_two_nuts_to_pockets` | 3/3 (100%) | 42.8 / 32.1 | 3/3 phys, 3/3 sym | 93.9 / 477.5 | 1.28→0.96 | 1.82→0.59 | 0.34→0.20 | 10/10 (0) | 6/6 |
| `nc_f2_nut_m30_on_edge_pocket` | 3/3 (100%) | 32.9 / 23.4 | 3/3 phys, 3/3 sym | 50.8 / 225.7 | 1.41→1.25 | 2.15→0.70 | 0.32→0.26 | 7/7 (0) | 3/3 |
| **Total** | **51/51 (100%), 17/17** | — | **40/51 phys (78.4%), 37/51 sym (72.5%), 16/17 ≥ 1/3** | — | **1.68→1.29 med (3.19→2.28 max)** | **2.11→1.07 med (4.38→2.00 max)** | **0.28→0.15 med (1.02→0.73 max)** | **155/161 (96.3%), 7 FP (95.7% prec)** | **62/63 (98.4%)** |

- **Sub-breakdowns**:
  - **Nuts only (14 cases × 3 seeds)**: Oracle **42/42 (100%)**; Perturbed Camera **37/42 physical (88.1%) / 37/42 symbolic (88.1%)** (10/14 nut cases at 3/3, up from 8/14 and 34/42 at `9701154`).
  - **Standing bolts (3 cases × 3 seeds)**: Oracle **9/9 physical & symbolic (100%)** (up from 5/9); Perturbed Camera **3/9 physical** (`a4 1001`, `a4 1002`, `jm_07 1001`, up from 0/9), `0/9` symbolic.
  - **Targeted 7 prior failures (`9701154` → `c98113f`)**:
    - 5 `"same motion geometry already failed"`: `hv_05 1002` **PASS**, `w_07 1001` **PASS**, `nc_f3 1000` **PASS**, `nc_a2 1002` **PASS**, `w_50 1002` **phys=True** (`sym=False` post-release occlusion). (4/5 full pass, 5/5 physical pass.)
    - 2 `"no hybrid plan"`: `b3 1002` **PASS** (`b3` now 3/3); `nc_f3 1002` progressed past `no hybrid plan` to `topple_edge_nut: push approach failed`.
  - **Continuous localisation (51 perturbed-camera episodes, `51.0 → 64.1` mean frames)**: Left median `1.68 → 1.29 mm` (-23%, rot `0.131° → 0.101°`), Right median `2.11 → 1.07 mm` (-49%, max `4.38 → 2.00 mm`, rot `0.112° → 0.074°`), Table plane median `0.28 → 0.15 mm` (-46%, tilt `0.098° → 0.082°`).
  - **Safety / stability**: 0 crashes, 0 timeouts, 0 protective stops across all 102 episodes.
  - **Tests**: `PYTHONPATH=. RC_SAFETY_STOP=enforce uv run pytest -q tests/symskill` -> **182 passed, 0 failed**.

### 4. Remaining open items at `c98113f` (superseded by `83f895d` below)
1. **Standing-bolt post-release perception inside recessed tray (`a4 1001/1002`, `jm_07 1001`)**: all 3 physically stood at `0.0°` tilt (`success=True`), but static multi-view pose estimation reported `45°–158°` tilt for a bolt standing head-down inside the recessed tray (tray rim occludes the hex head in side views), failing `observe_continuous_upright`.
2. **Remaining 6/9 camera standing-bolt physical failures**: initial/post-stage pick clearance or co-motion (`a4 1000`, `jm_07 1002`, `hv_09 1000/1002`), M30 transport (`hv_09 1001`), and short-bolt head/tip sign ambiguity after staging (`jm_07 1000`).
3. **Remaining 5/42 camera nut physical/symbolic gaps**: `w_26 1001` (phys=False, sym=True on GPU; phys=True, sym=True on CPU), `w_50 1000` (`no clearance-feasible grasp yaw`), `w_50 1002` (phys=True, post-release pocket occlusion `sym=False`), `w_46 1001` (`AtTable` missing after failed pick), `nc_f3 1001` (missing `FitsSeat`/`OrderReady` on second nut while holding first), `nc_f3 1002` (`topple_edge_nut: push approach failed`).

---

## Occluded bolt perception, active wrist observation, M30 bolt & nut edge-case fixes (`5b007c0` -> `83f895d`)

### 1. Root causes and general fixes across Items 1–4
1. **Item 1 — Upright bolts in recessed tray (`brain/perception/joint_multicam_fusion.py`, `joint_pose.py`, `pose_distribution.py`, `brain/symskill/hybrid.py`, `observed_scene.py`)**:
   - **Stepped CAD Z-buffer occluder**: replaced the single convex-hull `raster_occluder` wall over the fixture tray with 5-box stepped CAD Z-buffer rasterization (`_fixture_cad_boxes`: pocket block, tray floor, 3 rim walls) so the open tray cavity stays unoccluded from oblique/overhead viewpoints while the rim walls still occlude the submerged hex head.
   - **Occlusion-aware multimodal posterior & covariance**: added `upright_down`/`upright_up` tabletop seeds for single-view bolts (`held_centre is None and len(views) == 1`), occlusion-fraction (`occ_frac > 0.15`) Birge-ratio covariance inflation in `_fit_mode` (measuring occlusion without zeroing residuals, avoiding zero-cost bias toward hidden poses), Law-of-Total-Variance covariance widening in `pose_distribution.calibrate_object()` when competing modes carry `>= 5%` weight, and `JointPose.estimate_prior_multiview(...)` scored by pure multi-view gradient data likelihood (`-fit.cost`) + CAD table non-penetration.
   - **Active wrist-camera observation in `observe_continuous_upright`**: added `_wrist_cam_to_tcp_cad()` (exact CAD `T_tcp_wristcam` extrinsic), `_bolt_posterior_needs_axis_observation()`, and `observe_bolt_axis_with_wrist()` choosing oblique viewpoints by expected Fisher information gain about the bolt axis, gated by IK + `robot_limits_ok` + `mujoco_fixture_robot_penetration == 0` + `_joint_path_chance_clearance`. Certified upright via mode posterior (`upright_mode_weight >= 0.80`, `tilt <= UPRIGHT_TILT_RAD`, local std `<= 35°` accounting for `measurement.json`'s `6.52×` `bolt/3` tail multiplier) and refused to declare fallen while `sigma_post > 15°`.
2. **Item 2 — M30 bolt pick/transport (`brain/symskill/hybrid.py`, `observed_scene.py`)**:
   - Added fixture-only `chance_swept_fixture_clearance(..., table_plane=None)` precheck for pitched picks (`pitch_deg > 0`) in `bolt_grasp_candidates` and stage selection (`ch_pick30`).
   - Computed stage `place_z` from the lowest held CAD vertex + `ch_pl` check, restricted bolt `pad_contact_part_width` to gripped hex-head vertices (fixing leaning M30 `81.5 mm -> 44.5 mm`), added gripped-head pendulum co-motion in `verify_grasp_co_motion`, sorted `_merge_support_duplicates` by `(-round(weight, 6), rot_cov_trace)` so higher-precision `held_net` beats ambiguous side-view `held_modes` on ties, propagated re-resolved `part` IDs after staging, and marked lifted tracks `ever_table = False` in `_instance_tracks` so lifted parts do not resurrect as stale table ghosts.
3. **Item 3 — Short-bolt head/tip ambiguity after staging (`brain/symskill/hybrid.py`)**:
   - Added explicit antipodal head/tip ambiguity detection in `pick_flat_bolt_head` (`competing_weight >= 0.15` and `dot(a0, a1) < -0.5`) that invokes `observe_bolt_axis_with_wrist` with `("direct", T0)` / `("flip", T_flip)` seeds and re-resolves the bolt track ID.
4. **Item 4 — Remaining nut edge cases (`brain/symskill/hybrid.py`, `observed_scene.py`)**:
   - `w_50 1000`: cleared `_excluded_pick_yaws` after successful `observe_table_part` or `topple_edge_nut` and invalidated table cache in `observe_table_part`.
   - `w_50 1002`: added active post-release pocket inspection in `seat_nut_pocket` when the nut is occluded/stale after release while keeping strict `release_diag["tilt"] <= tilt_limit`.
   - `w_46 1001`: extended `open_gripper_for_regrasp` settling/mid-air wait.
   - `nc_f3 1001`: added held-part subgoal seating in `_run_control` when `plan()` fails while holding a goal part whose arm temporarily occludes another table part, plus 2-frame settle wait on `not p`.
   - `nc_f3 1002`: added chance-filtered 2-segment `(sign, 180°-flip, standoff)` push search in `topple_edge_nut` with clearance-positive fallback, and fixed numpy tuple membership crash (`c not in opp` -> sign-predicate partition in `83f895d`).

### 2. Full 17-case × 3-seed evaluation at `83f895d` (180 s cap, `/tmp/full17_83f895d`)
Camera column runs `--perception-fed --perturb-cameras` (`RC_SAFETY_STOP=enforce`, max 3 concurrent workers, online Track E localisation only, zero simulator truth at runtime).

| Case | Oracle (3 seeds) | Oracle mean sim / wall (s) | Perturbed Camera (3 seeds) | Cam mean sim / wall (s) | Left err 0→F (mm) | Right err 0→F (mm) | Plane err 0→F (mm) | Discovery (FP) | Binding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hv_05_nut_m36_pocket` | 3/3 (100%) | 25.1 / 18.1 | 3/3 phys, 3/3 sym | 34.2 / 137.5 | 1.74→1.10 | 2.05→1.14 | 0.32→0.13 | 7/7 (0) | 3/3 |
| `on_02_far_nut_to_pocket` | 3/3 (100%) | 24.8 / 17.1 | 3/3 phys, 3/3 sym | 36.1 / 151.0 | 1.80→1.49 | 2.38→1.51 | 0.37→0.31 | 10/10 (0) | 3/3 |
| `gp_04_mid_nut_pocket_2decoys` | 3/3 (100%) | 24.7 / 18.7 | 3/3 phys, 3/3 sym | 28.3 / 121.8 | 2.13→1.38 | 2.92→1.29 | 0.52→0.28 | 13/13 (0) | 3/3 |
| `a4_bolt_standing_in_tray` | 3/3 (100%) | 33.7 / 28.1 | 1/3 phys, 1/3 sym | 45.3 / 177.9 | 1.72→0.81 | 1.49→0.75 | 0.22→0.12 | 7/7 (0) | 3/3 |
| `w_26_ord_two_nuts_pockets` | 3/3 (100%) | 51.0 / 34.0 | 2/3 phys, 3/3 sym | 71.6 / 226.0 | 1.51→1.32 | 1.97→0.93 | 0.23→0.17 | 12/13 (1) | 6/6 |
| `nc_f3_two_nuts_on_edge_pockets` | 3/3 (100%) | 56.1 / 32.5 | 3/3 phys, 3/3 sym | 72.8 / 254.4 | 2.36→1.32 | 3.06→0.61 | 0.55→0.28 | 9/10 (2) | 5/6 |
| `nc_a2_large_nut_then_small_nut` | 3/3 (100%) | 42.8 / 30.9 | 3/3 phys, 3/3 sym | 77.9 / 305.6 | 1.72→1.29 | 2.20→1.12 | 0.29→0.31 | 9/10 (1) | 6/6 |
| `jm_07_short_bolt_stand_tray` | 3/3 (100%) | 30.2 / 27.3 | 1/3 phys, 0/3 sym | 27.7 / 132.2 | 1.86→1.48 | 1.93→1.40 | 0.39→0.32 | 10/10 (0) | 3/3 |
| `nc_f1_nut_m24_on_edge_pocket` | 3/3 (100%) | 30.2 / 20.8 | 2/3 phys, 2/3 sym | 89.8 / 410.8 | 1.80→1.18 | 1.95→0.99 | 0.34→0.19 | 7/7 (0) | 3/3 |
| `w_46_near_tray_nut_pocket` | 3/3 (100%) | 31.4 / 23.7 | 3/3 phys, 2/3 sym | 72.9 / 279.8 | 1.50→1.04 | 2.08→1.30 | 0.23→0.14 | 10/10 (0) | 3/3 |
| `hv_09_bolt_m30_stand_tray` | 3/3 (100%) | 31.8 / 30.5 | 0/3 phys, 0/3 sym | 8.3 / 92.7 | 1.76→1.70 | 1.57→1.13 | 0.20→0.19 | 6/7 (1) | 3/3 |
| `w_50_near_robot_nut_pocket` | 3/3 (100%) | 30.4 / 23.5 | 3/3 phys, 3/3 sym | 34.8 / 159.6 | 1.27→0.86 | 1.93→0.86 | 0.15→0.21 | 8/10 (1) | 3/3 |
| `hv_17_nut_m30_pocket_decoy` | 3/3 (100%) | 24.7 / 19.5 | 3/3 phys, 3/3 sym | 36.5 / 172.3 | 2.32→1.45 | 2.92→0.94 | 0.64→0.24 | 10/10 (0) | 3/3 |
| `hv_18_nut_m24_pocket_2decoys` | 3/3 (100%) | 25.3 / 20.9 | 3/3 phys, 3/3 sym | 31.4 / 131.4 | 2.37→1.63 | 2.66→1.71 | 0.56→0.19 | 13/13 (0) | 3/3 |
| `w_07_n36_on_edge_pocket` | 3/3 (100%) | 31.4 / 21.7 | 3/3 phys, 3/3 sym | 41.4 / 180.4 | 1.53→1.13 | 1.66→0.90 | 0.22→0.17 | 7/7 (1) | 3/3 |
| `b3_two_nuts_to_pockets` | 3/3 (100%) | 42.8 / 32.3 | 2/3 phys, 2/3 sym | 67.7 / 273.3 | 1.28→0.92 | 1.82→0.70 | 0.34→0.20 | 10/10 (0) | 6/6 |
| `nc_f2_nut_m30_on_edge_pocket` | 3/3 (100%) | 32.9 / 20.6 | 3/3 phys, 3/3 sym | 35.6 / 162.4 | 1.41→1.21 | 2.15→0.85 | 0.32→0.19 | 7/7 (0) | 3/3 |
| **Total** | **51/51 (100.0%), 17/17** | — | **41/51 phys (80.4%), 40/51 sym (78.4%), 16/17 ≥ 1/3** | — | **1.68→1.22 med (3.19→2.49 max)** | **2.11→0.97 med (4.38→2.11 max)** | **0.28→0.17 med (1.02→0.76 max)** | **155/161 (96.3%), 7 FP (95.7% prec)** | **62/63 (98.4%)** |

- **Sub-breakdowns (`c98113f` → `83f895d`)**:
  - **Nuts only (14 cases × 3 seeds = 42)**: Oracle **42/42 (100%)**; Perturbed Camera **39/42 physical (92.9%) / 39/42 symbolic (92.9%)** (up from 37/42 = 88.1% phys/sym; 12/14 nut cases at 3/3 phys, 10/14 at 3/3 phys & sym).
  - **All 5 targeted nut edge cases improved**: `w_50` `2/3 phys, 1/3 sym → 3/3 phys & sym`; `nc_f3` `1/3 → 3/3 phys & sym`; `w_46` `2/3 → 3/3 phys` (`w_46 1001` seated physically, failed symbolic re-pick loop after pocket occlusion).
  - **Standing bolts (3 cases × 3 seeds = 9)**: Oracle **9/9 (100%)**; Perturbed Camera broke through `0/9 → 1/9` full `(phys=True, sym=True)` (`a4 1002` certified upright via active wrist observation + stepped CAD occluder), `2/9` physical (`a4 1002`, `jm_07 1001`).
  - **Continuous localisation (51 perturbed-camera episodes, `51.0 → 66.5` mean frames)**: Left median `1.68 → 1.22 mm` (`0.131° → 0.100°`), Right median `2.11 → 0.97 mm` (`0.112° → 0.075°`), Table plane median `0.28 → 0.17 mm` (`0.098° → 0.078°`).
  - **Safety / stability**: 0 protective stops, 0 timeouts, 1 crash (`hv_09 1001`: `KeyError: 'length'` in `flat_bolt_head_target` after post-staging track class flickered to non-bolt).
  - **Tests**: `PYTHONPATH=. RC_SAFETY_STOP=enforce uv run pytest -q tests/symskill` -> **188 passed, 0 failed** (including the full `brain/` AST truth-leak guard and 6 new regression tests).

### 3. Remaining open items at `83f895d`
1. **`hv_09 1001` post-staging class-flicker crash**: `flat_bolt_head_target` reads `PARTS[mid]["length"]` without falling back to `self._bound_classes.get(part)` / checking bolt class when a freshly staged track flickers to a non-bolt class.
2. **Remaining standing-bolt physical/symbolic gaps (8/9 camera)**:
   - `a4 1000`, `jm_07 1000`: `no reachable chance-feasible tray release pose` (initial pitch/staging clearance with perturbed side cameras).
   - `jm_07 1002`, `hv_09 1000/1002`: `pick failed` (initial M30/short-bolt pick clearance or co-motion).
   - `a4 1001`, `jm_07 1001`: `continuous upright observation failed` (`a4 1001` released at 44 mm offset and settled outside upright tolerance; `jm_07 1001` physically upright `ok=True`, wrist observation still had wide multimodal axis variance).
3. **Remaining 3/42 camera nut misses (phys) / 3/42 (sym)**: `w_26 1001` (`ok=False, sym=True` on GPU; `ok=True, sym=True` on CPU), `w_46 1001` (`ok=True, sym=False`, post-seat re-pick loop), `nc_f1 1002` (180 s budget exhausted after retries), `b3 1000` (`same motion geometry already failed`).

---

## Deterministic 6-DoF on-edge nut grasp-and-reorient & `topple_edge_nut` deletion (`31e8c9c`)

### 1. Design & Implementation (`brain/symskill/hybrid.py`, `tests/symskill/test_hybrid.py`, `tests/symskill/test_hybrid_mujoco.py`)
- **Unified edge-nut planner (`plan_edge_nut_grasp` + `grasp_reorient_edge_nut`)**:
  - Jointly evaluates BOTH grasp families — **opposite hex flats** (`width = across_flats`, non-resting flat pairs `k ∈ {0,1,2}` at approach pitches `alpha ∈ {0°, ±10°, ±20°, ±30°, ±35°}` with exact pull-back above the estimated table plane and CAD flat overlap `ov_z >= max(4.5 mm, 0.13 * af)`) and **end faces** (`width = thickness`, `tool_x = ±a_h`) — against BOTH post-grasp strategies:
    - **(a) `direct_seat`**: lift, rotate wrist using the held in-hand pose estimate so the nut hole axis is vertical, and seat directly into the pocket (`DirectEdgeGraspPreferred` -> `grasp_reorient_edge_nut_direct` -> `seat_nut_pocket`);
    - **(b) `place_flat`**: lift, rotate wrist so the nut axis is vertical (pitching `end_faces` `25°–35°` with wrist camera up so the gripper body clears the table inside gravity's `59°` flat-face stability cone, plus clear-table release height offsets), release flat on the tabletop, then standard `pick_flat_nut` -> `seat_nut_pocket`.
  - Every candidate is gated by exact IK reachability, joint limits (`|q[2]| <= 2.45`), zero perceived-scene MuJoCo penetration, and the `CHANCE_COLLISION_EPS = 1e-3` swept-CAD chance constraint under the perceived pose posterior. One unified expected-cost model selects the grasp mode and `(a)` vs `(b)` strategy.
- **Generalized 3D pocket seating (`_nut_seating_rotations_from_rel`, `seat_release_motion`, `seat_nut_pocket`)**:
  - Searches all 12 D6-equivalent vertical-axis pocket rotations for tilted `hex_flats` grasps (`|rel[2,2]| <= 0.92`), retreats straight up via `move_to_q_checked(q_high, rel_cmd)` without sweeping sideways across the pocket rim, and checks non-adjacent robot self-collisions (`mujoco_fixture_robot_penetration(..., check_self=True)`) along joint-path waypoints `s ∈ {0.2, 0.4, 0.6, 0.8, 1.0}`.
- **Perceived tabletop-flat manifold projection & OOD `held_net` guard**:
  - `_project_on_edge_nut_to_table_manifold(R_nut, n_hat)` projects perceived edge-resting nuts onto the gravity-stable flat-on-table manifold using the estimated table normal `n_hat`, removing out-of-plane camera pitch noise from grasp/reorient transforms and pricing large raw visual residuals (`> 10.3°`) into `direct_seat`'s expected cost so ambiguous poses automatically select `place_flat`.
  - `update_grasp_tracking` / `verify_grasp_co_motion` flag flat-trained `held_net` OOD predictions (`ood_held_nut_ori`) on edge-grasped nuts (`|pre_closure_rel[2,2]| < 0.85`), preserving the accurate pre-closure orientation while still verifying rigid 3D lift co-motion, support separation, and aperture consistency.
- **`topple_edge_nut` deleted**: removed `topple_edge_nut` and `open_after_failed_push` completely from `SCHEMAS`, `make_operators()`, `HybridExecutor`, `HybridSymbolicExecutor`, and `tests/symskill/test_hybrid.py`.

### 2. Full 14-case × 3-seed on-edge nut acceptance table at `31e8c9c` vs `83f895d` (180 s cap, `/tmp/edge_nut_31e8c9c`)
All runs use `RC_SAFETY_STOP=enforce`, 180 s cap, max 3 workers, online Track E localisation only, zero simulator ground truth at runtime.

| Case | `83f895d` Oracle (mean s) | `31e8c9c` Oracle (mean s) | `83f895d` Cam (phys / sym, mean s) | `31e8c9c` Cam (phys / sym, mean s) | `31e8c9c` Cam edge strategies (`ok`) |
|---|---:|---:|---:|---:|---|
| `hv_05_nut_m36_pocket` | 3/3 (25.1) | **3/3** (23.4) | 3/3 / 3/3 (34.2) | **3/3 / 3/3** (33.1) | 1× `hex_flats direct_seat` |
| `on_02_far_nut_to_pocket` | 3/3 (24.8) | **3/3** (23.2) | 3/3 / 3/3 (36.1) | **3/3 / 3/3** (34.3) | 1× `hex_flats direct_seat` |
| `gp_04_mid_nut_pocket_2decoys` | 3/3 (24.7) | **3/3** (25.2) | 3/3 / 3/3 (28.3) | 2/3 / 3/3 (26.8) | 1× `hex_flats direct_seat` |
| `w_26_ord_two_nuts_pockets` | 3/3 (51.0) | **3/3** (52.4) | 2/3 / 3/3 (71.6) | 2/3 / 2/3 (108.8) | 3× `hex_flats direct_seat` |
| `nc_f3_two_nuts_on_edge_pockets` | 3/3 (56.1) | **3/3** (49.9) | 3/3 / 3/3 (72.8) | 2/3 / 3/3 (71.3) | 6× `hex_flats direct_seat` |
| `nc_a2_large_nut_then_small_nut` | 3/3 (42.8) | **3/3** (41.8) | 3/3 / 3/3 (77.9) | 2/3 / 3/3 (54.3) | 2× `hex_flats direct_seat` |
| `nc_f1_nut_m24_on_edge_pocket` | 3/3 (30.2) | **3/3** (24.9) | 2/3 / 2/3 (89.8) | **3/3 / 3/3** (47.3) | 2× `hex_flats direct_seat`, 1× `end_faces place_flat` |
| `w_46_near_tray_nut_pocket` | 3/3 (31.4) | **3/3** (25.5) | 3/3 / 2/3 (72.9) | **3/3 / 3/3** (52.1) | 2× `hex_flats direct_seat`, 1× `end_faces place_flat` |
| `w_50_near_robot_nut_pocket` | 3/3 (30.4) | **3/3** (26.6) | 3/3 / 3/3 (34.8) | 2/3 / 3/3 (42.3) | 3× `hex_flats direct_seat` |
| `hv_17_nut_m30_pocket_decoy` | 3/3 (24.7) | **3/3** (25.2) | 3/3 / 3/3 (36.5) | **3/3 / 3/3** (32.0) | 1× `hex_flats direct_seat` |
| `hv_18_nut_m24_pocket_2decoys` | 3/3 (25.3) | **3/3** (23.7) | 3/3 / 3/3 (31.4) | **3/3 / 3/3** (26.4) | 1× `hex_flats direct_seat` |
| `w_07_n36_on_edge_pocket` | 3/3 (31.4) | **3/3** (28.3) | 3/3 / 3/3 (41.4) | **3/3 / 3/3** (36.3) | 3× `hex_flats direct_seat` |
| `b3_two_nuts_to_pockets` | 3/3 (42.8) | **3/3** (41.1) | 2/3 / 2/3 (67.7) | **3/3 / 3/3** (62.9) | 1× `hex_flats direct_seat` |
| `nc_f2_nut_m30_on_edge_pocket` | 3/3 (32.9) | **3/3** (32.4) | 3/3 / 3/3 (35.6) | **3/3 / 3/3** (45.3) | 3× `hex_flats direct_seat` |
| **Total (14 × 3 = 42)** | **42/42 (100%) (34.5 s)** | **42/42 (100%) (31.7 s)** | **39/42 (92.9%) phys, 39/42 (92.9%) sym (52.2 s)** | **37/42 (88.1%) phys, 41/42 (97.6%) sym (48.1 s)** | **30 `hex_flats direct_seat`, 2 `end_faces place_flat`** |

- **Safety & tests**: **0 protective stops**, **0 crashes**, **0 timeouts** across all 84 episodes; `PYTHONPATH=. RC_SAFETY_STOP=enforce uv run pytest -q tests/symskill` -> **190 passed, 0 failed** (including full `brain/` AST truth-leak guard and MuJoCo regressions).
- **Did the cost model ever prefer `topple_edge_nut`?**
  - **Oracle**: **0 / 32** edge-nut plans exceeded `topple_reference_cost = 36.1 s` (all 32 selected `('hex_flats', 'direct_seat')` at `13.5–17.5 s`).
  - **Perturbed camera**: **42 / 43** edge-nut plans strictly beat `topple_reference_cost = 36.1 s` (`34` `hex_flats direct_seat`, `7` `end_faces place_flat`, `1` `hex_flats place_flat`). The single outlier (`nc_a2 1002`, `expected_cost = 147.1 s`) occurred because raw visual orientation residual (`35.5°`) penalized `direct_seat` while all 4 tabletop `drop_spots` for that candidate were blocked by clutter/IK — a drop-spot search gap, not a genuine topple preference. `topple_edge_nut` is deleted.
- **Improvements vs `83f895d`**:
  - All 4 prior `83f895d` nut failures fixed: `nc_f1 1002` (`2/3 → 3/3`, `89.8 → 47.3 s`), `w_46 1001` (`2/3 sym → 3/3 phys & sym`, `72.9 → 52.1 s`), `b3 1000` (`2/3 → 3/3`, `67.7 → 62.9 s`), and `w_26 1001` (`phys=False → phys=True`).
  - Mean episode sim time dropped **34.5 → 31.7 s** (oracle) and **52.2 → 48.1 s** (perturbed camera); symbolic success rose **39/42 (92.9%) → 41/42 (97.6%)**.
- **Remaining 5 perturbed-camera nut misses at `31e8c9c`**:
  - 4 direct-seat pocket-rim lip catches (`gp_04 1000`, `nc_f3 1002`, `nc_a2 1002`, `w_50 1000`; all `phys=False, sym=True`) where `post_observe_occluded_pocket` accepted an unobserved pocket after tilted direct release caught the chamfer;
  - 1 `w_26 1000` (`phys=False, sym=False`, 180 s): `seat alignment failed: joint path robot/self penetration` (self-collision waypoint check prevented a protective stop without an alternate IK branch before budget).

---

## Elegance Cleanup (`701d80f` -> `505403b`)

### 1. Audit C10 Items Status (1–9)
1. **Fixed (`joint_multicam_fusion.py:330`, `joint_pose.py:822`, `observed_scene.py:103`)**: Deleted `estimate_prior_multiview`, `set_active_observation_prior` / `clear_active_observation_prior`, forced `class_prob = 1.0`, zero `shared_jacobian`, `4/636/356` bounds, `0.05 rad` pruning, `4*score` clipping, and `0.16 m` replacement. Active wrist views now feed into the ONE unified `JointPose.estimate` posterior alongside side cameras using image-dimension bounds `(radius + 1)`, continuous calibration-derived occluder visibility (`expit((d_occ - z_s) / sigma_depth)`), exact shared camera/plane Jacobians, and CAD ray-depth rasterization.
2. **Fixed (`hybrid.py:3094` / `seat_nut_pocket`)**: Replaced absence inference, `+2.5 mm / +0.04 rad` slack, `0.08 m` stale gate, `gripper >= 0.8`, and `+0.24 m` inspection standoff with 64-point Halton QMC Gaussian integration over exact CAD seat tolerances (`_halton_normal_samples`), chi-square kinematic association (`chi2_0.999`), CAD-derived pocket visibility Bayes update, optics-derived inspection standoff, and expected-cost `{accept, inspect, recover}` decision.
3. **Fixed (`hybrid.py:3367`, `3896`)**: Replaced hand-set `8° / 0.10 / 0.15 / -0.5` ambiguity gates, `80`-point hand-picked view grid, `150/120 mm` proximity rebinds, and separate `0.80 / 35° / 45° / 15° / 1.5 s / 6 s` upright/fallen branches with full-mixture 64-point QMC posterior event probabilities (`_bolt_axis_event_probabilities`, never defaulting to certainty when covariance is missing under a camera provider), Mahalanobis track association (`_associate_bolt_track`), calibrated-optics/CAD-ray expected-cost view selection (`observe_bolt_axis_with_wrist`), and chi-square velocity settling (`observe_continuous_upright`).
4. **Fixed (`hybrid.py:3167`)**: `topple_edge_nut` and all push geometry / retry ladders / sign alternation / clearance-only fallbacks are deleted (`31e8c9c`).
5. **Fixed (`joint_pose.py:806`, `pose_distribution.py:262`)**: Removed the `occ_frac > 0.15` hard switch (replaced with continuous `1 + occ_frac * max(0, chi2_red - 1)`), removed `len(views) == 1` gating on upright bolt seeds, and removed the `second_weight >= 0.05` / `wm <= 1e-9` switches in `pose_distribution.calibrate_object` (always marginalises the full mixture).
6. **Fixed (remaining literals in `audit_C10/literals.txt`)**: Replaced bolt-only `pad_contact_part_width` margins and pendulum `25/12/15 mm` fallback with compiled pad CAD (`pad_centre_local` + `pad_box_collision_data`), replaced `open_gripper_for_regrasp` `range(2) / 0.055 / 0.35` settle loop with gravity free-fall kinematics, removed unused `wrist_moved >= 0.12`, unified `bolt_grasp_candidates` pitch checks with `table_plane=tplane_p`, replaced `0.8/0.96` basis cutoffs with least-aligned Cartesian basis, unified `observed_scene.py` contact reach from CAD jaw span, and folded `observe_table_part` double wait into one.
   - **Literals count before/after (`audit_C10/literals.txt`, 434 lines)**: **434 → 179** surviving verbatim (**-255 lines, -58.8%**): `joint_multicam_fusion.py` `75 → 54` (100% CAD `fixture_v3.json` boxes/topology), `joint_pose.py` `80 → 13` (structural indexing/math), `pose_distribution.py` `11 → 8` (structural), `observed_scene.py` `15 → 4` (structural), `hybrid.py` `253 → 100`. Zero hand-set thresholds survive in all 4 perception/scene modules.
7. **Partially fixed (`hybrid.py:3343`, `hv_09` `KeyError: 'length'`)**: Added `_resolve_bolt_class_posterior` carrying the bound class posterior through staging and `flat_bolt_head_target` -> **`hv_09` now has 0 crashes** (verified across all 3 seeds). However, `bolt_grasp_candidates` (`hybrid.py:4540`, `predict_upright_tray_feasible`) still reads `mid_b = poses_now[part][0]` directly, which hit `KeyError: 'length'` once on `jm_07 1001` — flagged as remaining.
8. **Fixed (`goal_binding.py:96`, `scripts/symskill_hybrid_eval.py`)**: Enforced stripped `InstructionSpec` / `InstructionGoalRelation` boundary (text + `(seat, pose)` semantics + `ordered` only); `goal_binding.py` no longer reads `getattr(task, "goals", ())` or raw task objects, and `scripts/symskill_hybrid_eval.py` no longer passes `env.task.ordered` or raw `task`. All seat poses come strictly from the perceived fixture pose + static CAD.
9. **Fixed (AST truth-leak guard, `tests/symskill/test_hybrid.py`)**: Extended `violations()` to reject dynamic `getattr`, `operator.attrgetter`, and `__dict__[...]` for forbidden attributes, extended `sim_interface.py` scanning to ALL inherited `EngineAdapter` methods (excluding oracle-only `truth`/`scene`), and added explicit injection-proof unit tests for both dynamic `getattr` and inherited `EngineAdapter.target`.
- **Tests**: `PYTHONPATH=. RC_SAFETY_STOP=enforce uv run pytest -q tests/symskill` -> **193 passed, 0 failed**.

### 2. Full 17-case × 3-seed evaluation at `505403b` vs `ebceb7f` (180 s cap, `/tmp/full17_505403b`)
All runs use `RC_SAFETY_STOP=enforce`, 180 s cap, max 3 workers, online Track E localisation only, zero simulator ground truth at runtime.

| Case | `ebceb7f` Oracle (sim s) | `505403b` Oracle (sim s) | `ebceb7f` Cam (phys / sym, sim s) | `505403b` Cam (phys / sym, sim s) |
|---|---:|---:|---:|---:|
| `hv_05_nut_m36_pocket` | 3/3 (25.1) | **3/3** (23.4) | 3/3 / 3/3 (34.2) | **3/3 / 3/3** (32.5) |
| `on_02_far_nut_to_pocket` | 3/3 (24.8) | **3/3** (23.2) | 3/3 / 3/3 (36.1) | **3/3 / 3/3** (35.8) |
| `gp_04_mid_nut_pocket_2decoys` | 3/3 (24.7) | **3/3** (25.2) | 3/3 / 3/3 (28.3) | 2/3 / 2/3 (39.0) |
| `a4_bolt_standing_in_tray` | 3/3 (33.7) | **3/3** (33.7) | 1/3 / 1/3 (45.3) | 0/3 / 0/3 (43.0) |
| `w_26_ord_two_nuts_pockets` | 3/3 (51.0) | **3/3** (52.4) | 2/3 / 3/3 (71.6) | **3/3** / 2/3 (96.9) |
| `nc_f3_two_nuts_on_edge_pockets` | 3/3 (56.1) | **3/3** (49.9) | 3/3 / 3/3 (72.8) | 2/3 / 2/3 (125.7) |
| `nc_a2_large_nut_then_small_nut` | 3/3 (42.8) | **3/3** (41.8) | 3/3 / 3/3 (77.9) | 2/3 / 3/3 (91.0) |
| `jm_07_short_bolt_stand_tray` | 3/3 (30.2) | **3/3** (30.2) | 1/3 / 0/3 (27.7) | 0/3 / 0/3 (33.5) |
| `nc_f1_nut_m24_on_edge_pocket` | 3/3 (30.2) | **3/3** (24.9) | 2/3 / 2/3 (89.8) | **3/3 / 3/3** (31.5) |
| `w_46_near_tray_nut_pocket` | 3/3 (31.4) | **3/3** (25.5) | 3/3 / 2/3 (72.9) | **3/3 / 3/3** (45.2) |
| `hv_09_bolt_m30_stand_tray` | 3/3 (31.8) | **3/3** (31.8) | 0/3 / 0/3 (8.3) | 0/3 / 0/3 (11.0) |
| `w_50_near_robot_nut_pocket` | 3/3 (30.4) | **3/3** (26.6) | 3/3 / 3/3 (34.8) | 2/3 / 3/3 (41.8) |
| `hv_17_nut_m30_pocket_decoy` | 3/3 (24.7) | **3/3** (25.2) | 3/3 / 3/3 (36.5) | 2/3 / 2/3 (58.8) |
| `hv_18_nut_m24_pocket_2decoys` | 3/3 (25.3) | **3/3** (23.7) | 3/3 / 3/3 (31.4) | **3/3 / 3/3** (25.5) |
| `w_07_n36_on_edge_pocket` | 3/3 (31.4) | **3/3** (28.3) | 3/3 / 3/3 (41.4) | 2/3 / 3/3 (37.3) |
| `b3_two_nuts_to_pockets` | 3/3 (42.8) | **3/3** (41.1) | 2/3 / 2/3 (67.7) | 2/3 / 2/3 (90.7) |
| `nc_f2_nut_m30_on_edge_pocket` | 3/3 (32.9) | **3/3** (32.4) | 3/3 / 3/3 (35.6) | **3/3** / 2/3 (46.8) |
| **Total (17 × 3 = 51)** | **51/51 (100%)** | **51/51 (100%) (31.7 s)** | **41/51 (80.4%) phys, 40/51 (78.4%) sym** | **35/51 (68.6%) phys, 36/51 (70.6%) sym** |

- **Sub-breakdowns at `505403b`**:
  - **Nuts (42)**: Oracle **42/42 (100%)**; Perturbed Camera **35/42 (83.3%) phys, 36/42 (85.7%) sym** (32/42 both; **0 protective stops**, **0 crashes**; `w_26` 3/3 phys, `nc_f1` 3/3, `w_46` 3/3, `hv_05` 3/3, `on_02` 3/3, `hv_18` 3/3, `nc_f2` 3/3 phys).
  - **Standing bolts (9)**: Oracle **9/9 (100%)**; Perturbed Camera **0/9 phys, 0/9 sym** (1 crash on `jm_07 1001` in `bolt_grasp_candidates:4540`, 0 crashes on `hv_09`). Removing `estimate_prior_multiview` + unifying `bolt_grasp_candidates` with `table_plane=tplane_p` + full mixture covariance widening made bolt pick/staging/upright certification genuinely stricter under perturbed cameras.
  - **Localisation & discovery (51 camera episodes)**: Left median `1.68 → 1.21 mm`, Right median `2.11 → 1.12 mm`, Table plane median `0.28 → 0.16 mm`; Discovery `155/161 (96.3%)`, `7 FP`; Binding `62/63 (98.4%)`; **0 protective stops** across all 102 episodes.

---

## Calibration & Belief=Physics Pass (`895cc49` -> `58a5f97`, reverted `d6bd32d`)

### 1. Root-Cause Attribution of `505403b` Regressions & Mismatches (vs `31e8c9c` / `ebceb7f`)
1. **Unified Estimator (`joint_pose.py:608–646`)**:
   - `m.occluder` renders the MuJoCo tabletop depth (`d_occ > 0` everywhere on the table). Applying two-sided `w_vis = expit((d_occ - z_s) / sigma_depth)` attenuated unoccluded tabletop parts (`z_s <= d_occ`) by ~40% and inflated Birge covariance.
   - Adding unassigned `wrist` views per-seed (`if not np.all(in_frame): continue`) gave flat vs on-edge orientation seeds different view counts and incomparable `log_mass`, causing `flat ↔ on_edge` flips at `t = 0` (`gp_04 1002`, `nc_a2 1000`, `hv_17 1002`) and slowdowns.
   - **Fix (`895cc49`)**: Select `contour_views` once per object (equal support across all orientation seeds, adding unassigned `wrist` only for close, centered, unoccluded active views) and use `C^0`-continuous one-sided visibility (`w_vis = 1.0` for `z_s <= d_occ`, `2 * expit((d_occ - z_s) / sigma_depth)` for `z_s > d_occ`).
2. **Tail-Inflated Covariance & Occluded Held Covariance (`pose_distribution.py`, `hybrid.py`)**:
   - `calibrate_object` multiplies local covariance by the 99.9% conformal collision-tail multiplier from `measurement.json` (`nut`: `[18.53, 21.47]`; `bolt/3`: `[21.82, 55.54]`), crushing 1-sigma QMC event probabilities (`w_26 1000` `p_rel=0.062`, `nc_f2 1000` `p_rel=0.078`, `hv_17 1000` `p_rel=0.188`) and widening bolt upright uncertainty by 7.5×.
   - `relative_fixture_covariance` dropped `tr["attachment_covariance"]` whenever `part not in poses` (occluded above the fixture), and `clearance_pose_covariance` zeroed Z/roll/pitch (`[2, 3, 4]`), leaving `0.0` tilt uncertainty on occluded tilted releases (`nc_a2 1002`, `w_50 1000`, `w_07 1002`).
   - Empirical post-release visibility on the cyan fixture was `0/44` (seated) and `0/6` (rim-caught unseated), so hand-set `p_vis_out = 0.85/0.95` created a fake 6.3–19× Bayes boost from non-detection (`w_07 1002` `p_rel=0.297 -> p_seat=0.862`).
   - **Fix (`895cc49`, `58a5f97`)**: Added `pose_distribution.gaussian_covariance` (removing exact `measurement.json` `tail` while preserving `shared` calibration covariance and keeping full tail-calibrated covariance for `CHANCE_COLLISION_EPS=1e-3` collision checks); added full 6-DoF `de_tail=True` path in `relative_fixture_covariance` retaining `attachment_covariance` under occlusion + unobstructed pre-transport fixture covariance; added rigid-body drop-tilt lateral coupling `(R_d - I) @ [0, 0, -h_drop]`; replaced hand-set visibility with Beta(1,1) empirically smoothed fixture rates (`p_vis_in = 1/46`, `p_vis_out = 1/8`); tightened kinematic drop gate to `0.5 * af_m` with de-tailed 1-sigma covariances (`b3 1000`).
3. **`jm_07 1001` `KeyError: 'length'` & Bolt Clearance (`hybrid.py:4540`, `4597`)**:
   - Resolved bolt class posterior via `_resolve_bolt_class_posterior` in `bolt_grasp_candidates`, `_standing_bolt_target`, and `stand_bolt_in_tray` (**0 crashes** across all 102 episodes).
   - De-tailed bolt axis covariance in `_bolt_axis_event_probabilities`, `upright_axis_tolerance`, and `_associate_bolt_track`, and replaced discrete vertex-in-pad check in `verify_grasp_co_motion` with continuous pad-proximity weighting for wide `bolt_m30` hex heads.
   - Note on `d6bd32d` (reverted): substituting `pre_closure_cov_tool` for OOD edge-nut orientation increased FN from 5 -> 8 (`36/51 -> 33/51`) and restoring `table_plane=tplane_p` on `ch_desc_p` broke `a4 1002` without lifting `jm_07` (`0/3` on both), because `swept_fixture_clearance(..., table_plane=None)` falls back to nominal `z = 0` rather than skipping the table check. Cleanly reverted `d6bd32d` so `HEAD` matches the verified `58a5f97` calibration state (`pytest tests/symskill`: **197 passed, 0 failed**).

### 2. Full 17 × 3 Results (`58a5f97`, 180 s cap, `RC_SAFETY_STOP=enforce`, `/tmp/full17_58a5f97`)
- **Oracle (51)**: **51/51 (100.0%)** phys, **51/51** sym, **51/51** match (`FP=0, FN=0`), **0 stops**, **0 crashes**, mean 31.7 s.
- **Perturbed Camera (51)**: **36/51 (70.6%)** phys (`+1` vs `505403b`), **30/51** sym, **45/51 (88.2%)** belief=physics match (**`FP = 0`**, `FN = 6` vs `FP = 4, FN = 3` at `505403b`), **0 protective stops**, **0 crashes** (`1 -> 0`).
  - **Nuts (42)**: **35/42 (83.3%)** phys, `30/42` sym, `37/42` match (**`FP = 0`**, `FN = 5`); `gp_04` `2/3 -> 3/3 (3/3)`, `hv_17` `2/3 (eq 1/3) -> 3/3 (3/3)`, `w_26` `3/3 (eq 2/3) -> 3/3 (3/3)`, `b3` `2/3 -> 3/3` phys.
  - **Bolts (9)**: **1/9 (11.1%)** phys (`a4 1002` stood physically), `0/9` sym, `8/9` match (`FP = 0, FN = 1`), **0 crashes**.

### 3. `P(seated)` Reliability Calibration Table (Perturbed Camera, Scored Against Truth Offline)
Single-nut exact truth (`N = 29` final seat decisions on `58a5f97` vs `505403b`):

| `P(seated)` bin | `505403b` N / Mean P / Emp truth | `58a5f97` N / Mean P / Accept / Emp truth |
|---|---:|---:|
| `[0.00, 0.20)` | 0 | 0 |
| `[0.20, 0.50)` | 0 | 1 / 0.374 / 0.000 / 1.000 |
| `[0.50, 0.80)` | 2 / 0.669 / 1.000 | 3 / 0.624 / 0.000 / 1.000 |
| `[0.80, 0.95)` | 6 / 0.906 / 0.833 | 11 / 0.900 / **0.818** / **0.818** |
| `[0.95, 1.00]` | 21 / 0.989 / 0.905 | 14 / 0.988 / **1.000** / **1.000** |
| **Summary** | **ECE 0.099, Brier 0.105, FP 4** | **ECE 0.097, Brier 0.078 (-26%), FP 0** |

### 4. Exact Next Levers to Reach `>= 41/51`
1. **Separate `check_table: bool = True` in `swept_fixture_clearance` / `mujoco_fixture_robot_penetration`**: today `table_plane=None` silently falls back to nominal `z = 0` (blocking `jm_07` on a `-16.4 mm` table), while `table_plane=tplane_p` adds fixture-cov Z-margin to tabletop contact descents (forcing `a4 1002` to stage). Adding an explicit `check_table=False` fixture-only mode unlocks BOTH `a4` and `jm_07` pitched picks simultaneously.
2. **Parallel-jaw flat-contact conditioning in `update_grasp_covariance` (`ood_held_nut_ori`)**: OOD `held_net` rotation variance (`0.46–2.02 rad²`) currently drives all 5 remaining nut false-negatives (`b3 1000`, `w_46 1001`, `nc_f1 1000`, `nc_f2 1000`, `w_50 1002`) and `w_50 1000`/`w_46 1002` chance-release rejections; conditioning the 3-DoF rotation covariance on the closed parallel jaw-normal constraint (projecting out the 2 jaw-clamped tilt axes while retaining in-plane yaw variance) eliminates those 5 FN and recovers `w_50`/`w_46` without reintroducing FP.

---

## Final Pre-Merge Freeze (`65761e8`, Branch Frozen for Merge)

### 1. Experimental Outcomes (`23f4f24` and `b306ea6` vs `58a5f97`)
All runs: 17 × 3 = 51 oracle + 51 perturbed camera (102 episodes), 180 s episode cap, `RC_SAFETY_STOP=enforce`, `CHANCE_COLLISION_EPS=1e-3`, 3 concurrent workers.

| Commit | Oracle (51) | Camera Phys (51) | Camera Sym (51) | Belief=Phys Match | False Accepts (FP) | False Negatives (FN) | Stops / Crashes | Single-nut Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `58a5f97` (baseline) | 51/51 (100%, 31.7 s) | **36/51 (70.6%)** | **30/51** | **45/51 (88.2%)** | **0** | **6** | **0 / 0** | **0.0777 / 0.0973** |
| `23f4f24` (Student-t + jaw manifold) | 51/51 (100%, 31.7 s) | 20/51 (39.2%) | 30/51 | 39/51 (76.5%) | 11 | 1 | 0 / 0 | — |
| `b306ea6` (6-DoF $SE(3)/D_6$ mixture + jaw manifold) | 51/51 (100%, 31.7 s) | 33/51 (64.7%) | 26/51 | 38/51 (74.5%) | 3 | 10 | 1 (`nc_a2 1000` J3 `-160.001°`) / 0 | 0.1284 / 0.2047 |

- **`b306ea6` per-case camera breakdown (phys/3 [sym/3])**:
  - `a4` 0/3 [0/3], `b3` 3/3 [2/3] (FN: 1000), `gp_04` 3/3 [3/3], `hv_05` 3/3 [3/3], `hv_09` 0/3 [0/3], `hv_17` 3/3 [3/3], `hv_18` 3/3 [2/3] (FN: 1000), `jm_07` 0/3 [0/3], `nc_a2` 1/3 [1/3], `nc_f1` 2/3 [1/3] (FN: 1001), `nc_f2` 3/3 [0/3] (FN: 1000/1001/1002), `nc_f3` 1/3 [0/3] (FN: 1000), `on_02` 3/3 [2/3] (FN: 1000), `w_07` 2/3 [3/3] (FP: 1001), `w_26` 2/3 [2/3], `w_46` 2/3 [2/3] (FP: 1002, FN: 1000), `w_50` 2/3 [2/3] (FP: 1000, FN: 1001).
- **`b306ea6` `P(seated)` single-nut calibration (`n = 29`)**:
  - `[0.50, 0.80)`: `n = 8`, mean `P = 0.579`, emp `1.000`
  - `[0.80, 0.95)`: `n = 6`, mean `P = 0.881`, emp `0.500`
  - `[0.95, 1.00]`: `n = 15`, mean `P = 0.981`, emp `1.000`
  - Brier `0.1284`, ECE `0.2047`.

### 2. Freeze Decision (`65761e8`)
Per the orchestrator stopping rule (`freeze b306ea6 only if >= 36/51 with 0 false accepts; otherwise revert held-pose fusion to 58a5f97, keep table_plane-required and pad-table compliance from 23f4f24, run pytest suite only, no new table`):
- **Frozen commit**: `65761e8` (plus this handoff update).
- **Retained from `23f4f24`**:
  1. **`table_plane` required everywhere**: `_require_table_plane()` raises `TypeError` if `table_plane` is omitted or `None`; `table_plane_world()` raises `RuntimeError` if `sim.scene().table` is absent (zero nominal `z = 0` fallback anywhere, zero `check_table=False` mode switch). Enforced by `test_table_plane_required_everywhere_and_pad_contact_compliance` (runtime `TypeError` checks + AST call-site audit over `brain/symskill/hybrid.py` + `assert "check_table" not in src`).
  2. **Unified pair clearance with pad-table contact compliance**: `pad_table_compliance_m = GRASP_CONTACT_COMPRESSION_M` (`7.5 mm`) is applied strictly to `pads/fingertips <-> support table` during intended tabletop-contact bolt grasps (`0.0` for all unintended pairs including `pads <-> fixture` and `non-pad robot/camera geoms <-> table`).
  3. **Disjoint-seed visibility calibration**: Post-release pocket visibility rates in `seat_nut_pocket` refitted strictly on separate calibration seeds **`[200, 201, 202]`** across 6 representative nut tasks (`hv_05`, `on_02`, `gp_04`, `hv_17`, `w_07`, `nc_f2` = 18 perturbed-camera episodes in `/tmp/cal_seeds_200_202/`, completely disjoint from `measurement.json` `[2..58]` and evaluation `[1000..1002]`):
     - Side views: `0/14` seated detected -> `p_vis_in_side = 1/16` (`0.0625`); `0/5` unseated detected -> `p_vis_out_side = 1/7` (`0.1429`); unobserved `LR = 1.094x`.
     - Overhead wrist inspection: `0/5` seated detected -> `p_vis_in_wrist = 1/7` (`0.1429`); `0/4` unseated detected -> `p_vis_out_wrist = 1/6` (`0.1667`); unobserved `LR = 1.029x`.
- **Reverted to `58a5f97`**: held-pose fusion (`start_grasp_tracking`, `update_grasp_tracking`, `update_grasp_covariance`, `verify_grasp_co_motion`, and `ood_held_nut_ori` sample filtering in `seat_nut_pocket` / `grasp_reorient_edge_nut`).
- **Verification**: `PYTHONPATH=$PWD RC_SAFETY_STOP=enforce uv run pytest -q tests/symskill` -> **198 passed, 0 failed** (including hardened AST leak guard and `table_plane` AST guard).

### 3. Post-Merge Backlog
1. **Standing bolts (`a4`, `hv_09`, `jm_07`)**: `pad_table_compliance_m` unlocked initial tabletop picks and staging on `jm_07` (`1000`, `1001`) and `a4`, exposing the next blocker: `pick_after_stage` fails with `no fresh observation after verification lift` even though `poses_after` sees the lifted bolt (`_posterior_part_measurement(..., prefer_hand=True)` finds no `"hand"` mode after `stage_regrasp` re-associates to a new track ID).
2. **Held-nut OOD orientation fusion**: Replace `ood_held_nut_ori` with a proper training/calibration fix in `held_net` (include on-edge hex-flat grasps in the held-nut network's training distribution and calibrated variance) rather than filtering flat-trained predictions downstream in `hybrid.py`.
3. **Pocket visibility**: Train or extend keypoint/contour detection to observe nuts resting on the cyan fixture rim so post-release inspection provides strong discriminative evidence rather than relying primarily on release dynamics.







