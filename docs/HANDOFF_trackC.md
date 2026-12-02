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
