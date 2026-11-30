# Evals

One suite, one runner and one results format for every system we test. Read `docs/EVALS_COORDINATION.md`
before every push.

## The suite

101 coverage tasks, drawn from the published task families, in the official `rc_engine` task schema, under `evals/tasks/packs/`.
They cover the published task space and eval-scene robustness; they are not a guess of the judged hidden tasks. Each pack folder mounts like the judged hidden set
(`visibility: "hidden"`, wire ids 1 to 4), so mount one pack at a time. `evals/tasks/manifest.json`
lists every task with its tier, pack, wire id, category and owner, and the duplicates that were removed.

- Tier A, B, C (Jack): washer and standing goals; size words, decoys and hex pockets; order, position
  words and hard start poses. See `evals/tasks/README.md`.
- Tier V (Zeus side): the hidden-like variant tasks (`hv_*`) and two tasks (`h4_*`, `h5_*`) converted from
  `evals/generalization_suite.py`.
- Tier G (Zeus side): ten gap tasks (`gp_*`): two tray goals, middle sizes, a four-part scene, a three-variant
  nut, an ordered M30 bolt then M36 nut, nuts to the tray with a bolt decoy, a leaning bolt and a tray plus pocket pair.
- Tier D (Jack): eight tasks (`jm_*`) for gaps in the families above: the kit's small parts as goals (M20 and M16
  washers, M12-M20 nuts, which no other task uses as a goal), two washers over two holes, a washer over one hole
  with a bolt in another, the short M16 bolt standing in the tray, and the thinnest washer grasp.
- Tier S (Zeus side): 35 single-skill micro tasks (`sk_*`), one skill each; read them with
  `evals/tools/skill_matrix.py` and `evals/tasks/skills_map.json`, not as task families.
- Tier X (x1-stress lane): 12 stress tasks (`x1_*`). Each keeps the scene and goals of one of the two public tasks
  and changes one thing: wording (reworded, negated), a distractor part or a fuller clutter pool, edge placement,
  start pose or part yaw. Read them per category against the public task, not as task families. Sources and what
  was left out: `evals/tasks/PROVENANCE.md`. Camera, light and fixture-pose shifts are the eval scenes below,
  not tasks; the task schema has no mid-episode disturbance, so there is no recovery task.
- `evals/tasks/profiles/`: our mocks of the judged eval scene (`eval_likely`, `eval_bound`, `eval_harsh`,
  `eval_stress`; `eval.json` is the likely scene).
- `evals/tasks/ground_truth/`: copies of the contest pack's fixture, fasteners, cell and public tasks.

| Tier | Pack | Wire | Task | Category | Owner |
|---|---|---:|---|---|---|
| A | tier_a | 1 | `a1_washer_over_hole` |  | jack |
| A | tier_a | 2 | `a2_washer_then_bolt` |  | jack |
| A | tier_a | 3 | `a3_washer_on_standing_bolt` |  | jack |
| A | tier_a | 4 | `a4_bolt_standing_in_tray` |  | jack |
| B | tier_b | 1 | `b1_large_bolt_to_fixture` |  | jack |
| B | tier_b | 2 | `b2_nut_size_to_pocket` |  | jack |
| B | tier_b | 3 | `b3_two_nuts_to_pockets` |  | jack |
| B | tier_b | 4 | `b4_mixed_pocket_and_tray` |  | jack |
| C | tier_c | 1 | `c1_ordered_spatial` |  | jack |
| C | tier_c | 2 | `c2_two_bolts_to_holes` |  | jack |
| C | tier_c | 3 | `c3_hard_pose_m30_bolt` |  | jack |
| C | tier_c | 4 | `c4_on_edge_nut_m36` |  | jack |
| V | tier_v1 | 1 | `hv_01_bolt_m16_tray` | tray | zeus |
| V | tier_v1 | 2 | `hv_02_bolt_m24_hole` | hole | zeus |
| V | tier_v1 | 3 | `hv_04_nut_m24_tray` | tray | zeus |
| V | tier_v1 | 4 | `hv_05_nut_m36_pocket` | hex_pocket | zeus |
| V | tier_v2 | 1 | `hv_06_nut_m24_pocket` | hex_pocket | zeus |
| V | tier_v2 | 2 | `hv_07_washer_over_bore_m16` | washer_over_hole | zeus |
| V | tier_v2 | 3 | `hv_09_bolt_m30_stand_tray` | standing_bolt | zeus |
| V | tier_v2 | 4 | `hv_11_bolt_m24_thru_washer` | bolt_through_washer | zeus |
| V | tier_v3 | 1 | `hv_14_washer_on_m24_bolt` | washer_on_bolt | zeus |
| V | tier_v3 | 2 | `hv_16_bolt_m30_hole_2decoys` | decoys | zeus |
| V | tier_v3 | 3 | `hv_17_nut_m30_pocket_decoy` | decoys | zeus |
| V | tier_v3 | 4 | `hv_18_nut_m24_pocket_2decoys` | decoys | zeus |
| V | tier_v4 | 1 | `hv_19_washer_tray_with_decoys` | decoys | zeus |
| V | tier_v4 | 2 | `hv_20_m24_bolt_nut_ordered` | ordered | zeus |
| V | tier_v4 | 3 | `hv_21_nut_then_bolt_ordered` | ordered | zeus |
| V | tier_v4 | 4 | `hv_24_washer_bore_and_nut_ord` | ordered | zeus |
| V | tier_v5 | 1 | `hv_25_stand_bolt_and_nut_ord` | standing_bolt | zeus |
| V | tier_v5 | 2 | `hv_26_washer_on_bolt_and_nut` | washer_on_bolt | zeus |
| V | tier_v5 | 3 | `hv_27_tray_plus_pocket_variants` | variants | zeus |
| V | tier_v5 | 4 | `hv_28_hole_or_pocket_variants` | variants | zeus |
| V | tier_v6 | 1 | `h4_two_nuts_hex_sort` | hex_pocket | zeus |
| V | tier_v6 | 2 | `h5_m24_bolt_and_m36_nut` | hole | zeus |
| G | tier_g1 | 1 | `gp_01_bolt_nut_tray` | gap | zeus |
| G | tier_g1 | 2 | `gp_02_washer_bolt_tray` | gap | zeus |
| G | tier_g1 | 3 | `gp_03_mid_bolt_hole_2decoys` | gap | zeus |
| G | tier_g1 | 4 | `gp_04_mid_nut_pocket_2decoys` | gap | zeus |
| G | tier_g2 | 1 | `gp_05_four_part_2goals_2decoys` | gap | zeus |
| G | tier_g2 | 2 | `gp_06_nut_pocket_3variants` | gap | zeus |
| G | tier_g2 | 3 | `gp_07_m30_bolt_then_m36_nut_ord` | gap | zeus |
| G | tier_g2 | 4 | `gp_08_nuts_tray_bolt_decoy` | gap | zeus |
| G | tier_g3 | 1 | `gp_09_m24_bolt_leaning_swap` | gap | zeus |
| G | tier_g3 | 2 | `gp_10_nut_m24_tray_m36_pocket` | gap | zeus |
| D | tier_d1 | 1 | `jm_01_small_washer_small_hole` |  | jack |
| D | tier_d1 | 2 | `jm_02_small_washer_then_bolt` |  | jack |
| D | tier_d1 | 3 | `jm_03_small_washer_on_bolt` |  | jack |
| D | tier_d1 | 4 | `jm_04_smallest_nut_to_tray` |  | jack |
| D | tier_d2 | 1 | `jm_05_two_washers_over_holes` |  | jack |
| D | tier_d2 | 2 | `jm_06_washer_hole_bolt_other` |  | jack |
| D | tier_d2 | 3 | `jm_07_short_bolt_stand_tray` |  | jack |
| D | tier_d2 | 4 | `jm_08_small_nut_washer_tray` |  | jack |
| S | tier_s1 | 1 | `sk_a_bolt_m16_leaning` | skill | zeus |
| S | tier_s1 | 2 | `sk_a_bolt_m16_lying` | skill | zeus |
| S | tier_s1 | 3 | `sk_a_bolt_m16_standing` | skill | zeus |
| S | tier_s1 | 4 | `sk_a_bolt_m24_leaning` | skill | zeus |
| S | tier_s2 | 1 | `sk_a_bolt_m24_lying` | skill | zeus |
| S | tier_s2 | 2 | `sk_a_bolt_m24_standing` | skill | zeus |
| S | tier_s2 | 3 | `sk_a_bolt_m30_leaning` | skill | zeus |
| S | tier_s2 | 4 | `sk_a_bolt_m30_lying` | skill | zeus |
| S | tier_s3 | 1 | `sk_a_bolt_m30_standing` | skill | zeus |
| S | tier_s3 | 2 | `sk_a_nut_m24_lying` | skill | zeus |
| S | tier_s3 | 3 | `sk_a_nut_m24_on_edge` | skill | zeus |
| S | tier_s3 | 4 | `sk_a_nut_m30_lying` | skill | zeus |
| S | tier_s4 | 1 | `sk_a_nut_m30_on_edge` | skill | zeus |
| S | tier_s4 | 2 | `sk_a_nut_m36_lying` | skill | zeus |
| S | tier_s4 | 3 | `sk_a_nut_m36_on_edge` | skill | zeus |
| S | tier_s4 | 4 | `sk_a_washer_lying` | skill | zeus |
| S | tier_s5 | 1 | `sk_b_bolt_m16_hole` | skill | zeus |
| S | tier_s5 | 2 | `sk_b_bolt_m24_hole` | skill | zeus |
| S | tier_s5 | 3 | `sk_b_bolt_m30_hole` | skill | zeus |
| S | tier_s5 | 4 | `sk_b_nut_m24_pocket` | skill | zeus |
| S | tier_s6 | 1 | `sk_b_nut_m30_pocket` | skill | zeus |
| S | tier_s6 | 2 | `sk_b_nut_m36_pocket` | skill | zeus |
| S | tier_s6 | 3 | `sk_b_washer_bore_m16` | skill | zeus |
| S | tier_s6 | 4 | `sk_b_washer_bore_m24` | skill | zeus |
| S | tier_s7 | 1 | `sk_b_washer_bore_m30` | skill | zeus |
| S | tier_s7 | 2 | `sk_c_bolt_m30_far` | skill | zeus |
| S | tier_s7 | 3 | `sk_c_bolt_m30_left` | skill | zeus |
| S | tier_s7 | 4 | `sk_c_bolt_m30_near` | skill | zeus |
| S | tier_s8 | 1 | `sk_c_bolt_m30_right` | skill | zeus |
| S | tier_s8 | 2 | `sk_d_larger_bolt` | skill | zeus |
| S | tier_s8 | 3 | `sk_d_larger_nut` | skill | zeus |
| S | tier_s8 | 4 | `sk_d_smaller_bolt` | skill | zeus |
| S | tier_s9 | 1 | `sk_d_smaller_nut` | skill | zeus |
| S | tier_s9 | 2 | `sk_e_bolt_then_nut` | skill | zeus |
| S | tier_s9 | 3 | `sk_e_nut_then_bolt` | skill | zeus |
| X | tier_x1 | 1 | `x1_01_tray_bolt_reworded` | wording | x1-stress |
| X | tier_x1 | 2 | `x1_02_tray_washer_reworded` | wording | x1-stress |
| X | tier_x1 | 3 | `x1_03_fixture_reworded` | wording | x1-stress |
| X | tier_x1 | 4 | `x1_04_fixture_negated` | wording | x1-stress |
| X | tier_x2 | 1 | `x1_05_tray_bolt_not_washer` | distractor | x1-stress |
| X | tier_x2 | 2 | `x1_06_tray_washer_not_bolt` | distractor | x1-stress |
| X | tier_x2 | 3 | `x1_07_fixture_washer_distractor` | distractor | x1-stress |
| X | tier_x2 | 4 | `x1_08_fixture_full_clutter` | clutter | x1-stress |
| X | tier_x3 | 1 | `x1_09_tray_bolt_far_edge` | edge | x1-stress |
| X | tier_x3 | 2 | `x1_10_tray_washer_near_edge` | edge | x1-stress |
| X | tier_x3 | 3 | `x1_11_fixture_hard_poses` | pose | x1-stress |
| X | tier_x3 | 4 | `x1_12_fixture_any_yaw` | yaw | x1-stress |

## Judged settings

- Contest pack commit `a4979fcf6edbb147c6e76ac9f7c1f22112e00589` (`PUBLISHED_FROM` in the pack). The runner refuses any other pack.
- SafetyBox protective stops are always on in this pack: joint origins outside the safety planes, J1 or J3
  out of range, or flange speed above 0.6 m/s end the episode as `protective_stop`.
- `RC_SAFETY_STOP=measure` (the runner default and the judged setting): force, momentum and power are
  measured only. `--safety-stop enforce` also stops on those three; it is not the judged setting.
- 1,200 steps at most and a 90 s cumulative `/act` budget per episode.
- Episode plan: by default the contest runner's judged plan (`rc_runner.judged_plan`): 4 episodes per task,
  3 at the public profile and 1 at the eval profile, seeds drawn from `--plan-secret` (our stand-in for the
  event's secret). `--seeds 0-3 --profile public|eval` runs fixed seeds instead.
- Lost requests: the judged policy server opens a new connection for every `/act`, and a few in 100,000
  connects stall in our one-container sandbox. A repetition that ends `policy_timeout` although the policy
  answered every request is run once more; if it happens again the row's `failure_type` is
  `harness_lost_request`. Such rows are harness faults, not policy losses: leave them out of comparisons.
- Policy restart: when the runner starts the policy itself (`--system` alone, `--policy-cmd`, or the Modal
  runner) it restarts it before each task, as the judged run does; `policy_restart` in every row says
  `per_task` or `none`, and the two are never pooled. `--no-restart` keeps one process.
  `--blocks 5` runs 5 such plans per task (20 episodes, 5 of them eval, the official share); `--reps 20` is one
  plan of 20 with a single eval episode and is kept so that older rows still pair.
- Every row has `final_offsets`: each goal part against its seated pose at the last step (`dx_mm`, `dy_mm` in
  the seat frame with axes along the fixture, `dz_mm`, `tilt_deg`).
- The staged task files carry a generic description, because the engine shows the description in `/tasks`.

## Systems under test

`evals/systems.json` is the one place a system is stated: label, repo, commit, Hugging Face model and
revision, `policy_env`, owner and note. Commit and revision are full SHAs, never a branch name; the runner
refuses anything else.

## Run

```sh
export RC_PACK=<contest pack root>
uv run --no-project evals/tools/run_evals.py --verify-only                 # every pack mounts, resets and renders
uv run --no-project evals/tools/run_evals.py --system brain-vlm            # all 44 tasks, judged plan
uv run --no-project evals/tools/run_evals.py --system brain-no-vlm --tiers a,b --include-public --seeds 0-3
uv run --no-project evals/tools/run_evals.py --system brain-vlm --replay --task a1_washer_over_hole --seed 2 --profile eval
```

On Modal (judged container image, network blocked, `MODAL_PROFILE=okeatilade`):

```sh
uv run --no-project --with modal python -m modal run evals/tools/run_evals_modal.py --system brain-no-vlm [--tasks a,b] [--tiers a,v]
```

Eval scenes (`evals/tasks/profiles/eval_<name>.json`, chosen with `--eval-profile`, default `likely,bound`):
`likely` is our best estimate of the judged eval scene and gives the main number; `bound` and `harsh` are worst
cases; `stress` has the stress wording pools, stands alone and writes under `<label>-stress`. Each further scene
after the first reruns only the eval-profile episodes; its rows carry `profile` `eval:<name>` and stay out of
the main number. `suite_version` (now 2: public-style wording pools, milder likely scene) is in every row, and
versions are never mixed in one table. Suite v1 runs used the older, harsher mock scene.

The judged plan gives every system the same seeds per task (they depend only on `--plan-secret` and the task),
so two systems can be compared episode by episode.

Selections: `--core` (14 tasks tagged `core` in the manifest, about one per task family, plus the public tasks),
`--public-deep` (public tasks only, several seeds per start case from `evals/public_deep_seeds.json`, table in
`PUBLIC_DEEP.md` under `<label>-public-deep`). `--system <label>@<branch>` uses the entry of `<label>` with the
commit read from that branch head now; the rows record the branch and the SHA.

`--system <label>` checks out the pinned commit and weights under `~/.cache/rc_evals` (`--cache`) and serves
the repo's `manifest.json` entry point with `--policy-python` (a Python that has the system's
dependencies). `--policy-url` uses a server of that system that already runs. Select tasks with `--tiers`,
`--packs`, `--tasks` or `--category`.

## Results

`evals/results/<label>/<UTC date>-<commit7>/` (`--out-root` changes the root):

- `results.jsonl`: one row per episode: `system`, `commit`, `hf_revision`, `pack_commit`, `safety_stop`,
  `profile`, `task`, `tier`, `pack`, `category`, `seed`, `success`, `score`, `steps`, `quality`,
  `limited_by`, `end_reason`, `protective_stop` (0 or 1), `failure_type`.
- `SUMMARY.md`: one section per configuration (HF revision, pack commit, safety mode; never pooled): per task
  (successes of n, mean score with its public and eval parts, stops), per tier (mean of the task means) and
  the failed episodes by failure type. Plain means only: nothing matches our tasks to the real hidden tasks
  from official scores (contest rule).
- A rerun of the same episode in the same configuration replaces its earlier row.
  Per-step signals the pack's runner drops, kept when they line up with the rows: `doneness` (last step),
  `peak_score`, `peak_step`, `peak_doneness`, `stop_limit` (which limit caused a protective stop).
- Failure classes (`scripts/classify_failures.py`, run by the runner): `SUMMARY.md` ends with "where our points
  go" (points lost per class against 105), `classes.json` is the dashboard list, and `BUGS.md` starts with a
  generated table of failed repetitions by class. `--rules` prints the rule of every class.
- `coverage.json` (`scripts/predict_total.py`): the official total formula with the 4 non-public slots filled
  from our task families (`evals/tasks/design_map.json`), every family equally. Written when the run has
  tasks from at least 4 families; a public task that was not run (`--include-public`) counts as 0. It measures how evenly a system
  covers the families; it is not a guess of the judged tasks. `scripts/leaderboard.py` tabulates several.
- `--record-failures` and `--proof-stills` work in the scoring pass: `videos/<label>-<commit7>-<task>-<seed>-<profile>.mp4`
  for every failed episode (left, wrist, right and goal view side by side, the prompt as caption) and
  `proofs/<same name>.jpg` for every episode (goal views above the final views, with each goal part's end state
  from the stage probe: seated, at pose but not counted, or not seated). On Modal they stay on the volume
  beside the rows.
- `--replay --task <id> --seed <n>` records one episode: `videos/<label>-<commit7>-<task>-<seed>.mp4` (three
  views side by side), `<same name>.jsonl` (per step: instruction, joint state, action, and the policy's
  debug or blackboard JSON when it returns one), `frames/` (last input views) and a nine-part entry in
  `BUGS.md` (ID and system, where, when, what happened and expected, inputs, outputs, video, one-line
  reproduce, suspected cause). Owners search `BUGS.md` for their label. Zeus uploads the clips and fills the
  Drive links.

## Preflight

`--contract` (with `--system`) first runs `scripts/contract_eval.py` against the served policy (startup, warmup,
unknown task id, odd instruction, black frames, latency against the 90 s act budget and more). A FAIL stops the
run before any episode; the cases are saved as `contract.json`.

`evals/tools/run_evals.py --verify-only` mounts every pack, resets and renders every task at each `--eval-profile`,
and runs two engine checks per pack (`--no-checks` skips them): `evals/tools/check_completable.py` seats the goal
parts with the engine's own goal pose and reads the engine's success, and `evals/tools/check_reachable.py` checks
that every grasp and place is in reach inside the safety box.

## Tests

```sh
RC_ENGINE_DIR=$RC_PACK/engine uv run --no-project --with pytest pytest -q tests/test_predicted_tasks.py tests/test_evals_unified.py
```

## Duplicates removed

Rule: two tasks with the same parts and goals are one task; Jack's file is kept.

| Removed | Kept | Why |
|---|---|---|
| `hv_03_bolt_m30_hole` | `c3_hard_pose_m30_bolt` | same parts and goals |
| `hv_08_washer_over_bore_m30` | `a1_washer_over_hole` | same parts and goals |
| `hv_10_bolt_m24_stand_tray` | `a4_bolt_standing_in_tray` | same parts and goals |
| `hv_12_bolt_m30_thru_washer_ord` | `a2_washer_then_bolt` | same parts and goals; coverage change: hv enforced order and swapped spawn; the stack physics already needs the washer first |
| `hv_13_washer_on_m30_bolt` | `a3_washer_on_standing_bolt` | same parts and goals; hv swapped spawn |
| `hv_15_bolt_m24_hole_decoy` | `b1_large_bolt_to_fixture` | same parts and goals; different spawn |
| `hv_22_two_bolts_holes_ordered` | `c2_two_bolts_to_holes` | same parts and goals; coverage change: hv enforced order, c2 accepts either order |
| `hv_23_two_nuts_pockets_unord` | `b3_two_nuts_to_pockets` | same parts and goals; hv swapped spawn |
| `jk_a1_washer_over_hole` | `a1_washer_over_hole` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_a2_washer_then_bolt` | `a2_washer_then_bolt` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_a3_washer_on_standing_bolt` | `a3_washer_on_standing_bolt` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_a4_bolt_standing_in_tray` | `a4_bolt_standing_in_tray` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_b1_large_bolt_to_fixture` | `b1_large_bolt_to_fixture` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_b2_nut_size_to_pocket` | `b2_nut_size_to_pocket` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_b3_two_nuts_to_pockets` | `b3_two_nuts_to_pockets` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_b4_mixed_pocket_and_tray` | `b4_mixed_pocket_and_tray` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_c1_ordered_spatial` | `c1_ordered_spatial` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_c2_two_bolts_to_holes` | `c2_two_bolts_to_holes` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_c3_hard_pose_m30_bolt` | `c3_hard_pose_m30_bolt` | copy of the original; only task_id, visibility and wire_id differed |
| `jk_c4_on_edge_nut_m36` | `c4_on_edge_nut_m36` | copy of the original; only task_id, visibility and wire_id differed |
| `h1_standing_bolt_in_tray` | `a4_bolt_standing_in_tray` | same parts and goals; inline spec in evals/generalization_suite.py, not converted |
| `h2_washer_then_bolt_in_bore` | `a2_washer_then_bolt` | same parts and goals; inline spec in evals/generalization_suite.py, not converted |
| `h3_washer_on_standing_bolt` | `a3_washer_on_standing_bolt` | same parts and goals; inline spec in evals/generalization_suite.py, not converted |
| `h6_ordered_two_bolts` | `c2_two_bolts_to_holes` | same parts and goals; inline spec in evals/generalization_suite.py, not converted |

## Stage funnel: which sub-process failed

`evals/tools/run_evals.py` starts the engine through `evals/tools/rc_engine_probe.py`: the same `rc_engine`, with
ground-truth stage reads from MuJoCo after every control step, returned in `/step` `info.stage_probe`. The
policy never sees `info`, and observations, state hashes and scores are unchanged (`tests/test_stage_funnel.py`).
`RC_STAGE_PROBE=0` runs the plain engine.

Each `results.jsonl` row gains `stages` (per goal part: `furthest`, `index` 0-8, first `steps` per stage,
`min_gripper_dist`), `events` (`wrong_part_grasped`, `dropped`, `set_down`, `wrong_seat`, `decoy_or_clutter_in_goal_seat`,
`knocked_out`, `order_violation`, `protective_stop`, `probe_error`) and `peaks` (TCP speed and force). Stage
definitions and thresholds are at the top of `evals/tools/rc_engine_probe.py`.

```
uv run --no-project evals/tools/stage_funnel.py evals/results/*/*/results.jsonl --json funnel.json
```

prints, per system and task family, the share of goal parts that reached each stage and the top loss stage;
`--json` writes flat rows `{system, family, stage, reached, total, stopped_here}`. For the Modal runs apply
`docs/stage_funnel_modal.patch` on `zeus/proxy-eval`.
## Contract and crash eval

`python3 scripts/contract_eval.py --url http://127.0.0.1:8080` plays the judged runner's side of `/act`
against a running policy server (stdlib only, synthetic 640x360 JPEGs, no simulator) and prints PASS or
FAIL per case with what the score loses (`--frame-size WxH`; `--frame-bytes N` pads each JPEG, default 40000). Cases: startup, warmup, normal, unknown_task_id,
odd_instruction, goal_equals_start, black_frames, part_already_seated, back_to_back, latency (1200 steps
against the 90 s act budget), and three the runner cannot send, which only WARN: restart_mid_episode,
empty_instruction, missing_fields. Exit code 1 on any FAIL. The padding is a JPEG comment, so entropy decode time is
under-measured.

How a repetition is lost for reasons other than the task (contestant pack, `runner/rc_runner`):

| Cause | Where | Result |
|---|---|---|
| `/act` returns HTTP 400 or above | `policy_client.py:153-155`, `episode.py:586-590` | Repetition ends, scored on the state reached (0 at step 0) |
| Timeout, refused or reset connection; never retried | `policy_client.py:139-145, 159-162`, `episode.py:263-264` | Same, as `policy_timeout` or `policy_crashed` |
| Response body over 2 MiB | `policy_client.py:126-138, 164-176` | Same; during warmup the run fails (`RULES.md:178`) |
| 90 s of cumulative `/act` time | `episode.py:41, 383, 568-571, 579-585` | Repetition cut, scored as it stands |
| 1200 steps used | `episode.py:384, 494-507` | Normal end, scored as it stands |
| 200 with bad JSON, NaN, wrong echo or no action | `policy_client.py:181-210`, `episode.py:591-594` | One hold-position step, nothing removed |
| Wrong action shape, unknown field, chunk not 1 to 16 | `motion.py:184-210`, `episode.py:625-638` | One hold-position step |
| Increment over 0.05 rad, gripper outside 0 to 1 | `motion.py:213-236` | Clamped, nothing removed |
| Protective stop | `episode.py:741-743` | Repetition ends, scored on the state reached |
| Not ready, load error, wrong contract or schema | `practice.py:278-296, 326-334` | Startup fails (30 min limit per policy start, `RULES.md:205`) |
| A warmup `/act` crashes | `practice.py:351-357` | Startup fails |
| Memory over the limit | `memwatch.py:25`, `RULES.md:210` | The run ends (`policy_memory_exceeded`) |

The proposed `act()` guard for the submit branch lives on `zeus/goalflow-fixes`.
