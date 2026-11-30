> Archived from the `missing-skills` branch (28 Nov 2026). Competition-era capability checklist; the task ids refer to `evals/tasks/`. Kept as a coverage checklist for skill learning, not as a design.

# Missing skills: what the brain needs for the hidden-task evals

This file lists the skills that the brain policy does not have, or has with a bug, for the task types in our
eval suite. Each skill must be folded into the brain, one skill per change, and measured with the eval suite.

- **Brain versions checked:** `brain-vlm` = `b059f5b` (branch `submit-vlm`, `policy/`) and
  `brain-no-vlm` = `7e27d5a` (branch `submit-pre-vlm-1db5dd5`, `policy/`).
- **Eval suite:** FHL-08/reality_check_learn, branch `evals/unified` @ `3a16069`, 44 tasks in
  `assets/predicted/packs/` (see `docs/EVALS.md` there). The task ids below are from that suite.
- **Reference code:** FHL-08/reality_check_learn `main`, `submission/policy/` @ `d6d1c9e` (Track 1
  `SpatialGoalPolicy`). It has code for most of these skills. Port the idea, not the file: the frames, the
  kinematics and the safety filter are different in the brain.
- **Evidence level:** "code" means a code review only (no episode run yet). "run" means an episode showed it.
  The baseline runs on the outpost (sessions `bv` and `bn`) will confirm or reject each row.

## Summary

| # | Skill | Eval tasks that need it | brain-vlm | brain-no-vlm | Evidence | Priority |
|---|---|---|---|---|---|---|
| S0 | Washer flat over a hole, without the VLM | a1, a2, hv_07, hv_11, hv_24 | VLM path only | **Missing** | **run:** a1 0/4, hv_07 0/4 (never moved) | 1 |
| S1 | Grasp a thin flat washer | a1, a2, a3, hv_07, hv_11, hv_14, hv_19, hv_24, hv_26, gp_02, P1 odd seeds | Fixed pad height | Fixed pad height | **run, not confirmed:** washer to tray works (P1 4/4, hv_19 4/4) | 4 |
| S2 | Pick again after an empty grasp | all tasks | Missing | Missing | **run, partly:** only one retry after a missed pick; part of one_of_two_placed (21) | 2 |
| S3 | Bolt standing on its head in the tray | a4, hv_09, hv_25 | Missing | Missing | **run:** a4 0/4, hv_09 1/4, hv_25 0/4 | 2 |
| S4 | Bolt through a washer into a bore | a2, hv_11 | Missing | Missing | **run:** a2 0/4, hv_11 0/4 | 2 |
| S5 | Washer around a standing bolt | a3, hv_14, hv_26 | Missing | Missing | **run:** a3 0/4, hv_14 0/4, hv_26 0/4 (never moved) | 2 |
| S6 | Choose the right nut by size | b2, b3, h4, hv_04, hv_17, hv_18, gp_04, gp_06, gp_10 | Bug | Bug | **run:** zeroed_at_end on b3, hv_04, h4 | 3 |
| S7 | Read two parts of one kind, order and position words | P2, b3, b4, c1, h4, h5, hv_20, hv_21, hv_24, gp_01, gp_02, gp_05, gp_07, gp_08 | Bug | Bug | **run:** one_of_two_placed (21), P2 only 1/4 | 1 |
| S8 | Check the seat after a release (and no release on timeout) | all tasks | Missing | Missing | **run:** partial_progress (46), the most common failure | 1 |
| S9 | Grasp a standing or leaning bolt near the turned fixture | P2 (leaning bolt), gp_09, c3 | Present | **Missing** | no direct evidence yet (gp_09 2/4, never moved) | 4 (no-vlm only) |

Already present in both versions (no change needed): lay a standing or leaning bolt or an on-edge nut flat
and grasp it again, bolt into a bore, nut into a pocket, part into the tray. The washer-over-hole executor
(`washer_on_hole`) exists in both, but only the VLM planner can select it (see S0).

## Baseline evidence (brain-no-vlm)

Session `bn`, 28 Nov 2026 18:07 UTC: `7e27d5a` + weights `e85bbc3`, pack `60b22ac`, judged plan (3 normal + 1
eval-scene repetition), safety mode `measure`, 42 tasks (all except tier C). Local run on the outpost, not
the team's Modal runner, so it is a reference for fixes, not a published score.

- **62/168 episodes succeed (37%).** P1 4/4, **P2 1/4**. Every tier A task is at 0/4.
- Failure types (BUGS.md): partial_progress 46 (S8), never_moved 30 (S0, S5), one_of_two_placed 21 (S7, S2),
  zeroed_at_end 6 (S6), protective_stop 3 (hv_18, hv_24, hv_26).
- The brain-vlm baseline (session `bv`) is still running. Its column stays "code" until then.
- Priority is now: S0, S7, S8 (most failed episodes), then S2-S6, then S1 and S9.

## Details

### S0. Washer flat over a hole, without the VLM
- **What fails:** brain-no-vlm never moves the washer in a1 and hv_07 (0/4 each, `never_moved`).
- **Brain code:** the executor has `washer_on_hole` (`skills.py:506` in 7e27d5a, `:577` in b059f5b), but the
  planner sets that seat kind only in the neural VLM path (`local_vlm.py:288-289` in 7e27d5a; `:302` in
  b059f5b). The geometric composer, which brain-no-vlm always uses, plans only tray, vertical-hole and
  hex-pocket goals (`local_vlm.py:244`, `skills.py:201` in 7e27d5a).
- **Fix:** in the geometric composer, when the instruction names a washer and the goal seat is a bore, plan
  `washer_on_hole` (reference: `spatial_goal_policy.py:220`, `:356-382` in reality_check_learn main).

### S1. Grasp a thin flat washer
- **What we saw:** brain-no-vlm, task `a1_washer_over_hole`, seed 0: the washer grasp missed two times and the
  washer never moved. But the baseline shows washer grasps work in tray tasks (P1 4/4, hv_19 4/4), so the a1
  miss is more likely S0 (wrong plan for a washer over a hole) than the grasp height.
- **Brain code:** one fixed pad height for every flat grasp: `PAD_PINCH_Z = 0.264`
  (`policy/kinematics_safety.py:81` in b059f5b, `:64` in 7e27d5a). The washer is only 5 mm thick, so the
  pads must close very near the table.
- **Reference:** `rc_ik.py:71` `pad_bottom_offset_from_tool0(gripper_open)`: the pad tips drop as the
  2F-140 closes, and the grasp height is corrected for the opening that the part needs.
- **Check first:** run P1 odd seeds (washer to tray) and a1 on several seeds. If P1 passes and a1 fails,
  look at the washer's start position near the fixture as well.

### S2. Pick again after an empty grasp
- **Brain code:** no check of the measured gripper opening after the jaws close. The arm carries nothing
  to the seat, and the task fails late.
- **Reference:** `spatial_goal_policy.py:820` (if the opening is under 0.095 after closing, go back and pick
  again, once). One brain version exists on branch `jack/hidden-task-training`, commit `51b9201`
  (`EMPTY_GRASP_MAX = 0.11`, up to 2 retries).

### S3. Bolt standing on its head in the tray (`goal pose: standing`)
- **Brain code:** no planner path and no skill. The brain lays every bolt flat in the tray.
- **Reference:** `spatial_goal_policy.py:599`, `:755`, `:772` (`want_standing_tray`): side grasp with the
  head down, lower until the head touches the tray floor, open to 0.45, then fully, then retract sideways.
- **Note:** Atilade's privileged teacher also scores 0/12 on standing-bolt tasks, so this skill is hard.

### S4. Bolt through a washer into a bore (`goal on: washer`)
- **Brain code:** no planner path. The brain can put the washer over the hole (`washer_on_hole`), but it
  does not then insert a bolt through it with the head resting on the washer.
- **Reference:** `spatial_goal_policy.py:220-247` (plan: washer first, then the bolt into the same bore with
  `washer_under_bolt=True`, seat height raised by the washer thickness), `:553` (keep the pair order).

### S5. Washer around a standing bolt (`goal on: bolt`, no seat)
- **Brain code:** no planner path. brain-vlm has a generic `table_target` (`local_vlm.py:310-312`) that
  places a part on the table, but not around a bolt shank. brain-no-vlm has nothing.
- **Reference:** `spatial_goal_policy.py:187` (plan), `:901-915` (execution: overhead wrist servo over the
  bolt tip, then release), `rc_perception.py:868-891` (find the standing bolt from the goal image).
- **Note:** Atilade's privileged teacher scores 0/12 here (a `KeyError` in its code), so the reference is
  not proven either.

### S6. Choose the right nut by size
- **Brain code:** the geometric fallback sorts nuts by aspect first and area second
  (`local_vlm.py:570-571` in b059f5b, `:366-367` in 7e27d5a). All nuts have an aspect of about 1, so the
  M24/M36 choice is close to random. A decoy nut in a seat scores 0.
- **Fix:** sort by image area (size) first. brain-vlm also asks Qwen3-VL first; brain-no-vlm has only this
  fallback.

### S7. Read two parts of one kind, order words and position words
- **Brain code:** `_detect_instruction_seat_order` (`local_vlm.py:104` in b059f5b, `:103` in 7e27d5a):
  - keeps only the first mention of each seat kind, so "two nuts" gives one pocket hint;
  - maps a plain "hole" to `bore_m16` (`:117` / `:116`) and "larger bolt" to `bore_m30`, even when the larger
    of the two bolts is the M24;
  - reads "tray" in "the bolt nearer the tray" as a destination (`:118` / `:117`).
- **Reference fix for the tray case:** branch `jack/hidden-task-training`, commit `51b9201`, `local_vlm.py`
  (position phrases about the tray are replaced before the seat patterns run).

### S8. Check the seat after a release
- **Brain code:** the release starts when the tool is within 8 mm of the drop point **or after 54 steps**
  (`skills.py:611` in b059f5b, `:539` in 7e27d5a), even when it is off target. After the release, the only
  check is whether the part is still at its start (`skills.py:670` / `:593`). `verify_seat_occupied_visual`
  exists (`perception.py:982` / `:875`) but is never called. A part that falls next to the seat is never
  picked again.
- **Fix:** do not release on the timeout when the tool is far from the drop point; after the release, call
  `verify_seat_occupied_visual` and pick the part again if the seat is empty.

### S9. Grasp a standing or leaning bolt near the turned fixture (brain-no-vlm only)
- **Brain code:** brain-vlm has the wall-tangent grasp (`skills.py:223-258` in b059f5b: jaws parallel to
  the nearest fixture wall, pick point pushed out by up to 12 mm). brain-no-vlm (`7e27d5a`) does not
  (`wall_tangent` does not occur in its `skills.py`), so its open jaws can hit the fixture when the fixture
  is turned.
- **Fix:** port the b059f5b wall-tangent grasp into the no-VLM branch.

## How to fold a skill in
1. One skill per change, on a branch of its own version (for example `jack/train-brain-vlm`).
2. Run the tasks of the tier that need it, plus P1 and P2, with the eval runner. Keep the change only if
   the total goes up and no task loses more than 1 of its 4 successes.
3. Add the kept commit to `evals/systems.json` on `evals/unified` as a new label and run it with the one
   Modal runner, so that the published score comes from the same runner as every other system.
4. Update the status column in the summary table above.
