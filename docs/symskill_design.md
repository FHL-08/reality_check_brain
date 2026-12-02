# SymSkill on the UR12e fastener cell — design, provenance and results

Track C (skill learning). Genuine symbol-and-skill co-invention after SymSkill (arXiv:2510.01661):
predicates and operators are invented from demonstrations, every skill is a Lyapunov-certified SE(3)
LPV-DS, and one planner/executor loop replans from the belief. Numbers in this document are measured;
the commands that produced them are listed at the end.

## 1. What is learned, what is given

| Given (physical data or method) | Learned from demonstrations |
|---|---|
| Part and fixture meshes, kit manifest, cell survey (`cell.json`) | Gripper free/blocked model, settle time, per-recording noise floors (segmentation) |
| Mesh symmetry groups, *measured* from the meshes (`symmetry.py`) | Relation predicates `R<k>(?o, ?r)` (relative-pose clusters) |
| UR12e kinematics (URDF/DH), the engine's published robot limits | Grasp-mode predicates `H<k>(?o)` and the hand-free predicate `F0()` |
| Task goal (part → seat / on / pose) from the task spec | Operators: parameters, typed classes, pre/add/delete (consensus) |
| Numerical constants of the method (below) | One SE(3) LPV-DS per operator (GMM gating, P, A_k, B_k), its time scale, end-pose covariance, retreat skill, gripper commands, world approach axis |

Constants of the method (not task tuning; each is a statistical or numerical convention):
`CHI2_GATE = 0.99` (predicate membership quantile), `BIC_MAX_K = 16` (mixture search bound),
`MIN_SUPPORT = 3` (a predicate needs 3 observations), `CONSENSUS = 0.5` (strict majority),
`EPS = 1e-3` (strictness of the Lyapunov LMIs), 3-sigma/MAD noise floors in segmentation. Skill
termination now uses each field's demonstrated end-pose covariance; lift-off uses the surface-sampling
resolution derived from mesh area and sample count. No fixed 2 mm / 0.02 rad servo criterion remains. Robot limits used by the
resolved-rate layer (0.04 rad/step, 0.4 m/s flange, safety planes, J1/J3) are the engine's published
limits with a margin.

No predicate, operator, seat or object role is named anywhere in `brain/symskill`. Names are automatic
(`R17`, `H3`, `place122`); a VLM may label them afterwards but never drives semantics.

## 2. Ground truth — exactly where

* Offline demo generation (`teacher.py`) reads simulator state as labels: part/fixture poses, seat targets
  (`env.seated_pose`), compiled collision geometry and contacts in a scratch `MjData` (collision oracle),
  and the engine's success/protective-stop verdict. Every motion goes through `env.step`; nothing is
  teleported, welded or attached. Teacher phase labels are stored in `meta` for evaluation only.
* Runtime (`scene.py`, `executor.py`): the only simulator access is `scene.sim_scene`, the **perception
  stand-in**: true part/fixture mean poses with Track A's measured pose covariance
  (`brain/perception/joint_covariance.json`), emitted as the scene-contract fields of Track A
  (`SceneObject{id,type_id,pose,pose_covariance,class_distribution,symmetry_modes}`, `TablePlane`). Swapping
  in Track A's `ViabilityScene` needs no code change.
* Goal: the task spec's goal, mapped onto invented atoms by seating the goal parts in a separate nominal goal
  scene (`executor.goal_atoms`) and classifying with the learning code. This is the task definition, not
  the live state.

## 3. Mapping to the paper

| SymSkill | Here |
|---|---|
| Segmentation at gripper events | `segmentation.GripperModel/segment` (GMM on stationary residual open−cmd, BIC, per-recording noise floors; blocking only above the free mean) + TCP-height apex split of retreat/approach (`learn.episode_events`) |
| Reference object | the supporting surface of the manipulated part at each boundary (nearest supporting surface among every tracked object and the table plane: `segmentation.support_poses`) — the paper's spatial-proximity reference |
| Predicate invention | relative poses at boundaries → symmetry-canonical features (`invention.rel_feature`) → full-covariance GMM, BIC (`invention.mixture_clusters`), pooled within-cluster variance floor |
| Operators | pick (approach start → part in transit) and place (in transit → released and settled) instances, grouped by their lifted effects; pre = atoms in > 50 % of instances (`learn.induce_operators`) |
| Skills | `lpv_ds.SE3LPVDS`: BIC-GMM gating, P from the P-QLF program, A_k/B_k by SDP under A_kᵀP+PA_k ≼ −εI, B_k+B_kᵀ ≼ −εI; certificate recomputed by `lpv_ds.certify` |
| Planning | `planner.plan`: A* with the FF delete-relaxation heuristic over grounded invented operators |
| Execution + replanning | `executor.Executor.run`: perceive → abstract state → plan → first operator's skills → perceive → replan (no recovery modes) |

Skill frames (`skills.py`, identical in learning and execution): approach = TCP in the canonical frame of the
part to grasp; lift/retreat = TCP displacement from the grasp/release pose; transport = the held part in the
reference object's frame (or a table-plane frame anchored under the part). Clearance is whatever the
demonstrations did; the resolved-rate layer only enforces the robot's limits and hands a blocked skill back
to the planner (the certified V must decrease; if it does not over one gripper-settle window, the skill
returns and the loop replans).

## 4. Rate independence and the sim interface

The skills are rate-independent. Each skill is a continuous-time SE(3) vector field
(`lpv_ds.SE3LPVDS`): it is fitted from timestamped demonstrations (velocities from timestamps, so
20 Hz real data and any other sampling fit the same way; `tests/symskill/test_lpv_ds.py::
test_fit_is_rate_independent`), certified in continuous time (A_kᵀP+PA_k ≼ −εI, B_k+B_kᵀ ≼ −εI), and
its learned time scale comes from adaptive ODE rollouts. No skill, executor or teacher code
contains a control period or a per-step limit. Audit (2026-12-01, `grep` over `brain/symskill`
for periods, step clamps and sample counts outside `sim_interface.py`/`isaac_cell.py`): two
couplings were left in the teacher and are fixed: the recorded episode's rate was the literal
`fps=20.0` (now `1 / sim.PERIOD`, stored as `meta.sample_period_s`), and "the gripper has stopped
moving" was a per-sample threshold (5e-4 between consecutive samples, i.e. a 25x looser criterion
at 500 Hz) and is now a rate on the interface clock (`GRIP_STILL_RATE = 0.01 /s`, identical at
20 Hz). `tests/symskill/test_teacher.py::test_gripper_settle_wait_is_rate_independent` runs the
same first-order gripper at 20 Hz and 500 Hz; with the per-sample threshold re-injected it fails
(the 500 Hz wait ends 1.02 s early). Remaining rate-like constants are geometric resolutions of
the teacher's planner (`CART_STEP` 2 mm, `RRT_STEP` 0.2 rad, `EDGE_RES`), not control periods.

`brain/symskill/sim_interface.py` is the only module that knows a simulator's rate and per-step
limits. `ServoAdapter.advance` integrates the field exactly over the adapter's own period
(`SE3LPVDS.flow`, LSODA), maps the integrated controlled-frame pose to a TCP target and moves the
joints there by one damped-least-squares step, clamped by the simulator's per-step joint limit and
2/3 of the robot's flange-speed stop, and admitted only inside the safety box and J1/J3 ranges
(URDF link chain). `ServoAdapter.play` samples the teacher's timed joint trajectories
(`teacher.time_parameterize`: seconds, rad/s, m/s) at the adapter period and dilates time where
the per-step clamp would cut the path. `EngineAdapter` drives the a4979fc engine at its 20 Hz;
`isaac_cell.IsaacAdapter` drives the Isaac twin with the twin's own period and clamp, with the
robot's gravity compensation applied as in the engine (§5.4). The adapter re-anchors each servo
target at the measured joint position, so it assumes a plant that holds its commanded pose; a
steady tracking error is not integrated away but becomes drift (§5.4, §5.5 item 8). Track B's
2 ms UR servo driver replaces the adapter by implementing the same interface (`advance`, `play`,
`hold`, `q`, `gripper`, `time`, `scene`); nothing above it changes. All execution results below
were produced through these adapters.

## 5. Results

All numbers below are measured on library `out/symskill_library/library.pkl` (relearned 2026-11-30
22:30 from the cached extraction; its invention report is identical to the 22:13 build) and the
executor at commit 9620443 or later. MuJoCo = a4979fc engine with protective stops enforced
(`RC_SAFETY_STOP=enforce`); a protective stop is a failure. Object poses at runtime come from the
**sim perception stand-in** (`scene.sim_scene`: true mean poses, measured Track-A covariance, scene-contract fields),
not from real perception.

### 5.1 C1 demonstrations

| | |
|---|---|
| teacher jobs (primitive × part × posture × fixture pose × seed) | 1918 |
| engine-verified, stop-free, kept | **1668** (87 %) |
| protective stops (discarded) | 20 |
| real teleop episodes imported (same `Episode` format) | 90 (22,410 frames, 20 Hz) |

Per primitive (ok / n): bolt lying→tray 449/450, bolt standing→tray 126/126, bolt leaning→tray
124/124, bolt lying→bore 136/165, bolt standing→bore 7/11, bolt leaning→bore 24/24, bolt
lying→bore over washer 18/38, bolt lying→tray standing 14/27, nut lying→pocket 176/177, nut
on-edge→pocket 9/23, nut lying→tray 280/307, nut on-edge→tray 132/133, washer lying→bore 198/278,
washer lying→onto standing bolt 33/80, washer lying→tray 60/60. Per part the generator is weakest on
washer_m20 (1/120) and nut_m12 (12/40): the dominant teacher failure is "part not in hand after
lift" (pad friction on thin parts), then "released but not seated". Full table:
`out/symskill_stats/sim_demos_summary.json`.

### 5.2 C2 invented vocabulary

1668 sim + 90 real episodes → 2048 gripper events (segmentation vs the teacher's own phase labels:
grasp median error 0 frames / p95 0, release median −1 / p95 1; 2 missed, 44 extra events) →
3975 operator instances →

| | total | sim-only | real-only | real + sim |
|---|---|---|---|---|
| relation predicates `R<k>(?o, ?r)` | 68 | 54 | 9 | 5 |
| grasp-mode predicates `H<k>(?o)` | 23 | | | |
| operators (96 pick, 140 place), each with a certified LPV-DS | 236 (+4 unfit: < 3 trajectories) | 194 | 35 | 7 |

Every fitted skill passes the recomputed certificate (max eig of A_kᵀP+PA_k and B_k+B_kᵀ < 0,
P ≻ 0). Examples (all names automatic; means are the symmetry-canonical relative position in m):

| predicate | symmetry | reference | classes | n | sources |
|---|---|---|---|---|---|
| R15 | C6+flip | table | nut_m30 | 440 | sim |
| R47 | SO2 | table | bolt_m16x50 | 351 | sim |
| R30 | SO2 | fixture | bolt_m16x50, m24x70, m30x100 | 170 | sim |
| R58 | SO2+flip | fixture | washer_m33 | 161 | sim |
| R0 | C6+flip | fixture | nut_m24, m30, m36 | 153 | sim 151, real 2 |

| operator | pre | add | del | n | sources |
|---|---|---|---|---|---|
| pick0(?o:bolt_m30x100, ?r:table) | F0(), R46(?o,?r) | H12(?o) | F0(), R46(?o,?r) | 172 | sim |
| pick1(?o:bolt_m16x50/m30x100, ?r:table) | F0(), R46(?o,?r) | H14(?o) | F0(), R46(?o,?r) | 162 | sim 155, real 7 |
| place96(?o:bolt_*, ?r:fixture) | H15(?o) | F0(), R30(?o,?r) | H15(?o) | 97 | sim |
| pick5(?o:washer_m33, ?r:table) | F0(), R62(?o,?r) | H17(?o) | F0(), R62(?o,?r) | 81 | sim 78, real 3 |

Real data supports 42 operators: 7 shared with sim (pick1, pick4, pick5, pick7, pick40, pick45,
place123: picks of bolts, nuts and the M33 washer from the table and a bolt place) and 35 real-only
(mostly nut_m30/nut_m24/bolt_m16x50 picks and places with 1–21 instances). The fixture-seat
relations (bolt in bore R30, washer over bore R58, nut in pocket except R0's 2 real instances)
are sim-only. Real object tracks are **proprioceptive estimates with covariance**
(`real_tracks.py`: class from the holding opening, pose = TCP ∘ most frequent grasp mode, fixture
at the survey pose), because Track A's multi-camera perception does not yet run on the real
recordings. Their covariance is carried into the relation records; its effect is visible: real
instances mostly form their own clusters (real-only predicates/operators) instead of joining the
sim clusters.

Observation: table relations are per size (R15 nut_m30, R16 nut_m24, …) — the canonical relative
pose includes the part's height, so "lying on the table" does not generalise across sizes; fixture
relations do merge sizes (R30, R0).

### 5.3 C3 task execution in MuJoCo (planner + learned skills through `EngineAdapter`)

Splits: `task_split.py` over the allowed specs (engine tasks + cleaned suite; train = 48 specs —
engine bolt_to_tray, tier_s1–s9, a1–a4, jm_01–04, b1, b2, c3, c4 — on which the teacher generated
demos with seeds ≥ 0; held-out = the other 127, never used for demos). Evaluation seeds 1000–1002.
Rate-independent skills executed through the 20 Hz `EngineAdapter`. Numbers are from the run of
2026-12-01 (`eval_{heldout,train}_v2.jsonl`, local, `scripts/symskill_eval_scenarios.py --split`)
with the deterministic planner (§5.5 item 2).

| split | runs | **task success** | protective stops | goal not expressible in the vocabulary | crashes |
|---|---|---|---|---|---|
| held-out | 381 | **35 (9.2 %)**; 21/127 tasks ≥ 1 seed | 33 | 38 | 0 |
| train | 144 | **24 (16.7 %)**; 16/48 tasks ≥ 1 seed | 6 | 12 | 0 |

Failure modes (held-out): "no plan from the current belief" 163, budget 150, protective stop 33.
Skill outcomes (held-out, all attempts incl. replans): pick approach converged 276 / did not
converge 2077 / grasp pose unreachable 77; place transport converged 69 / did not 157 / release
pose unreachable 26. Add effects observed after a converged skill: pick 122/276, place 40/69.
By operator support (held-out attempts / skill converged / effects observed): real+sim 348/66/32,
sim-only 2063/246/138, **real-only 271/33/0** (train: 191/43/0) — real-only skills never produce
their effect in sim.

The previous measurement of the same library on Modal (planner with process-dependent tie-breaking,
2026-12-01 03:40, `eval_{heldout,train}.jsonl`) gave 34/381 and 24/144; the 101-scenario subset of
§5.4 gave 10 then and 9 now. The difference is which of several equal-cost plans was executed.

### 5.4 Isaac PhysX cross-validation (sim-to-sim gap, our sim-to-real proxy)

**Setup.** 101 held-out scenarios at seed 1000: every held-out spec whose parts the twin's kit has
one free body for (`isaac_scenarios.json`, written by `modal_symskill_eval.py --scenarios`). A
scenario is the a4979fc engine's reset of the spec: fixture pose, part poses in the robot base
frame, goal atoms from the nominal goal scene. The Isaac Sim 6.2 twin (`sim/env/official_cell_env.py`)
places the same parts on the same fixture pose and runs the same library, planner and executor
through `isaac_cell.IsaacAdapter` (the twin's 20 Hz, 0.05 rad clamp). Checked identical: part and
fixture mesh frames (bounds 0.000 mm apart, same OBJ/STL files), robot base and DH frames. What
differs: the physics engine (PhysX TGS vs MuJoCo), contact and collision geometry (the twin's robot
colliders are 16 convex hulls from the official URDF meshes; the engine has its own MJCF gripper
geoms), the joint drives (twin PD 4000/900 N·m/rad, no velocity feedforward; engine 2000/500 with
the servo's Kv/Kp·q̇_des feedforward), and the twin has no protective stops. The twin has no task
checker for these placements, so Isaac task success = goal atoms reached; MuJoCo reports the
engine's checker and the goal atoms. The MuJoCo side is `mujoco_paired.jsonl` (same 101 scenarios,
local, deterministic planner).

**First run: the twin's arm could not hold itself up** (`isaac_eval_no_gravcomp.jsonl`, Modal,
2026-12-01 03:54). 0 of 823 pick approaches converged, no place was ever attempted, and the 4 goals
"reached" were true before any action. Not contact or friction: the engine sets `gravcomp=1` on
every arm and gripper body (the real UR controller carries its own weight), the twin's PD drives
have no gravity term, and the adapter re-anchors the servo target at the measured joint position
every period, so a steady sag becomes a drift. Measured in Isaac (`isaac_diag.json`, local):

| twin | static error holding HOME | executor tracking error per period (median) | probe picks (gp_10 pick2, nc_b5 pick65) |
|---|---|---|---|
| as built (gravity on the arm) | shoulder 6, elbow 12, wrist 1 5 mrad; TCP 11.6 mm low | 0.028 / 0.070 rad | neither converges |
| robot gravity compensated | 0 | 0.0019 / 0.00007 rad (MuJoCo: 0.0033) | both converge |

The same factor reproduced in MuJoCo by giving the engine's robot the twin's drive
(`symskill_eval_scenarios.py --isaac-actuation [--keep-gravcomp]`), 95 paired first actions:

| actuation | first approach converged | first effect observed | engine task success | protective stops |
|---|---|---|---|---|
| engine (gravcomp, engine servo) | 73 / 95 | 32 | 9 / 101 | 12 |
| twin gains, no feedforward, gravcomp kept | 59 / 95 | 21 | 2 / 101 | 13 |
| twin gains, no feedforward, no gravcomp | **0 / 95** | 0 | 0 / 101 | 74 (73 TCP force > 150 N) |

Fix: `isaac_cell.compensate_robot_gravity` disables gravity on the twin's articulation links
through its PhysX view (`SingleArticulation.disable_gravity`), the same physics as `gravcomp=1`.
Authoring the USD `disableGravity` attribute instead invalidates the twin's tensor views ("Simulation
view object is invalidated") and crashed every run; the queued Modal batch with that version was
cancelled before it ran. Every compensated record carries `home_track_err_rad` (≤ 3.7e-5 rad on all 101).

**Compensated run** (`isaac_eval_local.jsonl`, 101/101 recorded, all on this machine: Isaac Sim
6.2.0.0 pip in its own venv, RTX PRO 1000 Blackwell 8 GB, one headless instance, ~28 s per scenario,
peak 4.3 GB VRAM / 6.1 GB RSS; Modal was saturated by Track B). Task level (seed 1000):

| | MuJoCo | Isaac |
|---|---|---|
| goal atoms true before any action | 4 | 4 |
| **task achieved by execution** (MuJoCo: engine checker or goal atoms after ≥ 1 action; Isaac: goal atoms after ≥ 1 action) | **10** | **6** |
| both | b4_mixed_pocket_and_tray, hv_01_bolt_m16_tray, w_12_m24_standing_stand_tray, w_13_m24_leaning_stand_tray | |
| only this simulator | jm_07, hv_07, hv_09, w_09, w_10, w_16 | hv_05_nut_m36_pocket, w_33_rank_largest_nut_pocket |
| pick attempts / approach converged / part in hand (add effects) | 636 / 79 / 36 | 731 / 114 / 33 |
| place attempts / transport converged / add effects | 95 / 19 / 12 | 99 / 19 / 8 |
| converged pick, part not held, picked again | 0 | 45 |

The two Isaac-only successes are a rule difference, not physics: in MuJoCo the place192 transport of
the M36 nut pressed into the pocket past the engine's 150 N TCP-force stop; the twin has no stop.

Per operator, on the 95 runs whose first action is the same grounded operator in both simulators
(same start state, same skill, same target; the only paired comparison that does not depend on what
happened earlier in the run):

| operator (part class) | pairs | approach converged MuJoCo / Isaac | part in hand MuJoCo / Isaac |
|---|---|---|---|
| pick20 (nut_m24) | 9 | 9 / **3** | 0 / 0 |
| pick3 (nut_m30) | 7 | 7 / 7 | 0 / 0 |
| pick5 (washer_m33) | 7 | 7 / **1** | 1 / 0 |
| pick16 (bolt_m24x70) | 6 | 6 / 6 | **0 / 4** |
| pick25 (bolt_m16x50) | 6 | 6 / 6 | 6 / 6 |
| pick30 (bolt_m30x100) | 6 | 5 / 6 | **0 / 6** |
| pick36 (nut_m36) | 6 | 6 / 6 | 6 / 6 |
| pick70 (nut_m30, real-only) | 6 | 0 / 0 | 0 / 0 |
| pick21 (bolt_m16x50) | 5 | 5 / 5 | **5 / 0** |
| pick4 (nut_m24, nut_m36) | 5 | 4 / 5 | **4 / 0** |
| pick10 (bolt_m16x50) | 4 | 0 / 0 | 0 / 0 |
| pick39 (bolts) | 4 | 0 / 0 | 0 / 0 |
| pick0 (bolt_m30x100) | 3 | 3 / 3 | **3 / 0** |
| pick2 (nut_m36) | 3 | 3 / 3 | **3 / 0** |
| pick24 (bolt_m24x70) | 3 | 0 / 0 | 0 / 0 |
| pick22, pick23, pick35, pick7 | 2 each | 6 / 7 | 2 / 3 |
| 7 operators with 1 pair | 7 | 6 / 6 | 2 / 4 |
| **all** | **95** | **73 / 64** | **32 / 29** |

All attempts, including replans (which diverge between the simulators once an outcome differs), per
operator: `python3 scripts/symskill_eval_summary.py out/symskill_stats/mujoco_paired.jsonl --isaac
out/symskill_stats/isaac_eval_local.jsonl --markdown` (summary JSON: `mujoco_vs_isaac_summary.json`).

**Where the gap comes from** (traces: `isaac_diag_gaps.json`, `isaac_diag_nut.json`,
`mujoco_diag_gaps.json`, `mujoco_diag_nut.json`; every 5th period: TCP height over the table, gripper
opening, part heights, and in MuJoCo the gripper's contacts):

1. **Grasp outcome flips per operator: the largest skill-level gap, and a brittleness of the learned
   grasps that contact physics exposes.** Within a simulator a pick operator's grasp is all or
   nothing; between simulators it flips in both directions (MuJoCo-only: pick21, pick4, pick0, pick2,
   pick23; Isaac-only: pick16, pick30, pick35). Of the 61 first actions that converged in both, the
   part ended in hand in both 14, MuJoCo only 17, Isaac only 14, neither 16, which is what two
   independent coin flips would give. Two mechanisms, both visible in the traces:
   *the part is held in a different invented grasp mode*: gp_10 pick2 (nut_m36) lifts the nut 18 cm in
   Isaac, but the gripper closes to an opening of 0.221 on it where MuJoCo's stops at 0.47 (follower
   contacts on both sides), so the nut sits differently in the hand, is classified as H3 instead of
   pick2's H2, and the planner continues with place110 (pre H3) instead of place109 (pre H2). The
   one-flow loop absorbs this. *The part is missed*: gp_02 pick5 (washer_m33, 5 mm): at the same TCP
   height (0.135 vs 0.138 m) MuJoCo's followers close on the washer (opening 0.447, washer lifted
   5 mm), and Isaac's fingers close fully (0.0) above it, four times in a row. The washer stays on the
   table. Isaac re-picks after 45 of 114 converged picks, MuJoCo after none. A skill whose attractor
   is the mean of demonstrated grasps (pick10's end-pose spread is 10 cm / 1.87 rad) leaves no margin
   for a few millimetres of finger geometry.
2. **Approach convergence 73 → 64**, two different causes. *pick5 (washer, 7 → 1) is the drive*: the
   same approaches also fail in MuJoCo with the twin's gains (counterfactual above), because the last
   millimetres at table level need the engine servo's velocity feedforward. *pick20 (nut_m24, 9 → 3)
   is contact geometry*: with the twin's gains MuJoCo still converges, but in Isaac the descent stops
   2.7 cm higher (TCP 0.168 m over the table vs 0.141 m in MuJoCo, where the followers then close on
   the nut). Nothing moves (nut 17.9 mm, washer and bolt unchanged), V freezes at 0.0031 while the
   field still commands 2.9 cm/s, no limit rejections, and the servo error stays at the commanded
   step (median 2.2 mrad vs 1.1 in MuJoCo): the hand rests on static geometry. The twin's convex-hull
   finger and knuckle colliders (the curved 2F-140 links filled in) are the likely contact. Isaac
   contact reports were not recorded, so the touching pair itself is not confirmed.
3. **Skill brittleness common to both simulators dominates the failures.** pick10, pick70
   (real-only), pick39, pick24 and the one-instance operators pick87/pick73 almost never converge in
   either simulator (333 of 636 MuJoCo pick attempts, 347 of 731 Isaac): §5.5 item 5 (approaches that
   descend before they are over the part) and item 6 (unsupported operators). These are not
   sim-to-sim effects, and real hardware will not fix them.
4. **Rule differences**: no protective stops in the twin (hv_05, w_33 above).

Reading for sim-to-real: the skills are not robust to actuation (they assume a servo that holds the
commanded pose) or to grasp-contact details (the learned grasp is a mean pose without margin).
Both will matter on the real arm: Track B's driver must compensate gravity and payload, and the
grasp attractors need to be conditioned on the part's measured pose, or come from a grasp
distribution with margin, rather than a single mean.

### 5.5 Diagnosed problems

Fixed in this round (each with a test that fails when the defect is re-injected):

1. **Executor spin (fixed, 9620443).** An action that fails before moving the robot ("grasp/release
   pose unreachable") left the belief unchanged, so the planner returned it again at the same sim
   instant forever (Modal jobs ran to the 3600 s timeout). The outcome is now part of the belief: a
   grounded action that could not start is excluded from planning until the abstract state changes.
   Test + injected defect: `tests/symskill/test_executor_loop.py`.
2. **Planner results depended on the process (fixed, 063e439).** The FF heuristic iterated the goal
   and each precondition as Python sets, whose order follows string hashing (`PYTHONHASHSEED`
   differs per process), so equal-cost plans were broken differently run to run (nc_b5 seed 1000:
   pick25→place130 in 3 of 4 hash seeds, pick65→place97 in the fourth). Relaxed-plan extraction now
   runs in sorted order. Test + injected defect: `tests/symskill/test_planner.py::
   test_plan_is_independent_of_string_hashing` (8 hash seeds, 1 plan; unsorted: 2 plans).
3. **Teacher rate couplings (fixed, 78d551b)**: §4.
4. **Isaac twin without the robot's gravity compensation (fixed)**: §5.4.

Open:

5. **Pick approaches stall against the table** (the dominant failure in both simulators). Traced on
   jm_07_short_bolt_stand_tray seed 1001 (pick10, bolt_m16x50 lying): V falls 0.38 → 0.004 in 12 s,
   then the finger rests on the table (MuJoCo contact `world | left_follower`) 7.3 cm / 0.21 rad from
   the attractor while the field still commands 4 cm/s; no limit rejection. The learned field
   converges along a path that descends before it is over the grasp; demonstrations come down from
   above. With the hand-coded clearance envelope removed (owner rule), nothing in the field or the
   servo encodes "stay above the table until over the part". pick10's demonstrated end-pose spread
   is 10 cm / 1.87 rad: one attractor averages grasps along the shaft, so the attractor is not a
   tight grasp pose. Fix directions: clearance as a learned constraint (from the demonstrated
   height-vs-progress envelope) in Track B's controller constraint set; split operators by grasp
   position along SO2 axes (or make the attractor conditional on the start), rather than one mean.
6. **Operators with almost no support are planned like any other.** Real-only operators never
   produce their effect in sim (0 effects in 271 held-out attempts), and sim operators invented
   from 1–2 instances (pick87, pick73) are planned dozens of times and never converge. The planner
   treats all operators as equal-cost; operator support (n, sources, end-pose spread) should enter
   the cost or the belief.
7. **Goals the vocabulary cannot express, or expresses too coarsely.** 38 held-out / 12 train runs
   have goals no invented relation describes (e.g. bolt standing on the table, small washer on
   bolt): no demonstrations of those end relations. Conversely, in 4 of the 101 cross-validation
   scenarios (hv_14_washer_on_m24_bolt, nc_b6_middle_bolt_tray, w_24_w16_on_m16_bolt,
   w_49_near_robot_bolt_tray) the goal atoms already hold in the start state in both simulators
   while the engine's checker says the task is not done: the invented relation is wider than the
   task's goal region.
8. **Execution depends on the servo's actuation.** The skills are kinematic fields; the adapter
   re-anchors the servo target at the measured joint position every period, so any steady tracking
   error (sag, an unmodelled payload) becomes drift. §5.4 shows this with gravity; Track B's 500 Hz
   driver must hold the commanded pose (gravity and payload compensation) for the skills to apply.
9. Real perception: proprioceptive tracks only; Track A perception on the real videos is needed
   before real data can join the sim clusters.
10. The vocabulary contains one spurious grasp mode, H0 on the fixture (3 instances, used by no
    operator): a grasp event where the nearest tracked object was the fixture.

### 5.6 Round-2 review fixes and current evidence (2026-12-01)

Implemented after the independent review of `8c5c9ff`:

* command ownership and observed-effect updates (`4914218`), operator frame validation (`d686096`), explicit
  unexpressed goals (`91fdf5c`) — already present in the baseline review branch;
* dihedral plane features are quotiented correctly: C6+flip/C1+flip embeddings drop the sign-changing azimuth
  coordinate, removing the measured `plane flip feature mismatch 0.3435` defect;
* relation/grasp clustering carries measurement covariance through heteroscedastic mixtures and deconvolves it
  from latent predicate covariance; runtime sim adapters publish Track A's measured covariance instead of zero;
* gripper settle times are pooled in seconds across episode rates;
* operators pool incidental context but preserve core object/reference effects; BIC endpoint modes split
  incompatible contact strategies into separate certified skills; execution ranks duplicate modes by measured
  negative-log reliability and does not retry a failed action from an unchanged belief;
* skill convergence is the demonstrated terminal distribution, and stall detection compares measured progress
  with field-commanded progress rather than fixed millimetre/radian constants.

Measured library comparison (`/tmp/symskill_library_91fdf5c.pkl` vs `out/symskill_library/library_modes.pkl`):
operators 236 -> 287 after core-effect pooling plus endpoint-mode splitting; <=2-instance published operators
75 -> 52 (picks 39 -> 24); certificates recomputed valid for every published skill. The worst original bolt
mode (`pick10`, 62 demos, end spread 10.4 cm / 1.87 rad) no longer exists as one attractor; its largest
coherent bolt-table modes now have about 1-2 cm / 0.2 rad spread. Residual small modes remain fragmented when
the data support is genuinely small; seven modes with insufficient trajectories were not published.

Held-out smoke check, fixed scenario `b3_two_nuts_to_pockets` seed 1000, MuJoCo protective stops enforced:
**failure**. `pick27` ended `approach did not converge` with no effect; `pick28` then also failed to converge
and the run ended in a protective stop. Therefore the approach-stall root cause is **not closed**. The correct
next measurement is a per-tick comparison of commanded field progress, TCP contact forces and table clearance
for `pick27`; do not mask this with executor recovery or an override envelope. A full paired >=3-seed ablation
has not been rerun yet, so the older 101-scenario MuJoCo/Isaac table remains baseline evidence, not evidence
for these fixes.


### 5.7 Pivot to the hybrid production architecture (2026-12-01, round 3)

The pure symbol/operator co-invention branch is now evidence and provenance, not the production
direction. Its measured ceiling was structural rather than a single training bug: held-out MuJoCo
success 35/381 (9.2%), train success 24/144, 276 converged pick approaches against 2077
nonconverged approaches, advertised effects in only 122/276 converged picks, and 0/271 real-only
operator effects. Round-2 measurements then showed the same failure in detail on
`b3_two_nuts_to_pockets` seed 1000: the wrong nut-size relation was selected (`R15` instead of
`R18` for `nut_m36`), nut-m30 pick fields approached the M36 nut, the TCP descended beside the
fixture, contacted the fixture at 2.15 s, and then made almost no measured progress while nonzero
joint steps were still commanded. No safety-plane veto or zero-motion servo decision caused that
stall. A counterfactual that removed the support-count prior selected the correct M36 pick and the
pick converged, but the learned place field then drove the held nut into the fixture and reached a
292 N protective-stop peak. Thus even perfect size classification would not make mean-attractor
fields contact-safe.

Production direction: geometry first, learning second. `brain/symskill/hybrid.py` now owns explicit
object-centric schemas (`pick_flat_nut`, `topple_edge_nut`, `seat_nut_pocket`, plus the vertical
`pick_flat_bolt_head` approach), mesh/part dimensions, fixture seat geometry, gripper gap
calibration, uncertainty margins, jaw/wrist footprint clearance, and high-before-low approach
corridors. The shared FF/A* planner still sequences grounded operators, but the atoms and operator
schemas are hand-owned and auditable; no invented object or seat names are used. Continuous motion
is a rate-limited contractive pose-error servo inside those explicit valid regions. The legacy
submission LPV-DS weight files named by the old runtime (`out/submission_weights/
symskill_rc_lpvds.safetensors` and `symskill_rc_operators.json`) are absent in this worktree, so no
weight prior is loaded; the physically validated part dimensions, fixture seats, 2F-140 gap model,
and pinch geometry were ported as constants instead. Low-dimensional adaptation from outcomes is
still future work, not claimed here.

Measured vertical slice, MuJoCo protective stops enforced:

* `b3_two_nuts_to_pockets` seed 1000: **pass**, engine success true, symbolic success true,
  44.05 s, no protective stop. Planned hand-owned sequence: `pick_flat_nut(big_nut)`,
  `seat_nut_pocket(big_nut,hex_m36)`, `topple_edge_nut(small_nut)`, `pick_flat_nut(small_nut)`,
  `seat_nut_pocket(small_nut,hex_m24)`; every action reported done. Safety peaks: TCP force
  1.58 N, momentum 1.87 kg m/s, power 14.32 W. Both final `InSeat` atoms were perceived
  geometrically, not merely assumed from action completion.
* `jm_07_short_bolt_stand_tray` seed 1000 bolt-head approach regression: **approach converged** in
  9.45 s, no protective stop, minimum pinch height 21.4 mm, low-altitude lateral travel 12.7 mm,
  final approach error 1.45 mm. This is a primitive regression, not a full standing-in-tray task
  success; tray insertion and standing remain outside the implemented slice. Seed 1000 draws the
  short bolt leaning, so the target now uses the measured 3D shaft axis rather than projecting it
  into a false flat pose.
* Waypoint mutation evidence correction: the earlier 52.9 mm low-altitude-travel claim did not
  reproduce and is withdrawn. Re-measured on 2026-12-01 by deleting the high-alignment waypoint:
  seed 1001 moved 13.9 mm laterally below 60 mm and failed to converge (42.6 mm final error), while
  seed 1000 was rejected by swept-collision gating before motion and therefore recorded 0 mm travel.
  The useful invariant is the combination of swept-path gating, high-before-low ordering, and no
  descent after a failed high approach; the old 52.9 mm number must not be cited.

Round-3 review hardening:

* Clearance uses the correct tool frame: tool +Y is the wrist-camera side at `(sin yaw, -cos yaw)`.
  Feasibility is checked along the swept translation/rotation path of the wrist camera, gripper
  body, pads and held hex prism against an exact fixture-block SDF with subtracted CAD pockets and
  bores. Regression tests cover the side flip, the real pocket void, and the world-up sign of the
  held-nut yaw offset.
* `InSeat` now mirrors the engine/CAD success test: upright tilt, floor height, centre tolerance
  from pocket/part across-flats clearance plus engine slack, and hex flat alignment from
  `hex_fit_yaw` plus engine yaw slack. `SeatEmpty` is blocked by decoys, wrong-size parts and parts
  jammed in the pocket; `Holding` uses calibrated aperture plus contact or pad-relative pose.
  Regression tests cover a nut resting on the pocket lip, decoy occupancy and an already-seated nut.
* A failed high approach returns failure immediately; neither the bolt primitive nor the topple
  primitive descends or pushes after it. Push/grasp direction selection uses total expected cost
  (rotation time plus clearance risk), not a rule that trades millimetres of clearance for radians
  of rotation. Motion timeouts are budgets derived from the first admissible joint-clamped control
  step rather than the nominal Cartesian cap alone.
* Ordered tasks carry order into the planner state through `OrderReady` facts. Later-part actions
  remain present but are precondition-blocked until earlier goals are actually seated, so the old
  static-filter failure (no route to later goals) is avoided. Execution checks the same ordering
  precondition before each primitive.
* Seating corrects wrist rotation using the measured held-nut hex yaw. Hex symmetry is modulo 60°,
  but arbitrary grasp alignment is not equivalent; the swept collision model carries the measured
  part-in-tool yaw offset through the path.
* Evaluator hygiene: `RC_SAFETY_STOP` is restored after each run instead of being set process-wide
  at import, and the environment closes in `finally` on exceptions.

Required round-3 evaluation, all MuJoCo seed 1000 with protective stops enforced:

| task | engine success | symbolic success | protective stop | time |
|---|---:|---:|---:|---:|
| `b3_two_nuts_to_pockets` | yes | yes | no | 44.05 s |
| `jm_07_short_bolt_stand_tray` bolt approach | n/a (primitive only) | n/a (primitive only) | no | 9.45 s |
| `w_07_n36_on_edge_pocket` | yes | yes | no | 28.35 s |
| `nc_a2_large_nut_then_small_nut` | yes | yes | no | 44.55 s |
| `w_26_ord_two_nuts_pockets` | yes | yes | no | 46.75 s |
| `gp_04_mid_nut_pocket_2decoys` | yes | yes | no | 27.30 s |
| `nc_f1_nut_m24_on_edge_pocket` | yes | yes | no | 27.95 s |
| `hv_05_nut_m36_pocket` | yes | yes | no | 28.65 s |
| `on_02_far_nut_to_pocket` | yes | yes | no | 27.55 s |

The six required pocket cases are `b3`, `gp_04`, `nc_f1`, `hv_05`, `on_02` and `w_07`; all six
passed with no stops. Both ordered specs seated the large nut first and the small nut second. The
raw JSONL artifact is `out/symskill_stats/hybrid_required_round3.jsonl` (local ignored output).

Round-4 review hardening:

* Swept feasibility is checked twice at different levels: a conservative preflight sweep rejects
  impossible commanded motions, then every executed control step sweeps the actual measured joint
  trajectory segment with its measured changing gripper aperture. Rotation contributes to sample
  density through wrist/pad lever-arm distance, so the reviewer's pure-rotation counterexample is
  dense enough to catch the intermediate fixture penetration. Regression tests cover that
  counterexample and tray-wall collision geometry.
* The fixture collision model now includes the CAD tray floor and perimeter walls and the 4 mm
  hex-pocket lead-ins. Pads are represented across the full 27 mm face by overlapping conservative
  spheres. Carried nuts use all engine collision-hull vertices in the measured part-in-tool
  transform captured at the start of the carry; they are no longer represented by a fixed 5 mm
  offset, yaw-only correction, or sparse hand-written prism samples. A 0.5 mm table-contact slop is
  used only for resting-contact numerical penetration; fixture penetration keeps the tighter swept
  margin.
* `Holding` no longer reads simulator contact internals. It uses only the public perception
  stand-in and gripper observables: measured aperture versus the oriented hull width along the
  actual opening axis, no-contact command aperture/finger stall, and part pose relative to the pads.
  The 2 mm aperture slack and 6 mm pad-relative pose slack are explicit three-sigma calibration and
  pose-covariance bounds. Because MuJoCo's small-nut compliant grasp can track the command almost
  exactly while still carrying the nut, verified pad-centred lift height is used as additional
  public grasp evidence; an untouched tabletop nut at the same aperture fails the predicate.
* `SeatEmpty` uses oriented collision-hull overlap, so an edge-on nut over a pocket occupies it even
  when its body centre projection looked empty.
* Motion completion is progress-based. A stage fails when measured error reduction stalls relative
  to the contraction commanded by the control field over a sliding window; there is no extrapolated
  clock deadline or permanent global action exclusion. Failed actions are blocked only in the exact
  perceived state that produced the failure, so a changed state can replan the same schema. The bolt
  primitive reports success only when both approach and subsequent lift succeed.
* Planner regression: the ordered-task test asserts the large nut is planned first and that removing
  `OrderReady` makes the ordered plan impossible.
* Evaluator regression: `RC_SAFETY_STOP` restoration is in the outer `finally`, so even a failing
  `close()` cannot leave the process-wide setting mutated.

Round-4 required evaluation, MuJoCo with protective stops enforced, local CPU, one process:

| task | seed | engine success | symbolic success | protective stop | time |
|---|---:|---:|---:|---:|---:|
| `b3_two_nuts_to_pockets` | 1000 | yes | yes | no | 44.05 s |
| `w_07_n36_on_edge_pocket` | 1000 | yes | yes | no | 28.35 s |
| `nc_a2_large_nut_then_small_nut` | 1000 | yes | yes | no | 44.55 s |
| `w_26_ord_two_nuts_pockets` | 1000 | yes | yes | no | 46.75 s |
| `gp_04_mid_nut_pocket_2decoys` | 1000 | yes | yes | no | 27.30 s |
| `nc_f1_nut_m24_on_edge_pocket` | 1000 | yes | yes | no | 27.95 s |
| `hv_05_nut_m36_pocket` | 1000 | yes | yes | no | 28.65 s |
| `on_02_far_nut_to_pocket` | 1000 | yes | yes | no | 27.55 s |
| `w_46_near_tray_nut_pocket` | 1001 | yes | yes | no | 31.50 s |
| `nc_f2_nut_m30_on_edge_pocket` | 1001 | yes | yes | no | 30.85 s |
| `jm_07_short_bolt_stand_tray` bolt approach | 1000 | n/a primitive | n/a primitive | no | 9.45 s |

The `jm_07` primitive converged with final approach error 1.45 mm, minimum pinch height 21.4 mm,
low-altitude lateral travel 12.7 mm, and lift success. This remains a bolt pick regression, not a
standing/tray task claim. Raw artifact: `out/symskill_stats/hybrid_round4_eval.jsonl`.


Round-5 review hardening:

* Swept collision geometry uses numerically stable rotation angles (correct at exactly 180 degrees),
  continuous convex volumes and exact-sign separating-axis overlap tests. Pads are rectangular
  convex volumes spanning the full 27 mm face; carried parts are convex collision hulls; fixture
  colliders are the engine CAD boxes and convex pocket/tray prism pieces. This catches penetration
  between hull vertices. Runtime collision checks gate each candidate joint step before `_send`;
  a colliding candidate is never commanded. Regression tests cover the 180-degree rotation case,
  the between-vertex tray-wall case, and the no-send candidate gate.
* `Holding` no longer uses absolute carried height. A grasp is believed only after a verification
  lift produces support separation above the highest fixture support plus rigid part/tool co-motion
  in the measured tracked pose and forward-kinematic tool frame. The belief is revalidated against
  the current measured part-in-tool transform and cleared when tracking or attachment is lost. A
  seated nut under closed jaws therefore does not become `Holding` merely because it is high in a
  pocket.
* Seating is verified after release with the engine/CAD `InSeat` geometry. A lip-resting nut is
  explicit belief (`OnSeatMouth`, `GraspableFlat`, and `SeatAvailableFor`); `SeatEmpty` remains the
  strict geometric void test against the chamfered pocket volume. The same planner and primitive
  schemas re-grasp and re-seat from that state. There is no recovery-only branch or retry counter.
  The lip state is planner-representable and the physical re-grasp/re-seat path was verified during
  hardening; the final feedback alignment also prevents most lip occurrences. Failed-motion blocking
  is keyed by the failed action plus measured continuous part geometry quantized at the measurement
  scale, not only by discrete atoms.
* Progress-stall detection no longer uses a 1 s clock window, a fixed 10 percent ratio, or a fixed
  1e-6 command floor. The window is the time the rate-limited field needs to command one resolvable
  normalized progress increment, with a two-tick minimum and two consecutive bad windows for
  hysteresis. Frozen 50 ms, 30 ms and 2 ms control loops all terminate as stalls at 0.20 s, 0.12 s
  and 0.032 s respectively in the reviewer probe.
* Bolt pick success is measured from jaw closure and requires support separation plus rigid
  part/tool co-motion, the same attachment invariant as nuts; there is no distance-only heuristic.
  The head target uses the measured 3D shaft axis and measured head
  centre height. The primitive re-measures the settling/rolling bolt at the high corridor and before
  final descent. It does not use invalid 60-degree jaw rotations as if bolt-head rotation about the
  shaft were free. Seed 1000 displacement is 164.37 mm; seed 1001 displacement is 165.59 mm in the
  focused probe.
* Constants audit. CAD/engine constants are kept: robot base/tool offsets, measured 2F-140 pad
  geometry and gap table, fastener dimensions, fixture block/seat dimensions, 4 mm pocket lead-in,
  tray geometry, engine seat tolerances, and 0.5 mm table-contact numerical slop. The two 1 mm
  aperture allowances are measurement allowances, not task tuning: empty-close measurements across
  commands 0.0-1.0 showed maximum tracking error 0.492 mm; each independent calibration/interpretation
  term rounds that bound up to 1 mm. The 2 mm pinch allowance is the measured servo/pinch positioning
  allowance: passing nut approaches repeatedly converge with residuals around 1.2-1.9 mm, while the
  kinematic FK/IK chain itself is verified to 1e-7 m. Aperture slack now includes measured perception
  covariance (`joint_covariance.json` position variance 1.3217e-5 m², hence 3-sigma position error
  about 10.9 mm) through `pose_uncertainty_margin`. The former 2x no-load multiplier, absolute-height
  grasp rule, 2 mm occupancy inset, and unused 5 s timeout were removed rather than re-justified.
* The vacuous polygon test now uses a strip that crosses hexagon edges without containing any hexagon
  vertex, and is mutation-sensitive. The obsolete pre-refactor `tests/test_symskill.py` collection
  failure was removed with that legacy test file.


Round-5 required evaluation (MuJoCo, protective stops enforced, local CPU, one process):

| task | seed | engine success | symbolic success | stop | time |
|---|---:|---:|---:|---:|---:|
| `b3_two_nuts_to_pockets` | 1000 | yes | yes | no | 44.35 s |
| `w_07_n36_on_edge_pocket` | 1000 | yes | yes | no | 28.35 s |
| `nc_a2_large_nut_then_small_nut` | 1000 | yes | yes | no | 44.75 s |
| `w_26_ord_two_nuts_pockets` | 1000 | yes | yes | no | 46.85 s |
| `gp_04_mid_nut_pocket_2decoys` | 1000 | yes | yes | no | 27.35 s |
| `nc_f1_nut_m24_on_edge_pocket` | 1000 | yes | yes | no | 27.95 s |
| `hv_05_nut_m36_pocket` | 1000 | yes | yes | no | 28.60 s |
| `on_02_far_nut_to_pocket` | 1000 | yes | yes | no | 27.60 s |
| `w_46_near_tray_nut_pocket` | 1001 | yes | yes | no | 31.60 s |
| `nc_f2_nut_m30_on_edge_pocket` | 1001 | yes | yes | no | 30.90 s |
| `w_50_near_robot_nut_pocket` | 1002 | yes | yes | no | 27.45 s |
| `nc_f3_two_nuts_on_edge_pockets` | 1002 | yes | yes | no | 50.80 s |
| `jm_07_short_bolt_stand_tray` bolt pick | 1000 | yes primitive | n/a | no | 8.55 s |

At the round-5 checkpoint the bolt pick displaced the measured bolt by 164.37 mm (31.37 mm to
195.74 mm). Approach error was 2.287 mm; lift error was 5.328 mm. Round 6 adds the tray-standing
slice below.

Remaining risks are explicit: the hybrid slice covers hex-pocket nut placement plus standing a bolt
in the tray; washers, bolt insertion, general regrasping, blocker clearing, continuous-parameter
adaptation, and reliability learning are not yet ported. Noisy-pose execution remains limited by the
pre-recalibration held-part posterior width. The required evaluation is a focused vertical-slice
result, not a full replacement result across the 381-scenario suite.


Round-6 uncertainty and contact-geometry hardening:

* Grasp yaw selection uses the pose distribution rather than a hard 3-sigma position cut.
  `expected_tool_clearance` integrates relative part/fixture translation covariance and sampled
  base-frame fixture rotation perturbations with tensor-product Gauss-Hermite quadrature, extracts
  the resulting fixture yaw from the rotated matrix, and scores each hex-symmetry yaw mode. The
  published Track-A covariance is unchanged. Its orientation standard deviation is about 0.633 rad
  per rotvec coordinate, so grasp feasibility is explicitly perception-precision dependent; Tracks
  E/F must reduce that uncertainty for reliable noisy-pose execution. Expected clearance is a
  selection functional, not a collision certificate: the swept CAD check remains the authority.
* `NoisyPoseEngineAdapter` is the noisy-mean stand-in. Static objects use a 2 mm / 2 degree
  posterior. Once a part is lifted, the adapter adds a fixed held-part error drawn from a 5 mm /
  45 degree posterior, matching Track E's measured pre-recalibration rotational spread (median
  about 39-56 degrees). Errors do not resample every frame and physics is unchanged. This is a
  pessimistic pre-recalibration noise model, not evidence that the recalibrated filter has that width.
* Pad collision geometry now uses the compiled MuJoCo `gripper/*_pad1` box transform. The box has
  half extents 13.5 mm x 32.5 mm x 3.75 mm; its axes map to pinch Y/Z/X; measured free-space pad
  centres move from about 27 mm behind the pinch when closed to 51 mm when fully open. The sweep
  interpolates that aperture-dependent centre instead of using a fixed depth envelope. Convex part
  collision data keeps only extreme convex-hull vertices; dense CAD tessellation points do not
  change the convex hull but made SAT quadratic in practice.
* A verification lift may begin with the carried part resting on its support. The sweep therefore
  treats that initial measured contact as admissible only along a separating path: penetration may
  never deepen, must improve somewhere along the path, and any new or deeper contact remains a
  collision. Merely preserving contact is still rejected.
* The standing-bolt slice uses the measured bolt axis and measured part-in-tool transform. It lifts
  only after support separation plus co-motion, closes the reorientation loop on the measured axis,
  aligns the 65 mm pad-depth direction with the tray's long dimension, chooses the lowest release
  height whose swept corridor is clear, releases, retreats, and requires the engine goal check after
  a 2.2 s settle hold with no protective stop. The tray target is the fixture CAD tray centre plus
  half the bolt's standing length, not a learned attractor.


Round-6 evaluation (MuJoCo, protective stops enforced, local CPU, one run at a time). All rows in this table are oracle results: the runtime scene comes from simulator object
truth, or from noise added around that truth. They are not perception-fed results. The
round-5 truth-mean rows were rerun under the round-6 collision geometry; `nc_f3`, `hv_17`, `hv_18`,
both lip-jam replays, noisy pose, and the bolt pick complete the required round-6 set.

| case | seed | pose mean | engine success | symbolic/primitive success | stop | time |
|---|---:|---|---:|---:|---:|---:|
| `b3_two_nuts_to_pockets` | 1000 | oracle truth | yes | yes | no | 44.35 s |
| `w_07_n36_on_edge_pocket` | 1000 | oracle truth | yes | yes | no | 28.35 s |
| `nc_a2_large_nut_then_small_nut` | 1000 | oracle truth | yes | yes | no | 44.75 s |
| `w_26_ord_two_nuts_pockets` | 1000 | oracle truth | yes | yes | no | 46.85 s |
| `gp_04_mid_nut_pocket_2decoys` | 1000 | oracle truth | yes | yes | no | 27.35 s |
| `nc_f1_nut_m24_on_edge_pocket` | 1000 | oracle truth | yes | yes | no | 27.95 s |
| `hv_05_nut_m36_pocket` | 1000 | oracle truth | yes | yes | no | 28.60 s |
| `on_02_far_nut_to_pocket` | 1000 | oracle truth | yes | yes | no | 27.60 s |
| `w_46_near_tray_nut_pocket` | 1001 | oracle truth | yes | yes | no | 31.60 s |
| `nc_f2_nut_m30_on_edge_pocket` | 1001 | oracle truth | yes | yes | no | 30.90 s |
| `w_50_near_robot_nut_pocket` | 1002 | oracle truth | yes | yes | no | 27.45 s |
| `nc_f3_two_nuts_on_edge_pockets` | 1002 | oracle truth | yes | yes | no | 50.80 s |
| `hv_17_nut_m30_pocket_decoy` | 1003 | oracle truth | yes | yes | no | 30.75 s |
| `hv_18_nut_m24_pocket_2decoys` | 1003 | oracle truth | yes | yes | no | 31.25 s |
| `w_50` lip-jam replay +11.9869 deg | 1002 | oracle truth | yes | yes | no | 20.25 s |
| `w_50` lip-jam replay -11.9869 deg | 1002 | oracle truth | yes | yes | no | 20.25 s |
| `hv_05_nut_m36_pocket` noisy | 1000 | oracle noisy posterior | no | no | no | 21.25 s |
| `jm_07_short_bolt_stand_tray` bolt pick | 1000 | oracle truth | n/a | yes primitive | no | 8.55 s |

Oracle-truth nut results: 14/14 engine and symbolic successes. Lip-jam replays: 2/2. Bolt pick: 1/1
with verified support separation and co-motion. Noisy-pose result: 0/1. The noisy run toppled and
picked the nut successfully, including verified co-motion, but the wide held-part rotational posterior
made the seating pose inconsistent with the fixture; the swept CAD check correctly rejected the final
approach at 1.60 mm penetration rather than colliding. This is a planning/no-go failure, not a hidden
protective stop, and it quantifies the dependence on Track E/F perception precision.


Standing-bolt acceptance (final code, MuJoCo, protective stops enforced). Each run releases, retreats,
then holds the scene for 2.2 s before reading the engine goal/success checks; success is not inferred
from the commanded release.

| task | seed | co-motion lift | measured reorientation tilt | release offset | settled tilt | engine goal/success | stop | time |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `jm_07_short_bolt_stand_tray` (`short_bolt`) | 1000 | yes, 164.45 mm post-closure displacement | 1.937 deg | 10 mm | 0.033 deg | yes/yes | no | 29.40 s |
| `hv_09_bolt_m30_stand_tray` (`bolt`) | 1000 | yes, 164.58 mm | 1.271 deg | 4 mm | 0.013 deg | yes/yes | no | 29.30 s |
| `a4_bolt_standing_in_tray` (`bolt`) | 1000 | yes, 163.53 mm | 1.393 deg | 4 mm | 0.024 deg | yes/yes | no | 29.55 s |

All three standing runs satisfy the slice acceptance: verified co-motion, measured vertical
reorientation, release, stable standing for at least 2 s by the engine check, and zero protective
stops. The slice remains narrow: it does not yet insert a bolt into a vertical bore, regrasp a slipped
bolt, or stand bolts from every seed/pose family.

## 6. Reproduce

```sh
cd <worktree>
# C1 demonstrations (Modal CPU fan-out), pull, summarise
uv run --with modal python -m modal run scripts/modal_symskill_demos.py --seeds 0-39
uv run --with modal python -m modal volume get symskill-data sim out/symskill_episodes/ --force
python3 scripts/symskill_demo_stats.py
# real episodes: import, proprioceptive tracks
PYTHONPATH=. uv run python scripts/symskill_import_real.py
PYTHONPATH=. uv run python scripts/symskill_real_tracks.py
# C2 co-invention (sim + real)
PYTHONPATH=. uv run python scripts/symskill_learn.py --workers 4   # --reuse-extract skips extraction
# C3 MuJoCo evaluation: Modal (resumable), or locally in 2 shards
bash scripts/symskill_eval_until_done.sh heldout 1000-1002 381
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --split heldout --out out/symskill_stats/rerun/heldout_0.jsonl --shard 0/2
# Isaac cross-validation scenarios (engine resets of the held-out specs, seed 1000)
uv run --with modal python -m modal run scripts/modal_symskill_eval.py --split heldout --seeds 1000 --scenarios
# MuJoCo side of the same scenarios, and the actuation counterfactuals
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --out out/symskill_stats/mujoco_paired.jsonl
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --isaac-actuation --out out/symskill_stats/mujoco_isaac_actuation.jsonl
PYTHONPATH=. uv run python scripts/symskill_eval_scenarios.py --isaac-actuation --keep-gravcomp --out out/symskill_stats/mujoco_isaac_gains_gravcomp.jsonl
# Isaac: Modal GPU, or locally with Isaac Sim 6.2 pip in its own venv (one headless instance)
uv run --with modal python -m modal run scripts/modal_symskill_isaac.py::main
uv venv --python 3.12 ~/isaacsim62/venv && uv pip install --python ~/isaacsim62/venv/bin/python \
    'isaacsim[all,extscache]==6.2.0.0' --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
uv run --with modal python -m modal volume get rcb-assets robot/ur_description assets/robot/
uv run --with modal python -m modal volume get rcb-assets robot/ros2_robotiq_gripper assets/robot/
uv run --with modal python scripts/modal_symskill_isaac.py --python ~/isaacsim62/venv/bin/python --out out/symskill_stats/isaac_eval_local.jsonl
uv run --with modal python scripts/modal_symskill_isaac.py --python ~/isaacsim62/venv/bin/python --diag gp_10_nut_m24_tray_m36_pocket,nc_b5_smallest_bolt_tray
# hybrid vertical slice
PYTHONPATH=. uv run python scripts/symskill_hybrid_eval.py --spec out/symskill_evals/evals/tasks/packs/tier_b/b3_two_nuts_to_pockets.json --seed 1000
# pairing and tables
python3 scripts/symskill_eval_summary.py out/symskill_stats/mujoco_paired.jsonl --isaac out/symskill_stats/isaac_eval_local.jsonl --markdown
# tests
PYTHONPATH=. uv run python -m pytest -q tests/symskill
```
