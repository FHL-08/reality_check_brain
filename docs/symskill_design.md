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
`EPS = 1e-3` (strictness of the Lyapunov LMIs), `CONVERGED_POS/ANG = 2 mm / 0.02 rad` (servo resolution
floor of skill convergence), 3-sigma/MAD noise floors in segmentation. Robot limits used by the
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
  stand-in**: true part/fixture poses with zero covariance, emitted as the scene-contract fields of Track A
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
contains a control period or a per-step limit.

`brain/symskill/sim_interface.py` is the only module that knows a simulator's rate and per-step
limits. `ServoAdapter.advance` integrates the field exactly over the adapter's own period
(`SE3LPVDS.flow`, LSODA), maps the integrated controlled-frame pose to a TCP target and moves the
joints there by one damped-least-squares step, clamped by the simulator's per-step joint limit and
2/3 of the robot's flange-speed stop, and admitted only inside the safety box and J1/J3 ranges
(URDF link chain). `ServoAdapter.play` samples the teacher's timed joint trajectories
(`teacher.time_parameterize`: seconds, rad/s, m/s) at the adapter period and dilates time where
the per-step clamp would cut the path. `EngineAdapter` drives the a4979fc engine at its 20 Hz;
`isaac_cell.IsaacAdapter` drives the Isaac twin with the twin's own period and clamp. Track B's
2 ms UR servo driver replaces the adapter by implementing the same interface (`advance`, `play`,
`hold`, `q`, `gripper`, `time`, `scene`); nothing above it changes. All execution results below
were produced through these adapters.

## 5. Results

RESULTS_PLACEHOLDER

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
PYTHONPATH=. uv run python scripts/symskill_learn.py --workers 2
# C3 MuJoCo evaluation (Modal), Isaac scenarios and cross-validation (Modal GPU)
uv run --with modal python -m modal run scripts/modal_symskill_eval.py --split heldout --seeds 1000-1002
uv run --with modal python -m modal run scripts/modal_symskill_eval.py --split heldout --seeds 1000 --scenarios
uv run --with modal python -m modal run scripts/modal_symskill_isaac.py
# tests
PYTHONPATH=. uv run python -m pytest -q tests/symskill
```
