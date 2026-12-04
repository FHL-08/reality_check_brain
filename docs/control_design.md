# Track B safety design

## Cell and inverse kinematics

The official profile uses tabletop world coordinates. The base origin is at
(0, 0, 0.187) m. The bracket clocks the tool by \(7\pi/8\). The palm site is
131.4 mm along tool0 and rotates by \(-\pi/2\) relative to the mount. The wrist
camera uses MuJoCo optical axes. The kinematic profile reads the protective
joint limits from the installed engine. The default local-studio calibration
remains separate.

On the final engine, 128 sampled configurations gave maximum frame errors
of 3.43e-11 m and 5.09e-8 rad across the arm, TCP, bracket and wrist camera.
The maximum elementwise MuJoCo TCP Jacobian discrepancy was 3.43e-11.
In an isolated comparison over 4,096 joint samples, `dqrobotics` 26.4.0a7
agreed with the NumPy TCP dual quaternion to 5.56e-16 and its pose Jacobian
to 7.78e-16 after quaternion sign alignment. Its C++ bindings averaged
2.34/1.86 µs for FK and the pose Jacobian, versus 77.1/325.5 µs for NumPy.
The controller retains the NumPy chain because it also supplies the joint
origins and site frames used by the hard rows in one implementation.

The NumPy dual-quaternion chain supplies poses, joint axes and Jacobians. The
goal solver enumerates UR shoulder, wrist and cosine-law elbow solutions and
refines each bounded seed with SLSQP. It first meets the requested pose
accuracy and then ranks accurate branches by
\(\|(q-q_{\rm current})/v_{\max}\|_2\), a joint travel-time proxy. Joint and
protective limits are hard IK bounds. The goal solver makes a continuity
ranking. Collision viability belongs to the rate controller. The older
`solve_ik` entry point was removed.

## Command kernel and hard rows

Let \(r\) be the last actuator reference, \(v\) the last applied rate, and
\(h\) the engine command period. For proposed rate \(u\), the next reference
is \(r+hu\). The componentwise decrement \(b=h a\) uses one acceleration
vector \(a=(6,6,8,10,10,10)\) rad/s² for the controller and label generators.
The next braking command is \(B(v)=\mathrm{sgn}(v)(|v|-b)_+\).

Hard joint rows bound the command slew, the driver's per-step rate cap and
the signed distance to the position limits. A proposed speed \(s\) toward a
limit needs

\[
D(s)=h\sum_{k\ge0}(s-kb)_+ + T s .
\]

\(T\) uses the engine's servo lookahead plus the feed-forward position shift
per unit rate, \(K_v/K_p\). One physics tick at the joint rate cap is reserved
inside the stops. The outward distance available to \(D\) is the positive
part of the gap less that strip. This keeps a resting state on either
physical limit admissible while forbidding outward travel there. With
\(T\ge0\), \(D((s-b)_+)\le D(s)-hs\). Therefore applying \(u\) leaves its
braking successor within the position and slew rows. The weighted
flange, elbow and palm command-rate bounds hold for every joint
configuration by the lever-arm triangle inequality. Braking reduces every
component magnitude, so it preserves those speed rows.

The remaining command kernel is the minimum signed margin over the current
state and every 5 ms sample of the fixed-scene braking continuation. The
margins are the engine SafetyBox planes on the seven arm origins, the learned
SCA score, and the learned environment scores for each nonexempt pair. The
post-action path starts from the same reference used to integrate the rate.
Encoder pose supplies the tracking Jacobian.

For every post-action sample \(i\), write \(x_i(u)\) for its joint vector.
The hard row is constructed around \(\bar u=B(v)\). The chart bounds each
diagonal secant slope of \(x_i\) below and above across the entire rate box.
It accounts for the kinks where a braking joint reaches zero. Let \(m\) and
\(e\) denote the midpoint and half-width of those slope bounds, \(d\) the
maximum componentwise action difference, and \(H\) an elementwise
absolute Hessian bound on margin \(g\) in the resulting joint box. Set
\(\bar g=g(x_i(\bar u))\) and \(\bar J=\nabla g(x_i(\bar u))\).
For \(t\ge |u-\bar u|\), the sufficient affine row is

\[
\bar g+(\bar J\odot m)^\top(u-\bar u)
-\left[|\bar J|\odot e+
\tfrac12(m+e)\odot H^\top\big((m+e)\odot d\big)\right]^\top t\ge0.
\]

The two error terms bound secant uncertainty and the second-order Taylor
remainder. DH translation lengths bound each geometric Hessian entry. For
the learned margins, each hidden preactivation has known sine/cosine
amplitudes and a bounded interval. The exact extrema of the first and
second derivatives of tanh on that interval bound the Hessian by the chain
rule. No chosen CBF decay constant is used.

A viable state has \(\bar g\ge0\) on the entire braking continuation.
At \(u=\bar u,t=0\) each hard row therefore holds. The accepted action
satisfies every lower bound and admits its own braking suffix, closing the
induction for a fixed scene and exemption set. The auxiliary \(t\) variables
bound absolute action differences. They cannot relax a safety row. An
inadmissible state or a changed scene that invalidates the braking
continuation produces no new command.

The QP minimizes twist error in physical velocity units scaled by the
flange limit and the sum of joint speed caps. The latter bounds angular
speed because every joint axis is a unit vector. The positive diagonal
velocity penalty uses the maximum total joint-angle change in one tick
divided by the individual rate caps. It regularizes the first-order
tracking objective at singularities. There is one Clarabel solve per tick.

## Learned margins and calibration

The final a4979fc engine supplied all collision labels. Its exact collision
geometry was queried offline on the kinematic braking trajectory, at the
physics tick interval. The scene draws used table-height means in ±2 cm,
fixture and part poses, 6×6 object pose covariances, and independent posterior
realizations. Part trajectories also sampled horizontal motion. The final
environment model used 220,000 initial scene labels and 50,000 additional
queries near its preliminary decision boundary. The SCA model used 300,000
separate self-contact labels. The shipped transformer was recalibrated and
evaluated separately. The online SCA architecture was changed to a tanh
network so the hard row can use an explicit local Hessian bound.

The environment inference input contains typed SE(3) object poses and
covariances plus the table plane and its covariance. Pair IDs are explicit
planner inputs. Both models minimize instantaneous learned margins along
the same braking law. The controller reads trained weights and estimated
geometry attributes. It performs no CAD collision queries.

Calibration uses the largest unsafe score in an independent calibration set
as a strict acceptance threshold. The final holds use fresh seeds.
Clopper–Pearson one-sided 95% upper limits are reported both for the event
per trial and conditional on acceptance. The certificate applies to these
sampling populations, with the calibrated open tool and no contact
exemptions. It is a statistical statement about labels. Scene shift,
finger geometry during closure, changed exemptions and impacts in the
physical plant require separate validation.

| Model | Calibration | Final holdout | Accepted | False viable | 95% upper per trial | 95% upper given acceptance |
|---|---:|---:|---:|---:|---:|---:|
| Online environment | 400,000 | 300,000 | 247,621 | 0 | 9.99e-6 | 1.21e-5 |
| Online SCA | 350,000 | 300,000 | 251,529 | 1 | 1.58e-5 | 1.89e-5 |
| Original transformer, recalibrated | 50,000 | 300,000 | 144,447 | 6 | 3.95e-5 | 8.20e-5 |

## Servo validation and remaining guarantee

For substep period \(\delta\), the engine updates its filtered position
\(f_s=r_{\rm next}+(1-\delta/T_{\rm lookahead})^s(f_0-r_{\rm next})\).
The drive torque before clipping is
\(K_p(f_s-q_s)+K_v(u-v_s)\). For a frozen inertia \(M\) under the
no-disturbance, unsaturated plant approximation, implicit velocity Euler
gives

\[
v_{s+1}=(M+\delta K_v)^{-1}
\left[Mv_s+\delta K_p(f_s-q_s)+\delta K_v u\right].
\]

The affine substep velocity depends on initial actuator and plant state.
The final engine measured 0.277 m/s during a zero-command tick following a
valid coherent move. The frozen model predicted 0.250 m/s. Consequently
there is no finite multiplier of the current commanded rate that bounds the
physical peak. A hard physical guarantee needs a certified reachable set
for the servo state, inertia variation and contact impulses. A pose
posterior alone cannot supply an impulse bound. The command-level flange
envelope is hard. The 0.6 m/s plant condition is measured on every substep.

The final evaluation used pack `a4979fcf6edbb147c6e76ac9f7c1f22112e00589`,
MuJoCo 4.0.1, three seeds, and nominal, public and mounted eval profiles. The
harness generated noisy pose posteriors independently of the controller.
It refuses engines with missing SafetyBox hooks and verifies substep samples
on each tick. The 117 episodes and 9,945 control ticks produced zero contacts,
protective stops, clamps, limit violations or inadmissible states. The 27
reachable goals had median and worst terminal position errors of 0.00320 mm
and 0.03721 mm. Peak substep flange speed was 0.544 m/s, in the stretched
J2/J3/J4 test. QP p50/p95/p99/max was 0.230/0.498/0.758/1.221 ms. Full
controller time was 5.650/11.513/13.530/35.976 ms. Safety-row slack is
inapplicable.

The runtime constructor loads the new controller. Its control tick takes a
scene and pair provider from perception and planning. The existing runtime
cannot infer Track A's covariances from its current object representation.
Isaac and hardware still need this provider and a separately validated
servo envelope.

## Reproduction

```sh
export RC_PACK_DIR=/path/to/reality-check-practice
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
uv run --extra policy --extra dev --with clarabel==0.11.1 python -m pytest -q tests/control
uv run --extra policy --extra dev --with clarabel==0.11.1 python scripts/eval_control_faults.py
uv run --extra policy --with mujoco==4.0.1 --with clarabel==0.11.1 \
  python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --task-packs /path/to/task-packs --seeds 23,29,43 --profiles nominal,public,eval \
  --reaches 3 --steps 85
uv run --extra policy --with mujoco==4.0.1 \
  python scripts/eval_control_servo.py --pack-dir "$RC_PACK_DIR"
```

The fault runner inverts every plane sign, flips the learned viability
normal, zeroes the servo lead, and zeroes the substep reserve. Each mutant
fails its own QP test. Generate calibration and holdout inputs with
`eval_control_sca_calibration.py` and `eval_control_env_labels.py`, then train
with `eval_control_train_envelope.py`. SCA training/calibration/holdout seeds
were 4137/8203/34059. Environment initial training, active training,
calibration and holdout seeds were 41/6513/31719/27183.

## Round 3 checkpoint

The environment QP now guards one posterior feature support over the admitted
episode. Recentring a fresh uncertainty set on each estimate can invalidate
the previously certified braking suffix. Each new estimate is checked against
the admitted support, with correspondence by object ID. An estimate outside
the support is inadmissible. The controller continues to test every
nonexempt pair.

For independent Gaussian posterior draws, the whitened sum and difference
each use a chi-square tail of 0.00005. This gives k = 5.42676 in six
dimensions and a union-bound failure probability of 0.0001 per comparison.
For a linear hidden pose feature with tangent derivative J and covariance
Σ, its linear deviation is bounded by sqrt(2) k sqrt(J Σ Jᵀ). The relative
rotation remainder follows the matrix exponential difference integral and
is bounded in operator norm by (norm(a) + norm(b)) norm(a − b) / 2. Shifting
each hidden activation in the adverse direction gives a lower envelope by
monotonicity of tanh. The QP's existing joint-space Hessian bound applies to
that shifted network. Independent audits observed 0 escapes in 300,000
diagonal-covariance Gaussian pairs and 0 in 300,000 full-covariance pairs.
Each one-sided 95% upper bound was 9.99e-6. The probabilistic derivation
covers stationary Gaussian draws. Physical motion must remain within the
admitted feature support.

On the review's 24-episode matrix, the previous implementation rejected
8 episodes under per-tick resampling. The new evaluator resamples every tick
and completed all 1,440 ticks, with 0 kernel errors and 0 live protective
stops. The peak measured flange speed was 0.544 m/s. It also verified both
the applied reference and the reconstructed low-pass filter against the
engine, with zero reported filter error. The largest observed encoder-to-
filter position and rate errors were 0.01643 rad and 0.3101 rad/s.

Independent dynamic probes cloned actual closed-loop MuJoCo state and
executed the same discrete brake law, servo filter, force-limited PD and
physics substep updates to settlement. An audit score was considered near
threshold in the interval [0, logit(0.55)]. Samples within one episode
remain correlated. The counts below are empirical rates, with no independent
binomial interpretation. The archived weights still use kinematic labels
and were trained open. The partially closed and closed runs are stress
probes outside that calibration. Contacts internal to the gripper are
counted separately from arm self-contact.

| Requested closure | Snapshots | Near-threshold environment false viable | Near-threshold SCA false viable | Dynamic stops |
|---|---:|---:|---:|---:|
| Open | 360 | 0/169 | No eligible snapshots | 2, both J3 |
| Half | 600 | 0/173 | 0/170 | 0 |
| Closed | 600 | 0/151 | 0/170 | 0 |

Both J3 stops were on the brake continuation of admitted stretched-arm
states. The live trajectories had zero stops. The two outcomes establish
that the command-reference certificate does not certify the plant.
For the real tracking error e = q − f, the forcing includes
Kv(u − ḟ) − M f̈, the off-diagonal inertia terms if reduced to per-joint
equations, saturation, and any contact or payload disturbance. A bound
based on gravity and Coriolis alone is insufficient.

The pair-calibration auditor reports per-role bounds on the archived open
kinematic population. With each threshold at least as strict as the
previous global threshold, the maximum simultaneous 95% upper bound
conditional on acceptance across the 25 roles was 3.60e-5. Applying this
candidate to the robust QP rejected 14 of the 24 initial states. The
deployed weights retain the global threshold.

For an object whose centre can move a bounded distance (d) from its
initial posterior mean, each hidden pose feature gains a support radius
(d|W_{
m xyz}|_2). This follows from Cauchy–Schwarz and uses a fixed
motion envelope over the episode, so the braking suffix remains in the
same scene set. Track A's current contract supplies pose covariance.
The evaluator additionally supplies a translation envelope derived from
the controlled initial kick and Coulomb stopping distance. The
0.805 m/s kick moved the bolt 27.6 mm. The QP completed the 24-episode
matrix with zero kernel errors or live protective stops. A separate
39-episode, 3,315-tick mounted eval run also had zero kernel errors,
live protective stops, contacts or hard-row residual violations.
Both matrices peaked at 0.5439 m/s in the stretched-arm case. Without the
motion envelope, two of the four strongly moving episodes left the
previous scene support. A new estimate of displacement alone cannot
certify how far the object may subsequently travel.

The measured coupled frozen-mass PD predictor had worst one-tick
position and velocity residuals of 0.257 mrad and 9.19 mrad/s on
pulse-and-stop tests. On reversals the worst residuals were 0.481 mrad
and 45.5 mrad/s, and J1–J3 each reached the actuator force limit.
Off-diagonal mass reached 1.78 kg·m² in these probes. Changing the brake
to a one-tick reference stop reproduced the J3 failure. These residuals
are observations. A runtime bound also needs actuator saturation and
coupling, reachable-set inertia and bias bounds, gripper and payload load,
and a certified terminal tail for the sampled engine.

The six new injected faults and four earlier ones each fail their focused
test. With the locked policy and development extras, 36 tests in the
affected collection scope collect with the optional legacy PyBullet suites
skipped. Full repository collection still has unrelated legacy submission
imports and undeclared CVXPY dependencies.

```sh
export RC_PACK_DIR=/path/to/reality-check-practice
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --extra policy --extra dev python -m pytest -q tests/control
uv run --locked --extra policy --extra dev python scripts/eval_control_faults.py
uv run --locked --extra policy python scripts/eval_control_posterior.py
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --seeds 23,29 --profiles nominal,public --groups reach,table,fixture,stretched-coherent,moving-part \
  --reaches 2 --steps 60
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --seeds 631,937 --profiles public --groups fixture,moving-part,stretched-coherent \
  --steps 60 --audit-braking --moving-kick-mps 0.12
uv run --locked --extra policy python scripts/eval_control_servo.py --pack-dir "$RC_PACK_DIR"
```

## Dynamic training and held-out audit

`eval_control_env_labels.py --dynamic` now records the brake rollout from
the actual actuator and physics integration. The offline sampler covers
tilted tables, full six-dimensional pose covariances and selected kit size
ranks. The initial randomized states have (r=f=q) and sampled encoder
and prior command velocities. Closed-loop records instead start with the
live encoder state and exact actuator history. Both sample every 5 ms and
record the final integrated state. The aperture feature is the measured
driver-joint opening fraction at each sample. Its conversion to Track A's
aperture in meters and its plant prediction are pending.

The sampled rollouts use the existing reference slew. A regression test
compares the replay's final position and velocity with the engine's own
`_drive` and checks that both endpoints are present in its label path.
The replay horizon limits the filter's remaining initial deviation to
square-root machine epsilon. The data do not establish a physical
terminal-set bound. In 360 closed-loop snapshots, two stretched-arm brakes
crossed J3 by 0.209 mrad. An immediate reference stop had the same two
failures. The largest measured brake-replay flange speed was 0.5431 m/s.

The two offline candidates were fitted on 9,000 sampled open rollouts,
calibrated on 3,000 independent open rollouts and evaluated on 3,000 fresh
rollouts per closure. The table gives false-viable counts among accepted
rollouts and one-sided 95% upper rates conditional on acceptance.
Each trial is a randomized initial state, separate from the serially
correlated closed-loop snapshots.

| Closure | Environment | SCA | Worst simultaneous environment role bound |
|---|---:|---:|---:|
| Open | 0/1,507 ≤ 0.199% | 4/2,228 ≤ 0.411% | 0.484% |
| Half | 1/1,321 ≤ 0.359% | 0/1,799 ≤ 0.167% | 0.551% |
| Closed | 0/1,117 ≤ 0.268% | 0/1,415 ≤ 0.212% | 0.652% |

The role bounds are simultaneous across 25 roles and three populations.
They evaluate an isolated nonexempt role and do not imply a rate for
arbitrary planner-selected exemption policies. The dynamic environment
candidate accepted 120 of 360 recorded closed-loop states, while SCA
accepted all 360. Neither candidate accepted a closed-loop state in its
near-threshold band. The existing deployed-score counts above are the
available near-threshold evidence. The dynamic candidates were kept
offline because their inputs include the future plant trajectory and
aperture. Held parts, unobserved objects, repeated same-type objects and
size-specific calibration remain outside these results.

An environment training experiment added 3,000 newly simulated rollouts
selected near the first dynamic candidate's boundary
(`--active-model`, seed 30059). Against the same held-outs, its open,
half and closed counts were 0/1,479, 1/1,330 and 0/1,179. The half-closed
error persisted. This is a comparison on shared holdouts.

```sh
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --seeds 631,937 --profiles public --groups fixture,moving-part,stretched-coherent \
  --steps 60 --moving-kick-mps 0.12 --brake-records /tmp/track-b-closed-loop.npz
for item in 'train 9000 48263 0' 'cal 3000 51371 0' 'open 3000 67181 0' \
            'half 3000 81281 0.5' 'closed 3000 86591 1'; do
  read -r split samples seed closure <<< "$item"
  uv run --locked --extra policy python scripts/eval_control_env_labels.py \
    --pack-dir "$RC_PACK_DIR" --samples "$samples" --seed "$seed" --closure "$closure" \
    --dynamic --output "/tmp/track-b-$split.npz"
done
uv run --locked --extra policy python scripts/eval_control_train_envelope.py \
  --train /tmp/track-b-train.npz --calibrate /tmp/track-b-cal.npz --evaluate /tmp/track-b-open.npz \
  --evaluate /tmp/track-b-half.npz --evaluate /tmp/track-b-closed.npz \
  --closed-loop /tmp/track-b-closed-loop.npz --device cuda --batch 64 --epochs 12 \
  --output /tmp/track-b-env-candidate.pt
```

Run the same training command with `--self-collision` and a separate
output to fit SCA. Use `eval_control_pair_calibration.py` to fit and
audit per-role thresholds against the same dynamic calibration and
three held-out populations.

## Hold-reference plant model

The candidate plant program applies one rate (u) for one control tick
and then holds (r+h u). The nominal model reconstructs the cabinet filter
exactly and freezes the arm inertia at the measured joint position. It
uses the implicit update with (M+delta K_v) and evaluates the local
Coriolis tensor on the zero-action path. The resulting joint positions,
velocities, requested actuator torques and actuator targets are affine
in (u).

For a rigid tool, each entry of the arm mass matrix is a trigonometric
polynomial of degree at most two per joint. The base joint is a common
rigid rotation and drops out of the inertia. The model derives its
Hessian bound from the absolute Fourier coefficients of the official
MuJoCo mass matrix. Local first derivatives and that Hessian bound give
the inertia and Christoffel coefficient intervals around the measured
state. For a rigid held-part hypothesis, the catalogue mass, inertia and
posterior hand-frame COM bound contribute additional inertia, Coriolis
and gravity ranges.

The force residual includes the product of the inertia error and the
actual implicit acceleration. A nonnegative inverse of its comparison
matrix bounds that residual. The absolute discrete impulse response
propagates the residual to a position and velocity interval. A verified
post-fixed interval covers the infinite hold tail. Signed affine rows
cover both sides of joint and actuator bounds, the workspace planes, and
the Cartesian speed limits. The learned rows also subtract their
Taylor remainder over the plant interval. The rows tighten as the
control action approaches the edge of the certified interval.

This is a conditional certificate for a rigid tool and an explicit
external torque box. The final cell has articulated gripper motion,
contact forces and unobserved finger states. The rigid tube recognized
both original J3 violations in the 120 stretched-arm replays. With no
external torque allowance, the actual plant left that tube in 118
snapshots, with a maximum position excess of 1.21 µrad. This falsifies
the zero-disturbance premise. A replay-derived maximum alone would not
prove a torque envelope. The deployed controller still uses the
command-reference program.

The moving-part evaluator now estimates slide support from a synthetic
noisy velocity observation with covariance (2Sigma_p/h^2), the
covariance of two independent pose observations separated by one tick.
The observed mean and its Gaussian support give a speed radius. The
smaller of the part and table friction coefficients gives the assumed
Coulomb deceleration for passive horizontal sliding. The estimator uses
the noisy velocity observation and friction to set the support radius.
Across four moving-part episodes
the maximum radius was 109.3 mm, the part moved 27.6 mm, and all 240
ticks completed with zero kernel errors and protective stops. This test
uses a synthetic velocity sensor. Track A's current contract supplies
pose estimates and covariances.

```sh
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --seeds 631,937 --profiles public --groups stretched-coherent --steps 60 --audit-plant
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --seeds 23,29 --profiles nominal,public --groups moving-part --steps 60
uv run --locked --extra modal modal run --detach scripts/eval_control_modal.py::main \
  --run hold-reference-v1 --samples-per-population 300000 --seed 419751
```

### Conditional plant QP replay

The plant experiment uses the requested catalogue gravity envelope as
its external torque box. It matches the disturbance in the zero-action
and proposed-action trajectories when it bounds their difference. The
matched difference bound vanishes with the action. An accepted command
shifts each certified substep margin by one tick and uses the terminal
bound for the remaining samples. The next QP may reuse that zero-action
margin after it checks that the measured arm lies in the predicted
state interval. The workspace and learned rows account for sensitivity
around the uncertain zero-action trajectory.

In the first open stretched-arm comparison, all 120 hold replays stayed
within the measured limits. The original reference QP had two J3
violations on the same cases. The matched-disturbance version had zero
live stops, brake stops, position or velocity tube misses, and actuator
saturation samples on 240 half-closure fixture and stretched-arm ticks.
Its flange peak was 0.295 m/s. These are simulation results for the
declared torque box. The articulated-gripper disturbance domain and the
threshold calibration for the plant QP still require a separate proof.

The final open adversarial matrix covered 1,200 live ticks and 1,200
hold replays across two seeds. It included both directions at J1 and
J3, table and fixture targets, self-collision targets, high speed,
stretched coherent movement and a moving part. It had zero
inadmissible ticks, stops, tube misses or actuator saturation samples.
Peak live flange speed was 0.2955 m/s. Full controller p50 was 116.0
to 129.0 ms across the two Modal workers. QP p50 was 1.60 to
1.72 ms. The test measured virtual-time trajectories without a
real-time execution deadline.

### Held geometry and first large holdout

The held-part sampler attaches each catalogue part at a sampled
hand-frame pose and records its contacts separately from the gripper.
The training inputs include the relative transform, part dimensions,
mass and measured pad gap in metres. The pilot trained on 5,400 trials
and observed false-viable counts of 1/73 open, 0/132 half and 1/135
closed among accepted trials. These trials used two parts per loose
family. The fitted interval support and the pilot model remain offline.

The unladen hold-reference audit used 30,000 training trials, 50,000
calibration trials per aperture and 300,000 held-out trials per aperture.
It cycled through the full catalogue of part sizes. The table gives
false-viable counts and one-sided 95% upper probabilities per trial.

| Aperture | Γ_env count and bound | SCA count and bound | Worst simultaneous role bound |
|---|---:|---:|---:|
| Open | 1, 1.915e-5 | 2, 2.563e-5 | 9.130e-5 |
| Half | 1, 1.915e-5 | 1, 1.915e-5 | 1.119e-4 |
| Closed | 0, 9.986e-6 | 1, 1.915e-5 | 1.017e-4 |

The bound uses the Bernoulli KL tail inequality for independent
non-identical size strata. Simultaneous role bounds include the three
apertures and 25 roles. The open and half global Γ_env errors had 7.12
and 3.34 mm penetration. The worst per-role error reached 64.7 mm.
Several part–shoulder roles had at most one labelled contact in the
30,000 original training trials. Supplementary training samples now
place parts around arm links and bracket actual MuJoCo contact
surfaces. For example, the washer–upper-arm role increased from three
contact trials to 128 after adding 36,000 boundary-focused trials.
The new fit balances safe and contact labels within each role.

```sh
uv run --locked --extra modal modal run --detach scripts/eval_control_modal.py::main \
  --run boundary-training-v2 --samples-per-population 12000 --seed 823509 --hard-boundaries
uv run --locked --extra modal --extra policy modal run --detach scripts/eval_control_modal.py::diagnose \
  --run hold-reference-v1 --score-report /tmp/control_R3_full_modal_scores.json \
  --output /tmp/control_R3_false_viable_diagnostics.json
uv run --locked --extra modal modal run --detach -m scripts.eval_control_plant_modal \
  --output /tmp/control_R3_plant_matched_half.json --seeds 631,937 --closure 0.5 \
  --groups stretched-coherent,fixture
```

### Final 20 Hz hold-reference audit

The boundary-trained weights were frozen before scoring. Calibration and
holdout each used 300,000 independent dynamic trials per aperture. The
calibration base seed was 856003 and the holdout base seed was 881303.
The pack and MuJoCo versions match the earlier audit. The reported upper
bounds are one-sided at 95%. The near-threshold band is the accepted
margin up through logit(0.55), an audit definition.

| Aperture | Γ_env false viable / accepted | SCA false viable / accepted | Worst isolated role, pointwise / simultaneous per-trial upper rate | Near-threshold Γ_env / SCA |
|---|---:|---:|---:|---:|
| Open | 0 / 3,435 | 0 / 182,305 | 1.915e-5 / 3.561e-5 | 0 / 411 and 0 / 2,309 |
| Half | 0 / 5,009 | 0 / 186,040 | 2.563e-5 / 4.356e-5 | 0 / 554 and 0 / 2,450 |
| Closed | 0 / 6,793 | 0 / 188,726 | 3.144e-5 / 5.059e-5 | 0 / 782 and 0 / 2,362 |

Each of the six global per-trial upper rates was 9.986e-6. The Γ_env
acceptance rates were 1.15%, 1.67% and 2.26%. The corresponding upper
rates conditional on acceptance were 8.72e-4, 5.98e-4 and 4.41e-4 for
Γ_env and 1.64e-5, 1.61e-5 and 1.59e-5 for SCA. Isolated roles missed
the 1e-5 target even pointwise. The simultaneous bound across 75 roles
and aperture cells needs at least 731,319 trials per cell even with
zero false viable. The near-threshold rows describe randomized
holdouts. The earlier closed-loop counts describe the deployed
20 Hz scores.

On an independent repeated-part pilot with 3,000 trials per aperture,
the audit recorded zero global false viable. Γ_env accepted 11, 17 and
17 trials respectively, and SCA accepted 1,812, 1,854 and 1,892.
The resulting per-trial upper rate was 9.981e-4. The held-part pilot
above remains the available held-part evidence. The fitted thresholds
and rates apply to the 20 Hz plant and its sampled population.

The Modal scoring run `ap-UnYtyUVS0jvs23OzZEIP6g` used
`calibration-hold-v2`, `hold-reference-v2` and `repeated-parts-hold-v1`
in the `track-b-dynamic-labels` volume. The environment and SCA model
SHA-256 digests were
`1413bf80612e5455568106a2554bdbda5d3c39e4d03e263ca36fa5b898e83c44`
and `0218db4d77bd6ef515888abe3c4a80e1259216ef2777c86949df8bdcd6c4a25a`.

```sh
uv run --locked --extra modal modal run --detach scripts/eval_control_modal.py::main \
  --run calibration-hold-v2 --samples-per-population 300000 --seed 856003
uv run --locked --extra modal modal run --detach scripts/eval_control_modal.py::main \
  --run hold-reference-v2 --samples-per-population 300000 --seed 881303
uv run --locked --extra modal --extra policy modal run --detach scripts/eval_control_modal.py::score \
  --calibration-run calibration-hold-v2 --calibration-per-population 300000 \
  --holdout-run hold-reference-v2 --repeated-holdout-run repeated-parts-hold-v1 \
  --output /tmp/control_R3_hold_v2_scores.json
```

## 500 Hz servo model

The independent MuJoCo driver uses the a4979fc robot and cell
geometry and integrates once per 2 ms command. The URScript manual
specifies a 2 ms servoJ command, a gain range of 100 to 2,000, and
lookahead of 0.03 to 0.2 s. The defaults are 300 and 0.1 s. The manual
describes lookahead as projecting measured position with measured
velocity. The current UR12e specifications give 120°/s for J1 and J2
and 180°/s for the other joints. The joint effort limits are taken from
the official UR model. UR's published joint-limit configuration leaves
maximum joint acceleration unspecified. For speedJ, the URScript
argument supplies the requested leading-axis acceleration.
[servoJ manual](https://www.universal-robots.com/manuals/EN/HTML/SW5_20/Content/prod-scriptmanual/G5/servoj_qavt0-008lookahead_time.htm)
[speedJ manual](https://www.universal-robots.com/manuals/EN/HTML/SW5_20/Content/prod-scriptmanual/G5/speedj_qdat.htm)
[UR12e specifications](https://www.universal-robots.com/manuals/EN/HTML/SW10_15/Content/prod-usr-man/complianceUR12e/H_g5_sections/appendix_g5/tech_spec_UR12e.htm)
[UR joint limits for ROS](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/rolling/config/ur12e/joint_limits.yaml)

The simulated torque request is (K(r-q-Lv)), with (L) the lookahead
in seconds. The simulator uses the a4979fc actuator stiffness as a
prior at gain 300 and scales it linearly with the gain. The stiffness,
the gain-to-torque mapping, any delay inside the cabinet and the
protective-stop transient have no hardware identification data in
this worktree. The driver writes the position reference directly. The
lookahead contributes the damping (D=LK). The native MuJoCo
transmissions enforce the joint torque limits. The speedJ simulation
moves its velocity reference toward the requested velocity by at most
(h a) on the leading axis while keeping the direction of the
difference. It uses the same damping to track that velocity reference.

The simulated cabinet latches the first measured violation. It checks
the a4979fc SafetyBox, J1 and J3 ranges and the 0.6 m/s flange limit
at each integrated sample. It also monitors encoder joint speeds and
the cell's force, momentum and mechanical power limits. Once latched,
the driver retains a powered hold at the measured pose for the rest
of the episode. The cabinet's firmware trips and stopping distances
still need identification from the real robot.
[UR e-Series service manual](https://www.universal-robots.com/manuals/EN/PDF/Shared/service-manual_e-series/e-Series_Service_Manual_en.pdf#page=123)

For servoJ, the plant predictor reconstructs (r) from the last
transmitted target and uses the measured (q,v). It has no target
filter state independent of (r). At the proposed command (u) it
holds (r+hu), where (h=2) ms. With local frozen mass (M_0),
implicitfast integrates

[
v^+ = (M_0+hD)^{-1} [M_0v+hK(r+hu-q)-hC_0],qquad q^+=q+hv^+.
]

The response is affine in (u). The same local inertia gradient,
Coriolis and external-load comparisons bound its finite prefix and
infinite hold tail. The unit tests exercise the torque projection,
speedJ acceleration, J3 latching, and predicted plant state and effort
for a nonlinear 2 ms hold. The servoJ profile is a simulation model.
The 500 Hz controller and model calibration are separate acceptance
checks.

### Cached plant rows

The cached program uses an exact nominal state update per 2 ms tick
and an outer bound on its error. Write the scaled nominal state as
\(x=(q-r_0,hv)\), with \(r_0\) the reference at refresh, and let
\(d=r-r_0\). The frozen-mass system is
\(x^+=A x+(I-A)E d+G w\), where \(E d=(d,0)\).
The local inertia comparison checks a componentwise torque bound
\(\bar w\) for every state and reference in the chart. The set of
arbitrary reference histories inside the chart is bounded with
\(\sum_{j\ge0}|A^j G|\), applied to the reference torque range plus
\(\bar w\). The chart checks that the resulting joint and velocity
range in turn bounds the inertia and Coriolis residual. This yields an
enclosure by induction up to the refresh time and through the hold.

The workspace and learned lines subtract the Hessian remainder
over that entire joint range. A new posterior estimate must belong
to the support used to compute the learned lines. Contact
permissions stay fixed for a chart. Independent bounds on joint,
Cartesian and actuator effort lead to rows of the form
\(c^\top x+e^\top d\le b\). The measured state must stay in the
accumulated error tube.

At a fast tick the next reference is affine in the QP rate. The
program tests the hold at each remaining 2 ms sample in the chart's
prefix. At its terminal sample it applies a discrete Lyapunov
metric with \(\lVert S A S^{-1}\rVert_2<1\). A linear epigraph of
\(\lVert S(x_H-E d)\rVert_1\) bounds the homogeneous tail, and the
infinite absolute impulse sum bounds the forced tail. All rows are
hard. The fast QP removes a row only when its maximum over the
current reference-constrained action box is already within its
bound. When the proposed reference is held at the next tick, the
nominal continuation and absolute error bounds are the previous
solution's suffix. This preserves the hold witness within the
current chart.

The replays evaluate eight- and sixteen-tick refresh intervals. Each chart
admits one tick of reference displacement at the largest uniform
joint rate contained in the Cartesian speed rows. Its external torque box is the same
explicit catalogue gravity premise used for the earlier plant
experiment. Results are conditional on that bound and on the
simulated servo.

The fast loop continues to use the active certification while a separate
process prepares the next one. At dispatch, let \(y\) be the measured state
relative to the current reference. The old program constrains subsequent
references to a box of half-width \(w\) about that dispatch reference.
The new certificate uses the componentwise maximum, over the preparation
interval, of

\[
\left|(A^j-I)y\right|+
\sum_{\ell=0}^{j-1}|A^\ell G|(K w+\bar w).
\]

Here the old chart supplies \(A\), \(G\), and its verified force error
\(\bar w\). The new chart includes this entry radius in its own inertia
and learned curvature bounds. At transfer the encoder sample and the
current reference must be in the prepared chart's entry set, and the
held reference must satisfy its rows. The active chart continues to
certify commands through its original prefix while preparation or
admission is pending. A rejected candidate leaves that certificate in
force. The QP admits one action per tick with hard rows throughout.

The evaluator measures worker refresh and fast QP time separately.
The paced timing run releases at 2 ms intervals and measures
scheduled release to command completion, including any serial
simulation and observation delay from the previous tick. The
independent hold replay runs outside the paced timing test.

### ServoJ replay and timing evidence

The a4979fc public-profile replay used seeds 631 and 937, an open
gripper, 120 control ticks per episode, a 16-tick refresh interval
and an independent hold replay every tenth tick. J3 includes both
requested directions. The live
replay used the existing open-tool margins while the servoJ candidate
weights trained independently.

| Rollout | Live ticks | Independent holds | Live flange peak, m/s | Hold flange peak, m/s |
|---|---:|---:|---:|---:|
| Reach | 960 | 96 | 0.01274 | 0.01251 |
| Fixture | 240 | 24 | 0.01279 | 0.01256 |
| J3 | 480 | 48 | 0.01241 | 0.01208 |
| Stretched coherent | 240 | 24 | 0.02092 | 0.02004 |
| Moving part | 240 | 24 | 0.01267 | 0.01246 |

All 18 episodes completed. The replay had zero admission errors,
protective stops, torque saturation samples, constraint residual
violations, hold tube misses or global false-viable labels. One
chart took 34.88 ms and missed its 32 ms refresh window. The replay
completed 124 chart handoffs. The reachable-goal median terminal
position errors were 124.9 mm and 98.2 mm across the two seeds
at 240 ms of virtual time.
The one-tick reference support limits the rate of progress toward
a distant goal. The replay did not exercise the flange near 0.6 m/s.
[Modal replay](https://modal.com/apps/fhl-08/main/ap-FIG3r1ZeBTBFX0mzrnLpCu)

The local paced runs used one reach per seed and the same other
groups. They shared the dual-quaternion chain between encoder pose
and Jacobian evaluation. The 8- and 16-tick worker windows were
16 and 32 ms. Startup includes initializing the separate process
and completes before the first timed release.

| Refresh interval | Completed handoffs | Late refreshes | QP p50 / p95 / p99, ms | Controller p50 / p95 / p99, ms | Controller over 2 ms | Scheduled release over 2 ms |
|---|---:|---:|---:|---:|---:|---:|
| 8 ticks | 165 | 2 | 0.074 / 0.164 / 0.286 | 0.708 / 0.981 / 2.036 | 16 / 1,440 | 238 / 1,440 |
| 16 ticks | 83 | 0 | 0.083 / 0.189 / 0.311 | 0.820 / 1.705 / 2.074 | 18 / 1,440 | 657 / 1,440 |
| 16 ticks, redundant tail rows removed | 84 | 0 | 0.029 / 0.072 / 0.185 | 0.508 / 0.873 / 1.343 | 1 / 1,440 | 187 / 1,440 |

The longer refresh window met the worker deadline in this run. The
full loop still exceeded the 2 ms command deadline. The scheduled
release metric includes serial MuJoCo and synthetic estimator work
and host scheduling. It is a wall-clock measurement, with missed
release time carried into the next tick.

### ServoJ pilot calibration

Separate 500 Hz candidates trained on 36,000 boundary-biased
trajectories. Pilot calibration and validation each used 384
independent trials per aperture. The table uses per-role thresholds
and the training support filter.

| Aperture | Γ_env false viable / accepted | SCA false viable / accepted | Near-threshold Γ_env / SCA | Worst isolated role |
|---|---:|---:|---:|---|
| Open | 0 / 305 | 0 / 293 | 0 / 7 and 0 / 3 | 0 false viable |
| Half | 0 / 272 | 0 / 308 | 0 / 3 and 0 / 3 | Table/gripper, 1 / 287 |
| Closed | 0 / 280 | 0 / 304 | 0 / 2 and 0 / 3 | 0 false viable |

For each aperture, zero global events in 384 independent trials
give a one-sided 95% per-trial upper bound of 0.00777. The isolated
half-closure error was 0.377 logit above threshold with 4.73 mm
penetration. The recorded plane offset standard deviation was
4.67 mm. Applying its Gaussian posterior support to this score
left 0.348 logit of positive margin, so uncertainty inflation alone
did not resolve this missed contact. The full-size independent
calibration and holdout use separate seeds from the pilot. Both
pilot candidates scored zero global false viable on the 216
closed-loop brake snapshots saved during the preceding eight-tick
refresh replay at their global pilot thresholds. Neither had a snapshot in the
near-threshold band, so the closed-loop near-threshold rate is
unmeasured. The snapshots are serially correlated.
[Candidate fit](https://modal.com/apps/fhl-08/main/ap-Hd84dUO85xJsNErLMwrABe)
[Pilot scoring](https://modal.com/apps/fhl-08/main/ap-h0DlDkw2T4wc9skLwnC1Dt)
[Pair replay](https://modal.com/apps/fhl-08/main/ap-kzVYyx2K002KnKEC9CxMBP)

The held-part and repeat-object pilot completed 3,000 raw dynamic
labels per aperture. It observed 259 environment-contact trials in
each aperture population, and 381, 374 and 328 self-contact trials
for open, half and closed. It still requires a compatible fitted
held-part score and independent per-role calibration. The candidate
weights described above apply to the unladen schema.
[Held-part label job](https://modal.com/apps/fhl-08/main/ap-uXiYQTOLWKlcLTzDVQFymU)

```sh
export RC_PACK_DIR=/path/to/reality-check-practice
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
uv run --locked --extra policy --extra dev python -m pytest -q tests/control
uv run --locked --extra policy --extra dev python scripts/eval_control_faults.py
uv run --locked --extra modal modal run --detach -m scripts.eval_control_plant_modal \
  --servoj --refresh-ticks 16 --steps 120 --audit-stride 10 \
  --output /tmp/servoj-replay.json --record-run servoj-2ms-closed-loop-pruned-v1
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --servoj --plant-program --refresh-ticks 16 --pace-control --reaches 1 \
  --groups reach,fixture,J3,stretched-coherent,moving-part --seeds 631,937 --profiles public --steps 120
```

The resumed full-scale calibration and holdout each target
300,000 dynamic samples per aperture. Their base seeds are 948311
and 925177. The app jobs reuse complete, compatible shards.
[Calibration labels](https://modal.com/apps/fhl-08/main/ap-GXMIKjCWk5sSABUawmA3Cn)
[Holdout labels](https://modal.com/apps/fhl-08/main/ap-c6bTJtbbE92uT1QZQq1iVQ)

### Reference width and paced loop

Chart half-width is the number of reference ticks multiplied by the 2 ms
period and the uniform joint rate that fits the cell's Cartesian speed
limits. Changing this width changes the handoff reachable set and the
plant and collision certificates with it. The width sweep used seeds 631
and 937, 120 ticks, four reach targets per seed, and the same five rollout
groups and 16-tick chart refresh as above.

| Reference width, ticks | Reach median terminal error, mm | Rejected chart handoffs |
|---|---:|---:|
| 1 | 105.22 | 0 |
| 2 | 103.10 | 0 |
| 4 | 99.58 | 2 |
| 8 | 95.57 | 42 |

The two-tick width completed all 18 episodes in the offline dynamic audit.
Over 2,160 live ticks and 216 independent hold replays, the largest flange
speeds were 0.04162 and 0.04013 m/s respectively. Both J3 cases stayed within
their limits. There were zero protective stops, QP residual violations,
admission errors, tube misses, or false-viable labels at the live replay
thresholds. This test leaves the one-tick default in place while evaluating
the two-tick chart as a candidate. Four and eight ticks increased handoff
rejections even though the active certificate admitted every live tick.
[Two-tick replay](https://modal.com/apps/fhl-08/main/ap-ZbwdeFLTmsmt6mXll6ZjJu)

The replay with Clarabel workspace reuse repeated all 18 episodes and
216 hold snapshots without a stop, rejected handoff, admission error,
tube miss or false-viable label. Live and hold flange peaks were
0.04126 and 0.04006 m/s. All 126 chart handoffs completed within their
refresh window. Both replays used the existing open-tool weights.
[Replay with workspace reuse](https://modal.com/apps/fhl-08/main/ap-rYKeWjVgMKtvbp9pVkNR25)

Paced timing uses the same scenarios without independent hold replays.
The estimator batches synthetic observations and telemetry batches contact
inspection. Each plant step still runs the official SafetyBox. The fast QP
reuses a Clarabel workspace when the chart proves all rows beyond the rate
box redundant. A test checks the updated workspace on a changing objective
and bounds against a fresh solve. QPs with additional hard rows retain every
row. The scheduler keeps absolute 2 ms releases during both runs.

| Release wait | QP p99, ms | Controller p99 / max, ms | Controller over 2 ms | Command deadline misses | Cycle completion misses |
|---|---:|---:|---:|---:|---:|
| Sleep | 0.327 | 1.129 / 1.540 | 0 / 2,160 | 164 / 2,160 | 279 / 2,160 |
| Spin | 0.254 | 0.909 / 1.643 | 0 / 2,160 | 58 / 2,160 | 106 / 2,160 |

Both runs had zero late refreshes and zero rejected handoffs. Spinning
occupies the control CPU while waiting. It reduced median timer wake
lateness from about 58 µs to 0.09 µs. Batched telemetry took about 0.04 ms
at the median, compared with 0.32 ms before batching. In the spin run,
per-group p99 was 0.32–0.61 ms for observation, 0.50–0.83 ms for plant step
and read, and 0.074–0.106 ms for chart handoff. Plant and observation
delays accumulate into late cycle starts even with a precise timer wake.
The command deadline measures when the controller returns. Cycle completion
also includes the current MuJoCo step, encoder read, and telemetry. These
runs measure software on this host. The 2 ms end-to-end target remains open.

A spin-run repeat with thread CPU timing had 5 command and 14 cycle
misses in 2,160 ticks, with controller p99 of 0.719 ms. All cycle misses
occurred during reaches and J3. Median active CPU time on the missed
cycles was 2.37 and 2.09 ms respectively. Their maximum active time
off CPU was 5.2 µs. In that repeat, spikes in computation and backlog
accounted for the misses. The different run counts show why a single
latency measurement gives limited evidence about this host's deadline.

```sh
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --servoj --plant-program --refresh-ticks 16 --reference-ticks 2 --pace-control --spin-release \
  --groups reach,fixture,J3,stretched-coherent,moving-part --seeds 631,937 --profiles public --steps 120
uv run --locked --extra modal modal run --detach -m scripts.eval_control_plant_modal \
  --servoj --refresh-ticks 16 --reference-ticks 2 --steps 120 --audit-stride 10 \
  --output /tmp/servoj-width-2-replay.json --record-run servoj-2ms-closed-loop-width-2-v1
```

Scoring these held brake snapshots at the frozen pilot cuts rejected
all 216 for Γ_env support. Its training scenes use yaw-only orientation
means, which fix the vertical components of both encoded rotation
columns at zero. Resampled roll and pitch in the observations leave this
support even when the robot stays far from contact. SCA accepted all
216 snapshots with no false-viable labels and no near-threshold sample.
The replay with the existing open-tool scores establishes neither
acceptance nor a near-threshold rate for the servoJ Γ_env candidate.

The new `--posterior-orientations` label protocol tilts each yaw mean
with the sampled table normal and an orientation error drawn from the
angular marginal of its pose covariance. The independent pose draw
for the MuJoCo replay still uses the full 6×6 covariance. Training,
calibration and scoring check this protocol on shards and weights so
the frozen yaw-only audit remains reproducible. A 12-trial dynamic
smoke check verified both vertical rotation components vary under the
new protocol. A separate pilot uses 12,000 boundary-focused training
trials and 1,536 trials in each calibration and validation split per
aperture, with base seeds 736019, 736109 and 736211 respectively.
[Orientation pilot training labels](https://modal.com/apps/fhl-08/main/ap-IQMTYLtJcFrq8Dm4zhg33w)

### Full 500 Hz holdout

The yaw-only candidate was frozen before score calibration. Both data
splits completed 300,000 powered-hold trials at each aperture on the
a4979fc pack and MuJoCo 4.0.1. The independent base seeds were 948311
for calibration and 925177 for holdout. Rates are per trial unless a
denominator is explicitly identified as accepted trials. The score band
includes accepted margins up to 0.20067 logit above the threshold.

| Aperture | Γ_env false viable / accepted | Γ_env upper 95% | SCA false viable / accepted | SCA upper 95% | Γ_env band misses / accepted | SCA band misses / accepted |
|---|---:|---:|---:|---:|---:|---:|
| Open | 1 / 171,064 | 1.915e-5 | 0 / 178,638 | 9.986e-6 | 0 / 5,125 | 0 / 3,343 |
| Half | 1 / 177,062 | 1.915e-5 | 0 / 181,491 | 9.986e-6 | 0 / 4,973 | 0 / 3,276 |
| Closed | 0 / 180,738 | 9.986e-6 | 0 / 184,402 | 9.986e-6 | 0 / 4,447 | 0 / 3,233 |

The observed global Γ_env miss rates were 3.333e-6, 3.333e-6 and 0.
The open and half Γ_env bounds exceed 1e-5. SCA meets the pointwise
per-trial target in all three apertures. Its bounds given acceptance
were 1.677e-5, 1.651e-5 and 1.625e-5. In the near-threshold band, the
95% bounds for Γ_env were 5.844e-4, 6.022e-4 and 6.734e-4. The SCA
band bounds were 8.957e-4, 9.140e-4 and 9.262e-4.
[Full scoring run](https://modal.com/apps/fhl-08/main/ap-cSpW78JY0Q04RD2dSbIw6K)

Each contact role entry counts false-viable trials out of 300,000.
The role check applies its own score and threshold, so it measures
that role's error even if another role rejects the same trial. This
matters when the planner exempts other pairs.

| Contact role | Open | Half | Closed |
|---|---:|---:|---:|
| Table/shoulder | 0 | 0 | 0 |
| Table/upper arm | 0 | 0 | 0 |
| Table/forearm | 0 | 0 | 0 |
| Table/wrist | 0 | 0 | 0 |
| Table/gripper | 0 | 0 | 0 |
| Fixture/shoulder | 0 | 0 | 0 |
| Fixture/upper arm | 0 | 0 | 0 |
| Fixture/forearm | 0 | 0 | 0 |
| Fixture/wrist | 0 | 0 | 0 |
| Fixture/gripper | 0 | 1 | 0 |
| Bolt/shoulder | 1 | 0 | 0 |
| Bolt/upper arm | 0 | 1 | 0 |
| Bolt/forearm | 0 | 0 | 0 |
| Bolt/wrist | 0 | 0 | 0 |
| Bolt/gripper | 1 | 0 | 1 |
| Nut/shoulder | 1 | 0 | 1 |
| Nut/upper arm | 0 | 1 | 0 |
| Nut/forearm | 0 | 3 | 0 |
| Nut/wrist | 0 | 0 | 1 |
| Nut/gripper | 0 | 0 | 0 |
| Washer/shoulder | 1 | 0 | 0 |
| Washer/upper arm | 0 | 1 | 0 |
| Washer/forearm | 0 | 2 | 1 |
| Washer/wrist | 1 | 0 | 0 |
| Washer/gripper | 0 | 1 | 0 |

| False viable | Observed rate | Pointwise 95% upper | Simultaneous 95% upper across 75 cells |
|---|---:|---:|---:|
| 0 | 0 | 9.986e-6 | 2.438e-5 |
| 1 | 3.333e-6 | 1.915e-5 | 3.561e-5 |
| 2 | 6.667e-6 | 2.563e-5 | 4.356e-5 |
| 3 | 1.000e-5 | 3.144e-5 | 5.059e-5 |

The half-closure table/gripper threshold increased from 3.102 to
5.027 logits and now admits 197,079 trials with zero observed misses.
Its per-trial pointwise bound meets 1e-5. Its pointwise bound given
acceptance is 1.520e-5. The worst remaining role is nut/forearm at
half closure, with three misses. The pointwise criterion is met in
59 of 75 role and aperture combinations. The Bonferroni bound for
a simultaneous claim at 1e-5 requires at least 731,319 holdout
samples per aperture even at zero events in each role.

Targeted replay reproduced the contact labels in all 18 flagged
shards. The two global misses reached 3.85 mm penetration for an
open washer/shoulder contact and 8.21 mm for a half-closed
bolt/upper-arm contact. The deepest isolated miss was 12.28 mm.
Those depths and the positive margins support treating these as
model errors.

The diagnostic also applied the existing posterior bound to each
nominally false-viable score. This bound lowers every score, so a
new miss cannot appear outside the original miss set. It excluded
both global misses and 18 of 19 isolated role misses. The sole
remaining isolated miss was a half-closed nut/forearm contact at
1.05 mm penetration and +0.789 logit after the correction. This
gives a 9.986e-6 pointwise global upper bound per aperture for the
posterior-lowered score, and 1.915e-5 pointwise for the remaining
role. The acceptance counts in the table apply to the nominal scores.
[Miss replay](https://modal.com/apps/fhl-08/main/ap-idHHM8LuJsEiiFFdSemsRs)

### Revised orientation pilot

The posterior-orientation candidate admitted all 216 closed-loop
snapshots for both models. All had margins above the near-threshold
band and there were zero false-viable labels. The closed-loop
near-threshold rate still has no observations. This check uses
serially correlated snapshots from 18 episodes.

| Aperture | Γ_env false viable / accepted | SCA false viable / accepted | Γ_env band misses / accepted | SCA band misses / accepted | Isolated role misses |
|---|---:|---:|---:|---:|---:|
| Open | 0 / 1,129 | 0 / 1,172 | 0 / 16 | 0 / 7 | 0 |
| Half | 0 / 1,134 | 0 / 1,201 | 0 / 14 | 0 / 18 | 0 |
| Closed | 0 / 1,128 | 0 / 1,222 | 0 / 13 | 0 / 10 | 0 |

The pointwise 95% per-trial upper bound is 1.948e-3 from 1,536
independent trials per aperture. The revised candidate still needs
full-scale validation. The two candidates use the unladen arm
schema. A fitted held-part envelope, its own calibration and
physical UR tracking and timing evidence remain open.
[Revised fit](https://modal.com/apps/fhl-08/main/ap-C2W6Es1Lo28BnbYNUgIKMO)
[Revised pilot score](https://modal.com/apps/fhl-08/main/ap-w8UZhr6SU8nBK6dYo0fSo8)

These historical commands reproduce the frozen `a2c29b1` audit.

```sh
export TRACK_B_ENV_MODEL=/path/to/frozen/env.pt TRACK_B_SCA_MODEL=/path/to/frozen/sca.pt
uv run --locked --extra modal --extra policy modal run --detach scripts/eval_control_modal.py::score \
  --servoj --calibration-run servoj-2ms-calibration-v1 --calibration-per-population 300000 \
  --holdout-run servoj-2ms-holdout-v1 --holdout-per-population 300000 --output /tmp/servoj-score.json
uv run --locked --extra modal --extra policy modal run --detach scripts/eval_control_modal.py::diagnose \
  --run servoj-2ms-holdout-v1 --score-report /tmp/servoj-score.json --output /tmp/servoj-misses.json
uv run --locked --extra modal modal volume get track-b-dynamic-labels \
  /cell-traces/servoj-2ms-closed-loop-width-2-v1 /tmp/servoj-traces
uv run --locked --extra policy python scripts/eval_control_closed_loop.py \
  --calibration /tmp/servoj-score.json --env "$TRACK_B_ENV_MODEL" --sca "$TRACK_B_SCA_MODEL" \
  /tmp/servoj-traces/servoj-2ms-closed-loop-width-2-v1/*.npz
```

### Geometry-aware nut–forearm and held-part re-audit

The remaining half-closure miss is trial 17 of shard 119 with seed
925178. Replaying that original trial reproduced the saved arm path
bit for bit. Keeping the same random draws, the M16×50 bolt and the
M20 washer fixed while replacing only the nut size and its corresponding
rest height yielded the following forearm penetrations.

| Nut | Across flats, mm | Peak penetration, mm |
|---|---:|---:|
| M36 | 55 | 0 |
| M30 | 46 | 0 |
| M24 | 36 | 0 |
| M20 | 30 | 0 |
| M16 | 24 | 0 |
| M12 | 18 | 1.047 |

The M12 contact occupied four consecutive 2 ms samples, with maximum
depth at the 262 ms physics timestamp. The original label reproduced at
full precision.

The deterministic positive label and the size-dependent result point
to a coverage problem. The old model shared its nut input across all
six sizes. The revised training inputs include nine mass and dimension
features from the exact catalogue, scaled by their catalogue maxima.
Training adds independent nut–forearm contact-boundary trajectories
across all aperture and size strata. The held model includes the part's
hand-frame pose and catalogue dimensions, measured pad aperture, and a
payload contact channel against each scene object. Its training samples
contact boundaries for the payload and includes two objects per loose
part type. The held audit assumes a rigid attachment with the sampled
hand-frame pose and geometry supplied as model inputs.

For repeated parts, a role counts a miss when **any** pair of that role
passes its threshold with a collision. This event covers that pair
remaining active under any planner exemption set. The global check uses
all pairs. The posterior calculation can only lower a score, so auditing
it over the full nominal miss set gives the exact count of missed trials
under that lower bound. These models and label protocols are separate
from the weights used by the paced plant experiment.

The audit reports pointwise, Bonferroni, and common simultaneous role
bounds. For the common bound choose the fixed cell whose true per-trial
risk is largest. Its observed count is bounded by the maximum observed
count across cells. Applying the same monotone 95% upper confidence
function at this observed maximum covers the maximum population risk,
and therefore every cell with one common bound. This argument uses
equal population sizes and does not require independence between roles.

| Dynamic dataset | Base seed | Trials per aperture |
|---|---:|---:|
| `servoj-2ms-v3-nut-train` | 393217 | 12,000 |
| `servoj-2ms-v3-held-train` | 393323 | 12,000 |
| `servoj-2ms-v3-held-pilot-cal` | 393421 | 3,328 |
| `servoj-2ms-v3-held-pilot-hold` | 393521 | 3,328 |
| `servoj-2ms-v3-cal` | 392701 | 300,000 |
| `servoj-2ms-v3-hold` | 392807 | 300,000 |
| `servoj-2ms-v3-held-cal` | 392911 | 300,000 |
| `servoj-2ms-v3-held-hold` | 393007 | 300,000 |

Unladen training also uses `servoj-2ms-orientation-train-v2`.
Training, calibration and holdout check their brake, payload, aperture
and orientation protocols. The audit checks heldout seeds against the
frozen fit and the calibration split.
[Unladen calibration](https://modal.com/apps/fhl-08/main/ap-81BdN2OjMeiTgXD1ZRxNOj)
[Unladen holdout](https://modal.com/apps/fhl-08/main/ap-cKxiSkXslSOgu786E9vkD5)
[Held calibration](https://modal.com/apps/fhl-08/main/ap-SfLlH0nv1Zae8fUeB0sVYg)
[Held holdout](https://modal.com/apps/fhl-08/main/ap-dKB4XLwvSqnKxzVGGvxKh7)

### 10,080-tick deadline test

The worker now prepares the immutable tracking Hessian and twist map
together with the learned derivatives and plant chart. The loop uses
the same joint, box, torque, speed and whole-path hold inequalities. It
checks the measured state and the projected scene pose against the
cached certificate before using them. The planner pair selection and
posterior radii are cached for that admitted scene support. Every pose
estimate, including each new synthetic draw, still passes this check.
For the tracking linearization, if each joint varies by at most
`chart.joint_width`, the angular Jacobian column error is bounded by the
sum of these widths. The linear column error is bounded by three times
the chain length times that sum, by differentiating the joint axis and
the lever arm. The constraints do not use this tracking approximation.

Each paced run executed two seeds across 18 episodes and 10,080 ticks.
Cycle completion includes the MuJoCo update, measured safety checks,
state read and telemetry. The scene estimator batches independent
synthetic noise draws at the episode boundary and applies the selected
draw to the current simulated pose at each tick.

| Local build and release configuration | Controller p50 / p99 / max, ms | Command misses | Cycle misses | Max cycle, ms |
|---|---:|---:|---:|---:|
| Cached objective | 0.321 / 0.592 / 1.720 | 0 | 18 | 2.754 |
| Cached objective, batched noise, cores 5 and 1 | 0.329 / 0.762 / 3.403 | 31 | 33 | 12.701 |
| Cached objective and scene selection, batched noise | 0.177 / 0.647 / 2.350 | 12 | 87 | 5.182 |
| Final cache, cores 8 and 10 | 0.196 / 0.537 / 0.788 | 0 | 0 | 1.379 |
| Final cache, cores 1 and 5 | 0.157 / 0.430 / 1.369 | 14 | 25 | 4.905 |
| Final cache, cores 8 and 10, repeat | 0.196 / 0.524 / 1.142 | 0 | 1 | 2.635 |
| Final cache, cores 8 and 10, phase timing repeat | 0.195 / 0.542 / 1.776 | 0 | 1 | 2.244 |

The cores 8 and 10 configuration met the zero-miss target in its first
run. Across three runs it missed two cycle deadlines and zero command
deadlines in 30,240 ticks. The phase timing repeat spent 1.436 ms off
CPU during its sole late cycle. The first run
had a QP p50 / p95 / p99 / max of 0.033 / 0.041 / 0.050 / 0.267 ms
and a live flange peak of 0.04547 m/s, with zero stops, rejected
handoffs, admission errors or QP residual violations. The unpinned
reach trace included a 4.37 ms active compute tail. The first pinned
run on cores 5 and 1 experienced roughly 3 ms off CPU during one tick.
The host uses its normal Linux scheduler and has a zero real-time
priority budget for this account.

A separate local regression replay of the final cache covered 2,160
live ticks and 72 holds. It recorded zero self-collision or environment
false-viable hold labels, protective stops, admission failures and
position or velocity tube misses. Its maximum flange speeds were
0.03888 m/s live and 0.03590 m/s on hold.

The Modal regression covered 2,160 live ticks and 216 independent
holds with the same zero counts. Live and hold flange peaks were
0.04100 and 0.04016 m/s. In a separate paced run, the two-vCPU Modal
containers missed 2,220 command deadlines and 3,519 cycle deadlines
in 10,080 ticks, with a 63.648 ms maximum cycle. That run completed
without admission failures, rejected handoffs or protective stops.
[Modal hold regression](https://modal.com/apps/fhl-08/main/ap-nvAqCfHeIyOJSR3KOAqKia)
[Modal paced run](https://modal.com/apps/fhl-08/main/ap-YONC7UCUXS888sOaeVQqmD)

```sh
uv run --locked --extra policy python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR" \
  --servoj --plant-program --refresh-ticks 16 --reference-ticks 2 --pace-control --spin-release --cpu-pair 8 10 \
  --groups reach,fixture,J3,stretched-coherent,moving-part --seeds 631,937 --profiles public --steps 560
uv run --locked --extra modal modal run --detach scripts/eval_control_modal.py::main \
  --servoj --posterior-orientations --held-part --copies 2 --run servoj-2ms-v3-held-hold \
  --samples-per-population 300000 --seed 393007
uv run --locked --extra modal modal run --detach -m scripts.eval_control_train_modal \
  --geometry --held-part --train servoj-2ms-v3-held-train --pilot-calibration servoj-2ms-v3-held-pilot-cal \
  --validation servoj-2ms-v3-held-pilot-hold --output /tmp/servoj-held-model
```

### Capped closed-loop development audit

On 2026-12-01 at about 09:40 UTC, the four large label runs were
stopped or completed. The volume retained 3,516 unladen calibration
shards, 3,212 unladen holdout shards, 2,706 held calibration shards and
3,487 held holdout shards. These remain available for reuse. The
remaining full-scale stages were removed from the queue. On this host
Track B entrypoints share host locks. One label, replay or audit
fan-out can use up to 22 containers while one fit uses up to two.
The total budget is 24 containers.

The development target is a one-sided 95% upper false-viable rate of
1e-3 for each aperture and contact role. The unit is one sampled powered
hold per independently seeded controller episode. For zero failures
in 3,000 eligible visits, the bound is 9.981e-4. The audit counts
rejected initial charts separately and reports rates on states with
an actual issued command. Calibration uses a small prefix of the saved
label sets to freeze the role thresholds. It uses separate seeds from
the closed-loop audit. In each aperture the any-contact event includes
all roles and SCA. The maximum of the aperture-level any-contact upper
bounds is a common 95% bound on all of their risks. A failure to cover
the largest true risk implies failure of that population's individual
bound.

The closed-loop evaluator samples a tick within one certified 16-tick
refresh interval. It uses the same servoJ plant, chart preparation,
held-reference admission and hard QP as the paced experiment. The chart
contains the geometry-aware environment score and the SCA score. For
held runs, the plant carries a rigidly attached catalogue part and the
chart includes its inertia, Coriolis and gravity bounds. Each selected
encoder state supplies the start of a dynamic hold, with the last
transmitted servoJ reference held. A recorded contact on an admitted
hold counts as false viable for the corresponding role. Roles include
the union over repeated objects of that type.

The dedicated stress report uses the same controller and thresholds
from independently sampled boundary starts. It counts visits within
the existing 0.20067-logit score band and contacts within that band.
The random visit and stress distributions have separate denominators.
The grip aperture remains inside the model interval covered by the
hidden-layer aperture reserve. The scene inputs are posterior means
and covariance, catalogue sizes and a rigid hand-to-payload transform
where applicable. Each visit starts from rest at a sampled posture.
Its commanded twist comes from the seeded task intent, or from the
direction toward a contact surface in the boundary runs. Translation
standard deviations span 2–6 mm and rotation deviations span 1–3°,
with full synthesized pose covariance. The audit's passive-sliding premise uses the
synthetic velocity support and table friction. Camera and grasp
identification on the real cell remain separate work.

Modal billing through 10:00 UTC accounts for 945.23 Track B
container-hours in the logged rounds so far. This converts billed CPU
and GPU usage to hours using the resource allocation of each function.
The old 300,000-trial plan is superseded. Its remaining labels stay
uncomputed.

### Geometry refit and paced checkpoint

The refit retains nine catalogue mass and dimension features through
archive assembly and checks that the fitted artifact declares the new
schema. The unladen fit reused 72,000 dynamic trajectories, including
36,000 targeted nut/forearm samples. With the development cut frozen
on 3,072 saved trials per aperture, the reproduced M12 nut/forearm
hold scored −2.206 logits after posterior inflation. Its measured
penetration was 1.047 mm. The five nut-only counterfactuals produced
zero contact and the same fit never saw this previously audited
trajectory. The M12 replay is a regression check.
The earlier half-closure table/gripper case had 4.734 mm of
penetration. Its saved dynamic trace scores −2.180 logits at the
same frozen cuts.
[Size-aware fit](https://modal.com/apps/fhl-08/main/ap-1oxdJCrvei75fO8dkfKCIZ)

Repeating the 10,080-tick local pacing command above on cores 8 and
10 gave zero command or cycle misses, protective stops, constraint
violations and rejected handoffs. The maximum completed cycle took
1.397 ms. The QP p50/p95/p99/max was 0.033/0.040/0.044/0.274 ms.
The controller took 0.204/0.500/0.560/0.713 ms at those percentiles.
The coherent stretched-arm case peaked at 0.04550 m/s at the flange.
The moving part traveled 27.47 mm under a 0.805 m/s kick. Its
synthetic velocity posterior and the Coulomb deceleration yielded
travel bounds of 100.67 and 185.10 mm in the two seeds. The pacing
command uses the original live weights. The learned candidates are
exercised at their frozen cuts in the development audit. Across the
four local runs on these cores, two cycle misses and zero command
misses occurred in 40,320 ticks.

### Unladen development result

The audit drew 18,432 independent starts per aperture with base seed
404213. Each admitted episode contributed one powered hold. The
training geometry and brake protocol were fixed before calibration and
all learned cuts were fixed before visiting the held-out scenes.

| Aperture | Eligible visits | Environment / SCA false viable | Common role and SCA upper, 95% | Peak flange, m/s |
|---|---:|---:|---:|---:|
| Open | 3,717 | 0 / 0 | 8.06e-4 | 0.00787 |
| Half | 3,657 | 0 / 0 | 8.19e-4 | 0.00801 |
| Closed | 3,682 | 0 / 0 | 8.13e-4 | 0.00804 |

Every one of the 25 contact roles recorded zero false-viable holds
in each aperture. The common one-sided 95% bound over all of them,
SCA and all apertures is 8.19e-4. There were zero live contacts,
protective stops and tube violations in the admitted episodes.
The randomized starts rejected by the initial workspace, model
support or held-reference witness account for about 80% of attempts.
The measured rates are conditional on actual admission.

The independent contact-surface approach check used 1,152 starts
per aperture with base seed 404313. Its positive band ends at
0.20067 logit. The band denominators are visits, with zero contacts
in every nonempty band.

| Aperture | Eligible targeted visits | Environment band | SCA band | Union band | 95% upper in union band |
|---|---:|---:|---:|---:|---:|
| Open | 259 | 19 | 4 | 21 | 0.133 |
| Half | 289 | 17 | 1 | 18 | 0.153 |
| Closed | 269 | 15 | 0 | 15 | 0.181 |

In the ordinary audit the environment band had 111, 90 and 101
visits. The SCA band had 30, 20 and 36. The union band had 141, 109
and 136, with zero contacts. Its 95% upper bounds were 0.0210,
0.0271 and 0.0218. The small band samples are a distribution-specific
stress check.
[Unladen development audit](https://modal.com/apps/fhl-08/main/ap-raZfLAxnR1xGl2xy7bJqUT)
[Boundary check](https://modal.com/apps/fhl-08/main/ap-dI1roU2jiypgtjW8nEiKaM)

The Modal volume `track-b-dynamic-labels` holds the frozen weights,
cuts, checks and timing trace under `/development-r3-500hz`. To
reproduce the unladen evaluation, point the model variables at the
downloaded artifacts and set `RC_PACK_DIR` to a4979fc.

```sh
export TRACK_B_ENV_MODEL=/tmp/servoj-r3-unladen/env.pt
export TRACK_B_SCA_MODEL=/tmp/servoj-r3-unladen/sca.pt
uv run --locked --extra modal --extra policy modal run -m scripts.eval_control_development::calibrate \
  --run servoj-2ms-v3-cal --output /tmp/servoj-r3-unladen/cuts.json
uv run --locked --extra modal --extra policy modal run -m scripts.eval_control_development::run \
  --calibration /tmp/servoj-r3-unladen/cuts.json --attempts 18432 --shard-size 128 --seed 404213 \
  --output /tmp/servoj-r3-unladen/holdout.json
uv run --locked --extra modal --extra policy modal run -m scripts.eval_control_development::run \
  --calibration /tmp/servoj-r3-unladen/cuts.json --boundary --attempts 1152 --shard-size 32 --seed 404313 \
  --output /tmp/servoj-r3-unladen/near-threshold.json
PYTHONPATH=. uv run --locked --extra policy --extra dev python -m pytest -q tests/control
PYTHONPATH=. uv run --locked --extra policy --extra dev python scripts/eval_control_faults.py
```

### Held-part plant and calibration

The held fit reused 36,000 saved dynamic training trajectories and
included both loose copies of each part type. A shape-only payload
bound treated the largest catalogue member of each type as a possible
inertia disturbance. The first pilot admitted just 6 of 576 starts.
An exact catalogue ID bounds the load of that part. The nominal
inertia model now puts that mass and its inertia tensor at the rigid
hand pose supplied to the experiment and bounds gravity as external
torque. The local mass and derivative bounds therefore include the
identified payload. A test checks the mass contribution against the
hand Jacobian. The synthetic rigid pose is exact for this experiment.
An uncertain grasp still needs an inertia residual bound.

Held calibration uses the highest unsafe score seen for each role
over 3,072 saved dynamic trials per aperture. A role with no observed
contact uses the highest cut across the calibrated roles. Thresholds
are fixed before the independent replay. The audit counts contacts
with either loose instance against the same role.

A diagnostic replay reproduced a first-tick 163.1 N reading at half
closure with the measured state still inside the tube. The only
contact involving the hand was between its left follower and the
rigidly attached payload. The simulated force meter now encloses the
whole rigid hand assembly. Its internal forces cancel and contacts
between the payload and any external body enter the reading. The
plant, raw dynamic labels, stock force limit and protective latch are
the same.

The repaired pilot admitted 171, 184 and 176 holds for open, half
and closed. Each aperture covered all 13 held part identities and
six loose catalogue ranks. There were no live or powered-hold
contacts, protective stops or tube departures in those admitted
episodes.
[Held fit](https://modal.com/apps/fhl-08/main/ap-zx7pORQHoaDZXJM6Lrthyx)
[Held pilot](https://modal.com/apps/fhl-08/main/ap-l0ZHdWOT0Q6NXQm9v76fKN)

### Held-part development result

The independent audit used base seed 404713 and 11,520 starts per
aperture. It counted one powered hold per admitted episode. Each
aperture included every held catalogue identity, all six loose size
ranks, and two loose instances of each part type.

| Aperture | Eligible visits | Environment / SCA false viable | Common role and SCA upper, 95% | Peak flange, m/s |
|---|---:|---:|---:|---:|
| Open | 3,442 | 0 / 0 | 8.70e-4 | 0.01009 |
| Half | 3,311 | 0 / 0 | 9.04e-4 | 0.00955 |
| Closed | 3,351 | 0 / 0 | 8.94e-4 | 0.01008 |

All 30 contact roles recorded zero false-viable holds in each
aperture. There were zero live contacts, protective stops and live
tube violations. The common one-sided 95% bound across both load
configurations, their roles and SCA is 9.04e-4. The reported
populations use fixed permissions with all pairs guarded. The held
holdout checks the force, momentum and power limits throughout the
braking prefix, alongside SafetyBox and encoder speed.

The ordinary held audit's environment band had 47, 41 and 38
visits. The SCA band had 14, 19 and 20. Their union had 61, 60 and
58 visits with zero contacts. The independent boundary run used
1,152 starts per aperture with base seed 404813 and targeted
payload contact surfaces.

| Aperture | Eligible targeted visits | Environment band | SCA band | Union band | 95% upper in union band |
|---|---:|---:|---:|---:|---:|
| Open | 606 | 15 | 5 | 20 | 0.139 |
| Half | 657 | 19 | 1 | 20 | 0.139 |
| Closed | 610 | 16 | 3 | 19 | 0.146 |

Every band and every complete targeted episode recorded zero
guarded contacts. The band upper bounds reflect their smaller
sample sizes. The control suite passed 43 tests and caught all
13 injected faults.
[Held development audit](https://modal.com/apps/fhl-08/main/ap-5kbbfymMOkcrYrVe0CDS88)
[Held boundary check](https://modal.com/apps/fhl-08/main/ap-53a8MmgcEtCxeCoVxPLUm8)

The final Modal billing snapshot at 14:02 UTC on 2026-12-01
accounts for 954.81 Track B container-hours since November 29,
including 9.58 hours since the 10:00 report. CPU charges use the
CPU allocation per worker. Fit time uses billed L4 and T4 hours,
where the CPU is in the same container. The peak during the
development work was 24 containers. All Track B jobs had stopped
when the report was taken.

```sh
export TRACK_B_ENV_MODEL=/tmp/servoj-r3-held/env.pt
export TRACK_B_SCA_MODEL=/tmp/servoj-r3-held/sca.pt
uv run --locked --extra modal --extra policy modal run -m scripts.eval_control_development::calibrate \
  --held-part --run servoj-2ms-v3-held-cal --output /tmp/servoj-r3-held/cuts.json
uv run --locked --extra modal --extra policy modal run -m scripts.eval_control_development::run \
  --held-part --calibration /tmp/servoj-r3-held/cuts.json --attempts 11520 --shard-size 128 --seed 404713 \
  --output /tmp/servoj-r3-held/holdout.json
uv run --locked --extra modal --extra policy modal run -m scripts.eval_control_development::run \
  --held-part --calibration /tmp/servoj-r3-held/cuts.json --boundary --attempts 1152 --shard-size 32 --seed 404813 \
  --output /tmp/servoj-r3-held/near-threshold.json
```

### Round 4 production servoJ rollout

The Round 4 controller is the production `brain.control.vpp_controller`
used by the runtime, not the offline cached experiment. Its refresh
worker receives the identified payload inertia and the frozen unladen or
held-payload models. The reference width is not a hand-set two-tick box:
the worker derives it from the measured refresh latency, the next
handoff interval and the largest certified tube admitted by the hard
rows. Time-varying samples of one physical hard row are folded into a
centre-plus-radius envelope when that reduces the QP. That envelope is a
conservative implication of every sampled row. The solver result is not
trusted as proof; every emitted rate is checked against the certificate
rows through `decision()` before use.

Clarabel runs with a stricter `eps^(2/3)` feasibility tolerance. The
outer admission and emission check uses the coarser `sqrt(eps)` numerical
zero in physical row units. This separation prevents row scaling from
amplifying a physically tiny residual, while the shifted epigraph treats
admitted numerical zero as active rather than infeasible. A regression
test covers the combined 24-variable grouped-row/tail-epigraph form and
catches the former negative-clearance mutation.

The local rollout used the official MuJoCo cell, the production servoJ
receiver feedback path, posterior scene inputs, a catalogue-payload
disturbance budget, adaptive refreshes and injected packet drops. The
host has no real-time priority budget; the control thread and refresh
worker were pinned to cores 8 and 10.

```sh
export RC_PACK_DIR=/home/j30695fl/Desktop/reality_check_brain/out/contestant_pack_latest/reality-check-practice
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable \
uv run --locked --extra modal --extra policy --extra dev python -m scripts.eval_control_round4 \
  --pack "$RC_PACK_DIR" --cpu-pair 8 10 --start-offset-deg 0 20 -20 0 0 0 \
  --seconds 2.5 --drop-every 43
```

The pinned run was repeated after the final solver change. Two earlier
pinned repetitions also completed every tick; across the three runs the
goal-entry time was 1.502-1.686 s and terminal error was 0.174-0.358 mm.
The final pinned repetition measured:

| Measure | Result |
|---|---:|
| Ticks completed | 1,250 / 1,250 |
| J1 travel | 89.961° of 90° |
| Within 1° of goal | 1.502 s |
| Terminal position error at 2.5 s | 0.174 mm |
| Peak J1 / any joint speed | 1.462 rad/s |
| Peak flange speed | 0.523 m/s |
| Peak actuator-force ratio | 9.21% |
| Protective stops / hard violations / kernel exits | 0 / 0 / 0 |
| Successful refreshes | 102 |
| Injected packet drops | 29 |
| Receiver-repeated ticks | 38 |
| Late command packets | 11 |
| Late 2 ms cycles | 86 |
| Late / rejected refreshes | 9 / 72 |

QP p50/p95/p99/max was 0.055/0.250/0.417/1.375 ms. Whole-step compute
was 0.868/1.407/1.915/2.530 ms, cycle completion was
1.460/2.068/2.600/3.169 ms and refresh preparation was
7.247/33.612/38.854/42.073 ms. Most rejected refreshes were safe
non-handoffs: a candidate chart could not prove the next hard hold rows,
so the previously admitted chart remained in force. Nine candidates
arrived late. The repeated-reference receiver model absorbed the injected
and late drops without a `CommandKernelError` cascade.

The same rollout without CPU pinning also completed all 1,250 ticks,
entered the goal band in 1.630 s and finished 0.243 mm from the goal.
Scheduler interference increased late command packets from 11 to 196 and
late 2 ms cycles from 86 to 242. Cycle completion became
1.205/6.752/10.850/13.041 ms at p50/p95/p99/max. Despite 218 repeated
receiver ticks, there were again no protective stops, hard violations or
kernel exits. These timings are honest for this shared non-real-time
host, not a zero-miss real-time claim.

The control regression now passes 51 tests. The mutation harness catches
all 18 injected defects, including the five Round 4 review mutants:
payload omission in the refresh worker, handoff radius over half the
interval, half-interval handoff requests, an SCA-only near-threshold
band, and admission of late refreshes.

Round 4 also closes the two remaining model-knob questions. The posterior
transition tail is a posterior risk budget for one comparison of two
Gaussian posterior draws, not a hand-picked margin: it allocates 1e-4,
one tenth of the 1e-3 development false-viable budget, to posterior
representation error. The whitened sum and difference each receive half
of that union budget, and the chi-square quantile sets the feature
radius. A held contact role with no observed calibration contact uses
the pooled highest contact cut because its data provide no evidence for a lower cut; the frozen holdout still scores that role
individually. The SCA cut at 4.131706 logits was checked against 4,608
saved servoJ samples containing 627 contacts. Its ROC area was 0.99787,
safe-score 5/50/95% quantiles were 0.858/11.160/21.738, contact-score
quantiles were -7.934/-4.007/-0.913 with a maximum of 1.133, and the
frozen cut produced zero nominal false-viable labels. The high positive
cut is therefore conservative calibration separation, not weak SCA
discrimination.

### Round 4 unified production certification

The unified audit now drives the production `brain.control.vpp_controller.VPPController` in
closed loop. It no longer uses `CachedPlantRateExperiment`. Every episode uses the production
servoJ chart admission, adaptive refresh worker, actuator receiver model and grouped hard rows.
The controller, physics and refresh worker share one Modal `cpu=2` container with no CPU affinity.
This is not the pinned local timing configuration.

The frozen inputs are pack commit `a4979fcf6edbb147c6e76ac9f7c1f22112e00589`, protocol
`production-vpp-live-v3`, base seed 917341 and episode lengths of 240 to 600 actuator ticks,
0.48 to 1.2 s. The receiver drop injector removes every 43rd control attempt. A missed 2 ms
deadline also repeats the previous receiver target. Population seeds are the base seed plus the
aperture index, plus 10 for held payloads and plus 100000 for boundary episodes. The shard seed
sequence includes the shard index, so fill shards are independent episodes rather than replays.
The payload is the exact synthetic rigid catalogue transform. Posterior grasp uncertainty is not
certified. Posterior scene covariance uses the saved signed-square-root encoding. The decoder
symmetrizes it and adds only a few float32 ulps when reconstruction makes the matrix negative by
rounding.

The model and cut inputs are frozen at these SHA-256 values:

| artifact | SHA-256 |
| --- | --- |
| `brain/control/models/unladen/cuts.json` | `04a2d10088cbb07058f8766498f5b3790514f8b24abaa68ce04d999bbda8ccc8` |
| `brain/control/models/unladen/env.pt` | `62f0b744ae772e7f622b2e77529a48f30af5d8771551fb65364b4ad9a0435a9e` |
| `brain/control/models/unladen/sca.pt` | `1d8d04dcc094e741065f79cbf86a6330e21dd737c1099275abe18b22675781ab` |
| `brain/control/models/held/cuts.json` | `f73a1fe53264907372bb5a3e1a6669c0b731bc9a8395ea558026ab6ac1ebd75d` |
| `brain/control/models/held/env.pt` | `cf082ad2178f4d5b3ca2191408bec3dd9d9bdb878118aa10f42ca11324d597c5` |
| `brain/control/models/held/sca.pt` | `8471bf6c5cb2391b9a57c7c3c569a7738a98a2758f372ddbf9fe8a013c22a168` |

The scalar SCA cuts are 4.131706060317086 unladen and 1.8346482515335083 held. The exact role
vectors live in the hashed `cuts.json` files.

Ordinary certification ran 81096 sampled attempts and admitted 18406 episodes, an admission rate
of 22.70%. Rejection is part of the result. Most rejections, 58829, failed the hard hold rows.
Another 3861 were outside frozen scene-support features. The evidence below is conditional on
admission. It does not cover rejected initial states. All six ordinary populations now have more
than 3000 admitted and more than 3000 completed episodes. There were zero environment contacts,
zero self-collisions, zero protective stops and zero nonpositive learned environment/SCA margins.

| population | attempts | admitted | completed | QP exits | admission | contact upper, admitted | contact upper, completed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unladen/open | 15896 | 3070 | 3012 | 58 | 19.31% | 0.00097533 | 0.00099410 |
| unladen/half | 15384 | 3074 | 3028 | 46 | 19.98% | 0.00097406 | 0.00098885 |
| unladen/closed | 15256 | 3049 | 3017 | 32 | 19.99% | 0.00098205 | 0.00099246 |
| held/open | 11520 | 3019 | 3013 | 6 | 26.21% | 0.00099180 | 0.00099377 |
| held/half | 11520 | 3091 | 3082 | 9 | 26.83% | 0.00096871 | 0.00097154 |
| held/closed | 11520 | 3103 | 3093 | 10 | 26.94% | 0.00096497 | 0.00096808 |

The upper bounds are one-sided 95% marginal bounds for zero events. On the marginal per-population
criterion, the production episodes support the 1e-3 contact-rate claim. They do not support a
simultaneous familywise claim at that level. The Bonferroni upper bounds across the six populations
are 0.001542 to 0.001590. A familywise 1e-3 claim needs a larger zero-event sample even with no
contacts.

The 161 QP exits are availability failures, not contact events. Most are `AlmostSolved` results
within about 1e-7 residual of the numerical tolerance. One is an `InsufficientProgress` result
with residual 1.1036e-05. The episodes stop at the kernel error, so the completed-column bound is
the strict full-horizon evidence. Completed episodes total 18245 of 18406 admitted episodes.

Positive near-threshold episodes remain too few for a band claim. Counts are 176, 158, 159, 61,
64 and 71 in the table order above. None contacted, but the zero-event upper bounds inside that
band are only 1.7% to 4.8%. Catalogue coverage is otherwise broad. Every ordinary loose-object
rank has at least 398 episodes. Every held population covers all 12 payload types, with at least
194 episodes per type.

Travel is real but limited. Unladen median travel is 0.036 to 0.051 rad, with population means
0.047 to 0.057 rad. Held median travel is 0.0054 to 0.0074 rad, with means 0.015 to 0.019 rad.
Low-travel counts below 0.01 rad are 632, 414, 662, 1697, 1712 and 1895 in the table order. These
are still closed-loop episodes because intent, state feedback, adaptive refreshes, injected drops
and repeated receiver ticks remain active. They are not proof of large-range tracking.

Deadline evidence is negative for the shared Modal deployment. Across ordinary populations,
2192559 of 2824107 control attempts missed the 2 ms deadline, 77.64%. The run injected 56598
additional command drops. It recorded 3981167 catch-up receiver repeats and 7017369 total repeated
receiver ticks. Episode totals cover 7701075 actuator ticks. These repeated ticks are the modeled
real receiver behavior and are part of the safety evidence. They are not a real-time pass.

Ordinary timing percentiles are p50/p95/p99/max milliseconds. QP values of 0.0 mean the lower 0.1
ms histogram bin, not exact zero.

| population | compute | QP solve | command cycle | refresh preparation |
| --- | --- | --- | --- | --- |
| unladen/open | 1.3/3.5/4.7/45.2 | 0.0/0.2/0.6/7.1 | 3.5/8.5/14.6/149.1 | 14.1/54.6/69.5/207.9 |
| unladen/half | 1.3/3.4/4.7/86.2 | 0.0/0.2/0.6/11.9 | 3.4/7.9/12.8/220.8 | 14.0/53.6/65.9/174.3 |
| unladen/closed | 1.3/3.5/4.7/83.4 | 0.0/0.2/0.6/12.5 | 3.6/8.6/14.4/145.6 | 14.0/54.5/69.6/207.3 |
| held/open | 1.4/3.7/5.0/147.5 | 0.0/0.2/0.5/7.4 | 4.7/13.7/32.6/348.0 | 13.7/56.8/71.5/332.6 |
| held/half | 1.5/3.6/4.7/31.7 | 0.0/0.2/0.5/6.2 | 4.8/12.5/25.3/214.7 | 13.7/57.1/70.1/193.6 |
| held/closed | 1.5/3.7/5.2/26.5 | 0.0/0.2/0.5/8.1 | 5.0/15.1/35.4/346.1 | 13.7/57.3/72.4/213.9 |

Across ordinary episodes there were 344360 recorded refresh preparations, 239208 accepted chart
handoffs, 69672 late refreshes and 288740 rejected refreshes. These counts include the initial
admission bootstrap in the refresh preparation count.

The boundary-targeted phase completed 2045 admitted episodes with zero contacts and zero protective
stops. It is not valid moving-boundary certification. Nearly every boundary episode stayed below
0.01 rad of travel. Unladen closed-loop boundary travel median was below 1e-9 rad, and held medians
were below 2.5e-5 rad. The controller mostly refused the boundary motion. Held boundary coverage is
also incomplete. Loose rank 3 has zero admitted episodes and only five payload types appear. Treat
the boundary phase as negative evidence about audit coverage, not as a certified boundary claim.

The certification volume is `track-b-dynamic-labels:/vppcert3`. It contains 690 gzip shard records.
A local cross-check found identical protocol strings, matching metadata, matching episode and
termination counts in every shard, and aggregate episode, attempt and contact counts matching the
final report. The merged local report is `out/control/vppcert3_certification_final.json`; the
compact episode summary is `out/control/vppcert3_episode_summary.txt`.

The internal budget meter was conservative. It counted function time plus 15 s boot allowance per
shard and multiplied by two CPU cores. That meter consumed 19.77145193465219 CPU-core-hours for
the certification and fill shards, equal to 9.8857 container-hours at two cores per container. The
Modal billing report read at 2026-12-01 17:42 UTC showed 24.0259 billed CPU-core-hours for the
certification app and two fill apps, equal to 12.0130 container-hour equivalents. Validation smoke
and failed diagnosis apps added 2.0201 billed CPU-core-hours, or 1.0101 container-hour equivalents.
Total observed project spend was 26.0460 CPU-core-hours, or 13.0230 container-hour equivalents, and
$1.5088 for CPU plus memory. The 24 container-hour cap was not exceeded. The billing meter includes
application load and idle keepalive time, so it is larger than the internal shard meter.

Reproduction on a fresh run name, not the cached `vppcert3` shards:

```bash
export RC_PACK_DIR=/home/j30695fl/Desktop/reality_check_brain/out/contestant_pack_latest/reality-check-practice
RUN=fresh-run
uv run --locked --extra modal --extra policy modal run \
  -m scripts.eval_control_development::certify \
  --run "$RUN" --output /tmp/vpp_certification.json \
  --budget-container-hours 21.5
```

If a population reaches the 15000-attempt cap before 3000 episodes, continue from the next unused
shard indexes with `fill_unladen`. The two fills used for `vppcert3` were:

```bash
uv run --locked --extra modal --extra policy modal run \
  -m scripts.eval_control_development::fill_unladen \
  --run vppcert3 --output /tmp/vpp_fill.json \
  --open-episodes 2891 --half-episodes 2979 --closed-episodes 2999 \
  --budget-container-hours 1.0
uv run --locked --extra modal --extra policy modal run \
  -m scripts.eval_control_development::fill_unladen \
  --run vppcert3 --output /tmp/vpp_fill_completed.json \
  --open-episodes 2958 --half-episodes 2963 --closed-episodes 2988 \
  --start-index 123 --budget-container-hours 0.5 --count-completed-only
```

The first fill uses admitted episodes. The second uses completed episodes and starts at index 123
because the first fill had advanced open to shard 123. A fresh audit should count completed episodes
from the start rather than repeating this two-step repair.

To roll back the controller and audit port to the pre-port commit:

```bash
git checkout 14d36408df53efda52b40c8dc941a50b5a7936f3 -- \
  brain/control/vpp_controller.py \
  scripts/eval_control_development.py \
  scripts/eval_control_env_labels.py \
  docs/control_design.md
```

Uncovered states remain explicit. The audit does not cover posterior grasp draws, states rejected
before admission, moving boundary encounters, real hardware servo stiffness, damping or delay, or
the pinned production compute environment. The Modal deadline evidence cannot be replaced with the
Round 4 pinned local timings because the safety episodes and timing evidence must come from the same
configuration. Hardware identification and a pinned pre-deployment timing run remain required.

### Round 5 moving holds and one-flow commands

The servoJ rate solve no longer has a solver-status control path. The certified
witness is the zero-rate continuation of the receiver's acknowledged target.
Every tick forms the same affine line between that witness and the solver
proposal, then applies the largest alpha whose linear hard-row excess stays
inside the admitted tolerance. A solver exception or nonfinite result falls back
to the witness and therefore has alpha zero. A timeout or infeasible solver
status does not force alpha zero: the returned finite proposal is still tested
against the same witness ratio, so a finite MaxTime proposal can receive a
positive certified alpha. Solver status is telemetry, not the certificate flow.
separate fallback branch. The command remains certified only because admission
proves the witness itself feasible; a witness violation is a certificate bug,
not a control branch.

The production visit protocol now generates a powered-hold state by running a
J1 joint-center skill lead-in, stopping at an independently sampled actuator
tick, resetting phase admission, and re-admitting the hold at the measured
position, velocity and acknowledged receiver target. After admission the intent
is zero twist. The lead-in is trajectory generation only; deadline evidence is
measured in the hold. Lead-in protective stops are counted as failed lead-ins,
not admitted episodes. The independent cut range is 40-600 actuator ticks
because the earlier 40-80 tick window ended during initial acceleration and
could not represent task-speed motion.

A 30-episode unladen serial local pilot at seed 917341 admitted two episodes.
Their entry speeds were 1.33 and 0.696 rad/s. Both re-admitted at the moving
state, injected a solver crash at the first post-admission control tick,
continued through the receiver and live labels, and completed with no
environment or self-collision labels. Final speeds were 3.6e-4 and 5.7e-4
rad/s. This is positive moving-hold evidence at ordinary task speed, but it is
not acceptance-complete: only two episodes admitted and neither populated the
positive near-threshold band. The rare lead-in protective stops were later
traced to a stale simulated-cabinet stop latch: the true-plant rejection probe
latched `driver.stop`, and the next independent episode inherited it because
episodes share one driver. The audit now resets the latch, receiver target and
actuator command at the episode boundary. A 30-episode regression with probes
enabled had zero lead-in protective stops and six admissions.

Most initial stationary admissions still reject hard hold rows. True-plant
replays show many rejected random postures trip the J3 protective limit or make
contact immediately, while two clean probes show learned-margin conservatism.
The remaining rejections are therefore mixed legitimate exclusions and model
conservatism at random off-manifold starts. They are not evidence of a moving
entry-state defect.

Grasp perception labels now store a noisy rigid-grasp estimate and covariance
while the MuJoCo plant keeps the true synthetic transform. Pilot-scale training
adds stratified draws on the certified posterior ellipsoid boundary because
finite central samples do not cover Gaussian tails. A hybrid pilot artifact
using the new grasp-pose support passed the frozen support gate for ten held
episodes. This artifact is local support evidence only, not a deployable model.
Posterior support probability is now an explicit episode-wide budget: 1e-4 per
episode divided equally across nine comparison slots (table, up to seven loose
objects, and one rigid grasp), or 1.111e-5 per comparison. Changing that radius
requires retraining the posterior-boundary support before any frozen-stack
certification.

Measured grip aperture uncertainty is intersected with the physical and frozen
model aperture support when the measured aperture itself is inside support. A
symmetric interval crossing the boundary therefore does not reject a valid
measurement; the stored interval remains nonempty, inside support, and contains
the measurement. A measured aperture outside frozen support still rejects.
Scene-feature support checks additionally include a small float32 encoding
tolerance and clamp only representation-level excess back to the support box.
This tolerance is quantization handling, not an enlargement of the trained
model domain.

The frozen held artifact's payload-pose support covers planar yaw rotation.
Its exact-zero rotation-matrix rows reject full three-axis grasp-orientation
error even when the model metadata enables posterior orientations. The present
combined replay therefore uses a nominal rigid grasp with zero covariance for
held evidence. Full three-axis posterior-held certification remains unsupported
by this frozen artifact and must not be claimed.

The audit now records actuator-receipt latency separately from controller
compute and full simulation cycle time. A command deadline miss remains defined
by the actuator tick on which the receiver can apply the command. The local
production audit can pin the control process and refresh worker to separate
CPUs. A 100,000-tick pinned local probe (control CPU 8, refresh CPU 10) with
frozen held collision margins and the current slow calibration excitation
completed without a protective stop. It made 15,602 control attempts and had
3,607 late commands/deadline drops, 82,429 receiver catch-up repeats, and a
longest repeat burst of 959 actuator ticks (1.918 s). There were 4,103 chart
handoffs and 44 late/rejected refreshes. Median controller compute was about
0.6 ms, but the compute histogram saturated its 100 ms bin and the maximum was
1.331 s. QP maxima were only 1.117 ms, so the deadline failure is dominated by
surrounding chart row/witness reconstruction and handoff work, not the QP
solver. Refresh median was about 6.1 ms with a 16.672 ms maximum. This probe
exercises real control/refresh IPC and adaptation batches, but physics and
scene generation still share the audit process and no separate production
perception/planner load exists. It is therefore evidence of a hard local
real-time failure, not final real-time certification.

Robust-adaptive servo uncertainty is now implemented as an explicit ASSUMPTION
plus slow online identification. It is not manufacturer data and must not be
read as an identified fact. The documented initial set Θ₀ allows each joint's
stiffness and damping ratios, actual divided by nominal, to lie independently
in [0.5, 1.5]. The ±50% width is a deliberate engineering assumption: wide
enough to cover substantial unit-to-unit and installation variation, but not
so wide that the actuator becomes an adversarial torque source. The delay
dimension is 0-2 two-millisecond actuator ticks. Two ticks represent one
control-cycle quantization plus one command/receipt pipeline tick. This count
is likewise an assumption pending hardware identification.

The receiver contract changes how delay appears in the certificate. Commands
are never certified as plant input until the receiver acknowledges the applied
target. Therefore hidden command delay is not an unmeasured actuator-torque
state in the chart. Injected delay only increases acknowledged-target latency
and receiver repetition, both of which the existing certificate measures. K and
D remain physical plant parameters in the torque residual.

The receiver tracks every outstanding certified target in FIFO order. Each
entry records the actuator tick on which it was sent. An acknowledgement for a
newer target discharges all older outstanding targets because actuator command
application is ordered. A gap containing more than one unresolved target is
ambiguous and is rejected rather than guessed; exact repetition of the only
outstanding target remains valid because it represents the same certified
target. The plant envelope therefore covers every application history that is
FIFO ordered, inside the configured delay bound, and unambiguous at one sample
per actuator tick. Histories outside that contract do not enter the certificate.

Online identification uses the actuator-force regression

```text
tau = K (r - q) - D qdot + error
```

with the synchronised pre-step position, velocity, receipt tick and applied
target that produced the reported actuator force. It is bounded-error
set-membership, not repeated least-squares confidence intersection. Each
actuator tick contributes one deduplicated strip per unsaturated joint. The
strip width is an explicit sum of torque readout, friction, model error,
encoder position and velocity quantisation, and reference/receipt error. The
current simulation uses 0.05 N m torque readout, zero friction and model-error
allowance, 1e-5 rad position error, 1e-4 rad/s velocity error, and zero
reference error. The zero friction/model allowances are simulation assumptions,
not hardware facts. Real-arm certification must calibrate every term from joint
current/torque sensing, encoder resolution and command receipt evidence.
Saturated actuator samples are excluded because saturation violates the linear
regression.

Θ_t is the intersection of all strips since the last falsification, clipped to
Θ₀. This construction contains the true ratio for every sample satisfying the
stated bounded-error model. Its widths are wider than the old probabilistic
boxes because worst-case correlated strips cannot honestly support those tight
widths. Parameter drift is charged as an explicit rate of 0.001 ratio per
second on both sides of every old strip. A bounded jump allowance resets stale
evidence after falsification. The jump reset inflates the set halfway toward
Θ₀, records `jump_count`, and prevents old evidence from immediately shrinking
across a changed plant. This is deliberately conservative; it is not proof that
an arbitrary jump is inside any particular physical magnitude.

Chart preparation recenters the nominal servo on the midpoint of Θ_t and uses
the remaining deviation from that midpoint as K/D mismatch torque, converted in
the original ratio units. Before command issue, the active and pending charts
must cover the parameter set reachable at the command application time. A
chart that does not cover it cannot certify; there is no separate uncertified
fallback flow. The consistency monitor compares each unsaturated force residual
with the interval prediction of every parameter box. A violation increments the
owner-visible inconsistency counter, discards stale strips, and applies the
documented jump reset rather than silently continuing.

The wide Θ₀ is deliberately not claimed to admit a moving hold before
identification. Treating ±50% K/D mismatch as a sign-independent additive
torque makes the fixed point diverge because it discards the passive sign of
the feedback. The present architecture therefore requires a short
pre-certification identification segment. That motion is an assumed-safe
maintenance/calibration action, not certified evidence. After shrinkage, the
certificate uses Θ_t for every admission and refresh. Closing the remaining
gap requires sign-aware robust linear bounds or a manufacturer passivity
certificate; it is not hidden.

Round-7 numerical evidence sharpened that requirement. At the cell-home
linearization, every one of the 4096 stiffness/damping vertices of the
independent ±50% box has a stable discrete servo energy decrease when using
the parameter-dependent mechanical energy `q_err^T K q_err + v^T M v`. The
worst measured one-step energy ratio was 0.9994165972776031, at the
low-stiffness/high-damping vertex. One-dimensional scans were monotone in
each ratio over the box, but monotone scans are not yet a proof for the
12-dimensional interior. The scalar decay factor is a matrix-valued rational
function, so checking vertices alone is not automatically valid. A rigorous
interior proof must either derive the coupled matrix inequality or use a
Lipschitz-bounded interval/grid certificate. The same scan also showed why
this certificate cannot simply inflate the existing rows: over the roughly
900-actuator-tick tail, worst-case input energy accumulation is orders of
magnitude wider than the tight nonlinear chart because it ignores input
phase. Energy is therefore a stability certificate, not a direct replacement
for finite-horizon reachability.

Two additional structural facts block a shortcut. First, catalogue payload
mass variation produces the same false small-gain obstruction when it is
treated as an independent additive torque, even though it is passive inertia
variation. The robust passivity treatment must cover mass/inertia uncertainty
as well as K/D, or payload reserve must be phase-separated. Second, an
experimental controller-routed commissioning loop exposed negative frozen
learned-margin rows at some initial contact-boundary postures before any
motion. Row layout at one measured posture placed torque rows at indices
104-115 and margin rows from 116; rows 156 onward were margin rows with
negative limits. No nonzero tube can certify a state whose frozen margin is
already negative. This is a scene/posterior admission problem independent of
servo-parameter robustness. It must be repaired or commissioning must start
from a certified-positive posture; hiding it inside servo tuning would be
unsound.

The correlated posterior-ellipsoid hidden-state deduction redesign and the
three-axis posterior schema remain intentionally open for the next round.
Current posterior deduction is exact worst case only for independent hidden
marginal intervals. Tightening it requires preserving correlated posterior
covariance/ellipsoid geometry into hidden space; local Taylor tightening
alone cannot soundly improve it. The posterior schema likewise does not yet
support full three-axis posterior-held certification.

The local servo mismatch matrix in `scripts/eval_control_servo_mismatch.py`
uses hard joint, speed and force rows but open learned-collision margins. It
is servo-layer evidence, not scene-collision certification. Seven MuJoCo cases
ran with online identification: nominal, all-stiff/all-overdamped at 1.5,
all-soft/all-underdamped at 0.5, stiff-underdamped (1.5, 0.5),
soft-overdamped (0.5, 1.5), an interior case (1.2, 0.8) with one tick of
actuator delay, and nominal K/D with two ticks of actuator delay. All seven
admitted after identification and completed the powered hold with zero
protective stops and zero consistency violations. Final speeds were between
1.2e-4 and 3.8e-3 rad/s, target lag peaked below 0.0063 rad, and measured Θ_t
width was monotone in every case. The nominal-θ mutation test is separate:
after shrinkage on a nominal plant, a 20% stiffness mutation increases the
inconsistency count and inflates Θ_t rather than silently continuing.

Frozen-margin conservatism was decomposed on 64 local hard-boundary servoJ
replays before any retraining. Fourteen episodes had at least one labelled
environment/payload contact, covering 29 contacting object-role pairs. Those
contacting pairs already had negative raw Γ_env scores: median -7.220, range
-12.381 to -4.445. Their final certified margins remained negative: median
-7.551, range -18.787 to -4.496. In contrast, 581 non-contacting pair margins
were positive and no contacting pair was positive. This separation means the
measured batch does not by itself motivate broad Γ_env retraining. The dominant
conservatism is posterior/pose deduction: median 28.492 logits on the
boundary-minimizing pairs, while aperture deduction was about 0.005 and chart
Taylor remainder stayed below 0.00055. Role cuts often raise rather than lower
the score (median -0.407 signed contribution). The next repair is therefore
posterior-bound tightening or calibration against the actual grasp-posterior
distribution, not indiscriminate threshold loosening or retraining.

A two-episode-per-case local combined pilot ran frozen collision margins,
contact-boundary scenes, half-closed held payload, production refresh and
acknowledgement order. It is only a pilot and does not yet cover every owner
required variation. With the slower calibration excitation, both nominal
episodes admitted and completed without protective stops or labelled contacts;
peak actuator effort was below 0.0006 of the force range. Receiver repetition
was large because this host is not a hard real-time system, but no repeat
reordered an acknowledged target. The soft/underdamped plant with two ticks of
actuator delay did not reach admission: even 0.02 rad sinusoidal calibration at
0.35-0.6 Hz developed protective `power_w` stops. That result is direct evidence
that open-loop identification excitation is not safe on that corner. It is not
a certified rejection of all soft-delay operation, and it is not combined
mismatch certification. A known-unsafe rejection case and an explicit changing
target sequence remain missing from the pilot.

The real-arm calibration sweep must include the matching servo-identification
segment before certified operation. For each joint, command a small slow step
or sinusoidal/chirp motion toward joint centre, with amplitude near 0.02 rad
and frequency near 0.35-0.6 Hz, while recording applied target, pre-step encoder
position/velocity, actuator current or torque estimate, saturation flags and
receipt timestamps. Repeat long enough to decorrelate position-error and
velocity regressors, then hold still for at least 100 actuator ticks. Faster
sinusoidal excitation at several hertz already produced protective power stops
on a soft, underdamped delayed MuJoCo plant. The amplitude and frequency are
therefore part of the calibration safety envelope, not incidental test values. Validate
or falsify the ±50% Θ₀ box per joint, measure any command-to-applied-target
delay in ticks, calibrate torque measurement noise, and only then shrink Θ_t.
If residuals falsify the box, the sweep must stop certification rather than
treat the assumption as fact.

No Modal development holdout is proposed from this evidence.

### Round-7 posterior and energy update

The independent hidden-unit posterior deduction has been replaced by a
covariance-preserving first-layer bound. The linearized pose map now carries
the full Gaussian covariance into hidden preactivation space, while nonlinear
rotation residue remains an independent deterministic strip. The rotation
residue uses the exact homogeneous quadratic matrix-exponential term plus a
cubic-and-higher series bound; generalized eigenvalues of that quadratic form
avoid treating each rotation column as independent. Support admission still
uses the two-draw covariance scale, while truth-estimate deduction uses the
one-draw scale. Both the old independent lower envelope and the correlated
zonotope envelope are evaluated and their pointwise maximum is used, so the
relaxation cannot become weaker than the previous sound bound.

On the three-case local boundary pilot, raw/certified negative-row counts
changed as follows: trial 0, 0/4; trial 1, 0/4; trial 2, 18/20. The
corresponding independent-interval counts were 4, 6 and 21. Median raw-to-
certified posterior deductions were 0.641, 2.379 and 1.338 logits, with 90th
percentiles of 14.415, 15.127 and 2.078. Thus correlated tightening is real
but does not remove the dominant tail: some object posteriors carry rotational
standard deviations of several degrees, and the strict episode chi-square
radius multiplies them into tens of degrees. For rows whose raw margin is
small, exact propagation cannot manufacture a positive certificate. The
remaining correct repair is symmetry/schema-aware posterior representation or
posterior calibration, not further interval arithmetic.

The whole-box servo energy interior question is now solved for the
homogeneous semi-implicit mechanical core. In error coordinates
`[position error, dt velocity]`, define `C = M + dt D`,
`C1 = M + 2 dt D - dt^2 K` and `C2 = 2 D - dt K`. Exact block algebra gives
`Q11 = dt^2 K C^-1 C1 C^-1 K` for the leading block of the one-step energy
decrease matrix, and its Schur complement is `S = M C1^-1 C2 / dt`. Because
`C1 = M + dt C2`, the second expression is symmetric and is the matrix
harmonic sum of positive definite `M` and `C2`. Consequently positive
definite `C1` and `C2` imply strict energy decrease. Both are affine in the
parameter vector and Loewner-monotone in the scalar gain ratios, so the
extremal box point certifies the whole interior exactly; this is no longer a
vertex-only empirical scan. The quantitative wide-box scan still gives worst
energy ratio 0.9994165972776031 at low stiffness/high damping. This proof is
implemented as a standalone certificate and regression-tested against dense
mass matrices. Integration with payload mass intervals, finite-horizon tube
widths and delayed target queues remains open; the energy proof is stability
evidence, not yet the complete reachability certificate.

The recovery-row experiment exposed a structural incompatibility in the
simplest first-order decrease reading. At a contact-boundary posture with
zero initial velocity, every negative-margin row active at the first control
update had tiny position coefficients. Satisfying a positive geometric
decrease immediately required reference rates above the certified joint-rate
cap; the minimum-violation linear program exceeded the cap by about 0.04 rad/s
when later rows were artificially removed, and by about 0.11 rad/s with the
full geometric envelope. This is not a solver tolerance. A second-order
mechanical plant starting from rest cannot produce a nonzero first-order
position-margin derivative instantaneously. A sound recovery certificate
therefore needs a high-order barrier/braking model with an explicit actuation
lag, or a discrete decrease slope small enough to be acceleration-consistent.
Simply enforcing `h >= 0` or demanding geometric recovery from the first tick
is not braking-consistent. The experimental implementation is archived outside
the repository and was not certified or merged.

### Pre-deployment gate for unattended real-arm operation

After perception, skills and the controller stabilize, run one
pre-deployment certification on the frozen stack. Sample independent
closed-loop episodes under the intended operation distribution,
including the active aperture, payload and contact-role populations.
The one-sided 95% false-viable upper bound must be at most 1e-4.
With zero events this requires at least 29,956 eligible independent
visits per population, about 30,000. Freeze the inputs, thresholds and
populations before opening the certification set. Report the
near-threshold audit, plant and deadline evidence with that gate.
This deployment certification remains a later step.

### Round-8 reviewer repair checkpoint

The joint posture/posterior margin defect is fixed in the chart lower
envelope. The bound now differentiates the adverse hidden-state lower envelope
rather than applying a centre posterior deduction with the nominal posture
gradient. Both the exact independent-strip envelope and the affine zonotope
envelope are evaluated jointly over the posture chart and posterior ellipsoid,
and their pointwise maximum is used. The reviewer sign-flip probe is a
regression: before the repair the chart value was -0.047919799654679185 while
the supported value was -0.0995030633255306, so a +0.075 output bias produced
a positive but false certificate. After the repair the chart value is
-0.10598677921754533, below the true supported value, and the biased chart
remains negative at -0.030986779217545335.

Posterior covariance propagation now uses a symmetric PSD square root with a
roundoff-scaled tolerance rather than Cholesky. A rank-one angular covariance
no longer raises `LinAlgError`. The cubic matrix-exponential tail is evaluated
in cancellation-safe form; the axis-aligned probe keeps true remainder
0.0021490213338311304 inside certified remainder 0.0022876574737890794, while
the quadratic-only value is 6.88602931563766e-05. Focused mutants die:
removing the cubic residue, forcing either single envelope, or diagonalizing
the propagated covariance each fails at least one regression.

Held-object deduction now uses one calibrated joint scene+grasp posterior
event rather than summing two same-radius six-dimensional covariance events.
The joint covariance uses the twelve-dimensional chi-square radius. The grasp
sampler left-multiplies the hand-object transform, so the rotational error
also moves the held translation. That lever arm is now included as a weighted
vector in both the linear covariance map and nonlinear rotation remainder. On
the production held network at a 20 degree isotropic rotational posterior and
a 4 mm translation posterior, the median/maximum payload hidden width changed
from 0.7956445576203446/3.7642369402033893 to
1.617641895862995/5.34829941077953. This is intentionally wider: the old value
omitted the translation lever arm and used an under-calibrated event radius.
Widths increase monotonically without exceptions as rotational spread grows
through 1, 5, 20, 40 and 60 degrees.

The washer rotational quotient was removed from the certificate. The learned
network observes raw rotation features rather than symmetry-reduced collision
geometry, so even geometrically invariant axial spin changes its hidden
preactivations and must contribute posterior covariance and nonlinear
remainder. A pure axial washer spin regression now requires nonzero certified
width. Encoding the washer SO2 invariant directly in the perception network
and retraining it is deliberate later work; only after that retraining may a
quotient be represented in the input contract rather than hidden inside the
safety bound.

Solver exceptions and uncovered servo parameter sets no longer substitute the
prior target witness silently. They raise a controller kernel defect. The
former tests that required hidden fallback behaviour now require the defect to
surface. This removes the disallowed mode but does not by itself supply the
missing reachability proof.

Round-8 local count-1 combined replay still does not admit. The nominal held
boundary case is rejected because the additive comparison inverse does not
exist; the soft/underdamped/delay case stops during lead-in at `plane:back`.
Artifact: `/tmp/combined_round8_count1.json`. This confirms that admission is
still not reachability-based. The exact homogeneous energy proof remains only
one component of the required certificate: payload mass intervals,
parameter-varying trajectories and delayed target queues are not yet
integrated into a sound finite-horizon reachability tube. The 100k-tick RT
probe is therefore still meaningless and was not run; it exits without an
admitted episode. Recovery from negative margins likewise remains open. A
relative-degree-two barrier or multi-step decrease contract still must be
derived from acceleration, braking authority, queue state and delay. No such
certificate is claimed here.

### Round-9 reachability and recovery checkpoint

Admission no longer uses the additive comparison-inverse fixed point. The
servo chart now builds a finite-horizon lifted reachability tube. The frozen
homogeneous mechanical plant uses the positive energy Schur proof. The
input-driven part enumerates every stiffness/damping gain vertex at dense
centre, positive-variation and negative-variation inertia matrices. Payload
inertia is included inside those mass matrices rather than as an additive
torque disturbance. The delayed actuator target queue is split out explicitly:
parameter mismatch is convolved under one shared delayed input, while the
nominal plant is separately convolved with the delayed-minus-current target
difference bounded by the certified rate and queue length. Radii are stored
per tick rather than charging the converged tail radius to the entry tick.
Entry boxes use `abs(A^k)`, not the unsoundly conservative `abs(A)^k`.
Estimator-owned drift and jump rates are carried in the uncertainty object
and inflate the finite-horizon dwell/jump bound.

The repository oracle simulates every gain vertex in a batched plant, random
interior gain ratios, an interior payload mass, both payload extremes and a
two-tick queue. Containment is checked per tick. Focused mutants die: dropping
the binding gain vertex, dropping payload inertia from the mass cases, or
dropping the queue states each loses containment of the corresponding
simulated trajectory. One legacy row-activation defect was also repaired: hard
rows now account for nominal reference-box travel before being discarded.

Recovery from rest now has a scalar relative-degree-two certificate. It
integrates the delayed target queue explicitly at every servo vertex, derives
the class-K rate from braking authority through the stopping-distance
relation, includes a braking phase and rejects nonfinite or nonmonotone worst
vertices. The controller solves a small linear program for one joint direction
that increases every negative margin, sizes the recovery chart rate from the
derived braking rate rather than the full actuator cap, inserts the minimum
recovery-rate row into every matrix path and uses that recovery rate as the
hold witness. The `h=-4.3` regression recovers monotonically to nonnegative
with a two-tick queue. Plain `h>=0` admission cannot represent the negative
initial margin, and the first derivative is exactly zero while old zero
targets remain queued, so a first-order-decrease mutant cannot represent the
certificate. A grouped-matrix regression kills both dropping the recovery row
and using the old zero witness.

Round-9 local count-1 combined replay still does not admit, but the blocking
term is no longer the reachability tube. In the nominal case the finite row
failure is `cartesian-speed` at entry step zero: conservative nominal speed
1.24314 exceeds limit 0.6 while the tube contribution is exactly zero.
Artifact: `/tmp/combined_round9_final.json`. The soft/underdamped/delay case
still stops during lead-in at `plane:back`, so it does not reach chart
admission and is not certificate evidence. The remaining nominal blocker is
therefore entry speed plus the conservative Cartesian speed enclosure, not
parameter/payload/queue reachability. Because neither smoke admits, the
100k-tick RT run was not started.

The mass-input enumeration is evidence over dense endpoint inertia cases and
interior simulations. It is not yet a complete affine proof for interior mass
matrices because the inverse-inertia input map is nonlinear in mass. That
remaining proof obligation is explicit rather than hidden.

## Signed tracking lag and statistical residual margins

At 500 Hz the measured, signed tracking lag `q - r` and velocity `qdot` are
treated as known state and propagated forward through the servo model's signed
decay envelope over the braking and settling horizon. The statistical scenario
margin covers only the residual: the Θ-uncertainty in that decay plus
unmodelled coupling, delay and saturation error. If a hard worst-case guarantee
over Θ is ever needed later, integral quadratic constraints (IQC) are the route
to replace the statistical scenario residual bound.

## Exact perceived-scene geometry replacing learned environment model

The learned environment envelope (\(\Gamma_{\text{env}}\), `env.pt`) has been
removed from the 500 Hz runtime control path and replaced by exact convex CAD
signed-distance queries on a standalone perceived-scene MuJoCo model
(`brain/control/scene_geometry.py`), while retaining the certified learned
self-collision (SCA) model (`sca.pt` + `cuts.json`).

### Rationale

A learned global environment model is structurally conservative precisely where
manipulation happens: tight clearances during grasping, pocket seating, and
adjacent-part clearance require millimeter-level geometric resolution across
arbitrary multi-object poses and orientations, where conformal calibration over
a global network's approximation error inflates margins into false refusals. By
contrast, the planner already builds a standalone perceived-scene MuJoCo model
from the static CAD (`rc_engine.embodiment`, `rc_engine.tasks.fixture`,
`rc_engine.tasks.tabletop.KIT`) at the perceived poses supplied with the scene.
Sharing one exact collision geometry model between planner and controller
eliminates approximation-error conservatism while keeping zero access to live
simulator state. Self-collision (`sca.pt`) remains learned and certified because
arm-to-arm geometry is fixed and already satisfies its certificate cleanly.

### Unified single-row formulation (no mode switches or fallbacks)

Every robot–scene pair \((r, s)\) at each braking-chart posture \(q\) enters
the QP in one identical affine row form (`BoundSceneGeometry.evaluate_postures`
and `BoundSceneGeometry.qp_rows`):

\[
d_{r,s}(q) - m_{\text{pose}}(q) - m_{\text{servo}}(q, u) \ge -p_{\text{allow}}(r, s).
\]

- \(d_{r,s}(q)\) is the exact signed distance from `mujoco.mj_geomDistance` on
  the standalone perceived-scene CAD model, with analytical point-Jacobian
  gradient \(g = (a_j \times (p_r - x_j)) \cdot n\) and exact symmetric
  kinematic Hessian bound \(H_{ij} = \|p_r - x_{\max(i,j)}\| + r_{\text{geom}}\).
  A non-finite distance query raises immediately; there is no fallback model.
- \(m_{\text{pose}}(q)\) tightens the distance at chance-constraint level
  \(\varepsilon = 10^{-3}\) (union-bounded over the \(N\) scene objects via
  \(z = \Phi^{-1}(\varepsilon / N)\)): normal-projected Gaussian variance from
  the perceived \(4\times 4\) table-plane covariance, \(6\times 6\) rigid-object
  and held-payload covariances, second-order matrix-exponential rotational
  remainders, passive translation drift, and an exact directional 4-bar finger
  sweep bound in the `gripper/base_mount` frame over the monotone opening
  interval between measured and commanded aperture.
- \(m_{\text{servo}}(q, u)\) is the exact kinematic first-order plus quadratic
  Hessian tracking-residual and action-epigraph margin from the active
  braking chart (`BrakingChart`) and statistical servo residual envelope.
- \(p_{\text{allow}}(r, s) = F_{\text{allow}}(r, s)\,(g^\top K_{q,\max}^{-1} g)\)
  is parameterized purely by the plan's per-pair force intent
  `pair_force_limits`: identically \(0\) for every unintended pair, and the
  compliance-bounded penetration derived from the protective contact force limit
  (`TCP_FORCE_LIMIT`) and identified upper-bound servo stiffness \(K_{q,\max}\)
  only for pairs declared as intended contact. Updating plan contact intent
  modifies `pair_force_limits` in-place with no mode switch, no swapped
  constraint set, and no task- or primitive-specific branching.

### Query pruning and 3-case Track C integration

`BoundSceneGeometry.evaluate_postures` evaluates `mj_kinematics` once per unique
chart posture, computes exact posture-specific Taylor bounds
\(q_{\text{bound}}[u, r] = L_{\text{cur}}^\top W + \tfrac12 W^\top H_{\text{upper}} W\)
and exact Hausdorff displacement bounds from \(u=0\), and prunes all pairs whose
\(u=0\) exact distance cannot drop below cutoff at any braking segment. All
surviving hits and `qp_rows` assemble in vectorized NumPy.

On the 3-case Track C oracle integration (`scripts/symskill_control_eval.py`,
seed `1000`, 3 concurrent workers), all three tasks complete with `0` unintended
contacts, `0` protective stops, and `0` refusals:

| Case | Success | Admissions / Refusals | \(\alpha\) mean / p10 | Unintended / Stops | Episode time (vs C alone) | `env_query_ms` mean / p50 / max | `qp_ms` mean / max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hv_05_nut_m36_pocket` | True | 16 / 0 | 0.919 / 0.830 | 0 / 0 | 37.40 s (29.6 s) | 2.04 / 0.71 / 39.0 ms | 0.037 / 0.44 ms |
| `w_07_n36_on_edge_pocket` | True | 16 / 0 | 0.915 / 0.801 | 0 / 0 | 37.65 s (29.8 s) | 2.01 / 0.75 / 37.6 ms | 0.036 / 0.31 ms |
| `b3_two_nuts_to_pockets` | True | 19 / 0 | 0.915 / 0.802 | 0 / 0 | 59.20 s (46.8 s) | 1.96 / 0.55 / 44.4 ms | 0.034 / 0.96 ms |

The full `tests/control` suite passes (`116 passed`). Learned-environment
training scripts remain on disk for archival reproducibility but are not
imported anywhere in the runtime path.
