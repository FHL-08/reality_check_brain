# Track B safety design

## Cell and inverse kinematics

The official profile uses tabletop world coordinates. The base origin is at
(0, 0, 0.187) m. The bracket clocks the tool by \(7\pi/8\). The palm site is
131.4 mm along tool0 and rotates by \(-\pi/2\) relative to the mount. The wrist
camera uses MuJoCo optical axes. The kinematic profile reads the protective
joint limits from the installed engine. The default local-studio calibration
remains separate.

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
