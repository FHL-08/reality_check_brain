# Track B · UR12e kinematics and joint-rate control

## Cell and goal configuration

The official profile uses tabletop world coordinates. The UR base is at
\((0,0,0.187)\) m. `UR12eDQKinematics.official_cell((0,0,0))` gives the same
calibration in UR base coordinates. The URDF inertia frame adds \(R_z(\pi)\)
ahead of the standard DH chain. The bracket clocks the mount by \(7\pi/8\).
The palm site is \(24.4 + 7 + 100 = 131.4\) mm along tool0 +Z, with a
\(-\pi/2\) yaw relative to the mount. Its +Y is the opening axis. The wrist camera
uses MuJoCo optical axes. The default constructor retains the local-studio
pinch calibration.

One NumPy dual-quaternion chain supplies poses, joint origins and axes. The
pose Jacobian differentiates \(x=r+\epsilon p r/2\) on the local quaternion
sheet. The twist Jacobian uses the same axes and TCP point, with
\(J_{v,i}=z_i\times(p_{\rm TCP}-p_i)\) and \(J_{\omega,i}=z_i\).

The UR shoulder offset gives two shoulder angles. The wrist axis determines two
wrist signs and the arm-plane pitch. The cosine law gives two elbow branches.
At wrist lock the current arm-plane pitch initializes the free coordinate. Each
bounded seed goes through the same SLSQP pose-residual minimization. Among
solutions within the requested pose accuracy, the solver selects the smallest
\(\|(q-q_{\rm current})/v_{\max}\|_2\). Each component is a joint's travel time
at its rated speed. This preserves continuity and lets exact limit targets
compete. The bounds include the official J1/J3 stops. The initializer is an
analytic UR decomposition.

An isolated uv install of DQ Robotics `26.4.0a7` matched 500 poses and their
8×6 Jacobians to \(4.44\times10^{-16}\) and \(7.22\times10^{-16}\) in coefficient
max norm, after setting both base and reference frames and aligning quaternion
signs. Standalone tool0 FK/Jacobian averaged 56.6/292 µs in NumPy and 0.72/1.58 µs
through the extension. The controller also needs each joint origin and axis,
and the complete NumPy pass fits the measured loop budget.

## One QP per command

The variable is the next joint rate \(u\). The command target advances by
\(h u\), with \(h=0.05\) s. The objective is

\[
\frac12\|W(Ju-\xi_{\rm skill})\|^2+\frac12\|R u\|^2.
\]

\(W\) divides the linear and angular quantities by the flange speed limit and
summed joint rate caps, respectively. \(R_{ii}=h\sum_j v_{\max,j}/v_{\max,i}\)
uses the maximum aggregate angular travel over one tick as the scale of the
first-order kinematic approximation. Its positive diagonal makes the program
strictly convex even at wrist lock. Tracking needs no feasibility constraint.

Hard rows enforce the rated rate limits, the 0.05 rad driver step cap, the
position envelope and the command slew. A full-scale rate change takes the
cell's 0.1 s servo lookahead. The position envelope reserves that much travel
inside the configured joint stops for servo tracking error. For each body speed,
a constant lever-arm vector \(L\) bounds the Jacobian column norms using the
downstream link distances perpendicular to the joint. Thus
\(\|J_{\rm point}(q)u\|_2\le L^\top|u|\) at every configuration. The flange
(0.6 m/s), elbow and palm (1.5 m/s) limits are linear rows over the relevant sign
vectors. The bound holds as the Jacobian changes during the tick.

For speed \(s\geq0\) and per-tick slew \(b\), the stopping distance including
the proposed tick is \(D(s)=h\sum_{k\geq0}\max(s-kb,0)\). Inverting \(D\) at
the available distance to each joint bound gives an interval for \(u\).
After applying \(u\), \(D(s)-hs=D(\max(s-b,0))\). The next maximum-braking
rate stays within the slew and stop intervals. Its component magnitudes can
only decrease, so every weighted speed envelope still holds. Starting at rest
inside the command envelope establishes this invariant.

SafetyBox planes and optional CAD closest features give local distance rows at
the encoder pose and command target. Each reserves a lookahead of first-order
travel along the feature normal. For learned viability, autograd supplies the
signed margin \(g\) and derivatives. The next predicted margin is
\(g+(h\nabla_qg+\nabla_vg)^\top u-\nabla_vg^\top v_{\rm measured}\). Its requested
lower bound is \(\min(0,g)\). This applies to the existing transformer at its
checkpoint-calibrated threshold and to every nonexempt `EnvViability` pair.
The planner supplies unordered pairs of endpoint IDs.

For each local row \(a^\top u\ge c\), replace \(c\) by
\(\min(c,a^\top u_{\rm brake})\) before solving. This is the smallest relaxation
of that row that admits the common braking witness. The bound is fixed during
optimization. The single Clarabel program remains feasible on the command
invariant when learned and geometric predictions conflict. Telemetry reports
any consumed relaxation. This proof covers commands and the linearized program.
Plant tracking, nonlinear collision clearance and learned predictions require
their own validation.

## Measurements and integration

The evaluator loads the official `TabletopEnv` and uses its `JointDelta` API with
all protective stops enforced. The controller inputs come from goals, encoder
feedback and static calibration. The independent CAD copy uses the nominal
table and fixture envelope, official arm colliders and a calibrated open
gripper. It has no episode objects or live physical state. The open calibration
uses the pack's reset settling. Its clearance reserve includes the pad
contact-impedance width and one physics tick at the flange speed cap.
`EnvViability` awaits the learned scene model. Its test double lives in
`tests/control`.

```sh
export RC_PACK_DIR=/path/to/reality-check-practice
uv run --extra policy --extra dev --with clarabel==0.11.1 python -m pytest -q tests/control
MUJOCO_GL=egl uv run --extra policy --with clarabel==0.11.1 --with mujoco==4.0.1 \
  python scripts/eval_control_cell.py --pack-dir "$RC_PACK_DIR"
```

Pack `a4979fcf6edbb147c6e76ac9f7c1f22112e00589`, MuJoCo 4.0.1, seed 23.
Frame audit over 128 poses:

| Frame | Max position error (m) | Max orientation error (rad) |
|---|---:|---:|
| tool0 and flange | 3.43e-11 | 1.28e-15 |
| gripperframe | 3.43e-11 | 1.11e-15 |
| bracket puck | 3.43e-11 | 1.12e-15 |
| camera housing | 3.43e-11 | 5.09e-8 |
| wrist optical frame | 3.43e-11 | 1.22e-15 |

The TCP geometric Jacobian differed by at most 3.43e-11 per entry.
The original contestant pack (`f864e36`) gave the same maximum frame errors.
A separate
30-target IK round trip near HOME reached all targets, with max position and
rotation error 2.52e-8 m and 7.72e-9 rad. Median and p95 solve time were 74.5
and 97.8 ms on an Intel Core Ultra 7 255H. The focused suite also covers exact
wrist lock, near wrist lock, and both edges of J1 and J3.

| Commanded goal | Episodes | Worst terminal position error (mm) | Peak actual flange speed (m/s) | Contact ticks | Protective stops | Ticks using local row slack |
|---|---:|---:|---:|---:|---:|---:|
| Randomized reach | 12 | 0.00381 | 0.458 | 0 | 0 | 0 |
| Into table | 1 | 251.31 | 0.451 | 0 | 0 | 42 |
| Into fixture | 1 | 244.90 | 0.526 | 0 | 0 | 34 |
| Toward self-collision | 1 | 138.18 | 0.449 | 0 | 0 | 27 |
| Past either J1 stop | 2 | 127.15 | 0.420 | 0 | 0 | 33 |
| Past either J3 stop | 2 | 27.68 | 0.547 | 0 | 0 | 6 |
| High speed | 1 | 16.55 | 0.444 | 0 | 0 | 4 |

All 2,000 ticks passed joint-position, command acceleration and QP residual
checks. There were no driver clamps or TCP/elbow scaling events. Reach median
terminal error was 0.00057 mm, and worst rotation error was 0.000242 rad.
Across the sweep, QP p50/p95/p99/max was 0.369/0.731/0.863/1.103 ms.
Full controller wall time was 4.534/8.974/9.323/34.895 ms. The adversarial
errors include deliberate blocked motion. A consumed local relaxation is
recorded separately from a program violation or a physical contact.

The 15 focused tests passed. Injecting the 124.4 mm palm depth, omitting the
gripper base-mount offset, made the independent frame test fail at 7.000 mm.

The CAD guard models the open tool and surveyed static scene. Assembly needs
aperture-aware geometry or the learned scene input, including moving objects
and planned insertion pairs. The Isaac twin and physical arm still need frame
and servo validation. The pre-Track-B autonomous runtime and archived controller
tests still call the retired torque, seating and obstacle interfaces. Their
migration is outside the Track B file ownership.
