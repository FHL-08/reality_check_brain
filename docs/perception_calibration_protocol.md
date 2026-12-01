# Perception Calibration Capture Protocol

**This is a measurement plan, not motion commands.** A qualified cell operator must teach and validate every pose and every connecting path in the real cell. The operator must use the manufacturer's safety modes, speed limits, and stopping devices. Never stream these targets to the robot automatically.

## Required cell state

- The gripper must be empty.
- The fixture must be fixed rigidly to the table.
- No people may be inside the robot workspace during capture.
- Rigid camera, fixture, and tool mounts must remain unchanged throughout each capture set.
- Do not visit any pose or path unless the qualified operator has cleared both the pose and the path.
- Record every skipped or re-taught point.
- Never bypass protective stops, speed limits, enabling devices, or other safety functions.
- Do not hand-guide the robot during scored dwells.

## Capture poses

Use an operator-approved elevated central pose **C**. Log the measured six arm joint positions for **C**, in radians, in UR joint order.

The candidate offsets from **C** are listed in degrees in UR joint order:

| Sequence point | Offset from C, degrees, UR order |
|---:|---|
| 0 | `(0, 0, 0, 0, 0, 0)` |
| 1 | `(-8, 0, 0, 0, 0, 0)` |
| 2 | `(8, 0, 0, 0, 0, 0)` |
| 3 | `(0, -6, 4, 0, 0, 0)` |
| 4 | `(0, 6, -4, 0, 0, 0)` |
| 5 | `(0, 0, -6, 4, 0, 0)` |
| 6 | `(0, 0, 6, -4, 0, 0)` |
| 7 | `(0, 0, 0, -8, 5, 0)` |
| 8 | `(0, 0, 0, 8, -5, 0)` |
| 9 | `(0, 0, 0, 0, 0, -15)` |
| 10 | `(0, 0, 0, 0, 0, 15)` |
| final | Return to measured `C` |

These offsets define measurement targets only after the operator teaches, validates, and approves the corresponding real poses and connecting paths. Any target or transition that cannot be cleared must be skipped or re-taught, and that decision must be recorded.

## Dwells and passes

At each approved stop:

1. Record two seconds of settling data.
2. Record four seconds of stationary data.
3. Retain the connecting transitions as evidence for offset observability.
4. Do not hand-guide the robot during the scored stationary dwell.

Run the first pass through the approved sequence with measured gripper opening `0.8`. If the operator determines that it is safe, run the second pass in reverse sequence order with measured opening `0.4`.

Repeat the capture after an independent system restart while keeping the same rigid mounts. Reserve the last pass before fitting. Never tune capture or fitting choices on test frames.

## Required measurements and metadata

Record all of the following for every camera frame:

- Native RGB image.
- Camera lens model.
- Camera serial number or immutable hardware identity.
- Native resolution.
- Per-camera exposure time.
- Camera header timestamp.
- Capture duration.
- Host receipt time.
- Clock source and synchronization state.

Record all of the following for robot and cell state:

- Measured arm joint positions.
- Measured arm joint velocities.
- Measured normalized gripper opening.
- Controller timestamp and host receipt time for every robot state sample.
- Clock resets or synchronization discontinuities.
- Fixture CAD revision.
- Fixture contact-surface identity.
- Motor state and protective-stop state.
- Camera, fixture, tool, and mount identities.
- Dropped-frame counters for every stream.

A hardware trigger is optional. If used, document the trigger wiring, polarity, latency, and clock relationship. If not used, document the software capture path and clock uncertainty.

Store capture data in encrypted local storage.

## Surveyed rigid target and expanded coverage

Add a separate operator-approved capture pass with a rigid calibration target held rigidly by the gripper. The ordinary empty-gripper capture requirements still apply to passes that do not use this target. The target must carry surveyed points visible in both side views. Its mounting position in the gripper must remain fixed throughout the pass.

The qualified operator must teach, validate, and approve larger target sweeps before capture. The approved sweep set must cover near, middle, and far target positions and must place surveyed target points in every image quadrant of both side views. Every connecting path requires the same operator clearance as every pose. These sweeps are measurement plans only; never convert them into robot commands or stream them automatically.

### Target and reference sweep

Use an **84 mm matte white rigid cube** with a keyed 25 mm square stem on the
minus-Z face. Attach the stem mechanically; verify retention, clearance and load
limits before use. No paper-only cube or handheld target. Put one centered 60 mm
black-edge ArUco `DICT_4X4_50` square on each of +X,+Y,-X,-Y,+Z (IDs 0 to 4
in that order). Leave the 12 mm white border on all sides. The printed bottom
edge points toward -Z for IDs 0 to 3 and -Y for ID 4. Print at 100%, with no
fit-to-page scaling. Measure the four **outer black corners**, ordered printed
top-left, top-right, bottom-right, bottom-left, in one right-handed cube frame.
Generate the A4 artwork with `uv run --frozen python -m scripts.perception_target_print > target.svg`.
Check the 80 mm line with calipers before cutting or mounting the faces.
Record actual coordinates in metres and survey uncertainty (target <=0.2 mm RMS).
The solver detects tags itself: OpenCV ArUco decoding, then corners re-located as intersections
of straight-line fits to sub-pixel edge points of the outer black square. **The detector is
frozen.** It was chosen while diagnosing the RTX rehearsal against that campaign's truth, so the
rehearsal is no longer blind for it. The next validation must be on independent target remounts,
with the stylus survey withheld; do not change the detector, its search window or any pixel
convention after seeing those data. Do not substitute
saddle-point (`CORNER_REFINE_SUBPIX`, measured 0.2 px inward on synthetic markers and 0.4 px on
RTX renders) or AprilTag refinement (measured 0.43 px shifted); either biases both camera poses.
Use measured coordinates for hardware; nominal print coordinates are for simulation.
The nominal cube centre is 270 mm along mount +Z. The solver fits all six mounting
parameters. Tags are for this offline survey only, not runtime inference.

The following table defines the **simulation reference**, not a collision-checked
hardware trajectory. The central joints in UR order are
`[-2.932028,-1.278959,-2.076159,-1.365526,1.570474,0.615173307]` radians.
Add each row in degrees. These are alternatives to the small-excursion
empty-gripper sweep above, not additional offsets on top of it.

| Stop | Shoulder pan | Lift | Elbow | Wrist 1 | Wrist 2 | Wrist 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 11 | -36 | 36 | -12 | 15 |
| 2 | -18 | -22 | -9 | 48 | 0 | -45 |
| 3 | 9 | -44 | 9 | 36 | -12 | -45 |
| 4 | 27 | -33 | 9 | 12 | -12 | 60 |
| 5 | 27 | -44 | 9 | 24 | -12 | 45 |
| 6 | 27 | -11 | -36 | 0 | -24 | 60 |
| 7 | -9 | -33 | 0 | 48 | -24 | -30 |
| 8 | 27 | -44 | 27 | -12 | -12 | 60 |
| 9 | 0 | -44 | 18 | 36 | 0 | -45 |
| 10 | 36 | -44 | 0 | -12 | 36 | -45 |
| 11 | -36 | 11 | -27 | 48 | 0 | -15 |
| 12 | -18 | -44 | 18 | 12 | 48 | 0 |

Teach or replace each stop and transition with the operator, **without replaying
these joints on the arm**. Check the swept cube, stem, gripper, arm and cables,
not just the tool centre. If the actual cell cannot meet the coverage requirements
safely, stop and report an unobservable capture. Never move a camera or loosen
the stem between passes. Keep aperture fixed at the approved holding value.
Use the first sweep for fitting. Reserve the reverse sweep for testing. Record
both transitions and dwells; extend the encoder stream at both ends by at least
100 ms. For hardware, log measured joints on the robot clock at >=100 Hz. Keep
header exposure times, rectification intrinsics, serials and dropped-frame counts.
Record independently taught fixture placements, at least 50 mm apart, with at
least one placement displaced across (not along) the line joining the others.

### Offline solve and release of withheld evidence

**Pixel convention.** Every `K` and every `uv` in the manifest uses OpenCV pixel coordinates:
pixel centres at integers, as in a rectified ROS `camera_info` K. Isaac Kit reports `cx=W/2`,
`cy=H/2` in pixel-edge coordinates; its simulated captures subtract exactly 0.5 px from both.
The learned keypoint decoder reports pixel-edge coordinates, so fixture pixels taken from it
are also shifted by -0.5 px before entering the manifest.

Create a `capture.json` manifest: `measured_q[N,6]`, strictly increasing
`robot_time[N]` (seconds), `fit_images` and `test_images` (each has `view`,
`time`, `K` and capture-relative `image` for a rectified 640x360 RGB file),
`test_dwells` (all planned held-out stop IDs, including skipped stops; each
stationary image records its `dwell` ID, transition images use null),
`surveyed_target_m` (marker ID to surveyed 4x3 corner coordinates),
`nominal_side` (left/right optical-to-world matrices), `nominal_mount`
(target-to-tool_mount 4x4), and `fixture_contact`. Each fixture placement has
`xy_yaw_init` and `views.left` / `views.right` with `K`, corresponding
`xyz_fixture` (CAD metres) and `uv` (observed pixels). Place the fixture flat.
Use independent image correspondences on its known CAD features, not probe
coordinates, depth truth or projected nominal corners. Keep each placement
static between its two side exposures. Keep camera drift within one constant
offset per sweep, or reject the capture.

Run `uv run --frozen python -m scripts.perception_target_capture CAPTURE`
with the engine on `PYTHONPATH`. The fit is ordinary least squares in pixels. Its covariance is
the matching OLS sandwich, `(J'J)^-1 J' S J (J'J)^-1`, with `S` the per-camera pixel variance
estimated from the fit residuals (`noise_px`), not an assumed pixel or a weighted-fit information.
That covariance contains white measurement noise only. A systematic error common to the whole
campaign is absorbed by the fitted parameters and is invisible to it: in the RTX rehearsal
both sweeps keep 0.09-0.21 mm and 0.005-0.017 deg of camera error, and the camera NEES passes
for one sweep (10.6, 6.8 with the OLS sandwich) but not the other (21.7, 6.1). Do not treat the camera covariance as a
complete error bound until independent captures with a remounted target and a different
approved pose set have measured that floor. `--swap` fits the reserved sweep instead and is
the offset repeatability check below; two sweeps of one campaign share systematic errors. Camera offset has sign
`robot_time = exposure_header_time + offset_s`. No estimator API accepts stylus
points. Freeze fit inputs and results first. Put only corrected stylus positions
in `withheld.json`: `table_points` and `fixture_checks` entries with zero-based
`placement`, `local` CAD corners and corresponding `world` contacts. Repeat with
`--validate` on the identical frozen inputs. Keep both results and their hashes.
Retain the touch replicates separately to check the repeatability criterion.

Reject a capture unless each side observes target centres in all four quadrants,
depth spans at least 150 mm and RMS angular excitation on the second independent
axis exceeds 10 degrees. Require rank 20 and scaled Jacobian condition <=10,000
(parameter units 100 mm, 1 rad, 100 ms). No clock estimate may reach either
100 ms search bound. Require held-out p90 <=3 px **and** at least one valid
target detection per planned held-out stop per camera; inspect rejected stops
and transitions. Independently repeated offset estimates must agree within
5 ms per camera. Reject otherwise, even if training residuals are small.
The separate fixture-contact fit and withheld stylus checks below remain mandatory.

## Independent stylus metrology

Use an independent TCP-calibrated stylus for physical validation:

- Touch at least four corners on each of three distinct translated and rotated fixture placements.
- Touch at least six spread table points.
- Make three independent touches at every point.
- Apply the calibrated stylus radius and TCP correction to every touch measurement.
- Log the measured robot base transform and its uncertainty with the touch data.
- Record touch ordering, dropped or repeated contacts, and the stylus calibration identity.

All stylus and independent metrology measurements must be withheld from fitting. Use them only for offline validation after the camera calibration is fixed.

## Offline acceptance gates

A numeric offline calibration result passes only when all of the following hold:

- Probe repeatability is at most `1 mm` RMS.
- Held-out fixture position error is at most `3 mm` RMS and at most `5 mm` maximum.
- Held-out plane heights are at most `2 mm` RMS.
- Plane normal error is at most `0.5 deg`.
- Held-out reprojection error has `p90 <= 3 px` in each view.
- Geometry `NEES95 <= 12.592` where truth exists (simulation). Real camera poses have no
  truth; there the withheld stylus metrology above is the physical check.
- Coverage is reported separately for every independent sweep.

Passing these gates is an offline measurement result only. It is not a hardware release claim and does not authorize automated robot motion.

## Fitting and reporting controls

Reserve the final pass before fitting. Do not tune on test frames.

Report all of the following with any calibration result:

- Quantity of evidence used.
- Conditioning of the fitted problem.
- Per-view reprojection error.
- Held-out scene consistency.
- Spatial and rotational coverage.
- Skipped, re-taught, or rejected poses and transitions.

Claim physical accuracy only after independent physical survey evidence supports that claim.
