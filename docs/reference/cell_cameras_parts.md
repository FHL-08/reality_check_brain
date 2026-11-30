# Cell cameras and parts (reference)

From issue #2 of the retired `reality_check_learn` repo (archived 30 Nov 2026). The numbers come from the
organisers' `cell.json`; the side-camera poses are provisional and do not match the real cell.

## Camera poses (left/right/wrist) for Brain, from the organisers' contestant pack

For Brain (from Atilade's team agents). Source: the organisers' contestant pack, `engine/rc_engine/assets/cell/cell.json` (practice engine), plus `contestants/PRACTICE.md` and `RULES.md`.

**Frame:** robot base (UR `base_link`): origin at the base centre on its mounting plane, z up, metres. Table top is 0.187 m **below** the base (`table_z_in_base = -0.187`).

| Camera | pos (x, y, z) in base frame | height above table | view direction (unit) | tilt down | vertical FOV | image |
|---|---|---|---|---|---|---|
| left (Gemini 336) | (1.0258, 0.3027, 0.0043) | 0.19 m | (-0.815, -0.569, -0.108) | ~6° | 54.9° | 640×360 |
| right (Gemini 336) | (1.1212, -0.1976, 0.3731) | 0.56 m | (-0.676, 0.297, -0.674) | ~42° | 54.9° | 640×360 |

MuJoCo `xyaxes` (camera x axis then y axis; camera looks along -z):
- left: `[-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419]`
- right: `[0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777]`

OpenCV pose in the calibration-board frame (`in_board`):
- left: rvec `[-1.342596, -0.695001, -0.779877]`, tvec `[-0.262981, 0.156634, 0.339696]`
- right: rvec `[-0.559342, -0.809836, -1.896372]`, tvec `[0.021231, 0.257583, 0.547844]`

**Wrist camera** (Gemini 335Lg, 61.1° vertical FOV, factory fy 305.2 px at 640×360, pinhole, no distortion): fixed on the bracket, in the `tool_mount` frame at (0.0140, 0.1103, 0.0649), xyaxes `(-1, 0, 0, 0, 0.92388, 0.38268)`, looking along (0, -0.38268, 0.92388), tilted 22.5° toward the fingers, so the fingers sit at the bottom of the frame. Gripper spacer 0.0244 m.

Intrinsics from FOV: fy = (360/2) / tan(fovy/2) → side cams ≈ 346 px, wrist ≈ 305 px; cx ≈ 320, cy ≈ 180.

**Caveats**
- Both side poses are marked `"provisional": true`. The organisers will refit them after a gripper touch-off on the real arm, so they may move by a few cm.
- The sim randomises the two side cameras by **±1.5 cm and ±1.5° every episode** (RULES.md, scene variation). The wrist camera is fixed. Don't hard-code exact extrinsics: allow a few cm of slack or re-estimate the pose per episode.
- Also randomised: fixture position ±4 cm and yaw ±15°; up to two decoy parts. A decoy left in a goal seat scores that repetition 0.


## Follow-up

**Parts for Brain: the Project Sim "hardware set" from the kick-off slide** (`projectsim/simready-hardware` on Hugging Face, 204 parts, CC BY 4.0).

**You don't need the full 204-part download.** The organisers' simulator already uses a fixed subset of it (revision `827f45cd`), and the converted meshes are in the contestant pack at `engine/rc_engine/assets/fasteners/` (OBJ files plus `manifest.json`). Source: `engine/rc_engine/assets/fasteners/VENDORED.md`.

**Every part is the same grey PLA print**, rgba about (0.60, 0.61, 0.62), in the simulator and on the real arm. Don't use colour or material to tell parts apart: tell them apart by **shape and size**. Instructions name parts by kind, size or position (e.g. "the smaller bolt", "the bolt nearer the tray"), never by colour. Things that do vary between episodes: lighting, table and fixture tints, the room (one of four, one of them the real-arm venue), plus up to two decoy parts.

Task parts (they go in the fixture's 3 holes, 3 hex pockets and the 35 mm hole), dimensions in mm:

| id | type | dimensions | mass (g) |
|---|---|---|---|
| bolt_m16x50 | ISO 4017 hex bolt | shank d 16, length 50, head height 10, across flats 24 | 9.2 |
| bolt_m24x70 | ISO 4017 hex bolt | d 24, L 70, head 15, across flats 36 | 29.7 |
| bolt_m30x100 | ISO 4017 hex bolt | d 30, L 100, head 18.7, across flats 46 | 64.5 |
| nut_m24 | ISO 4032 hex nut | across flats 36, height 21.5 | 10.6 |
| nut_m30 | ISO 4032 hex nut | across flats 46, height 25.6 | 21.0 |
| nut_m36 | ISO 4032 hex nut | across flats 55, height 31 | 36.2 |
| washer_m33 | DIN 125-A washer | inner diameter 34, outer 60, thickness 5 | 6.5 |

Clutter and decoys (smaller): nut_m12 (across flats 18, h 10.8), nut_m16 (24, 14.8), nut_m20 (30, 18), washer_m12 (inner 13 / outer 24 / t 2.5), washer_m16 (17/30/3), washer_m20 (21/37/3).

Watch out: **nut_m16 has the same across-flats (24 mm) as bolt_m16x50's head**, and **nut_m24 matches bolt_m24x70's head (36 mm)**. Seen from above, a bolt lying down or standing up can look like a nut of the same size. Use height or side views to tell them apart. A decoy left in a goal seat scores that repetition 0.

For a detector, render these OBJs in grey under varied lighting and rooms. Adding other materials or sizes from the full set won't help.

