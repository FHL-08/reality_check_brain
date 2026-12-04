# Track C Failure Analysis (`65761e8` / `a945307`)

**Scope**: Facts, exact code mechanisms (`file:line`), and frame-by-frame evidence from offline debug recordings in `/tmp/trackC_episodes` (recorded with zero runtime behaviour change at `65761e8` / `a945307` against the 15 failed episodes of `/tmp/full17_58a5f97`, plus `w_07` seed `1001`). **No runtime fixes are proposed or applied here.**

---

## 1. Root Mechanisms of the Four Measured Perception/Tracker Failures

Summary metrics computed directly from `frames.json` vs `truth.json` (`scripts/episode_health.py`):

| Episode | Outcome (`65761e8`) | Held Tracked (within 3 cm, `e >= 0.3`) | Ghost Frames (`e >= 0.3`, `>5 cm` from truth, at pick spot) | Airborne Duplicate Frames (`e >= 0.3`, `z > 4 cm`, `>5 cm` from truth) | Confidently Wrong Object-Frames (`e >= 0.7`, `err > max(15 mm, 3σ)`) | First Divergence |
|---|---|---:|---:|---:|---:|---|
| `hv_09_bolt_m30_stand_tray_seed1001` | FAIL (`pick failed`) | **0/5** | **4** | **5** | **10** | `t=8.35s` (`f=1`): `perceived_010` airborne duplicate (`e=0.907`, `err=515.8 mm`) |
| `w_07_n36_on_edge_pocket_seed1001` | PASS | **21/47** | **51** | **8** | **61** | `t=8.35s` (`f=1`): `perceived_011` airborne duplicate (`e=0.902`, `err=526.1 mm`) |
| `a4_bolt_standing_in_tray_seed1000` | FAIL (`pick after stage failed`) | **24/30** | **21** | **21** | **30** | `t=14.85s` (`f=14`): `bolt` held part untracked (`err=39.5 mm`) |
| `a4_bolt_standing_in_tray_seed1001` | FAIL (`no reachable chance-feasible tray release pose`) | **20/42** | **22** | **5** | **51** | `t=8.35s` (`f=1`): `perceived_010` airborne duplicate (`e=0.874`, `err=520.7 mm`) |

### Direct Answers to the Three Tracker Questions

1. **Does the tracker have any motion model that carries a part with the gripper (FK) once grasped?**
   - **No.** `ObservationSceneProvider` (`brain/symskill/observed_scene.py:166-360`) has **no kinematic motion model** and no state prediction step carrying a grasped track forward with gripper FK (`H_ref @ inv(H_prev)`).
   - `JointMultiCamFusion.raw_scene` (`brain/perception/joint_multicam_fusion.py:312-320`) uses encoder FK only *within a single multi-camera bundle* (`D = Href @ inv(H_v)`) to align asynchronous camera exposures into one snapshot, and `HybridExecutor.grasp_tracking` in `brain/symskill/hybrid.py` maintains a separate local relative transform only inside an active primitive — never feeding back into `ObservationSceneProvider._instance_tracks`.
   - Between observation ticks, `_track_instances` (`brain/symskill/observed_scene.py:187-205`) compares the new candidate's world pose directly against the track's **static previous `track["pose"]`** with zero FK propagation.

2. **Why does a new instance get spawned instead of associating?**
   - **Mechanism (`observed_scene.py:129, 184-231`)**: Two mechanisms combine:
     1. While the lifted part stays within horizontal distance `xy <= 0.08 m` of the frozen table ghost at the pick spot, `_merge_support_duplicates` (`brain/symskill/observed_scene.py:121-130`) merges the `hand` candidate and the frozen `table` ghost into one candidate — and **forces its published pose to the `table` mode** (`observed_scene.py:137, 144, 159`).
     2. The instant the arm translates horizontally past `xy > 0.08 m` from the pick spot, `_merge_support_duplicates` (`observed_scene.py:129`) stops merging them, so `_track_instances` (`observed_scene.py:184-224`) receives **two separate candidates of the same class**: (A) the frozen `table` ghost sitting at `0.0 mm` from `track["pose"]` with the same `source_id`, and (B) the real `hand` candidate displaced by `>80 mm` horizontally and `~200 mm` vertically.
     3. In `linear_sum_assignment(cost)` (`observed_scene.py:202-219`):
        - Candidate A (frozen table ghost) has `distance = 0.0`, `overlap = 1.0`, matching `source_id` (`-0.01`) → `cost = -0.01`.
        - Candidate B (real held part) has `distance = xy + 0.1*|dz| >= 0.08 + 0.02 = 0.10`, minus `0.08 * hand_weight` → `cost >= +0.02 > -0.01`.
        - Therefore **the frozen table ghost wins the existing track ID**, and the real lifted part in the gripper has no remaining track to match and calls `self._new_instance_id()` (`observed_scene.py:229-231`), spawning a brand-new ID (`perceived_012` in `w_07 s1001`, `perceived_006` in `a4 s1000`, `perceived_010` and `perceived_015` in `a4 s1001`).

3. **Why doesn't existence decay for the ghost when the cameras clearly see the empty spot? (And what is the role of `p_vis_in_side = 1/16`?)**
   - **`p_vis_in_side = 1/16` is NOT the cause of the persistent table ghost.** That constant lives exclusively inside `HybridExecutor.seat_nut_pocket` (`brain/symskill/hybrid.py:3590-3639`) for post-release nut-in-pocket Bayesian scoring (`p_seat`), not in the object tracker or detector.
   - **Actual mechanism (`joint_multicam_fusion.py:276-302` + `observed_scene.py:254-266`)**:
     - Whenever `grasp_context` (`self.held_class_prior is not None`) AND `wrist_closed` (`float(wrist_frame.opening) <= 0.8`) are both true, `JointMultiCamFusion.raw_scene` (`brain/perception/joint_multicam_fusion.py:293-301`) **skips `self.objects.estimate(...)` completely and replays `objects = deepcopy(cached_table)`** — a frozen copy of the pre-pick table detections!
     - Because `cached_table` is replayed verbatim on every frame with `existence = 1.00`, `ObservationSceneProvider._track_instances` (`brain/symskill/observed_scene.py:260-266`) feeds `obs_existence = 1.00` into its log-odds filter (`0.65 * prev_logit + 0.35 * obs_logit`) on every single frame, resetting `missed = 0` (`observed_scene.py:273`) and locking the ghost's existence at **`1.00` indefinitely** with frozen `1σ = 0.8–3.1 mm`. The side and wrist cameras are never even queried for table-object absence while `opening <= 0.8` and `held_class_prior` is set!

---

### 1.1 Mechanism & Frame Confirmation: Airborne Duplicates

- **Exact code path**:
  1. `HybridExecutor.pick_flat_bolt_head` (`brain/symskill/hybrid.py:4724`), `pick_flat_nut` (`hybrid.py:2709`), and `grasp_reorient_edge_nut` (`hybrid.py:4314`) call `self._set_held_class_prior_for_part(part)` **at primitive entry**, while the gripper is still ~42 cm above the table approaching in free space.
  2. Before descending, the gripper pre-opens to a part-width-dependent aperture: `0.58` for `bolt_m30x100`, `0.65` for `nut_m36`, `0.52` for `bolt_m24x70` — all **`<= 0.8`**.
  3. `JointMultiCamFusion.network_held_candidate` (`brain/perception/joint_multicam_fusion.py:189-235`) gates execution ONLY on `self.held_class_prior is not None` (`line 192`) and `float(frame.opening) <= 0.8` (`line 205`). It runs `HeldPosePrior` on the **empty wrist image**, performs **no object-presence check**, and hardcodes existence/confidence to `np.clip(max(state["direction_prob"], state["flip_prob"]), 0.55, 0.98)` (`line 227`).
  4. `JointMultiCamFusion.publish` (`brain/perception/joint_multicam_fusion.py:436-441`) looks up `static.get(h["assignment"].get("wrist"))`, which is `static.get(-1) -> None` (`line 233` hardcodes `"assignment": {"wrist": -1}`), so it creates a brand-new high-existence airborne object floating between the empty gripper fingers.

- **Frame-by-frame confirmation**:
  - `hv_09_bolt_m30_stand_tray_seed1001`, **`f=1` (`t=8.35s`)**: `stage=pick_flat_bolt_head(perceived_001)`, `gripper_meas=0.58`, `gripper_cmd=0.58`. Gripper is empty high above the table. Belief spawns **`perceived_010` (`bolt_m30x100`, `sup=hand`, `e=0.907`, `held_p=1.00`, `pos=[547.7, -143.3, 423.5] mm`, `err=515.8 mm`)**, persisting across `f=1..5` (`t=8.35–10.35s`) while the real bolt sits untouched on the table (`z=4.7 mm`).
  - `w_07_n36_on_edge_pocket_seed1001`, **`f=1` (`t=8.35s`)**: `stage=grasp_reorient_edge_nut(perceived_002)`, `gripper_meas=0.64`, `gripper_cmd=0.65`. Belief spawns **`perceived_011` (`nut_m36`, `sup=hand`, `e=0.902`, `held_p=1.00`, `pos=[541.4, -118.6, 424.4] mm`, `err=526.1 mm`)** in the empty jaws.
  - `a4_bolt_standing_in_tray_seed1001`, **`f=1` (`t=8.35s`)**: `stage=pick_flat_bolt_head(perceived_001)`, `gripper_meas=0.51`, `gripper_cmd=0.52`. Belief spawns **`perceived_010` (`bolt_m24x70`, `sup=hand`, `e=0.874`, `pos=[549.6, -134.8, 420.3] mm`, `err=520.7 mm`)** in the empty jaws.

![Airborne duplicate perceived_010 in empty jaws at hv_09 s1001 t=8.35s](screenshots/trackC/01_airborne_dup_hv09_s1001_t008.35s.png)

---

### 1.2 Mechanism & Frame Confirmation: Held Part Not Tracked & Confidently Wrong

- **Exact code path**:
  1. During the lift, `network_held_candidate` (`joint_multicam_fusion.py:189-235`) **actually tracks the lifted part accurately** in its `hand` pose mode (typically 2.5–4.0 mm error from truth!).
  2. However, because `cached_table` (`joint_multicam_fusion.py:293-301`) simultaneously emits the frozen pre-pick `table` mode (`e=1.00`, `1σ=0.8–3.1 mm`), two override rules hide the accurate `hand` mode:
     - `ObservationSceneProvider._convert` (`brain/symskill/observed_scene.py:319-324`): `if table_modes: mean_mode = max(table_modes, ...); T = mean_mode["pose"]` — unconditionally picks the table mode as the object's published pose `T`.
     - `ObservationSceneProvider._merge_support_duplicates` (`brain/symskill/observed_scene.py:129, 137, 144, 159-162`): while `xy <= 0.08 m`, it merges the `hand` candidate into the `table` candidate, initializes `out = dict(table)`, and updates `out["pose"]` from `modes[0]` **only if `not any(m.get("support") == "table" for m in modes)`** (`line 159`)! Because the frozen table mode is present, `out["pose"]` and `out["pose_covariance"]` remain pinned to the empty table spot while `out["existence"] = 1.00` and `out["held_probability"] >= 1.0`.
  3. This simultaneously causes:
     - **Held part not tracked**: no published belief pose is within 3 cm of the real lifted part until the arm moves horizontally `> 80 mm` from the pick spot.
     - **Confidently wrong**: the merged object publishes `existence = 1.00`, `1σ = 1.2–3.1 mm` at the empty table pose (`z = 2.7–28.7 mm`) while the real part is `40–240 mm` above it (`err >> max(15 mm, 3σ)`).

- **Frame-by-frame confirmation**:
  - **`hv_09_bolt_m30_stand_tray_seed1001` (`held=0/5`, `conf_wrong=10`)**:
    - `f=17` (`t=16.35s`, `op=0.40`): truth `bolt` at `z=78.1 mm`. `perceived_001` contains `hand` mode at `z=74.6 mm` (3.5 mm error!) AND frozen `table` mode at `z=4.7 mm`. Published pose is pinned to **`z=4.7 mm` (`e=1.00`, `1σ=1.2 mm`, `err=73.5 mm` — CONFIDENTLY WRONG)**.
    - `f=18` (`t=16.85s`): truth `z=115.1 mm`; `hand` mode `z=112.1 mm` (3.0 mm error); published pose **`z=4.7 mm` (`err=110.4 mm`)**.
    - `f=19` (`t=17.35s`): truth `z=152.1 mm`; `hand` mode `z=149.3 mm` (2.8 mm error); published pose **`z=4.7 mm` (`err=147.4 mm`)**.
    - `f=20` (`t=17.85s`): truth `z=172.2 mm`; `hand` mode `z=169.7 mm` (2.5 mm error); published pose **`z=4.7 mm` (`err=167.5 mm`)**.
    - Because the bolt slips out before horizontal transport crosses `80 mm`, `held_part_tracked` stays **`0/5`**.
  - **`w_07_n36_on_edge_pocket_seed1001` (`held=21/47`, `conf_wrong=61`)**:
    - `f=18..41` (`t=16.85–28.35s`): truth `nut_m36` rises from `z=54.1 mm` to `z=232.1 mm` while `xy <= 80 mm` of `(668, -420) mm`. `perceived_002` has accurate `hand` mode (`z=57.6 -> 236.0 mm`, ~3.7 mm error), yet publishes frozen `table` mode **`z=14.0 mm` (`e=1.00`, `1σ=3.1 mm`, `err=40.1 -> 218.2 mm`)** for all 24 frames!
  - **`a4_bolt_standing_in_tray_seed1000` (`held=24/30`, `conf_wrong=30`)**:
    - `f=14..19` (`t=14.85–17.35s`): truth `bolt_m24x70` rises `z=68.2 -> 228.8 mm`; `perceived_002` has `hand` mode `z=53.2 -> 214.6 mm`, yet publishes frozen `table` mode **`z=28.7 mm` (`e=1.00`, `err=39.5 -> 204.1 mm`)**.
  - **`a4_bolt_standing_in_tray_seed1001` (`held=20/42`, `conf_wrong=51`)**:
    - `f=17..22` (`t=16.35–18.85s`): truth rises `z=75.0 -> 214.6 mm`; `perceived_001` has `hand` mode `z=76.5 -> 218.3 mm` (1.5–3.7 mm error!), yet publishes frozen `table` mode **`z=2.7 mm` (`e=1.00`, `err=72.3 -> 227.9 mm`)**.

![Held part untracked and confidently wrong table-locked pose at hv_09 s1001 t=16.35s](screenshots/trackC/02_held_untracked_ghost_hv09_s1001_t016.35s.png)

---

### 1.3 Mechanism & Frame Confirmation: Ghost Left Behind at Pick Spot & Duplicate ID Spawn

- **Exact code path**: `joint_multicam_fusion.py:293-301` (`deepcopy(cached_table)`) + `observed_scene.py:129` (`xy <= 0.08` merge cutoff) + `observed_scene.py:202-231` (Hungarian assignment gives original track ID to `0 mm`-drift table ghost and spawns a new ID for the moved hand candidate).

- **Frame-by-frame confirmation**:
  - **`w_07_n36_on_edge_pocket_seed1001` (`ghost=51`)**:
    - At **`f=42` (`t=28.85s`)**, the arm translates to `xy=(682, -333) mm` (`88 mm > 80 mm` from pick spot `(668, -420) mm`). `_merge_support_duplicates` splits them:
      - Ghost keeps **`perceived_002`** (`sup=table`, `e=1.00`, `z=14.0 mm`, `err=237.2 mm`).
      - Real lifted nut spawns brand-new **`perceived_012`** (`sup=hand`, `e=0.99`, `z=242.0 mm`, `err=8.1 mm`).
    - At **`f=55` (`t=35.35s`, seat release)**, `perceived_002` is STILL sitting on the empty table at `e=1.00`, `POS ERR=142.3 mm` (`PHANTOM`), visible in Left and Right Belief Reprojection while `perceived_012` (`e=0.99`) is held above the cyan pocket!
  - **`a4_bolt_standing_in_tray_seed1000` (`ghost=21`)**:
    - At **`f=20` (`t=17.85s`)**, `xy` moves `(539, -152) -> (487, -214) mm` (`81 mm > 80 mm`): ghost keeps **`perceived_002`** (`sup=table`, `e=1.00`, `z=28.7 mm`, `err=241.5 mm`), real lifted bolt spawns **`perceived_006`** (`sup=hand`, `e=1.00`, `z=243.2 mm`, `err=22.0 mm`).
  - **`a4_bolt_standing_in_tray_seed1001` (`ghost=22`)**:
    - Splits **twice** in one episode:
      1. First pick **`f=23` (`t=19.35s`)**: ghost keeps **`perceived_001`** (`z=2.7 mm`, `e=1.00`, `err=264.1 mm`), real bolt spawns **`perceived_010`** (`z=239.8 mm`, `e=0.85`, `err=11.0 mm`).
      2. Second pick after staging **`f=72` (`t=43.85s`)**: ghost keeps **`perceived_010`** (`z=-0.4 mm`, `e=1.00`, `err=261.8 mm`), real bolt spawns **`perceived_015`** (`z=217.3 mm`, `e=0.64`, `err=13.5 mm`).

![Ghost perceived_002 left on empty table while newly spawned perceived_012 is held over pocket at w_07 s1001 t=35.35s](screenshots/trackC/03_ghost_and_spawn_w07_s1001_t035.35s.png)

---

## 2. Failure Class A: Standing Bolts (`hv_09`, `jm_07`, `a4`)

### 2.1 Why the Wrist Camera Ended Up on the Table Side (`hv_09`, `jm_07`, `a4`)

- **Direct answer from `candidates.json` and `brain/symskill/hybrid.py:4869`**:
  - **No geometric check rejected the camera-up option.** In 6 of 8 standing-bolt episodes (`hv_09` 1000 & 1001, `jm_07` 1000 & 1001, `a4` 1000 & 1001), **both** the camera-down (`base_yaw + pi`, `cam_z - tcp_z = +15.5 mm`, `camera_table_side=True`) and camera-up (`base_yaw`, `cam_z - tcp_z = +125.5 mm`, `camera_table_side=False`) candidates at `pitch=30°` **passed every single check** (`chance_tool_clearance`, `swept_clearance`, `ik_limits`, `mujoco_penetration`, and `tray_ok=True`).
  - **The sign of `camera_down_penalty` at `brain/symskill/hybrid.py:4869` is inverted**:
    ```python
    for camera_down_penalty, cand0 in ((0, base_yaw + math.pi), (1, base_yaw)):
    ```
    In the tool frame, `base_yaw + math.pi` places the wrist camera **toward the table** (`cam_dz = +15.5 mm` at `30°`, `+3.6 mm` at `35°`) yet receives `camera_down_penalty = 0`, whereas `base_yaw` places the wrist camera **110 mm higher away from the table** (`cam_dz = +125.5 mm` at `30°`, `+129.8 mm` at `35°`) yet receives `camera_down_penalty = 1`!
  - Because `camera_down_penalty` is the 4th key in the lexicographic rank tuple `(not tray_ok, abs(pitch - 30), pitch, camera_down_penalty, cost, ...)` (`hybrid.py:4946`), whenever both orientations pass `tray_ok=True` at `pitch=30°`, the **camera-down pose ALWAYS beats the camera-up pose** — even when camera-up has **3.4× better clearance** (`jm_07 s1001`: `11.2 mm` vs `3.3 mm`) or **75× lower joint rotation cost** (`jm_07 s1000`: `0.021` vs `1.550 rad`)!
  - The only cases where camera-up was selected (`a4 s1000` batch 0, `hv_09 s1000` batch 0, `hv_09 s1002` batch 0, `jm_07 s1000` batch 0, `jm_07 s1002` batch 0, `a4 s1001` batch 3, `jm_07 s1001` batch 3) were when `chance_tool_clearance` or `swept_clearance` happened to reject the camera-down candidate outright.

| Episode & Selection Batch | Candidate (Yaw / Pitch) | `cam_z - tcp_z` | Camera Side | Check / Rejection | Margin | `tray_ok` | Rank Tuple `[!tray, \|p-30\|, p, cam_pen, cost, ...]` | Chosen? |
|---|---|---:|---|---|---:|---|---|---|
| `hv_09 s1001` batch 0 (`t=7.85s`) | `157.4° / 30°` | `+15.5 mm` | **TABLE SIDE** | feasible | `2.0 mm` | `True` | `[0, 0, 30, 0, 0.60, ...]` | **CHOSEN** |
| `hv_09 s1001` batch 0 (`t=7.85s`) | `-22.6° / 30°` | `+125.5 mm` | UP / CLEAR | feasible | `2.0 mm` | `True` | `[0, 0, 30, 1, 0.97, ...]` | no (lost on `cam_pen=1`) |
| `hv_09 s1000` batch 3 (`t=26.85s`) | `173.9° / 30°` | `+15.5 mm` | **TABLE SIDE** | feasible | `0.6 mm` | `True` | `[0, 0, 30, 0, 1.52, ...]` | **CHOSEN** |
| `hv_09 s1000` batch 3 (`t=26.85s`) | `-6.1° / 30°` | `+125.5 mm` | UP / CLEAR | feasible | `8.1 mm` | `True` | `[0, 0, 30, 1, 0.05, ...]` | no (lost on `cam_pen=1`) |
| `jm_07 s1001` batch 0 (`t=7.85s`) | `164.0° / 30°` | `+15.5 mm` | **TABLE SIDE** | feasible | `3.3 mm` | `True` | `[0, 0, 30, 0, 0.66, ...]` | **CHOSEN** |
| `jm_07 s1001` batch 0 (`t=7.85s`) | `-16.0° / 30°` | `+125.5 mm` | UP / CLEAR | feasible | `11.2 mm` | `True` | `[0, 0, 30, 1, 0.91, ...]` | no (lost on `cam_pen=1`) |
| `jm_07 s1000` batch 3 (`t=27.85s`) | `-177.6° / 30°` | `+15.5 mm` | **TABLE SIDE** | feasible | `1.5 mm` | `True` | `[0, 0, 30, 0, 1.55, ...]` | **CHOSEN** |
| `jm_07 s1000` batch 3 (`t=27.85s`) | `+2.4° / 30°` | `+125.5 mm` | UP / CLEAR | feasible | `1.5 mm` | `True` | `[0, 0, 30, 1, 0.02, ...]` | no (lost on `cam_pen=1`) |
| `a4 s1001` batch 0 (`t=7.85s`) | `157.6° / 30°` | `+15.5 mm` | **TABLE SIDE** | feasible | `2.1 mm` | `True` | `[0, 0, 30, 0, 0.60, ...]` | **CHOSEN** |
| `a4 s1001` batch 0 (`t=7.85s`) | `-22.4° / 30°` | `+125.5 mm` | UP / CLEAR | feasible | `2.1 mm` | `True` | `[0, 0, 30, 1, 0.97, ...]` | no (lost on `cam_pen=1`) |
| `a4 s1000` batch 3 (`t=26.35s`) | `-167.8° / 30°` | `+15.5 mm` | **TABLE SIDE** | feasible | `7.1 mm` | `True` | `[0, 0, 30, 0, 1.46, ...]` | **CHOSEN** |
| `a4 s1000` batch 3 (`t=26.35s`) | `+12.2° / 30°` | `+125.5 mm` | UP / CLEAR | feasible | `7.1 mm` | `True` | `[0, 0, 30, 1, 0.11, ...]` | no (lost on `cam_pen=1`) |

![hv_09 s1001 camera-down grasp selected over feasible camera-up option](screenshots/trackC/04_cam_down_hv09_s1001_grasp.png)

![jm_07 s1001 camera-down grasp selected despite 3.4x smaller clearance margin](screenshots/trackC/05_cam_down_jm07_s1001_grasp.png)

### 2.2 Per-Episode Standing-Bolt Failure Observations

- **`hv_09_bolt_m30_stand_tray` (`s1000`, `s1001`, `s1002`)**:
  - `s1001` (`fail=pick failed`, `23 frames`, `held=0/5`, `ghost=4`, `air_dup=5`, `cw=10`): Wrist camera faces the table (`157.4° / 30°`, `cam_dz=+15.5 mm`); during lift (`f=17..20`, `t=16.35–17.85s`) the bolt IS lifted to `z=172.2 mm` (`hand` mode `169.7 mm`), but belief stays table-locked at `z=4.7 mm` (`err=167.5 mm`) and the M30 bolt slips out of the jaws before post-lift verification (`f=22`, `t=18.85s`).
  - `s1000` (`fail=pick after stage failed`, `74 frames`, `held=15/31`, `ghost=20`, `air_dup=20`, `cw=28`): First pick succeeds with `pitch=20°` camera-up (because `chance_tool_clearance` rejected cam-down at `-39.6 mm`), stages the bolt, then on re-pick (`t=26.85s`, batch 3) picks camera-down (`173.9° / 30°`) over camera-up (`-6.1° / 30°`, `8.1 mm` margin) and fails the post-stage pick.
  - `s1002` (`fail=pick failed`, `23 frames`, `held=15/20`, `ghost=4`, `air_dup=6`, `cw=7`): `chance_tool_clearance` rejects cam-down (`-41.6 mm`); picks camera-up at `pitch=20°` (`margin=0.3 mm`), lifts partially, fails pick verification.
- **`a4_bolt_standing_in_tray` (`s1000`, `s1001`)**:
  - `s1000` (`fail=pick after stage failed`, `63 frames`, `held=24/30`, `ghost=21`, `air_dup=21`, `cw=30`): First pick (`pitch=0°`) stages the bolt, leaving `perceived_002` as a ghost (`f=20`, `t=17.85s`, `err=241.5 mm`) and spawning `perceived_006`; second pick (`t=26.35s`) selects camera-down (`-167.8° / 30°`) and fails.
  - `s1001` (`fail=no reachable chance-feasible tray release pose`, `86 frames`, `held=20/42`, `ghost=22`, `air_dup=5`, `cw=51`): Picks bolt (`f=17..22`), stages it, re-picks cleanly upright (`f=72..85`, visible upright between jaws in Wrist RGB at `t=50.35s`!), **but belief shows `perceived_010` stuck as a `e=1.00` ghost on the empty table (`POS ERR=275.7 mm`) while the true bolt is `MISSING`**, causing tray release planning to fail with `no reachable chance-feasible tray release pose`.
- **`jm_07_short_bolt_stand_tray` (`s1000`, `s1001`, `s1002`)**:
  - `s1000` (`fail=continuous upright observation failed`, `118 frames`, `held=26/32`, `ghost=22`, `air_dup=13`, `cw=34`): Picks, stages, re-picks (`t=27.85s` camera-down `-177.6° / 30°`), transports to tray, but the short M16×50 bolt tips onto its side on the tray (`f=117`, `t=66.35s`, `ORI ERR=26.6°`).
  - `s1001` (`fail=pick after stage failed`, `77 frames`, `held=21/27`, `ghost=25`, `air_dup=12`, `cw=51`): First pick (`t=7.85s`) picks camera-down (`164.0° / 30°`), stages bolt, fails post-stage pick at `t=45.85s`.
  - `s1002` (`fail=pick failed`, `18 frames`, `held=15/15`, `ghost=0`, `air_dup=18`, `cw=2`): `swept_clearance` failure at `t=14.95s`, followed by `pick failed` at `t=16.35s`; already had an airborne duplicate `perceived_003` at `f=0` (`t=7.85s`).

![a4 s1001 at failure t=50.35s: real bolt held upright in jaws while belief ghost perceived_010 sits 275.7 mm away on empty table](screenshots/trackC/06_standing_bolt_fail_a4_s1001_t050.35s.png)

---

## 3. Failure Class B: `w_07` False Accept (`b306ea6` vs `65761e8`)

Comparing `/tmp/full17_b306ea6/camera_perturbed/w_07_n36_on_edge_pocket_1001.json` (pre-freeze SE(3)/D6 fusion) against `65761e8` / `58a5f97` (`/tmp/trackC_episodes/w_07_n36_on_edge_pocket_seed1001` and `/tmp/full17_58a5f97/camera_perturbed/w_07_n36_on_edge_pocket_1001.json`):

| Metric | `b306ea6` (False Accept) | `65761e8` / `58a5f97` (Pass) |
|---|---|---|
| Physical / Symbolic Outcome | `phys=False`, `sym=True` (**FALSE ACCEPT**) | `phys=True`, `sym=True` (PASS) |
| `release_yaw` | `-2.6438 rad` (`-151.5°`) | `+3.0307 rad` (`+173.6°`, **24.9° apart mod 60°**) |
| `relative_covariance_diag[5]` (`var_yaw`) | `0.001674 rad²` (`1σ = 2.34°`) | `0.025252 rad²` (`1σ = 9.10°`, **15.1× larger**) |
| `observed_directly` (post-release) | **`False`** | **`False`** |
| `seat_probability` (`p_seat`) | **`0.8627`** (`post_release_in_seat=True`) | **`0.9579`** (`post_release_in_seat=True`) |

- **What happened**:
  1. At `b306ea6`, the SE(3)/D6 held-nut fusion collapsed `var_yaw` by **15.1×** (`1σ = 2.34°`) while shifting the estimated yaw by `~24.9° mod 60°` (`-2.644 rad` vs `+3.031 rad`). The hex nut was released rotated against the `hex_m36` pocket corners and caught on the rim (`phys=False`).
  2. After release and retreat, the detector **cannot see a metallic nut inside or on the rim of the cyan fixture** (`observed_directly = False` in *both* runs — see also `w_07 s1001` `f=55..69`, `t=35.35–42.35s`, where `perceived_002` stays frozen at the empty table pick spot while the pocket region has zero direct detection).
  3. Because `observed_directly = False`, `seat_nut_pocket` (`brain/symskill/hybrid.py:3590-3639`) falls back to the release-prior Bayes update (`p_rel * (1 - p_vis_in) / (p_rel * (1 - p_vis_in) + (1 - p_rel) * (1 - p_vis_out))`). Because `b306ea6`'s collapsed `1σ = 2.34°` made `p_rel` overly confident despite the 25° true yaw error, `p_seat = 0.8627` cleared the acceptance threshold (`(1 - p_seat) * 120 < 22` ↔ `p_seat > 0.8167`) and accepted a rim-hung nut!
  4. At `65761e8` (frozen with `58a5f97` fusion), `release_yaw = +3.031 rad` aligned cleanly with the hex flats and the nut physically dropped into the pocket (`phys=True, sym=True`), though `observed_directly` is still `False` and the recording reveals `held=21/47`, `ghost=51`, `air_dup=8`, `cw=61` underneath the passing score.

---

## 4. Failure Class C: `"same motion geometry already failed"` (`nc_a2`, `nc_f3`, `w_07 s1002`, `w_46 s1002`)

- **Loop-breaker location**: `brain/symskill/hybrid.py:7278` (`"same motion geometry already failed"`).
- **What the robot did, what the cameras saw, and where belief diverged from truth**:
  - **`w_07_n36_on_edge_pocket_seed1002`** (`190 frames`, `held=29/149`, `ghost=59`, `air_dup=8`, `cw=65`, first divergence `f=1`, `t=8.35s` airborne duplicate `perceived_008`):
    - The robot picks `nut_m36` (`perceived_002`) and releases it onto `hex_m36` (`t=39.85s`). Truth shows the nut caught **cocked on the rim of the `hex_m36` pocket** (`pos=[622.1, -68.9, 106.5] mm`, clearly visible in 3D and Left/Right cameras at `t=102.35s`).
    - Because the cyan fixture hides the rim-hung nut from the detector, `observed_directly = False` and `nut_m36` is `STATUS: MISSING` in belief. `p_seat = 0.8137` falls `0.003` below the `0.8167` accept cutoff → `"part unobserved after release"`.
    - Recovery then repeatedly targets **`perceived_001`** (`clutter0`, a **`washer_m16`** at `[698.6, -518.4, -15.7] mm`, `EXIST 1.00`, `POS ERR 0.6 mm`) and runs `pick_flat_nut(perceived_001)` **6 consecutive times** (`t=44..102.35s`) until the loop-breaker stops the episode.
  - **`nc_f3_two_nuts_on_edge_pockets_seed1002`** (`56 frames`, `held=0/8`, `ghost=23`, `air_dup=16`, `cw=40`, first divergence `f=1`, `t=8.35s` airborne duplicate `perceived_007`):
    - First pick/seat (`perceived_003`, `t=17.85–27.85s`) leaves `large_nut` (`nut_m36`) lying on the table right up against the cyan fixture wall (`[616.6, -160.9, 10.4] mm`).
    - Perception misclassifies `large_nut` (`nut_m36`) as **`nut_m30`** (`perceived_015`, `EXIST 0.28`, `POS ERR 6.8 mm`, `ORI ERR 27.0°`). Because the nut sits tight against the fixture wall, **every single edge-grasp candidate** fails `swept_clearance` / `mujoco_penetration` against the fixture (`t=31.85s`, `t=35.35s`, `"no clearance-feasible edge grasp"` × 2 → loop-breaker).
  - **`w_46_near_tray_nut_pocket_seed1002`** (`121 frames`, `held=6/30`, `ghost=27`, `air_dup=31`, `cw=57`, first divergence `f=2`, `t=8.85s` airborne duplicate `perceived_006`):
    - After `seat_nut_pocket(perceived_003, hex_m24)` returns `"part unobserved after release"` (`p_seat = 0.8137`, `observed_directly = False`), `small_nut` (`nut_m24`, `[485.5, -295.6, -6.3] mm`) is observed at `t=67.85s` as `perceived_013` (`EXIST 1.00`, `POS ERR 1.5 mm`, **`ORI ERR 86.7°`, `1Σ ORI 15.1°`, `ORI MISMATCH`**) next to the fixture. Every edge-grasp candidate is rejected by clearance/penetration → `"no clearance-feasible edge grasp"` × 2 → loop-breaker.
  - **`nc_a2_large_nut_then_small_nut`** (`s1000`: `271 frames`, `held=32/310`, `ghost=68`, `air_dup=51`, `cw=133`; `s1002`: `261 frames`, `held=28/187`, `ghost=63`, `air_dup=125`, `cw=150`):
    - In both seeds, `large_nut` (`nut_m36`) seats cleanly in `hex_m36` (`t=32.35s` in `s1000`, `t=68.85s` in `s1002`), then vanishes from belief (`MISSING` inside the cyan pocket).
    - For `small_nut` (`nut_m24`, on edge), `s1000` at `t=58.85s` (`f=102`) shows `perceived_008` with `EXIST 0.12`, **`ORI ERR 90.0°`, `1Σ ORI 97.0°`** (plus a `1525 mm` 1σ phantom `perceived_012`), and by `t=142.85s` (`f=270`) tracker IDs have churned to `perceived_039..058` while the planner keeps re-attempting `grasp_reorient_edge_nut(perceived_008)` until `"same motion geometry already failed"`.

![w_07 s1002 at failure t=102.35s: real nut_m36 caught on pocket rim (MISSING in belief) while robot loops pick_flat_nut on washer_m16 clutter](screenshots/trackC/07_same_geom_w07_s1002_t102.35s.png)

![nc_f3 s1002 at failure t=35.35s: nut_m36 against fixture wall misclassified as nut_m30 (e=0.28); all grasp candidates rejected by clearance/penetration](screenshots/trackC/08_same_geom_ncf3_s1002_t035.35s.png)

---

## 5. Failure Class D: Budget / Protective Stops (`nc_f3 s1000`, `w_50 s1000`)

- **`w_50_near_robot_nut_pocket_seed1000`** (`361 frames`, `t=187.85s`, `held=0/301`, `ghost=299`, `air_dup=22`, `cw=323`, first divergence `f=1`, `t=8.35s` airborne duplicate `perceived_007`):
  - After `grasp_reorient_edge_nut(perceived_003)` lifts `large_nut` (`nut_m36`) at `t=50.35s`, `seat_nut_pocket(perceived_003, hex_m36)` returns `"no chance-feasible seat release motion"`.
  - The arm remains hovering directly above the pick spot (`[456.1, -291.0, 269.3] mm`, `grip=0.46/0.46`, nut clearly held in Wrist RGB at `t=187.85s`).
  - Because `dxy = 2.4 mm <= 80 mm` from the pick spot, `_merge_support_duplicates` (`observed_scene.py:129, 137, 159`) pins `perceived_003` to the frozen `cached_table` ghost at **`[457.5, -289.0, 15.2] mm` (`e=1.00`, `POS ERR = 254.1 mm`, `1Σ POS = 3.3 mm`, `PHANTOM`)** while truth `large_nut` is `MISSING` — for **299 consecutive frames (`held=0/301`)** until the 180 s simulation budget expires!
- **`nc_f3_two_nuts_on_edge_pockets_seed1000`** (`361 frames`, `t=187.85s`, `held=306/333`, `ghost=331`, `air_dup=4`, `cw=337`, first divergence `f=1`, `t=8.35s` airborne duplicate `perceived_006`):
  - `grasp_reorient_edge_nut(perceived_002)` succeeds at `t=33.35s` and enters `seat_nut_pocket(perceived_002, hex_m36)`. Once translated over the fixture (`[598.1, -70.2, 118.3] mm`), the frozen ghost keeps **`perceived_002` (`sup=table`, `e=1.00`, `[636.3, -298.2, 15.8] mm`, `POS ERR = 138.3 mm`, `PHANTOM`)** for **331 consecutive frames**, while the real held nut spawns **`perceived_009` (`sup=hand`, `e=1.00`, `POS ERR = 11.0 mm`, `ORI ERR = 79.0°`, `1Σ ORI = 0.8°`, `ORI MISMATCH`)**.
  - The arm stalls holding the misaligned nut directly over the cyan fixture from `t=40.85s` to `t=187.85s` (147 s) until the 180 s budget expires.

![w_50 s1000 at budget stop t=187.85s: real nut_m36 held 269 mm above pick spot while perceived_003 stays locked to empty table 254.1 mm below for 299 frames](screenshots/trackC/09_budget_stop_w50_s1000_t187.85s.png)

![nc_f3 s1000 at budget stop t=187.85s: arm stalled over fixture with perceived_009 (79 deg ORI MISMATCH) while frozen ghost perceived_002 sits on empty table for 331 frames](screenshots/trackC/10_budget_stop_ncf3_s1000_t187.85s.png)

---

## 6. Complete Auto-Health Summary (All 16 Recorded Episodes in `/tmp/trackC_episodes`)

Generated automatically by `scripts/episode_health.py /tmp/trackC_episodes --keyframes` (also in `/tmp/trackC_episodes/summary.txt` and `/tmp/trackC_episodes/index.md`):

| Episode | Outcome | Held Tracked | Ghosts | Air Dups | Conf. Wrong | First Divergence | Failure |
|---|---|---:|---:|---:|---:|---|---|
| `a4_bolt_standing_in_tray_seed1000` | FAIL | 24/30 | 21 | 21 | 30 | `t=14.85s` `f=14` `held_part_untracked` (`bolt`) | `pick after stage failed` |
| `a4_bolt_standing_in_tray_seed1001` | FAIL | 20/42 | 22 | 5 | 51 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_010`) | `no reachable chance-feasible tray release pose` |
| `hv_09_bolt_m30_stand_tray_seed1000` | FAIL | 15/31 | 20 | 20 | 28 | `t=15.85s` `f=16` `held_part_untracked` (`bolt`) | `pick after stage failed` |
| `hv_09_bolt_m30_stand_tray_seed1001` | FAIL | 0/5 | 4 | 5 | 10 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_010`) | `pick failed` |
| `hv_09_bolt_m30_stand_tray_seed1002` | FAIL | 15/20 | 4 | 6 | 7 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_009`) | `pick failed` |
| `jm_07_short_bolt_stand_tray_seed1000` | FAIL | 26/32 | 22 | 13 | 34 | `t=15.35s` `f=15` `held_part_untracked` (`short_bolt`) | `continuous upright observation failed` |
| `jm_07_short_bolt_stand_tray_seed1001` | FAIL | 21/27 | 25 | 12 | 51 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_007`) | `pick after stage failed` |
| `jm_07_short_bolt_stand_tray_seed1002` | FAIL | 15/15 | 0 | 18 | 2 | `t=7.85s` `f=0` `airborne_duplicate` (`perceived_003`) | `pick failed` |
| `nc_a2_large_nut_then_small_nut_seed1000` | FAIL | 32/310 | 68 | 51 | 133 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_006`) | `same motion geometry already failed` |
| `nc_a2_large_nut_then_small_nut_seed1002` | FAIL | 28/187 | 63 | 125 | 150 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_009`) | `same motion geometry already failed` |
| `nc_f3_two_nuts_on_edge_pockets_seed1000` | FAIL | 306/333 | 331 | 4 | 337 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_006`) | `budget or protective stop` |
| `nc_f3_two_nuts_on_edge_pockets_seed1002` | FAIL | 0/8 | 23 | 16 | 40 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_007`) | `same motion geometry already failed` |
| `w_07_n36_on_edge_pocket_seed1001` | PASS | 21/47 | 51 | 8 | 61 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_011`) | `—` |
| `w_07_n36_on_edge_pocket_seed1002` | FAIL | 29/149 | 59 | 8 | 65 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_008`) | `same motion geometry already failed` |
| `w_46_near_tray_nut_pocket_seed1002` | FAIL | 6/30 | 27 | 31 | 57 | `t=8.85s` `f=2` `airborne_duplicate` (`perceived_006`) | `same motion geometry already failed` |
| `w_50_near_robot_nut_pocket_seed1000` | FAIL | 0/301 | 299 | 22 | 323 | `t=8.35s` `f=1` `airborne_duplicate` (`perceived_007`) | `budget or protective stop` |
