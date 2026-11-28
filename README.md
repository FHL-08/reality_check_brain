# reality_check_brain — Team Astro Competition Policy & Sim Stack

100% offline **UR12e + Robotiq 2F-140 + Wrist Camera** manipulation policy for the **Reality Check** competition (`rc-policy-v13`, Schema v3), combining:

1. **Multi-View 3D CV + Offline `Depth-Anything-V2-Small` (`submission/policy/perception.py`)**
   - 2-stage full-resolution wrist-camera 3D fixture CAD silhouette IoU localization (`±0.20 m`, `±66°`, `1.0–2.8 mm`, `IoU 0.985–0.992`).
   - Calibrated `right` + `left` + `wrist` multi-view goal-seat occupancy, blocker detection, seated-source detection (`from_seat_id`), extrinsic-jitter-invariant low-angle `left`-camera physical height estimation (`est_height_m`, separating 4 mm flat washers from 24 mm nuts and standing bolts), and 6-fold Fourier hex-flat orientation alignment.
2. **Offline Local VLM Scene Reasoner (`submission/policy/local_vlm.py`)**
   - `Qwen/Qwen3-VL-4B-Instruct` (BF16, PyTorch SDPA, strictly `HF_HUB_OFFLINE=1` from `/weights/qwen3_vl/`) outputting semantic step plans (`kind`, `target_type`, `size`, `part_mark`, `goal_pose`, ordering) with spatial referents (`nearest:tray|robot`), reverse-order clauses (`before/after/but first`), and negation/decoy exclusion, cross-validated against 3D multi-view CV seat occupancy.
   - Toggleable via `RC_DISABLE_VLM=1` for fast local A/B testing.
3. **Real Co-Invented SymSkill Library & A\* TAMP Planner (`submission/policy/symskill_runtime.py`, arXiv:2510.01661)**
   - Trained directly on official MuJoCo 4.0.1 `rc_engine` demonstrations (`scripts/train_symskill_rc.py`): **16 CLARABEL Lyapunov-certified SE(3) LPV-DS + Quaternion-DS motion skills** ($\lambda_{\max} \in [-2.548, -0.400] < 0$, stored in `symskill_rc_lpvds.safetensors`) paired with **21 typed STRIPS/NSRT operators** (`symskill_rc_operators.json`) and an A\* symbolic TAMP planner with online closed-loop wrist belief updates, automatic multi-step regrasping (e.g., 4-op 180° standing-bolt-to-bore regrasp, 8-op on-edge-nut + leaning-bolt replans), and Gaussian attractor resampling.
   - Pure NumPy + `safetensors` at inference (zero `cvxpy`/`sklearn`/`pickle`). Also preserves `submission/policy/skills.py` as `submit-vlm` (`RC_USE_SYMSKILL=0`).
4. **Full VPP-VC Whole-Body Viability Safety Filter (`submission/policy/kinematics_safety.py`, arXiv:2510.03367)**
   - **$V_{\text{jnt}}$:** Exact UR12e joint bounds (`J1 ∈ [-255°, -81°]`, `J3 ∈ [-157°, -33°]`, `|Δq| ≤ 0.044 rad`).
   - **$V_{\text{box}}$ & Flange Speed Guard:** Exact `0.0000 mm` link-chain FK enforcing all 5 real-arm `SafetyBox` planes on all 7 UR joint origins plus a `0.29 m/s` flange (`tool0`) cap well inside the `0.60 m/s` protective stop.
   - **$V_{\text{sca}}$ (Eq. 6):** 4-layer Transformer (`ur12e_sca_viability.safetensors`, `strict=True`) with PyTorch autograd half-space projection.
   - **$V_{\text{eca}}$ (Eqs. 8–11):** Whole-body per-link trivariate Bernstein-polynomial SDF (`ur12e_link_sdfs.safetensors`, 8 links, `0.88–2.74 mm` RMSE) evaluated along braking trajectories against the live perceived 3D fixture OBB, `wrist_mount_plate` camera bracket, and tabletop plane `z=0`, projected via pure-NumPy Dykstra QP (`<0.5 ms`/step, zero `osqp`/`pybullet` dependency).

---

## Teammate Quickstart (Recreate on Any Session in 3 Commands)

### 1. Clone & set up `.venv` + pinned Hugging Face weights
```bash
git clone git@github.com:FHL-08/reality_check_brain.git
cd reality_check_brain

# Pass --pack-zip pointing to the latest reality-check-contestant-pack.zip from EngineExchange:
./scripts/setup_teammate.sh --pack-zip /path/to/reality-check-contestant-pack.zip

# (Optional: on CPU-only laptops, pass --no-vlm to skip downloading the 8.3 GB Qwen3-VL folder)
```

This automatically:
- Creates `.venv` (Python 3.12) and installs `.[policy,dev]` (`torch`, `torchvision`, `transformers`, `accelerate`, `safetensors`, `huggingface_hub`, `mujoco`, `pytest`, etc.).
- Downloads the exact pinned public weights snapshot (`azarath-faisal/reality-check-brain-weights` @ `8241484dc63134940610f8f1aa59c95c864ca595`, including `symskill_rc_lpvds.safetensors` & `symskill_rc_operators.json`) into `out/submission_weights/`.
- Extracts the contestant pack to `out/contestant_pack_latest/reality-check-practice`.
- Verifies `pytest tests/test_isaac_adapter.py` and `rc_checks` (`check_repo` + `check_snapshot`).

### 2. Run local `rc_engine` & unseen compositional stress benchmarks
```bash
# 6-task genuinely unseen compositional stress test (u1-u6, SymSkill A* + LPV-DS):
RC_USE_SYMSKILL=1 RC_DISABLE_VLM=1 RC_WEIGHTS_DIR=$PWD/out/submission_weights MUJOCO_GL=egl \
  .venv/bin/python scripts/eval_unseen_stress.py --seeds 0,1

# Fast 12-seed public check without Qwen3-VL (~35 s):
.venv/bin/python scripts/eval_rc_engine.py --mode no-vlm --seeds 0,1,2,3,4,5 --check

# Re-train SymSkill 16 Lyapunov SE(3) LPV-DS skills + 21 STRIPS operators from scratch (~9 s):
MUJOCO_GL=egl .venv/bin/python scripts/train_symskill_rc.py
```
*(Note: On 8 GB local GPUs, `local_vlm.py` automatically caps GPU memory so `Qwen3-VL-4B` offloads cleanly without OOM; on the judged 96 GB RTX PRO 6000 it stays 100% on GPU and loads in ~0.9s.)*

### 3. Publish updates to all submit branches & submit on EngineExchange
```bash
# After committing edits under submission/ on main (updates submit, submit-symskill, submit-vlm, submit-novlm):
./scripts/publish_submit.sh
```

**Verified Submission Branches (all share the same HF repo & revision):**
- **GitHub Repository:** `https://github.com/FHL-08/reality_check_brain`
- **Hugging Face Model:** `https://huggingface.co/azarath-faisal/reality-check-brain-weights`
- **Pinned HF Revision:** `8241484dc63134940610f8f1aa59c95c864ca595`

| Branch | What Runs | 8-Task Public+Hidden (`seeds 0–1`, live VLM) | Unseen 6-Task Stress (`u1–u6`) |
|---|---|---|---|
| **`submit-symskill`** *(also `submit`)* | **Recommended:** Live `Qwen3-VL-4B` + `DepthAnythingV2` + 3D CV + **Real SymSkill (16 Lyapunov SE(3) LPV-DS + 21 STRIPS ops + A\* TAMP)** + VPP-VC (`V_jnt+V_box+V_sca+V_eca`) | **16/16 (100.0%)** · Weighted **`85.38`** · `0` stops · `0` violations | **7/12 (58.3%)** · mean **`53.11`** · `0` violations |
| **`submit-vlm`** | Live `Qwen3-VL-4B` + `DepthAnythingV2` + 3D CV + `skills.py` + VPP-VC | **15/16 (93.8%)** · Weighted `79.81` · `0` stops · `0` violations | 3/10 (30.0%) · mean `28.49` · 1 violation |
| **`submit-novlm`** | Fast No-VLM 3D CV + `DepthAnythingV2` + `skills.py` + VPP-VC | 27/32 (84.4%, `seeds 0–3` no-VLM) · `0` stops | — |

---

## Verified Local `rc_engine` Generalization A/B Results (`SafetyBox` Always-On)

### 8-Task Public + Hidden Generalization Suite (Live `Qwen3-VL-4B`, `seeds 0–1`)

| Task | Visibility | `submit-symskill` (LPV-DS + A\*) | `submit-vlm` (`skills.py`) | Protective Stops / Violations |
|---|---|---:|---:|:---:|
| `bolt_to_tray` | Public | **2/2 (100%)** · `94.33` | **2/2 (100%)** · `97.32` | `0` / `0` |
| `bolt_and_nut_to_fixture` | Public | **2/2 (100%)** · `76.46` | **2/2 (100%)** · `78.19` | `0` / `0` |
| `h1_standing_bolt_in_tray` | Hidden | **2/2 (100%)** · **`93.48`** (`Q=1.0`) | 1/2 (50%) · `49.02` | `0` / `0` |
| `h2_washer_then_bolt_in_bore` | Hidden | **2/2 (100%)** · **`84.36`** | **2/2 (100%)** · `74.44` | `0` / `0` |
| `h3_washer_on_standing_bolt` | Hidden | **2/2 (100%)** · `94.39` | **2/2 (100%)** · **`100.11`** | `0` / `0` |
| `h4_two_nuts_hex_sort` | Hidden | **2/2 (100%)** · `79.31` | **2/2 (100%)** · `82.82` | `0` / `0` |
| `h5_m24_bolt_and_m36_nut` | Hidden | **2/2 (100%)** · `77.98` | **2/2 (100%)** · `78.97` | `0` / `0` |
| `h6_ordered_two_bolts` | Hidden | **2/2 (100%)** · **`82.74`** | **2/2 (100%)** · `77.59` | `0` / `0` |
| **Weighted Contest Score (25% pub / 75% hid)** | **All 8** | **16/16 (100.0%) · `85.38`** | 15/16 (93.8%) · `79.81` | **`0` / `0`** |

### 6-Task Unseen Compositional Stress Suite (`scripts/eval_unseen_stress.py`, `seeds 0–1`, `RC_DISABLE_VLM=1`)

| Unseen Task | Primitive Tested | `SymSkill` (LPV-DS + A\*) | `skills.py` |
|---|---|---:|---:|
| `u1_standing_bolt_to_bore` | 4-op 180° standing-bolt-to-bore regrasp | **1/2 (50%)** · `41.61` (`79.61` on s0) | 0/2 |
| `u2_washer_only_over_bore` | Washer-only centering over bore (`≤5 mm`) | 0/2 (`doneness 0.915` on s0) | 0/2 |
| `u3_reverse_order_two_bolts` | Reverse-order English (`after` / `before`) | **1/2 (50%)** · `38.22` (`76.44` on s1) | 0/2 (1 violation) |
| `u4_negation_decoy_bolt` | Negation & decoy exclusion (`only` / `leave out`) | **2/2 (100%)** · **`96.48`** | 2/2 (100%) |
| `u5_two_parts_tray_packing` | Multi-part slot-allocated tray packing | **2/2 (100%)** · **`90.58`** | 1/2 (50%) |
| `u6_nearest_tray_referent` | `nearest:<part>:tray` spatial disambiguation | **1/2 (50%)** · `49.81` (`95.93` on s0) | — |
| **Overall** | **6 unseen compositions** | **7/12 (58.3%) · `53.11` · `0` violations** | 3/10 (30.0%) · `28.49` · 1 violation |

---

## Isaac Sim / Modal Digital Twin (`sim/`)

- **[sim/config.py](sim/config.py)** — Metric table, green mat, robot pedestal, camera, and PhysX configuration.
- **[sim/assets/fasteners.py](sim/assets/fasteners.py)** & **[sim/assets/poker_props.py](sim/assets/poker_props.py)** — ISO metric fasteners, fixture plate, and clutter asset generators.
- **[sim/assets/robot_assembler.py](sim/assets/robot_assembler.py)** — UR12e + Robotiq 2F-140 + Wrist Camera URDF/USD assembler.
- **[sim/env/tabletop_env.py](sim/env/tabletop_env.py)** & **[sim/modal_app.py](sim/modal_app.py)** — Core Isaac Sim environment and Modal GPU runner (`uv run --with modal modal run sim/modal_app.py::smoke`).
