# reality_check_brain — Team Astro Competition Policy & Sim Stack

100% offline **UR12e + Robotiq 2F-140 + Wrist Camera** manipulation policy for the **Reality Check** competition (`rc-policy-v13`, Schema v3), combining:

1. **Multi-View 3D CV + Offline `Depth-Anything-V2-Small` (`submission/policy/perception.py`)**
   - 2-stage full-resolution wrist-camera 3D fixture CAD silhouette IoU localization (`1.0–2.8 mm`, `IoU 0.985–0.992`).
   - Calibrated `right` + `left` + `wrist` multi-view goal-seat occupancy, blocker detection, seated-source detection (`from_seat_id`), and 6-fold Fourier hex-flat orientation alignment.
2. **Offline Local VLM Scene Reasoner (`submission/policy/local_vlm.py`)**
   - `Qwen/Qwen3-VL-4B-Instruct` (BF16, PyTorch SDPA, strictly `HF_HUB_OFFLINE=1` from `/weights/qwen3_vl/`) outputting semantic step plans (`kind`, `target_type`, `size`, `part_mark`, ordering), grounded to exact physical 3D seat coordinates by multi-view CV.
   - Toggleable via `RC_DISABLE_VLM=1` for fast local A/B testing.
3. **Generalized Compositional SymSkill Executor (`submission/policy/skills.py`)**
   - Posture-aware 6-DoF skills (`LayFlatAndRegrasp` for leaning/standing bolts and on-edge nuts, hex-head vertical bore insertion with Archimedean chamfer spiral, C6-aligned hex pocket seating, fixture-wall-tangent grasps, unseating, and closed-loop retry).
4. **Full VPP-VC Whole-Body Viability Safety Filter (`submission/policy/kinematics_safety.py`, arXiv:2510.03367)**
   - **$V_{\text{jnt}}$:** Exact UR12e joint bounds (`J1 ∈ [-255°, -81°]`, `J3 ∈ [-157°, -33°]`, `|Δq| ≤ 0.048 rad`).
   - **$V_{\text{box}}$ & Flange Speed Guard:** Exact `0.0000 mm` link-chain FK enforcing all 5 real-arm `SafetyBox` planes on all 7 UR joint origins plus a `0.38 m/s` flange (`tool0`) cap well inside the `0.60 m/s` protective stop.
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
- Downloads the exact pinned public weights snapshot (`azarath-faisal/reality-check-brain-weights` @ `e24793ca654dcdf438e7cbb9663d5508fd64081e`) into `out/submission_weights/`.
- Extracts the contestant pack to `out/contestant_pack_latest/reality-check-practice`.
- Verifies `pytest tests/test_isaac_adapter.py` and `rc_checks` (`check_repo` + `check_snapshot`).

### 2. Run the local `rc_engine` benchmark (with updated `SafetyBox` protective stops)
```bash
# Fast 12-seed check without Qwen3-VL (~35 s):
.venv/bin/python scripts/eval_rc_engine.py --mode no-vlm --seeds 0,1,2,3,4,5 --check

# Full 24-seed public (0-5) + held-out unseen (6-11) check (~70 s):
.venv/bin/python scripts/eval_rc_engine.py --mode no-vlm --seeds 0,1,2,3,4,5,6,7,8,9,10,11

# Full A/B comparison (NO_VLM vs live Qwen3-VL-4B):
.venv/bin/python scripts/eval_rc_engine.py --mode ab --seeds 0,1,2,3,4,5
```
*(Note: On 8 GB local GPUs, `local_vlm.py` automatically caps GPU memory so `Qwen3-VL-4B` offloads cleanly without OOM; on the judged 96 GB RTX PRO 6000 it stays 100% on GPU and loads in ~0.93 s.)*

### 3. Publish updates to all submit branches & submit on EngineExchange
```bash
# After committing edits under submission/ on main (updates submit, submit-vlm, and submit-novlm):
./scripts/publish_submit.sh
```

**Verified Submission Branches (all share the same HF repo & revision):**
- **GitHub Repository:** `https://github.com/FHL-08/reality_check_brain`
- **Hugging Face Model:** `https://huggingface.co/azarath-faisal/reality-check-brain-weights`
- **Pinned HF Revision:** `e24793ca654dcdf438e7cbb9663d5508fd64081e`

| Branch | Pinned Commit SHA | What Runs | Local Public `rc_engine` |
|---|---|---|---|
| **`submit-vlm`** *(also `submit`)* | `b059f5b8cd423f86a7db77c12150eb5681b23cd9` | **Full Stack:** Live `Qwen3-VL-4B` + `DepthAnythingV2` + 3D CV + SymSkills + VPP-VC (`V_jnt + V_box + V_sca + V_eca`) | **12/12 (100%)** · mean `91.74` · `0` stops |
| **`submit-novlm`** | `b6d4cf0e216f46db2b5bf2d9c29e23b6cfad73b6` | **Fast No-VLM:** 3D CV + `DepthAnythingV2` + SymSkills + VPP-VC (`V_jnt + V_box + V_sca + V_eca`; skips Qwen3-VL) | **12/12 (100%)** · mean `93.14` · `0` stops |

---

## Verified Local `rc_engine` A/B Results (Updated Pack w/ Always-On `SafetyBox`)

| Split / Task | Seeds | Without `Qwen3-VL-4B` | With Live `Qwen3-VL-4B` | Max TCP Force | Clamps / Protective Stops |
|---|---:|---|---|---:|:---:|
| **Public `bolt_to_tray`** | `0–5` | **6/6 (100%)** · mean **`103.39`** (`Q=1.00`) | **6/6 (100%)** · mean **`103.39`** (`Q=1.00`) | `110.7 N` | `0` / `0` |
| **Public `bolt_and_nut_to_fixture`** | `0–5` | **6/6 (100%)** · mean **`82.88`** | **6/6 (100%)** · mean **`80.09`** | `60.8 N` | `0` / `0` |
| **Public Combined** | `0–5` | **12/12 (100%)** · mean **`93.14`** | **12/12 (100%)** · mean **`91.74`** | **`110.7 N`** | **`0` / `0`** |
| **Held-Out `bolt_to_tray`** | `6–11` | **6/6 (100%)** · mean **`101.70`** (`Q=1.00`) | — | `45.9 N` | `0` / `0` |
| **Held-Out `bolt_and_nut_to_fixture`** | `6–11` | **4/6 (67%)** (`s=7,8,9,10` pass; `s=11` `done=0.95`) | — | `62.7 N` | `0` / `0` |

Full raw JSON saved in [docs/teammate_benchmark_results.json](docs/teammate_benchmark_results.json).

---

## Isaac Sim / Modal Digital Twin (`sim/`)

- **[sim/config.py](sim/config.py)** — Metric table, green mat, robot pedestal, camera, and PhysX configuration.
- **[sim/assets/fasteners.py](sim/assets/fasteners.py)** & **[sim/assets/poker_props.py](sim/assets/poker_props.py)** — ISO metric fasteners, fixture plate, and clutter asset generators.
- **[sim/assets/robot_assembler.py](sim/assets/robot_assembler.py)** — UR12e + Robotiq 2F-140 + Wrist Camera URDF/USD assembler.
- **[sim/env/tabletop_env.py](sim/env/tabletop_env.py)** & **[sim/modal_app.py](sim/modal_app.py)** — Core Isaac Sim environment and Modal GPU runner (`uv run --with modal modal run sim/modal_app.py::smoke`).
