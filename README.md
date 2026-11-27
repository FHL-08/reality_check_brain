# reality_check_brain

Photorealistic, interactive **NVIDIA Isaac Sim** tabletop simulation environment for a **UR12e** arm with a **Robotiq Wrist Camera** and **Robotiq 2F-140** gripper, set on a cluttered Texas Hold'em workbench with interactive playing cards, deck, poker chips, scattered metric fasteners (M6/M8/M10 hex bolts, hex nuts, flat washers), and a machined fixture plate.

## Architecture

- **[sim/config.py](sim/config.py)** — Metric table, green mat, robot pedestal, camera, and high-iteration PhysX (`solver_position_iterations=64`) configuration.
- **[sim/assets/fasteners.py](sim/assets/fasteners.py)** — Watertight ISO metric hex bolts, hex nuts, flat washers, and aluminum fixture plate mesh generator.
- **[sim/assets/poker_props.py](sim/assets/poker_props.py)** — Interactive playing cards, card deck, poker chips, plus 2048×1280 green felt mat & plywood PBR albedo/normal maps.
- **[sim/assets/robot_assembler.py](sim/assets/robot_assembler.py)** — Fetches official `ur12e` (`Universal_Robots_ROS2_Description`) + `robotiq_2f_140` (`ros2_robotiq_gripper`), attaches the Robotiq Wrist Camera spacer & optical frame, and compiles a unified URDF/USD.
- **[sim/visuals/lighting.py](sim/visuals/lighting.py)** & **[sim/visuals/materials.py](sim/visuals/materials.py)** — Makerspace dome + fluorescent `RectLight` rig, linear tonemapping, DLAA/DLSS, and PBR materials.
- **[sim/sensors/isp.py](sim/sensors/isp.py)** — Physical camera ISP post-processing (vignetting, tone curve, sharpening, sensor noise).
- **[sim/env/tabletop_env.py](sim/env/tabletop_env.py)** — Core Isaac Sim environment (`reset`, `step`, `render_cameras`, `set_targets`, `get_telemetry`).
- **[sim/dashboard/server.py](sim/dashboard/server.py)** & **[sim/dashboard/index.html](sim/dashboard/index.html)** — Multi-camera live MJPEG browser dashboard with UR12e joint sliders, 2F-140 gripper control, pose presets, and scene re-scattering.
- **[sim/modal_app.py](sim/modal_app.py)** — Modal GPU runner (`L40S` default; `RCB_GPU=RTX-PRO-6000` override) with persistent Kit shader cache volumes.

## Quickstart

### 1. Local asset generation & URDF assembly
```bash
uv run python -m sim.assets.fasteners
uv run python -m sim.assets.poker_props
uv run python -m sim.assets.robot_assembler
```

### 2. Authenticate Modal & run on GPU (`L40S`)
```bash
uv run --with modal modal token new

# Headless smoke test (saves hero.png, overhead.png, wrist.png, telemetry.json -> out/smoke/)
uv run --with modal modal run sim/modal_app.py::smoke

# Live interactive multi-camera web dashboard
uv run --with modal modal serve sim/modal_app.py
```
