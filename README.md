# Fuse Robotics Hackathon — Calibrated Real-to-Sim YAM Stack (3rd Place)

Calibrated real-to-sim digital twin, visual-verification runner, and live YAM manipulation stack built for the [Fuse Robotics Hackathon](https://hackathon.f.energy/#assembly), where our team placed **3rd**.

We calibrated the physical Fuse tabletop station (AprilTag rig extrinsics, overhead + wrist camera intrinsics, table plane, and 3D-printed fixture poses) directly into MuJoCo, developed and validated deterministic contact-rich subtasks in the calibrated twin (brass electrode stacking, rack screw pickups, guarded tie-rod insertion), and deployed the verified waypoints and visual checks onto the real i2rt YAM arm.

## Real-to-Sim Calibration (Live Fuse Station)

| Real Overhead Camera | Landmark & Pose Fit Overlay | Calibrated MuJoCo Twin |
| :---: | :---: | :---: |
| ![Real overhead camera view](docs/media/real-overhead.jpg) | ![3D landmark and brass-rim calibration overlay](docs/media/real-landmark-overlay.jpg) | ![Calibrated MuJoCo overhead render](docs/media/sim-overhead.jpg) |

![Calibrated MuJoCo brass electrode stacking](docs/media/sim-brass-stack.jpg)

## What's in this repo

- **`event-assets/`** — Real-to-sim station calibrations captured on hardware (`real-initial-scene/`, `real-current-scene/`, `fuse-station/`: measured `cameras.json`, `table.json`, `loaded-fixtures.json`), 3D-printed fixture STLs (`brass_holder.stl`, `screw_stand.stl`, `stand2.stl`), recorded waypoints (`waypoints/`: `brass_insert.json`, `plate.json`, `screws.json`), and saved recovery skills.
- **`tools/`** — Full real-to-sim and hardware pipeline:
  - Camera & table calibration: `solve_apriltag_rig.py`, `calibrate_official_rig.py`, `calibrate_official_rgb.py`, `measure_official_table.py`, `check_calibration_overlays.py`
  - Calibrated sim & subtask execution: `run_calibrated_official_sim.py`, `arrange_loaded_fixtures.py`, `run_brass_stack.py`, `run_electrode_placement.py`, `run_rack_screw_pickups.py`, `sim_subtasks.py`
  - Real YAM deployment & hand-teaching: `real_brass_lift.py`, `teach_grip_point.py`, `teach_replay.py`
- **`yam_starter/`** — Core Code-as-Policy runner, two-view RGB verification, contact-rich tie-rod insertion (`contact_trial.py`, `contact_search.py`), precision recipe qualification (`qualify.py`), bounded VLM jam recovery (`recovery_agent.py`), and live subtask dashboard (`console.py`, `dashboard/`).
- **`docs/`** — [Event quickstart](docs/event-quickstart.md) and [peg-insertion adaptation guide](docs/adapt-peg-insertion.md).
- **`PANDA_PRACTICE.md`** — Pre-event two-Panda MuJoCo practice environment ([19-step assembly replay](fuse_male_female_trajectory.mp4)).

## Quickstart

### 1. Live dashboard (Sim or Real station)

```sh
uv sync --locked --group sim
uv run --locked --group sim python -m yam_starter.console
```

Open `http://127.0.0.1:8765` to view both RGB feeds, select subtasks, inspect the active policy graph, and run/pause/stop trials. Connect external station adapters with:

```sh
uv run --locked --group sim python -m yam_starter.console --sim event_setup:mujo --real event_setup:real
```

Real-station tabs default to observe-only; pass `--allow-hardware-motion` plus measured jaw travel (`--gripper-open-mm`, `--gripper-closed-mm`) to enable hardware execution.

### 2. Calibrated real-to-sim station & hardware lift

```sh
# Launch the calibrated MuJoCo twin loaded with measured camera/fixture poses
uv run --locked --group sim python tools/run_calibrated_official_sim.py

# Stepwise real brass electrode pickup (or --dry-run --yes on sim backend)
uv run --locked --group sim python tools/real_brass_lift.py --dry-run --yes
```

### 3. 19-step Fuse workcell rehearsal & contact-rich tie-rod insertion

Uses the [MuJoCo Menagerie i2rt YAM](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/i2rt_yam) model with full-pose IK, swept collision checks, and two-view RGB advancement gating under nominal and shifted (`+13 mm, -11 mm, 4.5°`) fixture profiles:

```sh
# Kinematic 19-step rehearsal under shifted fixture pose
uv run --locked --group sim python -m yam_starter --backend fuse --profile shifted --sensor rgb --output outputs/fuse-shifted-rgb.json

# All 8 tie rods in live MuJoCo contact physics
uv run --locked --group sim python -m yam_starter --backend fuse-contact --contact-rod all --profile shifted --sensor rgb --output outputs/eight-rods-shifted-rgb.json

# Screen direct insertion, hex probe grid, and force-guided spiral recipes
uv run --locked --group sim python -m yam_starter.qualify --output outputs/precision-qualification.json
```

### 4. Bounded vision-guided recovery & deterministic replay

When the same step fails repeatedly, an optional `--recovery-model <model-id>` selects from (or composes over) guarded recovery primitives (`withdraw_axially`, `verify_held_rod_rgb`, `verify_open_bore_rgb`, `return_to_approach`, `rescan`, `stop`). Fresh post-release RGB still gates advancement, and verified recovery skills replay deterministically with zero model calls:

```sh
uv run --locked --group sim python -m yam_starter --backend fuse-contact \
  --contact-grip recovery --contact-jams 2 --recovery-skill event-assets/recovery-skill.json
```

## Hardware / Sim Adapter Interface

Any MuJoCo or physical station plugs into the runner via world-frame TCP poses (`metres`, quaternion `wxyz`):

| Operation | Role |
|---|---|
| `read_pose()` / `move_pose(pose)` | Measured TCP pose and collision-checked motion |
| `set_gripper(opened)` / `jaw_width_m()` | Gripper actuation and optional jaw-gap feedback for empty-grasp retry |
| `capture("top" \| "wrist")` | Fresh RGB `Frame` with pinhole intrinsics and camera-to-world transform (`RgbStation`, OpenCV/ZED, or `mujoco_frame`) |
| `contact_step(pose)` / `withdraw_pose(pose)` | Optional guarded contact push (`reached`, `contact`, `stalled`) and safe axial withdrawal |
| `stop()` | Cancel arm motion while holding gripper state |

Vendored single-arm manipulation primitives from [RoboSkillHub](https://github.com/runtime-si/RoboSkillHub/tree/fdf7309506b65d28041ecb99018c244ec920d0ef) (`approaching-above-a-target`, `recovering-from-empty-grasp-by-gripper-load`, `inserting-a-peg-with-pose-refinement`) are adapted in `yam_starter/_hub/`.

## Tests

```sh
uv run --locked --group sim pytest -q
```
