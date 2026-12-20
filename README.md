# Fuse Robotics Hackathon — YAM Assembly & Sim Stack (3rd Place)

Simulation digital twin, visual verification runner, and live station console built for the [Fuse Robotics Hackathon](https://hackathon.f.energy/#assembly), where our team placed **3rd**.

The stack runs a single-arm YAM manipulator (i2rt YAM + 4310 gripper) with an overhead camera and wrist camera. Rather than relying on open-loop trajectories or end-to-end policies alone, it pairs deterministic IK/contact primitives with strict two-view RGB verification at every step—refusing to advance unless fresh frames confirm part identity, lateral alignment, and seated height—plus bounded vision-guided recovery when insertions jam.

![Overview, left wrist, and right wrist RGB observations](fuse_scene_preview.png)
![Lower socket, upper lip, and seated assembly stack](fuse_male_female_alignment.png)

[Watch the 19-step assembly replay](fuse_male_female_trajectory.mp4)

## What's in this repo

- **`yam_starter/`** — Core Code-as-Policy runner, MuJoCo YAM workcell (`fuse_workcell.py`), contact-rich tie-rod insertion (`contact_trial.py`, `contact_search.py`), precision recipe screener (`qualify.py`), camera calibration (`sim_calibration.py`), bounded VLM recovery (`recovery_agent.py`), and browser console (`console.py`).
- **`tools/`** — Event station bring-up, AprilTag hand-eye / overhead calibration (`solve_apriltag_rig.py`, `calibrate_official_rig.py`), brass electrode stacking (`run_brass_stack.py`, `run_electrode_placement.py`), rack screw pickups (`run_rack_screw_pickups.py`, `screw_head_pose.py`), and MuJoCo overlay verification.
- **`event-assets/`** — Measured Fuse station camera/table calibrations, 3D-printed fixture STLs (`brass_holder.stl`, `screw_stand.stl`), and saved recovery skills.
- **`docs/`** — [Event quickstart](docs/event-quickstart.md) and [peg-insertion adaptation guide](docs/adapt-peg-insertion.md).
- **`PANDA_PRACTICE.md`** — Earlier two-Panda MuJoCo practice environment (`fuse_scene.py`, `tie_rod_trial.py`, `wrist_bore.py`, `insertion_skills.py`).

## Quickstart

### 1. Live dashboard (Sim or Real station)

```sh
uv sync --locked --group sim
uv run --locked --group sim python -m yam_starter.console
```

Open `http://127.0.0.1:8765` to view both RGB feeds, the active policy graph, and run/pause/stop controls. Connect external station adapters with:

```sh
uv run --locked --group sim python -m yam_starter.console --sim event_setup:mujo --real event_setup:real
```

Real-station tabs default to observe-only; pass `--allow-hardware-motion` plus measured jaw travel (`--gripper-open-mm`, `--gripper-closed-mm`) to enable motion.

### 2. Full 19-step Fuse workcell rehearsal (nominal & shifted)

Uses the [MuJoCo Menagerie i2rt YAM](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/i2rt_yam) model with full-pose IK, swept clearance checks (arm, wrist camera hull, gripper, held part), and fiducial fixture fitting under shifted poses (`+13 mm, -11 mm, 4.5°`):

```sh
uv run --locked --group sim python -m yam_starter --backend fuse --profile nominal --sensor rgb --output outputs/fuse-nominal-rgb.json
uv run --locked --group sim python -m yam_starter --backend fuse --profile shifted --sensor rgb --output outputs/fuse-shifted-rgb.json
uv run --locked --group sim python -m yam_starter --backend fuse --profile shifted --sensor depth --output outputs/fuse-shifted-depth.json
```

### 3. Contact-rich tie-rod insertion & jam recovery

Exercises frictional hex-head grasping, wrist-RGB tip localization, guarded axial insertion, contact probe search (hex grid / force-guided spiral), and withdrawal + RGB reinspection on jams across Tie Rods 01–08:

```sh
# All 8 tie rods in one live MuJoCo physics scene
uv run --locked --group sim python -m yam_starter --backend fuse-contact --contact-rod all --profile shifted --sensor rgb --output outputs/eight-rods-shifted-rgb.json

# Screen direct insertion, hex probe grid, and force-guided spiral recipes
uv run --locked --group sim python -m yam_starter.qualify --output outputs/precision-qualification.json
```

### 4. Bounded vision-guided recovery & replay

When the same step hits repeated failures, an optional `--recovery-model <model-id>` selects from (or composes over) the runner's guarded recovery menu (`withdraw_axially`, `verify_held_rod_rgb`, `verify_open_bore_rgb`, `return_to_approach`, `rescan`, `stop`). Final post-release RGB still gates progression, and verified recovery skills can be saved and replayed deterministically with zero model calls:

```sh
uv run --locked --group sim python -m yam_starter --backend fuse-contact \
  --contact-grip recovery --contact-jams 2 --recovery-skill event-assets/recovery-skill.json
```

## Hardware / Sim Adapter Interface

Any MuJoCo or physical station plugs into the runner by exposing a driver with world-frame TCP poses (`metres`, quaternion `wxyz`):

| Operation | Role |
|---|---|
| `read_pose()` / `move_pose(pose)` | Measured TCP pose and collision-checked motion |
| `set_gripper(opened)` / `jaw_width_m()` | Gripper actuation and optional jaw-gap feedback for empty-grasp retry |
| `capture("top" \| "wrist")` | Fresh RGB `Frame` with pinhole intrinsics and camera-to-world transform (`RgbStation`, OpenCV/ZED, or `mujoco_frame`) |
| `contact_step(pose)` / `withdraw_pose(pose)` | Optional guarded contact push (`reached`, `contact`, `stalled`) and safe axial withdrawal |
| `stop()` | Cancel arm motion while holding gripper state |

Vendored single-arm manipulation primitives from [RoboSkillHub](https://github.com/runtime-si/RoboSkillHub/tree/fdf7309506b65d28041ecb99018c244ec920d0ef) (`approaching-above-a-target`, `recovering-from-empty-grasp-by-gripper-load`, `inserting-a-peg-with-pose-refinement`) are adapted to this interface in `yam_starter/_hub/`.

## Tests

```sh
uv run --locked --group sim pytest -q
```

Covers two-view RGB triangulation and advancement gating, refusal on mis-seated parts, empty-grasp retry, guarded insertion and jam recovery, invalid advisor output handling, and read-only station startup.
