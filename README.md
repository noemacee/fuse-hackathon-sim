# Single-arm YAM starter

A Code-as-Policy runner for one gripper, a top camera, and a wrist camera. It advances each step only after fresh RGB confirms the expected part, lateral position, and height. The same runner takes either a MuJoCo station or a YAM station.

## Run the example

```sh
uv sync --locked --group sim
uv run --locked --group sim python -m yam_starter --output outputs/demo.json
uv run --locked --group sim pytest -q
```

The demo runs two placements in MuJoCo with rendered RGB, a mocap tool, and simulated weld grasps. The runner receives images and tool telemetry. The demo exercises that interface and the visual advancement gate. Use the event’s supplied MuJoCo environment to validate YAM kinematics, collisions, and contact handling.

## Connect the event setup

Create an `event_setup.py` that exports a context-manager factory such as `mujo` or `real`. Each factory yields `(station, Bounds(...), steps)`. Put native pose and gripper calls in the backend and pass the same `Step` definitions to both factories.

```sh
uv run --locked --group sim python -m yam_starter --backend event_setup:mujo --execute
uv run --locked python -m yam_starter --backend event_setup:real --observe-only
uv run --locked python -m yam_starter --backend event_setup:real --execute \
  --gripper-open-mm OPEN_MM --gripper-closed-mm CLOSED_MM
```

Use your measured jaw limits in the last command. The event API, camera IDs, calibration, and fixture geometry belong in the event adapter. The runner’s coordinate contract is **metres, world-frame TCP poses, quaternion wxyz**. The station driver must define the following operations.

| Operation | Contract |
|---|---|
| `read_pose()` | Return the measured TCP pose as `Pose(xyz, wxyz)`. |
| `move_pose(pose)` | Wait until motion completes or refuses. Return a boolean. The backend owns path collision checks, speed limits, and motion timeout. |
| `set_gripper(opened)` | Complete the open or close command. Raise on command failure. |
| `jaw_width_m()` | Optional measured jaw gap in metres. Enables empty-grasp retry and helps confirm a grip before jam withdrawal. With no jaw feedback, both RGB views must confirm the part followed the lift. |
| `capture("top" or "wrist")` | Return a fresh RGB `Frame` with pinhole intrinsics and camera-to-world pose. See `RgbStation` for a shared implementation. |
| `stop()` | Cancel arm motion on an execution failure and preserve the current gripper state. |
| `contact_step(pose)` | Optional native guarded movement returning `reached`, `contact`, or `stalled`. Raises on controller failure. Required for insertion. |
| `withdraw_pose(pose)` | Optional native guarded withdrawal. Required to offer automatic jam recovery. Return true only after safe arrival. |

`RgbStation(driver, top=Camera(...), wrist=Camera(...))` uses a fixed `world_from_camera` matrix for top RGB and composes the calibrated `tcp_from_camera` wrist matrix with measured TCP pose. Camera transforms use OpenCV optical axes (right, down, forward). The included `open_cv_reader(device)` returns an RGB reader and a release callback for USB cameras. A ZED SDK or simulator RGB getter can supply the same reader interface. Provide intrinsics for the image resolution you use. Capture fresh frames with the robot stationary.

The included `mujoco_frame(model, data, renderer, camera_name)` returns the same observation for a standard MuJoCo perspective camera configured by vertical field of view. Map the event scene's camera names to `top` and `wrist` in your simulator station.

Each starter `Step` defines an RGB feature, a calibrated expected world position after release, the marker-to-TCP vertical grasp offset, lateral and height tolerances, and hover clearance. The sample feature detector expects one uniquely colored visible region per part in both cameras. Calibrate the color range on the station. Use an `inspection_pose` if retreat alone occludes the target. For insertion, supply an `Insert` with the measured tip-in-TCP transform, opening prior and axis, insertion depth, and an `observe_opening(frames)` check that returns the **requested open** mating feature after visual inspection. Use the simulated ground truth only for scoring your event runs.

The external CLI defaults to observation only and reports both frame shapes plus triangulated points or `null`. Once the event backend has been validated in the workcell, `--execute` enables motion. With execution enabled, any unverified result halts the recipe at the current step.

## Skills and recoveries

The following RoboSkillHub scripts are vendored at commit `fdf7309506b65d28041ecb99018c244ec920d0ef`. Each uses one arm. Their only source edit switches the GAP context type to this runner’s tool interface. See the bundled license files.

| Bundle | How the runner uses it |
|---|---|
| [approaching-above-a-target](https://github.com/runtime-si/RoboSkillHub/tree/fdf7309506b65d28041ecb99018c244ec920d0ef/skills/approaching-above-a-target) | Rise, approach, and verify the hover with a measured pose. |
| [recovering-from-empty-grasp-by-gripper-load](https://github.com/runtime-si/RoboSkillHub/tree/fdf7309506b65d28041ecb99018c244ec920d0ef/skills/recovering-from-empty-grasp-by-gripper-load) | Use measured jaw width for a single grasp attempt. The runner allows one fresh RGB relocalization and retry after an empty close. |
| [inserting-a-peg-with-pose-refinement](https://github.com/runtime-si/RoboSkillHub/tree/fdf7309506b65d28041ecb99018c244ec920d0ef/skills/inserting-a-peg-with-pose-refinement) | Align before contact and use a native guarded push. After a short push, a guarded withdrawal can return to the verified pre-insertion pose, reacquire the opening, and retry once. |

Both cameras are used for localization, confirming a held part, and final verification. The RGB verifier rejects missing, ambiguous, or incompatible detections. A rescan uses fresh frames. Depth is optional for a task-specific detector. The stock RoboSkillHub RGB-D placement verifier is intended for an opaque container and accepts disappearance, so this runner uses a two-view position and height check.

Optional `--recovery-model gpt-6-astra` sends the two RGB views and the bounded recovery menu to the signed-in Codex CLI. The model can pick an allowed recovery or stop. The runner owns motion and verification. Reserve contact retries for a driver that supports a validated guarded withdrawal.

## Checks

```sh
uv run --locked --group sim pytest -q --cov=yam_starter --cov-report=term-missing
```

The tests exercise RGB localization, refusal to advance on a high placement, empty-grasp retry, invalid advisor output, guarded insertion retry, contact controller failure, and read-only external backend startup.
