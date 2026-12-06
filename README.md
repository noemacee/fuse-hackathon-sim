# Single-arm YAM starter

A Code-as-Policy runner for one gripper, a top camera, and a wrist camera. It advances each step only after fresh RGB confirms the expected part, lateral position, and height. The console accepts event station adapters. The precision contact policy has been verified in MuJoCo and still needs a contact adapter for the event YAM.

Start with the [event quickstart](docs/event-quickstart.md) for the offline rehearsal, calibration, and first real placement checklist.

## Run the Fuse workcell

```sh
uv sync --locked --group sim
uv run --locked --group sim python -m yam_starter.console
```

Open <http://127.0.0.1:8765>. The console shows both live RGB feeds, the active policy state and recovery branch, and the 19-step sequence. Choose RGB-only or depth input. **Run assembly** starts a fresh simulation and registers the fixture automatically. **Stop after motion** stops at the next published motion boundary. Use the physical station's emergency stop for immediate hardware stops.

The built-in workcell keeps the original Fuse fixture and practice-piece geometry with a compact one-arm staging layout. Its YAM and 4310 gripper use the [MuJoCo Menagerie model](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/i2rt_yam). The built-in run is a kinematic rehearsal. The arm solves full pose IK, objects follow a simulated rigid attachment during transport, and release leaves the result visible to the RGB or depth verifier. The runner checks intermediate poses against the arm, wrist-camera mesh hull, gripper, held part, and workcell geometry before applying any move. When alternate IK solutions and a Cartesian approach remain blocked, the run stops and reports the contact pair. These sampled checks exercise planned clearance. Contact dynamics, slip, and grip forces still need validation in the event environment.

```sh
uv run --locked --group sim python -m yam_starter --backend fuse --profile nominal --sensor rgb --output outputs/fuse-nominal-rgb.json
uv run --locked --group sim python -m yam_starter --backend fuse --profile shifted --sensor rgb --output outputs/fuse-shifted-rgb.json
uv run --locked --group sim python -m yam_starter --backend fuse --profile shifted --sensor depth --output outputs/fuse-shifted-depth.json
```

The shifted profile moves the fixture by 13 mm and −11 mm, rotates it 4.5°, and changes the camera setup. The timed measurement fits the fixture from rendered fiducials using the camera calibration supplied by the station. The elapsed time excludes camera intrinsics and hand–eye calibration. Each sim profile can be changed in `yam_starter/fuse_workcell.py`. The geometry exporter is `tools/export_fuse_layout.py` and uses the original Fuse repo on its Python path.

## Exercise physical contact and recovery

In the dashboard, choose **Contact recovery** and **Run contact trial**. The first five parts are fixtured to represent the start of step 6. Tie Rod 01 starts unmarked and loose in its rack. The controller finds the rod with wrist RGB, closes the actuated jaws on the hex head, checks contact at both pads, and lifts clear of the rack. MuJoCo models frictional retention with tuned practice-pad parameters. Wrist RGB measures the held rod before insertion. An 8 mm command offset causes rim contact. The controller reacts to the simulated axial contact force, retracts, rechecks the bore with RGB, and retries. The jaws open once the rod is guided in the bore, and fresh RGB verifies final seating. Unexpected arm or camera contact aborts the trial.

The [adaptation guide](docs/adapt-peg-insertion.md) covers what to configure, what feedback the station supplies, and how to qualify the same pickup and insertion sequence in a different workcell.

```sh
uv run --locked --group sim python -m yam_starter --backend fuse-contact --contact-jams 2 \
  --contact-grip recovery --recovery-model gpt-6.2-sol --recovery-effort low --recovery-keychain \
  --output outputs/fuse-contact.json
uv run --locked --group sim python -m yam_starter.console --contact-jams 2 --recovery-model gpt-6-astra
```

The dashboard starts with **Fine alignment · 2.2 mm**, which exercises local correction after contact. **Y miss · 2.2 mm** and **Diagonal miss · 3 mm** exercise the probe grid with wrist reinspection near the rim. Choose **Jam recovery · 8 mm** to exercise the wider withdrawal and RGB reinspection with the recovery grip. This Tie Rod 01 setup places the TCP 2 mm lower on the hex head before closing and uses a 2 mm height tolerance for RGB seating. `--contact-jams` controls the number of deliberate large misses, from zero to two. Two measured failures at the same step make the recovery model eligible. The contact report includes peak axial contact force, clearance and RGB checks, and the final seating verdict. The dashboard defaults to half speed, with quarter speed available for inspection. The 19-step sequence uses the separately guarded kinematic rehearsal.

The contact runner also supports the round-tip, nut-down Tie Rod 05. Both practice rods have a 9.8 mm shaft diameter. Tie Rod 05 uses a 23.8 mm bore to pass its lower nut, while Tie Rod 01 uses a 13.16 mm bore. The `RodInsertion` presets configure the tip, grasp height, rack viewing angle, bore radius and height, and gripper clearance at release. Tie Rod 05 is released once it is guided in the bore so the jaws clear the fixture. Top and wrist RGB then verify the seated tip.

```sh
for profile in nominal shifted; do
  uv run --locked --group sim python -m yam_starter --backend fuse-contact \
    --contact-rod tie_rod_05 --contact-jams 0 --profile "$profile" --sensor rgb \
    --output "outputs/tie-rod-05-${profile}-rgb.json"
done
```

Use `--contact-rod all` to run Tie Rods 01–08 in order in one live physics scene. The runner checks the assigned bore with fresh top RGB before each pickup. After release it checks the seated tip with top and wrist RGB and requires its height to be within 2 mm of the expected seat before advancing. The report includes independent MuJoCo scores for the rods at the end of the run.

```sh
for profile in nominal shifted; do
  uv run --locked --group sim python -m yam_starter --backend fuse-contact \
    --contact-rod all --profile "$profile" --sensor rgb \
    --output "outputs/eight-rods-${profile}-rgb.json"
done
```

### Screen precision recipes before hardware

```sh
uv run --locked --group sim python -m yam_starter.qualify --output outputs/precision-qualification.json
```

The screen compares direct guarded insertion, a bounded hexagonal grid of contact probes, and the force-guided spiral on the same cases. These three recipes get one attempt each. A separate case exercises withdrawal and reinspection after repeated misses. The report records the starting conditions, phase outcomes, simulator time, and independent errors for held-head estimates and final seating. Simulation completion requires RGB verification plus a final MuJoCo score within the stated screening limits. An occupied bore and a large miss are evaluated for correct refusal or stopping. The hardware whitelist stays empty until there is hardware evidence.

The following command connects event station factories to the console's generic runner.

```sh
uv run --locked --group sim python -m yam_starter.console --sim event_setup:mujo --real event_setup:real
```

The real tab shows both feeds without commanding motion by default. Add `--allow-hardware-motion` at launch after validating the station adapter and task. Use `--gripper-open-mm` and `--gripper-closed-mm` for the measured jaw travel. The supplied factory owns hardware calibration, contact controls, and operating envelope. A camera can provide registered metric depth via `Camera.read_depth_m`. RGB-only recipes remain available when depth is missing. Keep fixtures observable from an inspection pose after release.

The console and CLI route repeated failures at the same step and failure type to the optional recovery model. The first failure uses a bounded local action. On the second, `--recovery-model gpt-6.2-astra` requests that model as a selector over the actions in the runner's menu. The model id must be available to the selected Codex account. The adapter exposes a rescan for uncertain seating, and an event hardware backend can expose additional validated actions such as guarded withdrawal. Model errors stop the affected step.

For GPT-6.2 Sol at low reasoning with macOS Keychain, launch the console with the following command. The credential is a generic password with service `yam-starter.openai` and account `recovery`. The CLI supports the same recovery flags.

```sh
uv run --locked --group sim python -m yam_starter.console \
  --recovery-model gpt-6.2-sol --recovery-effort low --recovery-keychain
```

**Jam recovery** in the built-in simulator lets the model compose a named recovery from guarded operations. For the CLI, add `--compose-recovery` to the Fuse contact command above. Every generated skill must withdraw first, verify the assigned opening in fresh RGB, and return to a guarded approach. The model can add a wrist check of the held rod or a second view of the opening. Final post-release RGB still decides whether the skill succeeded. These compositions are currently enabled in the contact simulator.

After a verified run, save the skill JSON and replay it without a model call.

```sh
jq -e '.steps[0].recovery | select(.seating_verified) | .skill' \
  outputs/fuse-contact.json > outputs/recovery-skill.json
uv run --locked --group sim python -m yam_starter --backend fuse-contact \
  --contact-grip recovery --contact-jams 2 --recovery-skill outputs/recovery-skill.json
```

## Run the small example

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
