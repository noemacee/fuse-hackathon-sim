# YAM event quickstart

The first milestone is one repeatable real placement. Work in RGB and start with the standard grip, guarded descent, and post-release seating check. The repo includes a saved MuJoCo recovery. The precision contact runner still needs an adapter for the event API.

## First 30 minutes on the robot machine

- [ ] **0–10 min · Robot owner** gets SSH, the repo, and Python dependencies working. **Task owner** reads the scoring rules and picks one placement with a visible success condition.
- [ ] **10–20 min · Robot owner** captures overhead RGB and ZED Mini wrist RGB, reads the measured TCP pose, and checks available jaw and contact signals. **Task owner** picks a visible bolt if bolt handling is scored and records the grasp feature, destination, and evidence of a fully seated part.
- [ ] **20–30 min · Together** confirm the camera roles and the organizer's stop controls. Teach one clear inspection pose and run the first-bolt check below if ready. If robot access is still missing, the task owner can rehearse the placement in the supplied MuJoCo scene while the robot owner continues bring-up.

From your laptop, enter the organizer's SSH target in `user@host` form. This opens the robot-machine shell and forwards its dashboard to local port 18765.

~~~sh
printf 'Robot SSH target (user@host): '
read -r ROBOT_SSH
ssh -o ExitOnForwardFailure=yes -L 18765:127.0.0.1:18765 "$ROBOT_SSH"
~~~

In that SSH shell, use your approved GitHub credentials if the private repo prompts for access.

~~~sh
cd "$HOME"
if [ ! -d fuse-hackathon-sim/.git ]; then
  git clone --branch yam-event https://github.com/noemacee/fuse-hackathon-sim.git
fi
cd fuse-hackathon-sim
git switch yam-event
git pull --ff-only origin yam-event
git rev-parse --short HEAD

if ! command -v uv >/dev/null 2>&1; then
  python3 -m venv "$HOME/.venvs/yam-bootstrap" &&
    "$HOME/.venvs/yam-bootstrap/bin/python" -m pip install uv &&
    export PATH="$HOME/.venvs/yam-bootstrap/bin:$PATH"
fi
uv sync --locked --group sim
uv run --offline --locked --group sim python -c 'import cv2, mujoco; print("OpenCV", cv2.__version__, "MuJoCo", mujoco.__version__)'
~~~

### Check the two real RGB feeds

Use the organizer’s camera feeds if their service already owns the devices. For cameras you can open directly on the robot machine, run these one-shot checks from the repo root. Enter the event’s ZED SDK Python path, or press Enter if `python3` already imports `pyzed.sl`.

~~~sh
printf 'ZED SDK Python (Enter for python3): '
read -r ZED_PYTHON
ZED_PYTHON=${ZED_PYTHON:-python3}
"$ZED_PYTHON" -m tools.check_event_cameras zed-list
printf 'Wrist ZED Mini serial from the list: '
read -r ZED_SERIAL
"$ZED_PYTHON" -m tools.check_event_cameras wrist "$ZED_SERIAL"

if command -v v4l2-ctl >/dev/null 2>&1; then v4l2-ctl --list-devices; fi
ls -ld /dev/v4l/by-id /dev/video* 2>/dev/null
if [ -d /dev/v4l/by-id ]; then ls -l /dev/v4l/by-id; fi
printf 'Overhead RGB capture device (full /dev path): '
read -r TOP_CAMERA
uv run --offline --locked python -m tools.check_event_cameras overhead "$TOP_CAMERA"
~~~

The checks write `outputs/bringup/wrist.png` and `outputs/bringup/top.png`. The wrist command uses the ZED’s rectified left image and prints its matching intrinsics. Stereo depth starts disabled. Keep it optional, and if you enable it later, verify that it is registered to left RGB, expressed in metres, and valid at the actual inspection distance. [Stereolabs video API](https://docs.stereolabs.com/docs/development/zed-sdk/modules/camera/using-the-api)

To inspect the saved frames without a dashboard adapter, run this in a second laptop terminal using the same SSH target:

~~~sh
printf 'Robot SSH target (user@host): '
read -r ROBOT_SSH
scp "$ROBOT_SSH:fuse-hackathon-sim/outputs/bringup/wrist.png" "$ROBOT_SSH:fuse-hackathon-sim/outputs/bringup/top.png" .
~~~

If the event supplies a compatible [station factory](../README.md#connect-the-event-setup), enter its importable `module:factory` name. The event's native API, camera assignments, and real station factory are inputs to this bring-up. Press Enter to use the built-in simulator while you locate or wire the adapter.

~~~sh
printf 'Real station factory (module:factory, or Enter for sim): '
read -r EVENT_REAL
if [ -n "$EVENT_REAL" ]; then
  uv run --offline --locked --group sim python -m yam_starter --backend "$EVENT_REAL" --observe-only --sensor rgb &&
    uv run --offline --locked --group sim python -m yam_starter.console --real "$EVENT_REAL" --port 18765
else
  uv run --offline --locked --group sim python -m yam_starter.console --port 18765
fi
~~~

On your laptop, open <http://127.0.0.1:18765/>. With the real factory, the probe should report `observe_only` and two image shapes. Select **Real** in the dashboard to verify both feeds. Use the organizer's native interface for any supervised jog or gripper test.

### First bolt pickup check

- [ ] **Task owner** chooses one separated bolt. Use overhead RGB to locate it and check clearance from the tray walls and neighboring parts.
- [ ] **Robot owner** brings the wrist to a clear, taught inspection pose using the organizer’s supervised controls. Confirm the bolt and finger approach are visible. Fit opposing flats if grasping an external hex head, or fit the shaft direction if gripping the shaft. Verify the intended jaw alignment in the wrist image before closing.
- [ ] **Together** lift just clear of the tray using the supervised controls. Pass when fresh wrist RGB shows the same bolt following the gripper without visible slip or twist and overhead RGB shows the source spot empty. Stop and re-inspect if the fit, clearance, or grip is unclear.

**Rest of the event.** Aim for one real pickup, lift check, insertion, and RGB-verified seat by minute 90. Repeat that placement before chaining others. Reserve the last 30 minutes to freeze the setup and rehearse the demo.

## 1. Rehearse from this copy

### Show the official simulator in our dashboard

Keep the two repositories in separate checkouts. From the official checkout's `sim` directory, run the setup in [the official simulation guide](https://github.com/fuse-energy/hackathon-base/blob/main/setup/3-sim.md).

~~~sh
scripts/station.sh install --sim
scripts/station.sh check --sim
scripts/station.sh sim
~~~

With the official simulator listening on port 8098, open a second terminal in this repo:

~~~sh
uv sync --locked --group sim
uv run --locked --group sim python -m yam_starter.console --sim tools.official_fuse_preview:sim --preview-hz 4
~~~

Select **Sim** at <http://127.0.0.1:8765/> to see the official top and wrist images. **Official sim controls** opens the organizer's page on port 8098 for simulator commands. The bridge reads the two image streams. The assembly policy still needs to be ported to the official task.

On the event Mac with FFmpeg and Homebrew libusb already installed, use this command to also show the USB cameras and the read-only YAM pose under **Real**:

~~~sh
uv sync --locked --group sim --group mac-preview
uv run --locked --group sim --group mac-preview python -m yam_starter.console --sim tools.official_fuse_preview:sim --real tools.mac_camera_preview:real --preview-hz 4
~~~

Stop this dashboard before handing its USB cameras or Candlelight adapter to another process. The Real view shows measured joint angles and a nominal tool pose. Verify joint zeros and the mounted tool offset against a physical reference before using that pose for control.

### Rehearse with the built-in practice scene

Run from the project root. The baseline and saved recovery run locally with no model call.

```sh
uv sync --locked --group sim
uv run --offline --locked --group sim python -m yam_starter \
  --backend fuse-contact --contact-jams 0 --sensor rgb \
  --output outputs/event-baseline.json
uv run --offline --locked --group sim python -m yam_starter \
  --backend fuse-contact --contact-grip recovery --contact-jams 2 --sensor rgb \
  --recovery-skill event-assets/recovery-skill.json \
  --output outputs/event-recovery-replay.json
uv run --offline --locked --group sim python -m yam_starter.console
```

Open [the local dashboard](http://127.0.0.1:8765). If a console is already using that port, add `--port 8766` and open port 8766 instead. In the two JSON reports, check `passed` and `steps[0].rgb_delta_m`. The recovery report also lists the executed steps.

Use the first command while online on a fresh robot-machine clone. If this machine already has the dependencies cached, add `--offline` to that command. The separate Desktop take-along kit also bundles runtime wheels for **Apple Silicon, macOS 15 or newer, CPython 3.13**. From that kit and with that Python already installed, set up from the wheels without network access:

```sh
uv venv --offline --python 3.13
uv pip sync --offline --no-index --python .venv/bin/python --find-links event-assets/wheels \
  event-assets/requirements-macos-arm64-py313.txt
```

For the wheel installation, replace `uv run --offline --locked --group sim python` in the commands with `.venv/bin/python`.

## 2. Use the first hour on the real setup

- [ ] **Read the task and score sheet.** Pick one high-value placement with a visible seated state. Identify any part the fixture must hold in place.
- [ ] **Open both RGB feeds.** Check measured TCP pose, jaw feedback, any effort or force signal, and the native stop behavior. Save paired images and measured poses at stationary views.
- [ ] **Check frames at the work surface.** Use the printed tags and [camera calibration recipe](adapt-peg-insertion.md#apriltag-camera-and-fixture-recipe). Hover over one hole and check the projected hole center and jaw direction from two wrist poses.
- [ ] **Check the grasp feature.** Use the [RGB orientation recipe](adapt-peg-insertion.md#reuse-the-rgb-orientation-fit) to choose the part feature and verify its angle from the wrist view before closing.
- [ ] **Qualify pickup before contact.** Close on the actual grasp feature, confirm the grip after lift, and confirm it again after transfer.
- [ ] **Qualify one insertion.** With usable contact feedback, run a guarded descent. Capture an empty hole, a seated part, and a shallow seat. Before chaining placements, check that the RGB verifier advances only on the seated example.

Keep the checklist on the current step when the evidence is ambiguous. Use a tested withdrawal and rescan if the rod is still held. Leave automatic contact search off while the feedback is unverified. The lower recovery grip was verified on the nominal MuJoCo setup. Wrist correction is experimental and worked for one bias direction. Generated recovery executes in MuJoCo.

## 3. Fill in the actual placement

| Step | Prerequisite | Source and grasp feature | Assigned hole and approach axis | Evidence that allows the next step |
| --- | --- | --- | --- | --- |
| | | | | |

To check the calibration tools independently of the arm, generate and replay the MuJoCo calibration example:

```sh
uv run --offline --locked --group sim python -m tools.rehearse_apriltags
uv run --offline --locked --group sim python -m tools.solve_apriltag_rig \
  outputs/apriltag-rehearsal/wide-100mm/mujoco/dataset.json \
  --output outputs/event-calibration-replay.json
```

The Desktop take-along kit already includes the example at `event-assets/apriltag-example/dataset.json`.

## Match the official simulator to the live cameras

Capture the printed 5 × 7 ChArUco board on a flat backing. Keep the mounts and camera modes fixed. Hold the board still at different image positions, distances, and tilts about both axes. Cover the edges as well as the center. Collect 12–20 distinct views per camera. Use `--role top` or `--role wrist` for separate captures in the same dataset directory.

```sh
.venv/bin/python -m tools.calibrate_official_rgb outputs/station-charuco --capture 180
.venv/bin/python -m tools.calibrate_official_rgb outputs/station-charuco \
  --fit outputs/station-cameras.json
```

This uses the overhead service's rotated 1920 × 1080 RGB and the ZED Mini's unrectified left 1280 × 720 RGB as delivered by the current streams. The fit prints reprojection error on unseen board views. Check those errors and visibly straight edges across the image before using the result. If you change the resolution, crop, rotation or focus, verify the calibration again.

```sh
OFFICIAL_SIM=../hackathon-base/sim
"$OFFICIAL_SIM/.venv/bin/python" tools/run_calibrated_official_sim.py \
  "$OFFICIAL_SIM" outputs/station-cameras.json --port 8108 --photographed-arm
```

`--photographed-arm` uses the white covers and black gripper from the photographed station and adds a collidable ZED Mini housing with an estimated bracket. The camera pose is loaded separately from the rig solve.

In a second terminal, start the dashboard with the matched camera pair. It undistorts live RGB while keeping the fitted pinhole matrix and the stream's pixel orientation. The official simulation streams are 640 × 360 and use the corresponding scaled projection. Depth is optional and unused here.

```sh
YAM_OFFICIAL_SIM_URL=http://127.0.0.1:8108 \
YAM_OFFICIAL_CAMERAS=outputs/station-cameras.json \
  .venv/bin/python -m yam_starter.console --port 8767 \
  --sim tools.official_fuse_preview:sim --real tools.official_fuse_preview:real --preview-hz 4
```

Measure the printed tag size for metric alignment. Use the [AprilTag recipe](adapt-peg-insertion.md#apriltag-camera-and-fixture-recipe) with a fixed board, raw images, their fitted intrinsics and distortion, and stationary wrist images paired with measured joint feedback. Compute the TCP poses from the official `yam_sim.kinematics.fk`. Once the rig solve passes its held-out checks, add `--rig outputs/station-rig.json` to the sim command to load `base_from_top` and `tcp_from_wrist` in the official arm base and grasp-site frames. Check the result against independent tag corners or measured fixture landmarks in both cameras at working distance.

## Replay the saved station

From the starter checkout, with the official simulator installed in `../hackathon-base/sim`:

```sh
OFFICIAL_SIM=../hackathon-base/sim
STATION=event-assets/fuse-station
"$OFFICIAL_SIM/.venv/bin/python" tools/run_calibrated_official_sim.py \
  "$OFFICIAL_SIM" "$STATION/cameras.json" --table "$STATION/table.json" \
  --native-preview "$STATION/native-preview-cameras.json" --port 8118 --photographed-arm
```

In a second terminal:

```sh
YAM_OFFICIAL_SIM_URL=http://127.0.0.1:8118 \
YAM_SIM_NATIVE_CAMERAS=event-assets/fuse-station/native-preview-cameras.json \
  .venv/bin/python -m yam_starter.console --port 8765 \
  --sim tools.official_fuse_preview:sim --real tools.official_fuse_preview:real --preview-hz 4
```

The saved table-to-arm placement is a single-pose estimate. The Real tab is an observe-only preview of the official camera and arm services. To regenerate the asset bank with the measured parts, brass holder and screw stand, run:

```sh
.venv/bin/python -m tools.build_official_asset_bank ../hackathon-base/sim outputs/official-asset-bank
```

For the photographed starting layout with one compact screw holder and two screws in its outer slots, set `STATION=event-assets/real-initial-scene` in the simulator command. Add `--loaded-fixtures "$STATION/loaded-fixtures.json" --captured-arm-start`. This scene includes the upright brass plate, two clear housings, and two electrodes. Its camera files use a four-tag overhead fit and a single stationary wrist observation with the saved table-to-arm transform. Fixture placement is estimated from the images.

### Run subtasks from the dashboard

With the official simulator serving the current scene on port 8128, start the dashboard from this checkout:

```sh
STATION=event-assets/real-current-scene
YAM_OFFICIAL_SIM_URL=http://127.0.0.1:8128 \
YAM_SIM_NATIVE_CAMERAS="$STATION/native-preview-cameras.json" \
  ../hackathon-base/sim/.venv/bin/python -m yam_starter.console --port 8765 \
  --sim tools.official_fuse_preview:sim --real tools.official_fuse_preview:real \
  --sim-subtasks "$STATION" --preview-hz 4
```

Select a subtask to preview its graph or press **Run** to run it from a fresh scene. White screw pickup and brass lift use the captured scene. Brass stacking and the brown screw routines use their practice fixtures. White screw fastening is pending a thread engagement model.

The printable fixture STLs are in `event-assets/fixtures`. The generator preserves their source orientation and writes standalone MuJoCo models in metres with the bottoms at Z=0. The collision models preserve the holder slot and the screw stand's four bores at 1 mm sampling resolution.

After generating the bank, add `--loaded-fixtures event-assets/fuse-station/loaded-fixtures.json` to the simulator command to load two original screw holders with four head-up bolts each, the upright midplane in the brass holder, and the adjacent enclosure and electrode. Set `screw_stand_asset` to `stand2` in the fixture layout to use the wider rack. The pickup runner reads the same layout. The fixture positions are estimates from the photograph. If the overhead mount moves again, `tools.refit_official_overhead` computes its new pose from the fixed AprilTags while keeping the wrist calibration.

## Rehearse the brass electrode pickup

Start the pickup graph on a separate port from the official-scene dashboard:

```sh
uv run --locked --group sim python -m yam_starter.console --scenario brass_pickup --port 8769
```

Open <http://127.0.0.1:8769/> and press **Start**. The practice scene uses the measured cap diameter and overall height, with simplified contact geometry. The policy fits the round cap from wrist RGB, checks both pad contacts, and verifies the grip with wrist RGB after a 35 mm lift. The rehearsal uses the starter team's contact simulator.

## Pick up the large brown screw in the loaded scene

```sh
mkdir -p outputs/brown-screw-pickup
../hackathon-base/sim/.venv/bin/python tools/run_electrode_placement.py ../hackathon-base/sim \
  --pickup-only --output outputs/brown-screw-pickup/report.json \
  --video outputs/brown-screw-pickup/pickup.mp4
```

The calibrated overhead camera locates the screw. Both RGB views confirm the lifted cap, then wrist RGB checks it through a short carry and overhead RGB checks the original spot. The `sim_score` event checks physical contact and lift after the policy finishes. To reuse `pick_brown_screw` with a hardware adapter, supply a calibrated top and wrist RGB stream, a source prior in the arm base frame, and a reachable downward wrist orientation.

## Rehearse placement into the center bore

With the asset bank generated, run the placement trial in the official simulator environment:

```sh
mkdir -p outputs/electrode-placement
../hackathon-base/sim/.venv/bin/python tools/run_electrode_placement.py ../hackathon-base/sim \
  --nominal-fit --output outputs/electrode-placement/report.json \
  --video outputs/electrode-placement/placement.mp4
```

The nominal-fit run uses the 20.0 mm CAD thread collision diameter and a 20.5 mm center bore, with clearance under the enclosure. The 20.9 mm photo-estimated thread fails the fit check. The runner checks the center bore with overhead RGB, runs the verified RGB pickup, and aligns for insertion. A descent that stalls backs off before trying a nearby offset. After release, both cameras verify the cap at the center bore and expected height. MuJoCo object pose and contacts are read for scoring after the policy finishes.

## Rehearse stacking the brass plate on the clear housing

```sh
../hackathon-base/sim/.venv/bin/python -m tools.run_brass_stack ../hackathon-base/sim \
  --output outputs/brass-stack
```

The rehearsal uses the saved holder and housing positions. The YAM grips the plate's rim, turns it near-horizontal above the housing, opens its grip, then slides its lower finger free. MuJoCo checks the grip and scores the plate's center, tilt, and support after release. The output folder contains the replay, final camera frames, and a JSON report.

### Dry-run the hardware pickup script on the photographed layout

```sh
../hackathon-base/sim/.venv/bin/python tools/real_brass_lift.py --dry-run --yes \
  --station event-assets/real-initial-scene \
  --holder event-assets/real-initial-scene/loaded-fixtures.json \
  --clearance-mm 50 --staging-inset-mm 60
```

The arm turns down 60 mm closer to its base before approaching the holder, then lifts 50 mm. In dry-run the script uses i2rt's simulated robot. Its real jaw-stall and wrist RGB checks run only with the hardware adapter.

## Pick up the white screws from the loaded racks

```sh
../hackathon-base/sim/.venv/bin/python -m tools.run_rack_screw_pickups ../hackathon-base/sim \
  --output outputs/rack-screw-pickups
```

Each trial starts with the loaded scene. Overhead RGB locates the requested screw, wrist RGB fits its flats, and the gripper approaches across the flats. The arm lifts the screw vertically to clear the guide, then carries it clear of the rack. The pickup finishes when wrist RGB sees the shaft during lift and carry and overhead RGB confirms the source hole is empty. The runner uses MuJoCo object pose and pad contacts for scoring. Use `--slot 2 5 --video` to save example replays from both racks.

### Current simulation results

- Brown screw pickup and center-bore placement passed with RGB verification and the nominal-fit geometry above.
- The brass plate settled on the clear housing 3.8 mm off center with 0.8° of tilt using the saved fixture poses and simulated contact feedback.
- The screw pickup passed all eight slots in separate runs on both the original holders and Stand2. The Stand2 RGB checks also rejected an empty slot and a deliberately missed grasp.
