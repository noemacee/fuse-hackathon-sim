# Adapt RGB peg pickup and insertion

## 1. Describe one placement

Start at a rack inspection pose and call `run_contact_trial(station, part=placement, jams=0, mode="rgb")`. Use the [recipe](../yam_starter/assets/fuse_recipe.json) as a template. Match `name` to the rod preset, set `source` to the rack position, and set `target` to the seated part origin. Top RGB registers that target against the fixture. In the [rod preset](../yam_starter/contact_trial.py), set the tip shape, radius and height, grasp TCP height, bore radius and mouth height, and jaw clearance at release. Use metres. This policy approaches vertical bores along world Z.

## 2. Connect the station

Supply top and wrist RGB with intrinsics and camera-to-base transforms. Update the wrist transform from the measured TCP pose. Check the jaw closing axis in tool coordinates and overlay the projected tip and hole on live images. The [detectors](../yam_starter/hex_rgb.py) fit round and hex faces.

Register against features that exist on the hardware. Fuse contact uses the fixture's fasteners. The standalone workcell uses the socket's outer rim. Check that the features remain visible from the inspection pose and that the resulting fit places the expected bore inside the local search range.

Map fixture registration, TCP motion, collision preview, gripper commands, grip feedback, and axial contact to the station. MuJoCo supplies force and pad contacts in the example. On hardware, set motion and force limits using validated station feedback.

### AprilTag camera and fixture recipe

1. **Build the board.** Mount at least two distinct `tag36h11` IDs upright on one rigid matte backing. Use the 100 mm prints if both fit in the top and wrist views. Measure the black square edges and the tag centers in metres. Use board +X to the right and +Y up when facing it. The sheets reuse IDs across sizes. Use each ID once in view.
2. **Capture the fixed board.** Use intrinsics for the actual image resolution. If these are unavailable, use the printed ChArUco sheet to obtain them. Keep the AprilTag board and top camera fixed. Save one top image and eight stationary wrist images with paired measured TCP poses. Change wrist angle about two axes and vary distance. Hold out two wrist poses.
3. **Solve and check.** Copy a generated `dataset.json` as a template. Fill in `tags` with each ID's `center_m` and `size_m`. Set the 3×3 `intrinsics` under `top` and `wrist`, and optional OpenCV `distortion` for raw images. Supply `image`, `xyz` in metres, `wxyz`, and `holdout` for each wrist view. For undistorted images, supply the resulting intrinsics and omit distortion.
4. **Check the task in robot coordinates.** Read the held-out board deltas. Project a known point near the first hole into the live images and check it from two wrist poses against the visible feature and a taught hover. A small corner reprojection error can coexist with a poorly located target. Pass `base_from_top` and `tcp_from_wrist` to the corresponding `Camera.mount_from_camera` fields when the station uses the robot base as world and reports the same TCP.
5. **Re-register the fixture after a move.** For a board rigidly attached to the fixture, estimate `top_from_board` from a fresh top image and compose `base_from_top @ top_from_board`. Apply the measured board-to-target offsets. If the board is separate, re-observe the fixture itself. Recheck the affected transforms if a camera moves or the wrist mount changes. Use wrist RGB on the actual bore for fine alignment and verify seating on the released part.

```sh
uv run --locked --group sim python -m tools.rehearse_apriltags \
  --output outputs/apriltag-calibration-rehearsal
uv run --locked python -m tools.solve_apriltag_rig \
  outputs/apriltag-calibration-rehearsal/wide-100mm/mujoco/dataset.json \
  --output outputs/apriltag-calibration-rehearsal/replayed.json
```

Both rehearsal scenes use rendered tag images and TCP poses as solver inputs. MuJoCo renders a 3D rig. The independent pinhole scene changes intrinsics, wrist mount, board pose, and image blur. Ground truth scores an offset target before and after a 35 mm fixture translation and 8° rotation. The wide 100 mm layout had **1.09 mm** error after the move in MuJoCo and **0.92 mm** in the pinhole scene. The compact 50 mm layout had **2.20 mm** and **5.92 mm**. The comparison changes both tag size and layout. The 2 mm rehearsal budget is for coarse alignment in these scenes. Set the hardware acceptance margin from the actual insertion clearance and check it at the working distance.

### Load the measured cameras and compare overlays

Regenerate the solver output from the dataset so it contains `cameras.top` and `cameras.wrist` with their pinhole matrices and image sizes. For a bore overlay, add `bores_in_board_m` to the dataset manifest, mapping each bore name to its measured mouth center `[x, y, z]` in the tag board frame. Optional `top_bore_pixels` and per-wrist-view `bore_pixels` use the same names and record independently marked pixel centers on the original images. The solver uses tag corners and robot poses. Bore annotations are reserved for the overlay check.

```sh
uv run --locked --group sim python -m tools.solve_apriltag_rig real/dataset.json \
  --output real/calibration.json
uv run --locked --group sim python -m tools.check_calibration_overlays \
  real/calibration.json real/dataset.json --output outputs/real-camera-overlays
```

Open the side-by-side PNGs for the top view and the held-out wrist poses. Pink marks the detected tag corners and annotated bore centers. Cyan marks positions projected through the imported camera. In the report, compare the source-frame residuals near the work surface and check that the simulated tags match their own projected corners. The replay creates a board and bore rig in robot-base coordinates and uses the recorded TCP poses.

For camera preview in the built-in Fuse workcell, run `uv run --locked --group sim python -m yam_starter.console --calibration real/calibration.json`. This mounts the top camera in the robot-base frame and the wrist camera on the modeled TCP, with each camera's own resolution. Use the overlay check first for a new camera setup. The full Fuse scene uses its own fixture geometry and camera housing mesh. For the event scene, match the simulated TCP to the measured TCP and place the fixture using its measured board-to-fixture offset.

## 3. Reuse the sequence

1. Confirm the assigned hole is empty in top RGB. Approach the peg with open jaws. For a hex head, turn to the opposing flats at the pre-grasp pose. Close, lift briefly, and confirm the peg stayed in the gripper.
2. Center the held peg over the hole with wrist RGB and descend under a force guard. On a rim hit, unload and reposition for a bounded probe grid, or regulate axial load during a force-guided spiral. Check the measured TCP after a lateral probe before descending. After a withdrawal, reacquire the held tip in wrist RGB before retrying. Stop if grip is lost, the tip position cannot be verified, or the search leaves its local range.
3. Release once the peg is guided and the jaws can clear the fixture. Retreat for a fresh top and wrist view, triangulate the tip, and check its lateral position and seated height against the assigned slot. Advance only after that check passes.

### Reuse the RGB orientation fit

1. **Choose the feature the tool engages.** For each part, record the view or fixture that exposes it, its measured dimensions and face height, the shape to fit, and the symmetry period. Define the tool axis from the planned contact, such as the normal to a pair of flats. Measure only the degrees of freedom the operation needs.
2. **Locate, approach, and rectify.** Use top RGB or a registered rack slot for the search area. Move the wrist to a taught inspection pose close to face-on and let it settle. Rectify the feature plane with the calibrated camera and TCP transforms. The Mac demo uses a fitted round rim to normalize the image patch.
3. **Fit the task feature.** Use coarse-to-fine search over center and orientation, followed by local refinement against edge evidence in the source image. Search one symmetry period and choose the nearest reachable equivalent tool angle. For hexes, reuse [the shared planar hex fit](../yam_starter/hex_rgb.py). For the internal hex with a round outer head, reuse [the socket detector](../tools/screw_head_pose.py) as a worked example.
4. **Verify before motion.** Overlay the fitted feature and the intended tool axis in the original RGB frame. Require enough independently observed edges and agreement across fresh frames. If glare, tilt, or occlusion prevents a fit, move to a second inspection pose or return to the taught view. If a grasp follows, confirm the part stays put during a small lift.

| Object feature | Local fit | Rotation to use |
| --- | --- | --- |
| External hex head | Fit the outer six edges | Align the jaw-closing axis to opposing flats, modulo 60° |
| Internal hex socket | Locate the head rim and fit the recessed six edges | Align the bit to the socket, modulo 60° |
| Round head, pin, or bore | Fit its circle in the rectified plane | Use the center and the known approach axis for a round grasp or insertion |
| Square or rectangular face | Fit the perimeter lines and their intersections | Align to the chosen face, modulo 90° for an interchangeable square or 180° for a rectangle |
| Keyed or slotted part | Fit the part outline and visible key or slot | Use the key direction. A straight slot with identical ends repeats every 180° |

Qualify one part at a time. Test known rotations across one symmetry period, then repeat with offsets, tilted views, glare, partial occlusion, and the wrong part. Record angular error modulo symmetry, center error, and rejected frames. Use MuJoCo poses for scoring and independently measured angles for the real-camera check. Set the hardware acceptance limits from the actual jaw or bit clearance.

~~~sh
uv run --locked --group sim python -m tools.check_socket_angles
uv run --locked python -m tools.screw_camera --port 8766
~~~

The MuJoCo check writes the overlay and angle errors to `outputs/inner-socket-angles/`. In the Mac demo at <http://127.0.0.1:8766/>, select **Enable camera** and **Track socket flats**. Rotate the head-up screw in view. Cyan shows the fit and orange shows the selected pair of flats. The demo's approximate camera intrinsics support an overlay check. Use measured intrinsics and hand–eye calibration to command a robot.

For the example screw, six of six tested rotations passed straight on and at 15° camera tilt. Three of six fit at 25°, and the fit rejected all six at 40°. Use those results to plan the inspection pose for this screw. Qualify the angle range again for each new part.

## 4. Qualify before chaining

Run the same placement in the nominal and shifted fixtures. Then try an occupied hole, a shallow seat, and a small lateral miss. Record which corrections seat the peg and which conditions stop the run. Use simulator object poses to score the result after execution. Chain more placements once every handoff depends on fresh RGB verification.

### Stress the RGB inputs before hardware

```sh
uv run --locked --group sim python -m tools.stress_rgb --seeds 7 23 \
  --output outputs/rgb-stress-final
```

The sweep runs the full contact policy on clean frames, synthetic sensor noise with directional blur and JPEG compression, uneven exposure with color cast and glare, and combined image degradation. A separate case supplies a biased camera transform while leaving the rendered RGB unchanged. Each case uses the existing perception thresholds and records the last top and wrist frames the policy read. Inspect `report.json` for the failure stage and the independently scored seat.

Compare against the clean case for the same workcell and recipe. An occupied socket is a correct refusal only if the policy rejects it before grasping. A shallow seat is a tested rejection only if execution reaches post-release RGB verification. A stop earlier in the run leaves seating verification untested. These synthetic profiles help identify fragile settings to check on real frames.

For the experimental hex-rod wrist correction, run:

```sh
uv run --locked --group sim python -m tools.stress_rgb --wrist-servo \
  --profiles clean calibration_bias reverse_bias \
  --cases hex_nominal hex_shifted hex_occupied hex_shallow \
  --seeds 7 23 --output outputs/rgb-wrist-servo
```

At the unloaded hover, the wrist image gives both the assigned bore center and the held hex head. The loop uses the head center and the known vertical shaft axis to estimate where the shaft meets the bore plane. When the wrist bore estimate differs from top RGB by more than 1 mm, it makes up to two bounded XY corrections, each followed by a fresh wrist image. Grip, contact, and post-release RGB checks still gate progression. The correction is opt-in and has been exercised on Fuse's hex rod in MuJoCo. Check both signs of camera error and the rejection cases before porting it to hardware.

## Checklist and state-machine plan

Define one checklist row per placement from the assembly instructions and observed workcell. Record the part and source, assigned hole and required size, prerequisite placements, approach axis, and what a fully seated part looks like. Set the allowable position and seat-height errors for the fixture. Use the same row format for MuJoCo and hardware.

| State | Evidence to advance | If the check fails |
| --- | --- | --- |
| Inspect | Fixture registered. Assigned bore identified and empty. | Refresh the view. Block if the bore is occupied or its identity is uncertain. |
| Pick | Wrist RGB resolves the grasp feature. Lift check confirms the part stayed in the jaws. | Reinspect the source if the part can be located. Otherwise block. |
| High alignment | Wrist RGB resolves the held tip and centers it above the assigned bore. | Reacquire the tip before descending. |
| Low alignment and insert | Guarded descent confirms bore entry and reaches the release condition. | On a rim hit, unload, reacquire the held tip, and use a bounded local retry. |
| Verify | After release and retreat, fresh RGB confirms the assigned bore and seated height. | Keep the row open and show the placement error. |

Update the checklist from state transitions. Record the evidence and retry count for the current row, and mark it complete only after verification. A recovery returns to the earliest state whose evidence needs refreshing. After repeated failures, the recovery advisor can select an allowed transition. The live graph can show the active row, the advisor's choice, and the state the runner returned to.

## Worked example

The [standalone workcell](../yam_starter/peg_workcell.py) uses a 62 mm × 11 mm round peg, a rack pad, and a 38 mm deep socket with a 13 mm bore and a chamfer. Its adapter reuses the YAM model and contact station. It supplies a new rack position, seating target, rod preset, and fixture registration from the visible socket rim. The top camera sits 180 mm lower than in Fuse to give the smaller bore more pixels. For the bright socket, the empty-hole check compares the brightness at the registered bore center with the surrounding rim. Check that this contrast distinguishes empty and occupied sockets in the new camera view.

The pickup, force guard, and two-camera seating verifier use the same policy in both workcells. Both fixture profiles seated the peg. A 2 mm lateral miss required withdrawal and retry. The occupied socket stopped the run before pickup, and a 4.5 mm floor shim prevented RGB from approving the final seat.

```sh
uv run --locked --group sim python -m yam_starter \
  --backend peg-contact --profile shifted --sensor rgb \
  --output outputs/standalone-peg-shifted-rgb.json
```

### Check the empty-hole viewing angle

The bright-socket sweep keeps the center-to-rim threshold at 0.75 and changes only the top-camera viewpoint and lighting. With the current geometry, all registered empty and occupied scenes at 5–9° off vertical were classified correctly. At 10°, some occupied sockets cleared the gate as the raised cap projected to the side of the registered bore center. Fixture-registration failures are reported separately from gate decisions.

Run the coarse sweep with the command below. For the finer boundary sweep, add `--tilts 6 7 8 9 11 12 13 14 --output outputs/bright-socket-rgb-fine-sweep.json`.

~~~sh
uv run --locked --group sim python -m tools.sweep_peg_rgb
~~~
