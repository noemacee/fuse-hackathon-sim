# YAM event quickstart

The first milestone is one repeatable real placement. Work in RGB and start with the standard grip, guarded descent, and post-release seating check. The repo includes a saved MuJoCo recovery. The precision contact runner still needs an adapter for the event API.

## 1. Rehearse from this copy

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
