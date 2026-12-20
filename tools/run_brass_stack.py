"""Rehearse one contact-physics brass plate stack in Fuse's MuJoCo station."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from tools.run_electrode_placement import (
    ENCLOSURE,
    PlacementTrial,
    build_loaded_spec,
    compile_contact_model,
)
from yam_starter.core import Failed


def lift_plate(trial, base_from_table, layout):
    holder = layout["brass_holder"]
    plate = trial.model.body("piece_midplane_0").id
    height = holder.get("plate_center_height_m", .0505) + .035925
    start = (base_from_table @ np.r_[holder["center_m"], height, 1.])[:3]
    normal = base_from_table[:3, :3] @ np.r_[np.cos(np.deg2rad(holder["yaw_deg"])),
                                             np.sin(np.deg2rad(holder["yaw_deg"])), 0.]
    heading = np.arctan2(-normal[0], normal[1])
    heading = (heading + np.pi / 2) % np.pi - np.pi / 2
    down = trial.kin.tool_rotation(np.pi / 2, heading)

    trial.phase("approach")
    trial.move(start + [0., 0., .090], rotation=down, verify=.005)
    trial.grip(.55)
    trial.move(start + [0., 0., .040], rotation=down, verify=.005)
    trial.phase("grasp")
    trial.move(start, rotation=down, verify=.005)
    trial.grip(.02)
    trial.phase("lift")
    trial.move(start + [0., 0., .094], rotation=down, verify=.006)
    if trial.pad_contacts(plate) != trial.pads:
        raise Failed("Both pads must hold the plate through lift")
    trial.phase("verify_grip")
    return plate, down


def stack(trial, base_from_table, layout):
    plate, down = lift_plate(trial, base_from_table, layout)
    housing = trial.model.body(ENCLOSURE).id
    goal = (base_from_table @ np.r_[layout["enclosure_center_m"], 0., 1.])[:2]
    flat = trial.kin.tool_rotation(*np.deg2rad([5., -30., -90.]))
    # Allow for the slide off the lower jaw as the plate settles into contact.
    release_center = np.r_[goal + [.011, -.007], .078]
    release_tcp = release_center - .0363 * flat[:, 2]
    transfer = np.r_[release_tcp[:2], .180]

    trial.phase("transfer")
    trial.move(transfer, rotation=down, verify=.006)
    trial.phase("turn_flat")
    trial.move(transfer, rotation=flat, verify=.008)
    if trial.pad_contacts(plate) != trial.pads:
        raise Failed("The plate slipped while turning flat")
    trial.phase("lower")
    trial.move(release_tcp, rotation=flat, verify=.008)
    if trial.pad_contacts(plate) != trial.pads:
        raise Failed("The plate slipped during lowering")
    trial.phase("release")
    trial.grip(.30)
    trial.move(release_tcp - .065 * flat[:, 2], rotation=flat, verify=.008)
    trial.advance(1000)

    center_error = np.linalg.norm(trial.data.xpos[plate, :2] - trial.data.xpos[housing, :2])
    normal_z = trial.data.xmat[plate, 8]
    tilt = np.rad2deg(np.arccos(np.clip(abs(normal_z), 0., 1.)))
    supported = any(set(trial.model.geom_bodyid[c.geom]) == {plate, housing} for c in trial.data.contact)
    held = bool(trial.pad_contacts(plate))
    trial.phase("score", center_error_mm=float(center_error * 1000), tilt_deg=float(tilt),
                supported_by_housing=supported, held_by_gripper=held)
    return bool(supported and not held and center_error < .007 and tilt < 3.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_sim", type=Path)
    parser.add_argument("--station", type=Path, default=Path("event-assets/fuse-station"))
    parser.add_argument("--asset-bank", type=Path, default=Path("outputs/official-asset-bank"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_sim.resolve()))
    from yam_sim import kinematics, scene, spec

    def load(name):
        return json.loads((args.station / name).read_text())

    args.output.mkdir(parents=True, exist_ok=True)
    layout = load("loaded-fixtures.json")
    loaded, table_pose = build_loaded_spec(scene, load("table.json"), load("cameras.json"), layout,
                                          args.asset_bank.resolve())
    model = compile_contact_model(loaded)
    video = cv2.VideoWriter(str(args.output / "stack.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20., (1280, 720))
    if not video.isOpened():
        raise OSError("Could not open the brass stack video output")
    trial = PlacementTrial(model, kinematics, spec, video)
    report = {"passed": False, "events": trial.events}
    try:
        report["passed"] = stack(trial, table_pose, layout)
    except Failed as exc:
        report["failure"] = str(exc)
    finally:
        for role in ("top", "overview"):
            rgb = trial.capture(role).rgb
            cv2.imwrite(str(args.output / f"{role}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        trial.render.close()
        video.release()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return not report["passed"]


if __name__ == "__main__":
    sys.exit(main())
