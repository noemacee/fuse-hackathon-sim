"""Try RGB screw pickups from the loaded racks in independent MuJoCo trials."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tools.arrange_loaded_fixtures import BOLT_LENGTH_M, SCREW_STAND_HEIGHT_M, screw_slot_xy
from tools.run_electrode_placement import PlacementTrial, build_loaded_spec, compile_contact_model
from yam_starter.core import Failed
from yam_starter.hex_rgb import HEX_PERIOD
from yam_starter.rack_screw_pickup import pick_rack_screw


class RackTrial(PlacementTrial):
    grip_opening = .53

    def move_pose(self, pose):
        rotation = Rotation.from_quat(pose.wxyz, scalar_first=True).as_matrix()
        return self.move(np.asarray(pose.xyz), rotation=rotation, verify=.004, resolution=.002)

    def set_gripper(self, opened):
        self.grip(self.grip_opening if opened else .09)


def run_slot(trial, table_pose, stand, index, stand_asset):
    row, column = divmod(index, 4)
    xy = screw_slot_xy(stand, stand_asset)[column]
    head = (table_pose @ np.r_[xy, BOLT_LENGTH_M, 1.])[:3]
    opening = (table_pose @ np.r_[xy, SCREW_STAND_HEIGHT_M, 1.])[:3]
    inspection_yaw = np.arctan2(head[1], head[0])
    part = trial.model.body(f"piece_bolt_{index}").id
    start_z = float(trial.data.xpos[part, 2])
    report = {"slot": index + 1, "passed": False, "events": trial.events}
    compact = stand_asset == "screw_stand"
    trial.grip_opening = .39 if compact else .53
    try:
        pick_rack_screw(trial, head, opening, inspection_yaw, trial.phase,
                        head_radius=.01683 / np.sqrt(3.), shaft_radius=.004885,
                        grasp_depth=.018 if compact or index >= 3 else .016,
                        turn_bias=-HEX_PERIOD if compact or row != 0 else 0.)
        report["rgb_verified"] = True
    except Failed as exc:
        report["rgb_verified"] = False
        report["failure"] = str(exc)
    lift = float(trial.data.xpos[part, 2] - start_z)
    pads = len(trial.pad_contacts(part))
    if report["rgb_verified"]:
        trial.phase("sim_score", lift_mm=lift * 1000, pads_in_contact=pads)
    report.update(lift_mm=lift * 1000, pads_in_contact=pads, passed=report["rgb_verified"] and lift > .040 and pads == 2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_sim", type=Path)
    parser.add_argument("--station", type=Path, default=Path("event-assets/fuse-station"))
    parser.add_argument("--asset-bank", type=Path, default=Path("outputs/official-asset-bank"))
    parser.add_argument("--slot", type=int, nargs="+", choices=range(1, 9), default=list(range(1, 9)))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_sim.resolve()))
    from yam_sim import kinematics, scene, spec

    def load(name):
        return json.loads((args.station / name).read_text())

    args.output.mkdir(parents=True, exist_ok=True)
    layout = load("loaded-fixtures.json")
    stand_asset = layout.get("screw_stand_asset", "stand2")
    loaded, table_pose = build_loaded_spec(scene, load("table.json"), load("cameras.json"), layout,
                                          args.asset_bank.resolve())
    model = compile_contact_model(loaded)
    results = []
    for slot in args.slot:
        video = None
        if args.video:
            video = cv2.VideoWriter(str(args.output / f"slot-{slot}.mp4"),
                                    cv2.VideoWriter_fourcc(*"mp4v"), 20., (1280, 720))
            if not video.isOpened():
                raise OSError(f"Could not open video for slot {slot}")
        trial = RackTrial(model, kinematics, spec, video)
        try:
            result = run_slot(trial, table_pose, layout["screw_stands"][(slot - 1) // 4], slot - 1, stand_asset)
            results.append(result)
            print(json.dumps(result), flush=True)
        finally:
            trial.render.close()
            if video is not None:
                video.release()
    report = {"passed": all(result["passed"] for result in results), "slots": results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return not report["passed"]


if __name__ == "__main__":
    sys.exit(main())
