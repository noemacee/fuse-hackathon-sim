"""Run the dashboard subtasks in local MuJoCo scenes."""

import json
from pathlib import Path
import sys

from tools.run_brass_stack import lift_plate, stack
from tools.run_electrode_placement import PlacementTrial, build_loaded_spec, build_scene, compile_contact_model
from tools.run_rack_screw_pickups import RackTrial, run_slot


PICKUP = [
    ("locate", "Locate cap in overhead RGB"), ("approach", "Approach the cap"), ("grasp", "Close on the cap"),
    ("lift", "Lift and inspect"), ("lift_verified", "Confirm lift in both cameras"),
    ("carry", "Carry clear"), ("pickup_verified", "Verify grip and empty source"),
]
PLATE = [
    ("approach", "Approach the plate rim"), ("grasp", "Grip the rim"),
    ("lift", "Lift from the holder"), ("verify_grip", "Check both pad contacts"),
]
TASKS = {
    "white_pickup": ("Pick up a white screw", True, [
        ("overhead_locate", "Locate screw in overhead RGB"), ("wrist_inspect", "Inspect with wrist RGB"),
        ("align_flats", "Align jaws to the hex flats"), ("grasp", "Grip the screw head"),
        ("lift", "Lift vertically through the guide"), ("carry", "Check shaft and carry clear"),
        ("verify_slot", "Inspect the source slot"), ("pickup_verified", "Confirm the pickup in RGB"),
        ("sim_score", "Score lift and pad contacts"),
    ]),
    "brass_pickup": ("Lift the brass plate", True, PLATE),
    "brass_stack": ("Stack the brass plate", False, PLATE + [
        ("transfer", "Transfer above the housing"), ("turn_flat", "Turn the plate flat"),
        ("lower", "Lower over the housing"), ("release", "Release and withdraw the jaw"),
        ("score", "Check support, center and tilt"),
    ]),
    "brown_pickup": ("Pick up the brown screw", False, PICKUP + [("sim_score", "Score lift and pad contacts")]),
    "brown_place": ("Place the brown screw in the center hole", False, [
        ("bore_open", "Check the center hole in overhead RGB"), *PICKUP,
        ("align", "Align above the hole"), ("insert", "Probe the insertion depth"),
        ("release", "Release and retract"), ("rgb_verify", "Verify the cap in both cameras"),
        ("sim_score", "Score depth, center and support"),
    ]),
}


class SimSubtasks:
    def __init__(self, official, station, practice):
        sys.path.insert(0, str(official.resolve()))
        from yam_sim import kinematics, scene, spec

        self.scene, self.kinematics, self.spec = scene, kinematics, spec
        self.station, self.practice = station, practice
        self.asset_bank = Path("outputs/official-asset-bank").resolve()
        layout = json.loads((station / "loaded-fixtures.json").read_text())
        self.slots = [1 + row * 4 + column for row, stand in enumerate(layout["screw_stands"])
                      for column in stand.get("occupied_slots", range(4))]

    def catalog(self):
        tasks = [{"id": name, "label": label, "scene": "Captured layout" if captured else "Practice layout",
                  "phases": [{"id": phase, "label": title} for phase, title in phases], "enabled": True}
                 for name, (label, captured, phases) in TASKS.items()]
        tasks[0]["slots"] = self.slots
        tasks[0]["enabled"] = bool(self.slots)
        tasks[0]["reason"] = "The rack is empty." if not self.slots else ""
        tasks[-1]["scene"] = "Nominal-fit practice layout"
        tasks[-1]["retry"] = {"from": "insert", "id": "low_align", "label": "Back off and try a nearby offset"}
        tasks.append({"id": "white_insert", "label": "Fasten the white screws", "enabled": False,
                      "reason": "Thread engagement is pending.", "phases": []})
        return tasks

    def run(self, name, slot, *, on_pose, on_phase, on_end):
        _, captured, _ = TASKS[name]
        station = self.station if captured else self.practice

        def load(filename):
            return json.loads((station / filename).read_text())

        layout = load("loaded-fixtures.json")
        table, cameras = load("table.json"), load("cameras.json")
        if not captured:
            layout["screw_stand_asset"] = "stand2"
        if name in {"brown_pickup", "brown_place"}:
            model, start, goal = build_scene(self.scene, table, cameras, layout, self.asset_bank,
                                             name == "brown_place", pickup_only=name == "brown_pickup")
        else:
            loaded, table_pose = build_loaded_spec(self.scene, table, cameras, layout, self.asset_bank)
            model = compile_contact_model(loaded)

        cls = RackTrial if name == "white_pickup" else PlacementTrial
        trial = cls(model, self.kinematics, self.spec, None, on_phase=on_phase)
        trial.on_pose = on_pose
        try:
            on_pose(trial)
            if name == "white_pickup":
                report = run_slot(trial, table_pose, layout["screw_stands"][(slot - 1) // 4], slot - 1,
                                  layout.get("screw_stand_asset", "stand2"))
                return report["passed"], report.get("failure")
            if name == "brown_pickup":
                return trial.run_pickup(start), None
            if name == "brown_place":
                return trial.run(start, goal), None
            if name == "brass_pickup":
                lift_plate(trial, table_pose, layout)
                return True, None
            return stack(trial, table_pose, layout), None
        finally:
            try:
                on_end(trial)
            finally:
                trial.render.close()
