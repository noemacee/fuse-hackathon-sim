"""Rehearse one RGB-guided electrode placement with physical MuJoCo contact."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.arrange_loaded_fixtures import arrange_fixtures
from tools.run_calibrated_official_sim import register_table, apply_table, apply_cameras, apply_photographed_arm
from yam_starter.contact_trial import observe_open_bore
from yam_starter.core import Failed, Pose, triangulate_pixels
from yam_starter.hex_rgb import observe_round_tip
from yam_starter.rgb_station import mujoco_frame
from yam_starter.screw_pickup import CAP_FACE_RADIUS, has_brown_cap_color, pick_brown_screw


ELECTRODE = "piece_main_electrode_0"
ENCLOSURE = "piece_enclosure_0"
SUPPORT_HEIGHT = .012
ELECTRODE_HEIGHT = .0419
BORE_RADIUS = .01025


def build_loaded_spec(scene, table, calibration, layout, asset_bank):
    spec = scene.build_spec(scene.SceneConfig(layout="bin"))
    base_from_plane = register_table(spec, table, calibration)
    apply_table(spec, table, base_from_plane)
    arrange_fixtures(spec, asset_bank, layout, base_from_plane)
    apply_cameras(spec, calibration)
    apply_photographed_arm(spec)
    return spec, base_from_plane


def compile_contact_model(spec):
    model = spec.compile()
    # Use the same stiffer simulation position servo as the starter contact trial.
    model.actuator_gainprm[:6, 0] *= 3.
    model.actuator_biasprm[:6, 1] *= 3.
    model.actuator_biasprm[:6, 2] *= 1.5
    return model


def build_scene(scene, table, calibration, layout, asset_bank, nominal_fit, *, pickup_only=False):
    spec, base_from_plane = build_loaded_spec(scene, table, calibration, layout, asset_bank)
    start, goal = [(base_from_plane @ np.r_[layout[name], 0., 1.])[:2]
                   for name in ("main_electrode_center_m", "enclosure_center_m")]
    if not pickup_only:
        spec.body(ENCLOSURE).pos[2] += SUPPORT_HEIGHT
        box = mujoco.mjtGeom.mjGEOM_BOX
        # Four pads leave a gap beneath the center bore for the protruding stud.
        for i, (dx, dy) in enumerate(((-.040, -.032), (-.040, .032), (.040, -.032), (.040, .032))):
            spec.worldbody.add_geom(name=f"placement_support_{i}", type=box,
                                    pos=[goal[0]+dx, goal[1]+dy, SUPPORT_HEIGHT/2],
                                    size=[.010, .010, SUPPORT_HEIGHT/2], rgba=[.26, .28, .31, 1.])
        if nominal_fit:
            spec.geom(f"{ELECTRODE}_loaded_thread_contact").size[0] = .010
    return compile_contact_model(spec), start, goal


class PlacementTrial:
    def __init__(self, model, kinematics, arm_spec, video, *, on_pose=None, on_phase=None):
        self.model = model
        self.kin = kinematics
        self.arm = arm_spec
        self.data = mujoco.MjData(model)
        self.data.qpos[:6] = arm_spec.HOME[:6]
        self.data.qpos[6:8] = arm_spec.HOME[6] * arm_spec.FINGER_STROKE
        self.data.ctrl[:7] = arm_spec.HOME
        self.render = mujoco.Renderer(model, 720, 1280)
        self.video = video
        self.events = []
        self.on_pose = on_pose
        self.on_phase = on_phase
        # Approach across the available gap between the enclosure and the disk holder.
        self.down = kinematics.tool_rotation(np.pi/2, np.deg2rad(30.))
        self.pads = {model.geom(name).id for name in ("tip_left_pad", "tip_right_pad")}
        self.electrode = model.body(ELECTRODE).id
        self.enclosure = model.body(ENCLOSURE).id
        self.advance(320)

    def phase(self, name, **metrics):
        self.events.append({"phase": name, **metrics})
        if self.on_phase is None:
            print(json.dumps(self.events[-1]), flush=True)
        else:
            self.on_phase(name, **metrics)

    def advance(self, steps):
        mujoco.mj_step(self.model, self.data, steps)
        if self.video is not None:
            self.render.update_scene(self.data, camera="overview")
            rgb = self.render.render()
            self.video.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if self.on_pose is not None:
            self.on_pose(self)

    def pose(self):
        return self.kin.fk(self.data.qpos[:6])

    def camera(self, role):
        return mujoco_frame(self.model, self.data, self.render, role)

    capture = camera

    def read_pose(self):
        xyz, rot = self.pose()
        return Pose(tuple(xyz), tuple(Rotation.from_matrix(rot).as_quat(scalar_first=True)))

    def move_pose(self, pose):
        return self.move(np.asarray(pose.xyz), rotation=Rotation.from_quat(pose.wxyz, scalar_first=True).as_matrix())

    def set_gripper(self, opened):
        self.grip(.53 if opened else .12)

    def run_pickup(self, start):
        orientation = Rotation.from_matrix(self.down).as_quat(scalar_first=True)
        pick_brown_screw(self, np.r_[start, ELECTRODE_HEIGHT], orientation, self.phase)
        self.advance(360)
        lift = float(self.data.xpos[self.electrode, 2] - ELECTRODE_HEIGHT / 2)
        pads = len(self.pad_contacts())
        self.phase("sim_score", lift_mm=lift*1000, pads_in_contact=pads)
        return lift > .065 and pads == 2

    def move(self, target, *, rotation=None, resolution=.004, verify=.0018, probe=False):
        point, orientation = self.pose()
        rotation = self.down if rotation is None else rotation
        rotations = Rotation.from_matrix([orientation, rotation])
        angle = (rotations[0].inv() * rotations[1]).magnitude()
        n = max(1, int(np.ceil(np.linalg.norm(target-point)/resolution)), int(np.ceil(angle/.045)))
        turn = Slerp([0, 1], rotations)
        seed = self.data.qpos[:6].copy()
        for fraction in np.linspace(0., 1., n+1)[1:]:
            xyz = (1-fraction)*point + fraction*target
            seed, ok = self.kin.ik(xyz, turn(fraction).as_matrix(), seed, max_iters=100)
            if not ok:
                raise Failed(f"No continuous IK near {np.round(xyz, 4).tolist()}")
            self.data.ctrl[:6] = seed
            self.advance(42 if probe else 28)
            if probe and xyz[2] < self.pose()[0][2] - .003:
                self.data.ctrl[:6] = self.data.qpos[:6]
                return False
        self.advance(125)
        error = float(np.linalg.norm(self.pose()[0]-target))
        if error > verify:
            if probe:
                self.data.ctrl[:6] = self.data.qpos[:6]
                return False
            raise Failed(f"Arm missed waypoint {np.round(target, 4).tolist()} by {error*1000:.1f} mm")
        return True

    def grip(self, opening):
        start = float(self.data.ctrl[6])
        for pos in np.linspace(start, opening, 20)[1:]:
            self.data.ctrl[6] = pos
            self.advance(14)
        self.advance(100)

    def pad_contacts(self, part=None):
        part = self.electrode if part is None else part
        return {int(a) for contact in self.data.contact for a, b in (contact.geom, contact.geom[::-1])
                if a in self.pads and self.model.geom_bodyid[b] == part}

    def score(self):
        part = self.data.xpos[self.electrode]
        housing = self.data.xpos[self.enclosure]
        axis = self.data.xmat[self.electrode].reshape(3, 3)[:, 2]
        tip = part + axis * ELECTRODE_HEIGHT / 2
        throat = housing[2] - .021255 + .01905
        contacts = set()
        for contact in self.data.contact:
            first, second = contact.geom
            for item, support in ((first, second), (second, first)):
                if self.model.geom_bodyid[item] == self.electrode:
                    name = self.model.body(self.model.geom_bodyid[support]).name
                    contacts.add(name if name != "world" else self.model.geom(support).name)
        return {"xy_error_mm": float(np.linalg.norm(part[:2]-housing[:2])*1000),
                "bore_entry_mm": float((throat-tip[2])*1000), "tilt_deg": float(np.rad2deg(np.arccos(np.clip(-axis[2],-1,1)))),
                "contacts_after_release": sorted(contacts)}

    def verify_rgb(self, nominal, bore):
        self.move(np.r_[nominal + [.045, -.065], .177])
        frames = [self.camera(role) for role in ("top", "wrist")]
        # The cap lies near the enclosing lip after insertion. Fit its image in both views.
        prior = np.r_[bore, SUPPORT_HEIGHT + .032]
        observations = [observe_round_tip(frame, prior, radius_m=CAP_FACE_RADIUS, estimate_height=True,
                                          search_m=.006, grid_step_m=.00075) for frame in frames]
        if not all(has_brown_cap_color(frame, cap.pixel) for frame, cap in zip(frames, observations, strict=True)):
            raise Failed("RGB did not identify the brown screw cap in the center hole")
        point = triangulate_pixels(frames, [cap.pixel for cap in observations], max_ray_gap=.006)
        if point is None or np.linalg.norm(point[:2] - bore) > .006 or abs(point[2] - prior[2]) > .006:
            raise Failed("Top and wrist RGB did not agree on the cap pose inside the enclosure")
        return point

    def insert(self, bore, held_offset):
        hover_z = SUPPORT_HEIGHT + .072
        depth_z = SUPPORT_HEIGHT + .043
        offsets = np.array([(0, 0), (1, 0), (2, 0), (-1, 0), (0, 1), (0, -1),
                            (1, 1), (1, -1), (2, 1), (2, -1), (-1, 1), (-1, -1)], dtype=float) * .0009
        first = bore - np.clip(held_offset, -.0008, .0008)
        self.move(np.r_[first, hover_z])
        tracking_offset = np.clip(first - self.pose()[0][:2], -.0015, .0015)
        candidates = np.vstack((first, bore + tracking_offset + offsets))
        for i, xy in enumerate(candidates):
            if i:
                self.phase("low_align", retry=i)
                self.move(np.r_[xy, hover_z])
            self.phase("insert")
            if self.move(np.r_[xy, depth_z], resolution=.001, verify=.0016, probe=True):
                return xy
            above = np.r_[self.pose()[0][:2], hover_z]
            self.move(above)
        raise Failed("The rim blocked the bounded insertion search")

    def run(self, start, goal):
        expected = np.r_[goal, SUPPORT_HEIGHT + .01905]
        bore = observe_open_bore(self.capture("top"), expected, radius_m=BORE_RADIUS, clear_center=True)
        self.phase("bore_open", bore_m=bore.tolist())
        orientation = Rotation.from_matrix(self.down).as_quat(scalar_first=True)
        pick_brown_screw(self, np.r_[start, ELECTRODE_HEIGHT], orientation, self.phase)
        tcp = self.pose()[0]
        held = observe_round_tip(self.capture("wrist"), tcp + [0., 0., .006], radius_m=CAP_FACE_RADIUS,
                                 search_m=.004, grid_step_m=.00025)
        held_offset = held.center[:2] - tcp[:2]
        self.phase("align")
        self.move(np.r_[bore[:2], tcp[2]])
        release_xy = self.insert(bore[:2], held_offset)
        self.phase("release")
        self.set_gripper(True)
        self.move(np.r_[release_xy, .145])
        self.phase("rgb_verify")
        measured_cap = self.verify_rgb(goal, bore[:2])
        self.phase("rgb_verify", verified=True, cap_m=measured_cap.tolist())
        score = self.score()
        pads = len(self.pad_contacts())
        self.phase("sim_score", **score, pads_in_contact=pads)
        return (score["xy_error_mm"] < 2. and score["bore_entry_mm"] > 6. and score["tilt_deg"] < 4.
                and ENCLOSURE in score["contacts_after_release"] and pads == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_sim", type=Path)
    parser.add_argument("--asset-bank", type=Path, default=Path("outputs/official-asset-bank"))
    parser.add_argument("--station", type=Path, default=Path("event-assets/fuse-station"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--nominal-fit", action="store_true", help="Use Fuse CAD's 20 mm thread collision diameter")
    parser.add_argument("--pickup-only", action="store_true", help="Pick and hold the brown screw with RGB verification")
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_sim.resolve()))
    from yam_sim import scene, kinematics, spec

    report = {"passed": False, "thread_collision_diameter_mm": 20. if args.nominal_fit and not args.pickup_only else 20.9,
              "center_bore_diameter_mm": 20.5}
    if not (args.nominal_fit or args.pickup_only):
        report["failure"] = "Estimated thread diameter exceeds the measured bore by 0.4 mm"
    else:
        load = lambda filename: json.loads((args.station / filename).read_text())
        model, start, goal = build_scene(scene, load("table.json"), load("cameras.json"), load("loaded-fixtures.json"),
                                         args.asset_bank.resolve(), args.nominal_fit, pickup_only=args.pickup_only)
        video = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), 20., (1280, 720)) if args.video else None
        if video is not None and not video.isOpened():
            raise OSError(f"Could not open {args.video} for video output")
        trial = PlacementTrial(model, kinematics, spec, video)
        try:
            report["passed"] = trial.run_pickup(start) if args.pickup_only else trial.run(start, goal)
        except Failed as exc:
            report["failure"] = str(exc)
        finally:
            report["events"] = trial.events
            trial.render.close()
            if video is not None:
                video.release()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
