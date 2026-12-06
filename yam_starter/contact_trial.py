"""Actuator-driven YAM tie-rod pickup, insertion and recovery."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
from time import perf_counter
from xml.etree.ElementTree import SubElement, fromstring, tostring

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .calibration import fixture_fit, image_to_plane
from .contact_search import contact_spiral
from .core import Bounds, Failed, Runner, depth_at_pixels, triangulate_pixels
from .fuse_workcell import (
    DOWN, FIXTURE_FASTENERS, FIXTURE_FASTENER_RADIUS, PROFILES, TABLE, UP, YamRehearsal,
    as_calibration, build_scene, locate_fixture_circle, project,
    recipe, seat_target, xyz, yaw,
)
from .hex_rgb import HEX_PERIOD, observe_hex_head, observe_round_tip
from .rgb_station import mujoco_renderers

ROD = "tie_rod_01"
BORE_Z = TABLE + .0014 * 97.5
BORE_RADIUS = .0014 * 4.7
STANDOFF = .023
JAM_OFFSET = np.array((.008, 0., 0.))
FINE_ALIGNMENT_OFFSET = np.array((-.0022, 0., 0.))
Y_ALIGNMENT_OFFSET = np.array((0., .0022, 0.))
DIAGONAL_ALIGNMENT_OFFSET = np.array((.00212, .00212, 0.))
FORCE_TRIGGER_N = .35
MATE_FORCE_TRIGGER_N = .55
FORCE_ABORT_N = 10.0
GRIP_COMMAND = -.004
TRANSFER_Z = TABLE + .31
HEX_RADIUS_M = .0098
HEAD_FACE_HEIGHT_M = .1274
RACK_INSPECTION_YAW = np.deg2rad(15.)
PREGRASP_CLEARANCE_M = .012
JAW_AXIS_IN_TOOL = np.array([0., 1., 0.])
HELD_HEAD_BELOW_TCP_M = .004
GRIP_CHECK_LIFT_M = .012
MAX_LIFT_SLIP_M = .0035
MAX_LIFT_TWIST_RAD = np.deg2rad(6.)
BORE_ENTRY_M = .007
SEARCH_LIFT_M = .005
SEARCH_STEP_M = .001
LOCAL_ALIGNMENT_RANGE_M = .003
RETRY_CLEARANCE_M = .010
GRID_RADIUS_M = .003
GRID_SPACING_M = .001
GRID_POSE_TOLERANCE_M = .00022
PROBE_MAX_TRACKING_ERROR_M = .001
REINSPECTION_RANGE_M = .0045
ALIGNMENT_RECIPES = ("guarded", "probe_grid", "force_spiral", "auto")
CONTACT_RECOVERY_OPERATIONS = {
    "withdraw_axially": "Unload along the current axis. Check that the rod is still gripped and contact cleared.",
    "verify_open_bore_rgb": "Find the same assigned hole and confirm it is empty using fresh top RGB.",
    "verify_held_rod_rgb": "Detect the held rod end in fresh wrist RGB and check the grip again.",
    "confirm_bore_from_side": "Move to a checked clear side pose and verify the same open bore again.",
    "return_to_approach": "Return above the verified bore for the existing guarded insertion skill.",
}
STANDARD_WITHDRAWAL = ["withdraw_axially", "verify_open_bore_rgb", "return_to_approach"]


@dataclass(frozen=True)
class RodInsertion:
    rod: str
    matching_rod: str
    tip_radius_m: float
    tip_height_m: float
    grasp_tcp_height_m: float
    bore_radius_m: float
    bore_height_m: float = BORE_Z
    round_tip: bool = False
    inspection_yaw_deg: float = 15.
    release_tcp_clearance_m: float = 0.
    max_axial_grip_shift_m: float = MAX_LIFT_SLIP_M
    max_bore_core_ratio: float | None = None
    pickup_lift_m: float | None = None


CONTACT_RODS = {
    ROD: RodInsertion(ROD, "tie_rod_02", HEX_RADIUS_M, HEAD_FACE_HEIGHT_M, .1288, BORE_RADIUS),
    "tie_rod_05": RodInsertion("tie_rod_05", "tie_rod_06", .0049, .1274, .1148, .0119,
                              round_tip=True, inspection_yaw_deg=-172., release_tcp_clearance_m=.014,
                              max_axial_grip_shift_m=.005),
}
RECOVERY_ROD = replace(CONTACT_RODS[ROD], grasp_tcp_height_m=.1268)
ROD_SEQUENCE = tuple(f"tie_rod_{index:02d}" for index in range(1, 9))
for index, name in enumerate(ROD_SEQUENCE):
    if name not in CONTACT_RODS:
        template = CONTACT_RODS[ROD_SEQUENCE[0 if index < 4 else 4]]
        CONTACT_RODS[name] = replace(template, rod=name, matching_rod=template.rod)
SEQUENCE_RODS = {
    name: replace(CONTACT_RODS[name], inspection_yaw_deg=angle)
    for name, angle in zip(ROD_SEQUENCE, (30., 15., 15., 15., -172., -180., -110., -120.), strict=True)
}


def heading(axis):
    return float(np.arctan2(axis[1], axis[0]))


def angular_difference(angle, reference, period):
    return (angle - reference + period / 2) % period - period / 2


def flat_grasp_orientation(hex_yaw, inspection_yaw=RACK_INSPECTION_YAW):
    flat_heading = hex_yaw + HEX_PERIOD / 2
    jaw_heading_at_zero_yaw = heading(DOWN.apply(JAW_AXIS_IN_TOOL))
    turn = angular_difference(flat_heading - jaw_heading_at_zero_yaw, inspection_yaw, HEX_PERIOD)
    return yaw(inspection_yaw + turn) * DOWN, turn


def motion_waypoints(measured, target, orient, step_m):
    start = np.asarray(measured.xyz)
    start_rotation = Rotation.from_quat(measured.wxyz, scalar_first=True)
    distance = np.linalg.norm(target - start)
    angle = (start_rotation.inv() * orient).magnitude()
    count = max(1, int(np.ceil(distance / step_m)), int(np.ceil(angle / .065)))
    rotate = Slerp([0., 1.], Rotation.concatenate([start_rotation, orient]))
    return zip(np.linspace(start, target, count + 1)[1:], rotate(np.arange(1, count + 1) / count), strict=True)


def tune_contact_gripper(root, pad_friction=None):
    root.find(".//actuator/position[@name='gripper']").set("kp", "3500")
    root.find(".//equality/joint[@joint1='left_finger']").set("solref", ".006 1")
    for name in ("left_pad", "right_pad"):
        pad = root.find(f".//geom[@name='{name}']")
        pad.attrib.update(friction="1.3 .012 .001" if pad_friction is None else xyz(pad_friction), solref=".006 1")


def contact_scene(profile, rack_yaw_offset_deg=0., *, config=CONTACT_RODS[ROD], occupied_bore=False, pad_friction=None,
                  sequence=False, obstruction_m=0.):
    xml, assets = build_scene(profile)
    root = fromstring(xml)
    tune_contact_gripper(root, pad_friction)
    world = root.find("worldbody")
    rotation = yaw(np.deg2rad(profile.yaw_deg))
    parts = recipe()
    selected = next(part for part in parts if part["name"] == config.rod)
    if obstruction_m:
        seat = rotation.apply(selected["target"]) + [*profile.xy, 0.]
        SubElement(world, "geom", name="seat_obstruction", type="cylinder",
                   pos=xyz(seat + .5 * obstruction_m * UP), size=xyz([.0049, .5 * obstruction_m]),
                   rgba=".22 .27 .31 1", conaffinity="3")
    active_rods = set(ROD_SEQUENCE) if sequence else {config.rod}
    for index, part in enumerate(parts):
        name = part["name"]
        body = world.find(f"./body[@name='{name}']")
        occupies_bore = occupied_bore and name == config.matching_rod
        if name == config.rod and rack_yaw_offset_deg:
            staged = Rotation.from_quat(part["quaternion"], scalar_first=True)
            body.set("quat", xyz((yaw(np.deg2rad(rack_yaw_offset_deg)) * staged).as_quat(scalar_first=True)))
        if name not in active_rods:
            body.remove(body.find("freejoint"))
        if index < 5:
            target = rotation.apply(part["target"]) + [*profile.xy, 0.]
            body.set("pos", xyz(target))
            body.set("quat", xyz((rotation * yaw(part["yaw"])).as_quat(scalar_first=True)))
        if occupies_bore:
            seat = rotation.apply(selected["target"]) + [*profile.xy, 0.]
            body.set("pos", xyz(seat))
    return tostring(root, encoding="unicode"), assets


class ContactStation(YamRehearsal):
    def __init__(self, *args, config, profile, **kwargs):
        super().__init__(*args, **kwargs)
        self.select_rod(config)
        self.sim_profile = profile
        self.pad_geoms = {self.model.geom(name).id for name in ("left_pad", "right_pad")}
        self.jaw_bodies = {self.model.body(name).id for name in ("left_finger", "right_finger", "left_pad", "right_pad")}
        self.carrying_rod = False
        self.data.ctrl[:6] = self.data.qpos[:6]
        self.data.ctrl[6] = .024
        self.data.qpos[6:8] = .024

    def calibrate(self):
        start = perf_counter()
        top = self.capture("top")
        reference, measured = [], []
        for center in FIXTURE_FASTENERS:
            try:
                found = locate_fixture_circle(top, center, FIXTURE_FASTENER_RADIUS)
            except Failed:
                continue
            reference.append(center[:2])
            measured.append(found[:2])
        if len(measured) < 3:
            raise Failed("Fixture registration needs three visible fasteners")
        fit = fixture_fit(reference, measured)
        if fit.rms_m > .0015:
            raise Failed("Fixture fastener fit exceeds 1.5 mm")
        return fit, perf_counter() - start

    def start_above_rack(self, tool, orient):
        joints = self.find_ik(tool, orient)
        if joints is None:
            raise Failed("The rack approach is outside YAM reach")
        self.data.qpos[:6] = joints
        self.data.ctrl[:6] = joints
        self.physics(140)

    def select_rod(self, config):
        self.config = config
        self.rod_id = self.model.body(config.rod).id

    def score_rod(self, part):
        profile = self.sim_profile
        actual_slot = yaw(np.deg2rad(profile.yaw_deg)).apply(part["target"]) + [*profile.xy, 0.]
        body_id = self.model.body(part["name"]).id
        delta = self.data.xpos[body_id] - actual_slot
        axis = self.data.xmat[body_id].reshape(3, 3)[:, 2]
        return {"position_delta_mm": (1000. * delta).tolist(),
                "tilt_deg": float(np.rad2deg(np.arccos(np.clip(axis[2], -1., 1.))))}

    def go_to_rack(self, part):
        point, orient = rack_inspection(part, self.config)
        if self.can_drive(point, orient):
            self.drive(point, orient)
            return
        joints = self.data.qpos[:6].copy()
        goals = list(self.ik_goals(point, orient))
        for goal in goals:
            if self.sweep(joints, goal) is None:
                self.drive_rack_joints(joints, goal)
                return
        for intermediate in (np.array([0., 1.047, 1.047, 0., 0., 0.]),
                             np.array([0., 1.9, 1.7, 0., 0., 0.])):
            if self.sweep(joints, intermediate) is not None:
                continue
            for goal in goals:
                if self.sweep(intermediate, goal) is None:
                    self.drive_rack_joints(joints, intermediate)
                    self.drive_rack_joints(self.data.qpos[:6].copy(), goal)
                    return
        raise Failed("No clear motion to the next rack inspection pose")

    def drive_rack_joints(self, start, goal):
        for target in self.joint_samples(start, goal)[1:]:
            self.data.ctrl[:6] = target
            self.physics(24)
            self.publish_contact_pose()
        self.physics(105)
        if np.max(np.abs(self.data.qpos[:6] - goal)) > .03:
            raise Failed("The arm did not settle at the rack inspection pose")

    def pick_from_rack(self, tool, orient, hex_yaw):
        self.drive(tool, orient, position_tolerance=GRID_POSE_TOLERANCE_M)
        observed = Rotation.from_quat(self.read_pose().wxyz, scalar_first=True)
        jaw_heading = heading(observed.apply(JAW_AXIS_IN_TOOL))
        flat_error = None if hex_yaw is None else angular_difference(jaw_heading, hex_yaw + HEX_PERIOD / 2, HEX_PERIOD)
        if flat_error is not None and abs(flat_error) > np.deg2rad(4.):
            raise Failed("The jaws did not reach the observed hex-flat angle")
        self.move_jaws(GRIP_COMMAND)
        if not self.gripping_rod():
            raise Failed("Both pads must grip the rod before lifting")
        self.carrying_rod = True
        before = head_in_tool(self)
        closure_twist = None
        if hex_yaw is not None and before[2] == "full_outline":
            head_yaw = before[1] + heading(observed.apply([1., 0., 0.]))
            closure_twist = abs(angular_difference(head_yaw, hex_yaw, HEX_PERIOD))
            if closure_twist > MAX_LIFT_TWIST_RAD:
                raise Failed("The rod twisted as the jaws closed")
        check_z = max(tool[2], self.read_pose().xyz[2]) + GRIP_CHECK_LIFT_M
        def lift_to(z):
            self.drive(np.r_[tool[:2], z], orient)
            if not self.gripping_rod() or self.forces()[0] > FORCE_TRIGGER_N:
                raise Failed("The rod did not lift clear of the rack")
            return check_grip_motion(before, head_in_tool(self), self.config)

        drift, twist = lift_to(check_z)
        transfer_z = TRANSFER_Z if self.config.pickup_lift_m is None else tool[2] + self.config.pickup_lift_m
        lift_drift, lift_twist = lift_to(transfer_z)
        return {"jaw_flat_error_deg": None if flat_error is None else float(np.rad2deg(flat_error)),
                "lift_mm": 1000. * GRIP_CHECK_LIFT_M,
                "head_shift_mm": 1000. * drift, "twist_deg": twist,
                "closure_twist_deg": None if closure_twist is None else float(np.rad2deg(closure_twist)),
                "transfer_height_head_shift_mm": 1000. * lift_drift, "transfer_height_twist_deg": lift_twist,
                "total_lift_mm": float(1000. * (transfer_z - tool[2]))}

    def transfer_orientation(self, above_bore, approach, insertion_z):
        """Find the least-turn straight transfer with a reachable vertical insertion."""
        start = self.read_pose()
        current = Rotation.from_quat(start.wxyz, scalar_first=True)
        heading_now = heading(current.apply([1., 0., 0.]))
        start_joints = self.data.qpos[:6].copy()
        for angle in range(181):
            for turn in ((angle,) if angle in (0, 180) else (angle, -angle)):
                orient = yaw(heading_now + np.deg2rad(turn)) * DOWN
                q = self.preview_motion(start, above_bore, orient, start_joints)
                if q is None:
                    continue
                goal = self.solve(approach, orient, q)
                if goal is not None and not self.sweep(q, goal, contacted_part=self.rod_id):
                    insertion = np.r_[approach[:2], insertion_z]
                    if self.solve(insertion, orient, goal) is not None and self.retry_clearance(approach, orient, goal):
                        return orient, float(np.rad2deg((current.inv() * orient).magnitude()))
        raise Failed("No reachable transfer orientation can approach and enter the bore")

    def retry_clearance(self, approach, orient, joints):
        # Keep room to unload an off-center rod and inspect again before changing wrist orientation.
        for direction in ((1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.)):
            offset = RETRY_CLEARANCE_M * np.array(direction)
            side = self.solve(approach + offset, orient, joints)
            if side is None or self.sweep(joints, side, contacted_part=self.rod_id):
                return False
            lifted = self.solve(approach + offset + STANDOFF * UP, orient, side)
            if lifted is None or self.sweep(side, lifted, contacted_part=self.rod_id):
                return False
        return True

    def preview_motion(self, start, target, orient, joints):
        for point, rotation in motion_waypoints(start, target, orient, .006):
            goal = self.solve(point, rotation, joints)
            if goal is None or self.sweep(joints, goal, contacted_part=self.rod_id):
                return None
            joints = goal
        return joints

    def can_drive(self, target, orient):
        return self.preview_motion(self.read_pose(), target, orient, self.data.qpos[:6]) is not None

    def gripping_rod(self):
        touching = set()
        force = np.zeros(6)
        for i, contact in enumerate(self.data.contact[:self.data.ncon]):
            for pad, other in (contact.geom, contact.geom[::-1]):
                if pad in self.pad_geoms and self.model.geom_bodyid[other] == self.rod_id:
                    self.mj.mj_contactForce(self.model, self.data, i, force)
                    if force[0] > .1:
                        touching.add(pad)
        return touching == self.pad_geoms

    def rod_fingertip_contact(self, ga, gb):
        bodies = self.model.geom_bodyid
        return ((bodies[ga] == self.rod_id and gb in self.fingertip_geoms)
                or (bodies[gb] == self.rod_id and ga in self.fingertip_geoms))

    def blocking_contacts(self, data, contacted_part=None):
        for hit in super().blocking_contacts(data, contacted_part):
            # The scratch sweep keeps the rod at its current pose while the real grasp moves with the jaws.
            _, _, a, b, _ = hit
            if self.carrying_rod and ((a == self.rod_id and b in self.jaw_bodies)
                                      or (b == self.rod_id and a in self.jaw_bodies)):
                continue
            if self.rod_fingertip_contact(*hit[:2]):
                continue
            yield hit

    def forces(self):
        force = np.zeros(6)
        rod_force = 0.
        rod_axial = 0.
        other_force = 0.
        body = None
        for i, contact in enumerate(self.data.contact[:self.data.ncon]):
            a, b = [int(self.model.geom_bodyid[g]) for g in contact.geom]
            if self.rod_id not in (a, b) and not (a in self.robot_bodies or b in self.robot_bodies):
                continue
            if self.rod_fingertip_contact(*contact.geom):
                continue
            self.mj.mj_contactForce(self.model, self.data, i, force)
            if self.rod_id in (a, b) and not (a in self.robot_bodies or b in self.robot_bodies):
                sign = 1. if b == self.rod_id else -1.
                contact_axes = contact.frame.reshape(3, 3)
                rod_axial += sign * np.dot(force[:3], contact_axes[:, 2])
                if force[0] > rod_force:
                    rod_force = float(force[0])
                    receiver = b if a == self.rod_id else a
                    geom = int(contact.geom[1] if a == self.rod_id else contact.geom[0])
                    body = self.model.body(receiver).name or self.model.geom(geom).name or "fixture"
            else:
                other_force = max(other_force, float(force[0]))
        return max(0., float(rod_axial)), body, other_force

    def physics(self, ticks, stop_force=None):
        peak = 0.
        struck = None
        for _ in range(ticks):
            self.mj.mj_step(self.model, self.data)
            normal, body, other = self.forces()
            if other > 4.:
                self.data.ctrl[:6] = self.data.qpos[:6]
                raise Failed(f"Unexpected arm or camera contact ({other:.1f} N)")
            if stop_force is not None and normal > FORCE_ABORT_N:
                self.data.ctrl[:6] = self.data.qpos[:6]
                raise Failed(f"Rod contact exceeded the trial limit ({normal:.1f} N)")
            if normal > peak:
                peak, struck = normal, body
            if stop_force is not None and normal >= stop_force:
                self.data.ctrl[:6] = self.data.qpos[:6]
                break
        return peak, struck

    def drive(self, target, orient, *, insertion=False, on_sample=None, entry_z=None, position_tolerance=.0014):
        """Drive real model actuators. Only the insertion segment permits rim contact."""
        target = np.asarray(target)
        waypoints = motion_waypoints(self.read_pose(), target, orient, .0006 if insertion else .006)

        peak, struck = 0., None

        def advance(ticks):
            nonlocal peak, struck
            limit = None
            if insertion:
                entered = entry_z is not None and self.data.site_xpos[self.site, 2] <= entry_z
                limit = MATE_FORCE_TRIGGER_N if entered else FORCE_TRIGGER_N
            force, body = self.physics(ticks, limit)
            if on_sample is not None:
                on_sample(float(self.data.site_xpos[self.site, 2]))
            if force > peak:
                peak, struck = force, body
            return limit is not None and force >= limit

        for index, (point, rotation) in enumerate(waypoints, 1):
            goal = self.solve(point, rotation, self.data.ctrl[:6], position_tolerance=position_tolerance)
            if goal is None:
                raise Failed(f"YAM actuator target unreachable at {point.round(3).tolist()}")
            if not insertion and self.sweep(self.data.qpos[:6].copy(), goal, contacted_part=self.rod_id):
                raise Failed("Free-space or withdrawal path blocked")
            self.data.ctrl[:6] = goal
            hit = advance(13 if insertion else 24)
            if not insertion or index % 8 == 0 or hit:
                self.publish_contact_pose()
            if hit:
                return "contact", peak, struck
        if advance(54 if insertion else 105):
            return "contact", peak, struck
        xyz_now = np.asarray(self.read_pose().xyz)
        if np.linalg.norm(xyz_now - target) > (.004 if insertion else .006):
            if insertion:
                return "stalled", peak, struck
            raise Failed(f"Arm did not reach the clear pose ({1000*np.linalg.norm(xyz_now-target):.1f} mm)")
        return "reached", peak, struck

    def move_jaws(self, opening):
        if opening > GRIP_COMMAND:
            self.carrying_rod = False
        self.data.ctrl[6] = opening
        for _ in range(5):
            self.physics(19)
            self.publish_contact_pose()

    def fine_contact_step(self, target, orient):
        joints = self.solve(target, orient, self.data.ctrl[:6], position_tolerance=.00012)
        if joints is None:
            raise Failed("Low-level alignment target is unreachable")
        self.data.ctrl[:6] = joints
        peak, _ = self.physics(12, stop_force=1.5)
        return peak

    def publish_contact_pose(self):
        if self.on_pose is not None:
            self.on_pose(self)


def rack_inspection(part, config):
    source = np.asarray(part["source"])
    angle = np.deg2rad(config.inspection_yaw_deg)
    offset = yaw(angle - RACK_INSPECTION_YAW).apply([0., .055, 0.])
    return np.r_[(source + offset)[:2], TRANSFER_Z], yaw(angle) * DOWN


@contextmanager
def open_contact_trial(profile="nominal", *, depth=False, on_pose=None, rack_yaw_offset_deg=0.,
                       occupied_bore=False, pad_friction=None, config=CONTACT_RODS[ROD], sequence=False,
                       obstruction_m=0., calibration=None):
    profile = PROFILES[profile]
    xml, assets = contact_scene(profile, rack_yaw_offset_deg, config=config, occupied_bore=occupied_bore,
                                pad_friction=pad_friction, sequence=sequence, obstruction_m=obstruction_m)
    if calibration is not None:
        root = fromstring(xml)
        calibration.apply_to_yam(root)
        xml = tostring(root, encoding="unicode")
    part = next(part for part in recipe() if part["name"] == config.rod)
    with open_contact_scene(xml, assets, profile, config, part, depth=depth, on_pose=on_pose) as station:
        yield station


@contextmanager
def open_contact_scene(xml, assets, profile, config, part, *, depth=False, on_pose=None, station_type=ContactStation):
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml, assets)
    # Tune the simulation's position servo for this slow Cartesian trial.
    model.actuator_gainprm[:6, 0] *= 3.
    model.actuator_biasprm[:6, 1] *= 3.
    model.actuator_biasprm[:6, 2] *= 1.5
    with mujoco_renderers(model) as renderer:
        station = station_type(mujoco, model, mujoco.MjData(model), renderer, config=config, profile=profile, depth=depth)
        station.start_above_rack(*rack_inspection(part, config))
        station.on_pose = on_pose
        yield station


def observe_open_bore(frame, prior, *, radius_m=BORE_RADIUS, clear_center=False, max_core_ratio=None):
    center = project(frame, prior)
    edge = project(frame, prior + [radius_m, 0, 0])
    if center is None or edge is None:
        raise Failed("Requested bore is outside the top view")
    radius = float(np.linalg.norm(edge - center))
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    u0, v0 = np.rint(center).astype(int)
    if clear_center or max_core_ratio is not None:
        core = int(max(1., .20 * radius))
        if not (core <= u0 < gray.shape[1] - core and core <= v0 < gray.shape[0] - core):
            raise Failed("Requested bore center is outside the top view")
        # Keep the center sampler on the registered axis even when searching for the rim.
        center_level = float(np.median(gray[v0-core:v0+core+1, u0-core:u0+core+1]))
        if max_core_ratio is None and center_level > 110:
            raise Failed("RGB could not confirm an open bore at the requested slot")
    n = int(np.ceil(radius * 2.5))
    ys, xs = np.ogrid[-n:n+1, -n:n+1]
    r = np.hypot(xs, ys)
    best = None
    scores = {}
    for v in np.arange(v0 - n // 2, v0 + n // 2 + 1):
        for u in np.arange(u0 - n // 2, u0 + n // 2 + 1):
            if np.linalg.norm(np.array((u, v)) - center) > .65 * radius:
                continue
            if u - n < 0 or v - n < 0 or u + n >= gray.shape[1] or v + n >= gray.shape[0]:
                continue
            sample = gray[v-n:v+n+1, u-n:u+n+1]
            inner = float(np.median(sample[r <= .7 * radius]))
            rim = float(np.median(sample[(r >= 1.12 * radius) & (r <= 1.5 * radius)]))
            neighborhood = float(np.mean(sample[r <= .9 * radius]))
            if rim - inner < 30:
                continue
            if max_core_ratio is None and inner > 120:
                continue
            if max_core_ratio is not None and center_level > max_core_ratio * rim:
                continue
            score = rim - neighborhood - 3. * np.linalg.norm(np.array((u, v)) - center)
            scores[u, v] = score
            if best is None or score > best[0]:
                best = score, (u, v)
    if best is None:
        raise Failed("RGB could not confirm an open bore at the requested slot")
    if not clear_center or max_core_ratio is not None:
        return image_to_plane(frame, best[1], prior[2])
    peak, (u, v) = best
    # Interpolate the local peak before projecting a small bore back into the workcell.
    pixel = np.array((u, v), dtype=float)
    for axis, (du, dv) in enumerate(((1, 0), (0, 1))):
        before = scores.get((u - du, v - dv), peak)
        after = scores.get((u + du, v + dv), peak)
        curvature = before - 2. * peak + after
        if curvature < 0. and before < peak and after < peak:
            pixel[axis] += .5 * (before - after) / curvature
    return image_to_plane(frame, pixel, prior[2])


def observe_assigned_bore(station, prior):
    config = station.config
    return observe_open_bore(station.capture("top"), prior, radius_m=config.bore_radius_m,
                             clear_center=config.round_tip, max_core_ratio=config.max_bore_core_ratio)


def recheck_open_bore(station, prior, mouth, retreat_z, orient):
    candidates = (None, (-.075, .115), (.075, .115), (-.075, -.085), (.075, -.085))
    for offset in candidates:
        if offset is not None:
            inspect = np.r_[mouth[:2] + offset, retreat_z]
            if not station.can_drive(inspect, orient):
                continue
            station.drive(inspect, orient)
        try:
            return observe_assigned_bore(station, prior)
        except Failed:
            continue
    raise Failed("RGB could not confirm an open bore after withdrawal")


def measure_held_head(station, frame=None):
    pose = station.read_pose()
    tcp = np.asarray(pose.xyz)
    frame = station.capture("wrist") if frame is None else frame
    config = station.config
    if config.round_tip:
        observation = observe_round_tip(frame, tcp + (config.tip_height_m - config.grasp_tcp_height_m) * UP,
                                        radius_m=config.tip_radius_m, estimate_height=True)
    else:
        wrist_rotation = Rotation.from_quat(pose.wxyz, scalar_first=True)
        jaw_heading = heading(wrist_rotation.apply(JAW_AXIS_IN_TOOL))
        observation = observe_hex_head(frame, tcp - HELD_HEAD_BELOW_TCP_M * UP,
                                       radius_m=config.tip_radius_m, estimate_height=True,
                                       yaw_hint_rad=jaw_heading - HEX_PERIOD / 2)
    return tcp, observation


def head_in_tool(station):
    pose = station.read_pose()
    rotation = Rotation.from_quat(pose.wxyz, scalar_first=True)
    frame = station.capture("wrist")
    tcp, head = measure_held_head(station, frame)
    # Use the same jaw-relative image plane before and after lifting. Scale fits can change as the rack leaves view.
    if head.yaw_rad is None:
        return rotation.inv().apply(head.center - tcp), None, head.fit
    projected = image_to_plane(frame, head.pixel, tcp[2] - HELD_HEAD_BELOW_TCP_M)
    return rotation.inv().apply(projected - tcp), head.yaw_rad - heading(rotation.apply([1., 0., 0.])), head.fit


def check_grip_motion(before, after, config):
    shift = after[0] - before[0]
    drift = float(np.linalg.norm(shift))
    slipped = (np.linalg.norm(shift[:2]) > MAX_LIFT_SLIP_M or abs(shift[2]) > config.max_axial_grip_shift_m
               if config.round_tip else drift > MAX_LIFT_SLIP_M)
    twist = None
    if before[2] == after[2] == "full_outline":
        twist = abs(angular_difference(after[1], before[1], HEX_PERIOD))
    if slipped or (twist is not None and twist > MAX_LIFT_TWIST_RAD):
        raise Failed(f"The rod slipped or twisted during the grip check ({1000. * drift:.1f} mm measured shift)")
    return drift, None if twist is None else float(np.rad2deg(twist))


def align_wrist_view(station, target, orient, on_estimate, tcp, head, bore):
    command = start = tcp[:2]
    config = station.config
    for index in range(3):
        # Drop the observed head along the known insertion axis to the bore plane.
        error = bore[:2] - head.center[:2]
        on_estimate({"center_m": head.center.tolist(), "fit": head.fit,
                     "wrist_residual_mm": (1000. * error).tolist()}, head.center - tcp)
        if np.linalg.norm(bore[:2] - target[:2]) > REINSPECTION_RANGE_M or not station.gripping_rod():
            raise Failed("Wrist alignment could not confirm the assigned bore and retained grip")
        if index == 2 or np.linalg.norm(error) < .0005:
            if np.linalg.norm(error) > .0015:
                raise Failed("Wrist alignment did not converge at the clear hover")
            return command, config.tip_height_m + tcp[2] - head.center[2]
        command = command + error
        if np.linalg.norm(command - start) > REINSPECTION_RANGE_M:
            raise Failed("Wrist alignment left its local search range")
        station.drive(np.r_[command, tcp[2]], orient, position_tolerance=GRID_POSE_TOLERANCE_M)
        frame = station.capture("wrist")
        bore = observe_open_bore(frame, target, radius_m=config.bore_radius_m)
        tcp, head = measure_held_head(station, frame)


def high_align(station, target, orient, seat_z, on_estimate, *, open_bore, revalidate_grip=False, wrist_servo=False):
    config = station.config
    station.drive(target + STANDOFF * UP + config.grasp_tcp_height_m * UP, orient)
    if revalidate_grip and not station.gripping_rod():
        raise Failed("The rod lost pad contact before insertion retry")
    centered = np.linalg.norm(target[:2] - open_bore[:2]) < .0005
    frame = station.capture("wrist") if wrist_servo and centered else None
    try:
        tcp, observation = measure_held_head(station, frame)
    except Failed as exc:
        if not revalidate_grip:
            raise
        raise Failed(f"Could not verify the held rod before insertion retry: {exc}") from exc
    if frame is not None:
        bore = observe_open_bore(frame, target, radius_m=config.bore_radius_m)
        if np.linalg.norm(bore[:2] - open_bore[:2]) > .001:
            centered_xy, tcp_to_tip = align_wrist_view(station, target, orient, on_estimate, tcp, observation, bore)
            release_z = max(seat_z + tcp_to_tip + .0015, target[2] + config.release_tcp_clearance_m)
            return np.r_[centered_xy, release_z], target[2] + tcp_to_tip
    head = observation.center
    on_estimate({"center_m": head.tolist(), "fit": observation.fit}, head - tcp)
    centered_xy = tcp[:2] + (target[:2] - head[:2])
    station.drive(np.r_[centered_xy, tcp[2]], orient,
                  position_tolerance=GRID_POSE_TOLERANCE_M if centered else .0014)
    tcp_to_tip = config.tip_height_m + tcp[2] - head[2]
    release_z = max(seat_z + tcp_to_tip + .0015, target[2] + config.release_tcp_clearance_m)
    return np.r_[centered_xy, release_z], target[2] + tcp_to_tip


def reobserve_contact(station, contacted_pose, rim_z, orient, target_bore, open_bore, planned_xy):
    clear = np.r_[contacted_pose[:2], max(contacted_pose[2], rim_z) + .009]
    station.drive(clear, orient)
    if station.forces()[0] >= FORCE_TRIGGER_N or not station.gripping_rod():
        raise Failed("Contact reinspection could not clear the rim with the rod still held")
    frame = station.capture("wrist")
    try:
        bore = observe_open_bore(frame, target_bore, radius_m=station.config.bore_radius_m)
        tcp, head = measure_held_head(station, frame)
    except Failed:
        return None
    if np.linalg.norm(bore[:2] - open_bore[:2]) > .002:
        return None
    corrected = tcp[:2] + bore[:2] - head.center[:2] - planned_xy
    if np.linalg.norm(corrected) > REINSPECTION_RANGE_M:
        return None
    return {
        "bore_center_m": bore.tolist(), "head_center_m": head.center.tolist(),
        "correction_mm": (1000. * corrected).tolist(),
    }


def observe_seated_head(frames, expected, mode, *, config=CONTACT_RODS[ROD]):
    try:
        if config.round_tip:
            top, wrist = frames
            pixels = [observe_round_tip(top, expected, radius_m=config.tip_radius_m, bright_face=True).pixel,
                      observe_round_tip(wrist, expected, radius_m=config.tip_radius_m).pixel]
        else:
            pixels = [observe_hex_head(frame, expected, radius_m=config.tip_radius_m).pixel for frame in frames]
    except Failed:
        return None
    return (depth_at_pixels if mode == "depth" else triangulate_pixels)(frames, pixels)


def hex_probe_offsets():
    points = []
    bands = int(np.ceil(2. * GRID_RADIUS_M / (np.sqrt(3.) * GRID_SPACING_M)))
    for column in range(-bands, bands + 1):
        for row in range(-bands, bands + 1):
            point = GRID_SPACING_M * np.array([column + row / 2., row * np.sqrt(3.) / 2.])
            distance = np.linalg.norm(point)
            if 0. < distance <= GRID_RADIUS_M + 1e-10:
                points.append((distance, point))
    return [point for _, point in sorted(points, key=lambda entry: entry[0])]


def low_align(station, seated_tcp, rim_z, orient, *, visual_correction, alignment_recipe,
              on_progress, on_contact, on_phase, target_bore, open_bore):
    corrections = [np.zeros(2)]
    visual_error = np.linalg.norm(visual_correction)
    near_bore = visual_error <= LOCAL_ALIGNMENT_RANGE_M
    local_search = near_bore and alignment_recipe in {"force_spiral", "auto"}
    if alignment_recipe == "probe_grid" and near_bore:
        corrections.extend(hex_probe_offsets())
    if alignment_recipe == "auto" and local_search:
        if visual_error >= .0005:
            corrections.append(visual_correction)
        else:
            corrections.extend(SEARCH_STEP_M * np.array(((1., 0.), (0., 1.), (-1., 0.), (0., -1.))))
    offsets = []
    search = None
    reinspected = False
    reinspection = None
    deep_retries = 0
    entered = False
    entry_z = rim_z - BORE_ENTRY_M

    def track_entry(z):
        nonlocal entered
        if not entered and z <= entry_z:
            entered = True
            travel = search and search["entry_travel_mm"]
            on_progress("engaged", offsets[-1], **({"entry_travel_mm": travel} if travel is not None else {}))
            on_phase("mate")

    def push(xy, tolerance=.0014):
        return station.drive(np.r_[xy, seated_tcp[2]], orient, insertion=True, on_sample=track_entry,
                             entry_z=entry_z, position_tolerance=tolerance)

    for index, correction in enumerate(corrections):
        candidate = seated_tcp[:2] + correction
        offset_mm = np.round(1000. * correction, 2).tolist()
        local_probe = index > 0
        if local_probe:
            if entered:
                on_phase("low_align")
            on_progress("unloading", offsets[-1])
            current = np.asarray(station.read_pose().xyz)
            clear_z = rim_z + SEARCH_LIFT_M
            station.drive(np.r_[current[:2], clear_z], orient)
            if station.forces()[0] >= FORCE_TRIGGER_N or not station.gripping_rod():
                raise Failed("Low alignment could not clear contact with the rod still gripped")
            on_progress("searching", offset_mm)
            station.drive(np.r_[candidate, clear_z], orient, position_tolerance=GRID_POSE_TOLERANCE_M)
            if np.linalg.norm(np.asarray(station.read_pose().xyz[:2]) - candidate) > PROBE_MAX_TRACKING_ERROR_M:
                raise Failed("Measured TCP did not reach the lateral probe target")
        offsets.append(offset_mm)
        on_progress("probing", offset_mm)
        entered = False

        precise = local_probe or visual_error < .0005
        outcome, peak, obstacle = push(candidate, GRID_POSE_TOLERANCE_M if precise else .0014)
        if not entered and outcome == "contact" and obstacle is not None:
            on_contact(peak, obstacle)
            if search is None and local_search and station.read_pose().xyz[2] >= rim_z - .003:
                def show_search(displacement, load):
                    on_progress("spiraling", np.round(displacement * 1000., 2).tolist(), axial_n=load)
                    station.publish_contact_pose()

                xy, displacement, search = contact_spiral(station, orient, show_search)
                if xy is not None:
                    offsets.append(np.round(displacement * 1000., 2).tolist())
                    on_progress("spiral_entry", offsets[-1], entry_travel_mm=search["entry_travel_mm"])
                    outcome, peak, obstacle = push(xy)
        if not station.gripping_rod():
            raise Failed("The rod lost pad contact during insertion" if entered else
                         "The rod lost pad contact during low alignment")
        reached_depth = station.read_pose().xyz[2] <= seated_tcp[2] + .006
        if (outcome == "contact" and not reached_depth and not reinspected and near_bore
                and alignment_recipe in {"probe_grid", "force_spiral"}):
            reinspected = True
            if entered:
                on_phase("low_align")
            on_progress("rechecking", offsets[-1])
            observed = reobserve_contact(station, np.asarray(station.read_pose().xyz), rim_z, orient,
                                         target_bore, open_bore, seated_tcp[:2])
            if observed is not None:
                refined = np.asarray(observed["correction_mm"]) * .001
                if visual_error < .0005 or np.dot(refined, visual_correction) > 0.:
                    reinspection = observed
                    corrections.insert(index + 1, refined)
                    continue
            if alignment_recipe == "force_spiral":
                break
        if entered:
            if alignment_recipe != "probe_grid" or reached_depth or deep_retries >= 2:
                return entered, outcome, peak, obstacle, offsets, search, reinspection
            deep_retries += 1
    on_progress("blocked", offsets[-1])
    return False, "contact" if outcome == "contact" else "stalled", peak, obstacle, offsets, search, reinspection


def pick_rod(station, part, step, progress):
    config = station.config
    rack_head = np.asarray(part["source"]) + config.tip_height_m * UP
    progress("observing")
    detector = observe_round_tip if config.round_tip else observe_hex_head
    head = detector(station.capture("wrist"), rack_head, radius_m=config.tip_radius_m)
    pick = head.center + config.grasp_tcp_height_m * UP - config.tip_height_m * UP
    inspection_yaw = np.deg2rad(config.inspection_yaw_deg)
    inspection = yaw(inspection_yaw) * DOWN
    orient, turn = (inspection, 0.) if head.yaw_rad is None else flat_grasp_orientation(head.yaw_rad, inspection_yaw)
    alignment = step["pickup_alignment"] = {
        "hex_yaw_deg": None if head.yaw_rad is None else float(np.rad2deg(head.yaw_rad)),
        "wrist_turn_deg": float(np.rad2deg(turn)), "tip_fit": head.fit,
        "grasp_tcp_height_mm": 1000. * config.grasp_tcp_height_m,
    }
    approach = pick + PREGRASP_CLEARANCE_M * UP
    progress("approaching")
    station.drive(np.r_[pick[:2], TRANSFER_Z], inspection)
    station.drive(approach, inspection, position_tolerance=GRID_POSE_TOLERANCE_M)
    if head.yaw_rad is not None:
        progress("turning")
        station.drive(approach, orient, position_tolerance=GRID_POSE_TOLERANCE_M)
    progress("gripping")
    alignment.update(station.pick_from_rack(pick, orient, head.yaw_rad))


def verify_seating(station, expected, orient, mode, tolerance_m):
    for shift, scan_yaw in (
        ((-.095, -.095, .17), orient), ((.03, -.105, .165), None),
        ((-.095, -.095, .17), None), ((.09, -.095, .19), None),
    ):
        scan = expected + shift
        rotation = station.tool_down(scan) if scan_yaw is None else scan_yaw
        if not station.can_drive(scan, rotation):
            continue
        try:
            station.drive(scan, rotation)
        except Failed:
            continue
        seen = observe_seated_head(station.observe(), expected, mode, config=station.config)
        if seen is not None:
            delta = seen - expected
            if np.linalg.norm(delta[:2]) < .003 and abs(delta[2]) < tolerance_m:
                return delta.tolist()
    raise Failed("Fresh views did not verify seating")


def run_contact_trial(station, *, part=None, jams=1, rim_offset=JAM_OFFSET, advisor=None, on_event=None, mode="rgb",
                      alignment_recipe="auto", max_attempts=3, position_to_rack=False, seating_tolerance_m=.003,
                      compose_recovery=False, recovery_source="model", wrist_servo=False):
    if not 0 <= jams <= 2:
        raise ValueError("Contact trial supports zero, one, or two deliberate misalignment attempts")
    if alignment_recipe not in ALIGNMENT_RECIPES or not 1 <= max_attempts <= 3:
        raise ValueError("Choose a valid alignment recipe and one to three attempts")
    config = station.config
    if part is not None and part["name"] != config.rod:
        raise ValueError("Placement name must match the configured rod")
    runner = Runner(station, Bounds((-.7, -.6, .79), (.7, .6, 1.45)),
                    advisor=advisor, escalation_after=2, on_event=on_event)
    can_compose = compose_recovery and mode == "rgb" and isinstance(station, ContactStation)
    recovery_actions = ("stop", "withdraw_and_retry", "compose_skill") if can_compose else ("stop", "withdraw_and_retry")
    skill_spec = {"operations": CONTACT_RECOVERY_OPERATIONS, "required_order": STANDARD_WITHDRAWAL} if can_compose else None
    step = {"step": config.rod.replace("_", " ").title(), "advance": False}
    attempts = []
    released = False
    first_grip_offset = None

    def emit(state):
        runner.emit(step, state)

    def notify(state, **payload):
        if on_event is not None:
            on_event({"state": state, **payload})

    def low_progress(status, offset, **details):
        notify("alignment_progress", alignment={"status": status, "offset_mm": offset, **details})

    def pickup_progress(status):
        notify("pickup_progress", pickup={"status": status, **step.get("pickup_alignment", {})})

    def show_contact(attempt_index, peak, obstacle):
        notify("contact", contact={"index": attempt_index, "contact_body": obstacle, "peak_axial_n": peak})

    def record_held_head(estimate, offset):
        nonlocal first_grip_offset
        step.setdefault("held_head_estimates", []).append(estimate)
        notify("held_head_estimate", estimate=estimate)
        if not config.round_tip:
            return
        if first_grip_offset is None:
            first_grip_offset = offset
            return
        shift = offset - first_grip_offset
        estimate["grip_shift_since_first_approach_mm"] = (1000. * shift).tolist()
        if np.linalg.norm(shift[:2]) > MAX_LIFT_SLIP_M or abs(shift[2]) > config.max_axial_grip_shift_m:
            raise Failed("The rod shifted in the gripper after contact; insertion retry blocked")

    try:
        emit("locate")
        if part is None:
            part = next(entry for entry in recipe() if entry["name"] == config.rod)
        if position_to_rack:
            station.go_to_rack(part)
        fit, elapsed = station.calibrate()
        notify("calibration", calibration=as_calibration(fit, elapsed))
        seat, _ = seat_target(part, fit)
        prior = np.r_[seat[:2], config.bore_height_m]
        step["assigned_bore_center_m"] = prior.tolist()
        mouth = observe_assigned_bore(station, prior)
        step["empty_bore_verified"] = True
        step["bore_center_m"] = mouth.tolist()
        lift = config.grasp_tcp_height_m * UP
        emit("grasp")
        pick_rod(station, part, step, pickup_progress)
        step["pickup_verified"] = True
        pickup_progress("verified")
        above_bore = np.r_[mouth[:2], TRANSFER_Z]
        orient, turn_deg = station.transfer_orientation(above_bore, mouth + STANDOFF * UP + lift,
                                                       seat[2] + lift[2])
        step["transfer_wrist_turn_deg"] = turn_deg
        station.drive(above_bore, orient)

        for index in range(max_attempts):
            # Inject a calibration-error-like offset in the commanded target only.
            target = mouth + (rim_offset if index < jams else 0.)
            emit("align")
            correction = mouth[:2] - target[:2]
            seated_tcp, rim_z = high_align(station, target, orient, seat[2], record_held_head,
                                           open_bore=mouth, revalidate_grip=bool(attempts), wrist_servo=wrist_servo)
            emit("low_align")
            entered, outcome, peak, obstacle, offsets, search, reinspection = low_align(
                station, seated_tcp, rim_z, orient,
                visual_correction=correction, alignment_recipe=alignment_recipe,
                on_progress=low_progress,
                on_contact=lambda peak, obstacle: show_contact(index + 1, peak, obstacle),
                on_phase=emit, target_bore=target, open_bore=mouth,
            )
            actual_z = station.read_pose().xyz[2]
            in_bore = entered and actual_z <= seated_tcp[2] + .006
            if in_bore:
                outcome = "in_bore"
            attempt = {"index": index + 1, "outcome": outcome, "peak_axial_n": peak,
                       "contact_body": obstacle, "offset_mm": float(1000. * np.linalg.norm(target[:2] - mouth[:2])),
                       "low_alignment_offsets_mm": offsets,
                       "tcp_above_seat_mm": float(1000. * (actual_z - seated_tcp[2]))}
            attempts.append(attempt)
            if search is not None:
                attempt["contact_search"] = search
            if reinspection is not None:
                attempt["wrist_reinspection"] = reinspection
            if outcome == "contact":
                step["contact"] = {key: attempt[key] for key in ("contact_body", "peak_axial_n", "tcp_above_seat_mm")}
            if entered and outcome == "contact" and obstacle:
                show_contact(index + 1, peak, obstacle)
            if in_bore:
                break
            if index == max_attempts - 1 or outcome not in {"contact", "stalled"}:
                raise Failed("Guarded push did not seat the rod")
            action = runner.recovery(step, "insertion_blocked", recovery_actions, station.observe(),
                                     skill_spec=skill_spec, advisor_source=recovery_source)
            if action == "stop":
                raise Failed("Recovery stopped at contact")
            current = np.asarray(station.read_pose().xyz)
            retreat = np.r_[current[:2], target[2] + STANDOFF + lift[2] + .012]
            skill = step["recovery"].get("skill")
            operations = STANDARD_WITHDRAWAL if skill is None else skill["steps"]
            if skill is not None:
                attempt["executed_recovery_steps"] = []
            for operation in operations:
                if operation == "withdraw_axially":
                    low_progress("withdrawing", offsets[-1])
                    station.drive(retreat, orient, insertion=False)
                    if station.forces()[0] > FORCE_TRIGGER_N or not station.gripping_rod():
                        raise Failed("Withdrawal did not clear contact while retaining the rod")
                    attempt["withdrawal_verified"] = True
                elif operation in {"verify_open_bore_rgb", "confirm_bore_from_side"}:
                    low_progress("rechecking", offsets[-1])
                    if operation == "confirm_bore_from_side":
                        view = np.r_[mouth[:2] + [-.075, .115], retreat[2]]
                        if not station.can_drive(view, orient):
                            raise Failed("The extra RGB inspection pose is unreachable")
                        station.drive(view, orient)
                        mouth = observe_assigned_bore(station, prior)
                    else:
                        mouth = recheck_open_bore(station, prior, mouth, retreat[2], orient)
                    attempt["rgb_opening_verified"] = True
                elif operation == "verify_held_rod_rgb":
                    _, held_head = measure_held_head(station)
                    if not station.gripping_rod():
                        raise Failed("The composed recovery could not verify the grip")
                    attempt["held_rod_rgb_fit"] = held_head.fit
                elif operation == "return_to_approach":
                    station.drive(np.r_[mouth[:2], TRANSFER_Z], orient)
                if skill is not None:
                    attempt["executed_recovery_steps"].append(operation)

        emit("release")
        station.move_jaws(.024)
        released = True
        current = np.asarray(station.read_pose().xyz)
        station.drive(np.r_[current[:2], config.bore_height_m + STANDOFF + lift[2]], orient)
        emit("verify")
        expected = np.r_[mouth[:2], seat[2] + config.tip_height_m]
        step["rgb_delta_m"] = verify_seating(station, expected, orient, mode, seating_tolerance_m)
        if "skill" in step.get("recovery", {}):
            step["recovery"]["seating_verified"] = True
        step["advance"] = True
        emit("complete")
    except Failed as exc:
        step["failure"] = str(exc)
        emit("blocked")
    scorer = getattr(station, "score_rod", None)
    return {"passed": step["advance"], "mode": "actuator-driven contact trial", "sensor": mode,
            "rod": config.rod, "alignment_recipe": alignment_recipe,
            "attempts": attempts, "steps": [step], "mujoco_score": scorer(part) if released and scorer else None}


def run_contact_sequence(station, *, advisor=None, on_event=None):
    parts = {part["name"]: part for part in recipe()}
    results = []
    for index, name in enumerate(ROD_SEQUENCE):
        config = SEQUENCE_RODS[name]
        needs_travel = bool(index) or station.config != config
        station.select_rod(config)
        result = run_contact_trial(station, part=parts[name], jams=0, mode="rgb", advisor=advisor, on_event=on_event,
                                   position_to_rack=needs_travel, seating_tolerance_m=.002,
                                   alignment_recipe="probe_grid"
                                   if name in {"tie_rod_01", "tie_rod_04", "tie_rod_06"} else "auto")
        results.append(result)
        if not result["passed"]:
            break
    completed = [result["rod"] for result in results if result["passed"]]
    final_scores = {name: station.score_rod(parts[name]) for name in completed}
    return {"passed": len(results) == len(ROD_SEQUENCE) and all(r["passed"] for r in results),
            "mode": "actuator-driven contact sequence", "sensor": "rgb", "rod_sequence": ROD_SEQUENCE,
            "completed": len(completed), "seating_height_tolerance_mm": 2.,
            "results": results, "final_mujoco_scores": final_scores}


if __name__ == "__main__":
    with open_contact_trial() as trial:
        print(json.dumps(run_contact_trial(trial), indent=2))
