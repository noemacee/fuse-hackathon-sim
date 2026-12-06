"""Single-YAM rendering and RGB-verified rehearsal of the Fuse assembly."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from xml.etree.ElementTree import Element, SubElement, fromstring, parse, tostring

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .calibration import fixture_fit, image_to_plane
from .core import Failed, Frame, Marker, Pose, depth_position, triangulate
from .hex_rgb import observe_round_tip
from .rgb_station import mujoco_frame, mujoco_renderers

ASSETS = Path(__file__).with_name("assets")
TABLE = .798
BASE = np.array((0., -.300, TABLE + .220))
UP = np.array((0., 0., 1.))
DOWN = Rotation.from_euler("x", np.pi)
PART_MARKER = Marker((144, 100, 115), (178, 255, 255), 4)
LARGE_ROD_MARKER = Marker((72, 100, 115), (92, 255, 255), 4)
REHEARSAL_LANDMARK = Marker((22, 155, 150), (40, 255, 255), 6)
REHEARSAL_CORNERS = np.array([[-.157, -.158], [.179, -.105], [.157, .158], [-.157, .158]])
FIXTURE_FASTENERS = np.array([[x, y, .815528] for x in (-.1358, .1358) for y in (-.1358, .1358)])
FIXTURE_FASTENER_RADIUS = .0105
PROFILE_NAMES = ("nominal", "shifted")


@dataclass(frozen=True)
class Profile:
    xy: tuple = (0., 0.)
    yaw_deg: float = 0.
    top_offset: tuple = (0., 0., 0.)
    wrist_fovy: float = 75.


PROFILES = {
    "nominal": Profile(),
    "shifted": Profile((.013, -.011), 4.5, (.045, -.038, .055), 69.),
}


def xyz(values):
    return " ".join(f"{float(value):.9g}" for value in values)


def yaw(angle):
    return Rotation.from_rotvec(UP * angle)


def camera_axes(position, target):
    back = np.asarray(position) - target
    back /= np.linalg.norm(back)
    right = np.cross((0., 1., 0.), back)
    right /= np.linalg.norm(right)
    return xyz(np.r_[right, np.cross(back, right)])


def build_yam_template():
    arm_dir = ASSETS / "yam4310"
    root = parse(arm_dir / "yam_linear_4310.xml").getroot()
    root.remove(root.find("keyframe"))
    root.find("compiler").attrib.pop("meshdir")
    meshes = {}
    for element in root.findall("./asset/mesh"):
        path = element.get("file")
        meshes[path] = (arm_dir / "assets" / path).read_bytes()
    workcell = root.find("worldbody")
    arm = workcell.find("body")
    arm.set("pos", xyz(BASE))
    arm.set("quat", xyz(yaw(np.pi / 2).as_quat(scalar_first=True)))
    return root, meshes


def add_yam_riser(workcell):
    SubElement(workcell, "geom", name="yam_riser", type="box", size=".049 .045 .110",
               pos=xyz(BASE - .110 * UP), rgba=".17 .23 .27 1", conaffinity="3")


def build_scene(profile, *, rehearsal_markers=False):
    root, meshes = build_yam_template()
    fixture_root = parse(ASSETS / "fuse_geometry.xml").getroot()
    root.find("asset").extend(fixture_root.find("asset"))
    workcell = root.find("worldbody")
    fixture_world = fixture_root.find("worldbody")
    for part in recipe():
        body = fixture_world.find(f"./body[@name='{part['name']}']")
        body.insert(0, Element("freejoint", name=f"{part['name']}_free"))
        if not rehearsal_markers:
            for marker in body.findall(f"./geom[@name='cal_marker_{part['name']}']"):
                body.remove(marker)
    workcell.extend(fixture_world)
    for geom in fixture_world.iter("geom"):
        if geom.get("conaffinity", "1") != "0":
            geom.set("conaffinity", str(int(geom.get("conaffinity", "1")) | 2))
    add_yam_riser(workcell)
    for name in ("practice_fixture", "practice_electrode_seat"):
        fixture = workcell.find(f"./body[@name='{name}']")
        current = np.fromstring(fixture.get("pos"), sep=" ")
        fixture.set("pos", xyz(current + [*profile.xy, 0.]))
        fixture.set("quat", xyz(yaw(np.deg2rad(profile.yaw_deg)).as_quat(scalar_first=True)))
    rotation = yaw(np.deg2rad(profile.yaw_deg))
    for geom in workcell.findall("./geom"):
        position = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
        fastener = np.allclose(np.abs(position[:2]), np.abs(FIXTURE_FASTENERS[0, :2]))
        if (np.linalg.norm(position[:2]) < .15 or fastener) and TABLE < position[2] < TABLE + .04:
            geom.set("pos", xyz(rotation.apply(position) + [*profile.xy, 0.]))
    if rehearsal_markers:
        for index, xy in enumerate(REHEARSAL_CORNERS):
            pos = rotation.apply([*xy, TABLE + .002]) + [*profile.xy, 0.]
            SubElement(workcell, "geom", name=f"cal_marker_corner_{index}", type="cylinder",
                       size=".005 .0007", pos=xyz(pos), rgba=".98 .89 .025 1", contype="0", conaffinity="0")
    add_yam_cameras_and_collision(root, profile)
    return tostring(root, encoding="unicode"), meshes


def add_yam_cameras_and_collision(root, profile):
    workcell = root.find("worldbody")
    arm = workcell.find("./body[@name='arm']")
    pos = np.array((0., 0., TABLE + .99)) + profile.top_offset
    SubElement(workcell, "camera", name="top", pos=xyz(pos),
               xyaxes=camera_axes(pos, (0., 0., TABLE)), fovy="56")
    # Use convex visual-mesh envelopes against the workspace as well as the
    # manufacturer's primitive contact shapes for the mechanism itself.
    for body in (arm, *arm.findall(".//body")):
        if body.get("name") not in {"arm", *(f"link_{i}" for i in range(1, 7))}:
            continue
        for index, mesh in enumerate(body.findall("./geom[@class='visual']")):
            if "mesh" not in mesh.attrib:
                continue
            attrs = {key: mesh.attrib[key] for key in ("mesh", "pos", "quat") if key in mesh.attrib}
            SubElement(body, "geom", **attrs, name=f"{body.get('name')}_hull_{index}", type="mesh",
                       contype="2", conaffinity="0", group="4", rgba="0 0 0 0", density="0")
    camera_body = arm.find(".//body[@name='wrist_camera']")
    SubElement(camera_body, "geom", name="wrist_camera_mesh_hull", type="mesh", mesh="d405_wrist_linear_4310",
               contype="2", conaffinity="0", group="4", rgba="0 0 0 0", density="0")
    wrist = camera_body.find("camera")
    wrist.attrib.update(name="wrist", fovy=str(profile.wrist_fovy))
    for key in ("focal", "resolution", "sensorsize"):
        wrist.attrib.pop(key, None)
    visual = SubElement(root, "visual")
    SubElement(visual, "global", offwidth="960", offheight="720")
    SubElement(visual, "map", znear=".001")
    SubElement(visual, "quality", shadowsize="2048")


def project(frame, point):
    rotation = frame.world_from_camera[:3, :3]
    local = rotation.T @ (point - frame.world_from_camera[:3, 3])
    if local[2] <= 0:
        return None
    return (frame.intrinsics @ (local / local[2]))[:2]


def locate_fixture_circle(frame, prior, radius_m):
    coarse = observe_round_tip(frame, prior, radius_m=radius_m, bright_face=True, search_m=.026, grid_step_m=.001)
    return observe_round_tip(frame, coarse.center, radius_m=radius_m, bright_face=True, search_m=.0015).center


def nearby(frame, marker, point, radius):
    center = project(frame, point)
    if center is None:
        return None
    u, v = np.rint(center).astype(int)
    h, w = frame.rgb.shape[:2]
    a, b = max(0, u - radius), max(0, v - radius)
    c, d = min(w, u + radius + 1), min(h, v + radius + 1)
    if a >= c or b >= d:
        return None
    patch = cv2.cvtColor(frame.rgb[b:d, a:c], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(patch, np.array(marker.hsv_low), np.array(marker.hsv_high))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    ids = 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= marker.min_pixels)
    if len(ids) == 0:
        return None
    candidates = centers[ids] + [a, b]
    return candidates[np.argmin(np.linalg.norm(candidates - center, axis=1))]


def measure(frames, prior, mode, marker=PART_MARKER):
    # Keep the detector constrained to the task's recorded geometry.
    cropped = []
    for frame in frames:
        pixel = nearby(frame, marker, prior, 31)
        rgb = np.zeros_like(frame.rgb)
        if pixel is not None:
            u, v = np.rint(pixel).astype(int)
            a, b = max(0, u - 5), max(0, v - 5)
            rgb[b:v+6, a:u+6] = frame.rgb[b:v+6, a:u+6]
        cropped.append(Frame(rgb, frame.intrinsics, frame.world_from_camera, frame.depth_m))
    return (triangulate if mode == "rgb" else depth_position)(cropped, marker)


class YamRehearsal:
    """Kinematic reach and camera rehearsal with a rigid simulated attachment."""

    def __init__(self, mj, model, data, renderer, *, depth=False, on_pose=None):
        self.mj, self.model, self.data, self.renderers = mj, model, data, renderer
        self.depth = depth
        self.on_pose = on_pose
        self.site = model.site("grasp_site").id
        self.ranges = model.jnt_range[:6].copy()
        self.scratch = mj.MjData(model)
        self.collision_scratch = mj.MjData(model)
        base = model.body("arm").id
        self.robot_bodies = {base}
        for body in range(base + 1, model.nbody):
            if int(model.body_parentid[body]) in self.robot_bodies:
                self.robot_bodies.add(body)
        self.fingertip_geoms = {
            geom for geom in range(model.ngeom)
            if model.geom(geom).name.startswith(("left_pad", "right_pad", "left_tip_bevel", "right_tip_bevel"))
        }
        self.data.qpos[:6] = (0., 1.047, 1.047, 0., 0., 0.)
        self.data.qpos[6:8] = .045
        self.held = None
        self.part_offset = None
        self.grasp_opening = .045
        self.mj.mj_forward(model, data)

    def tool_down(self, point, offset=0.):
        direction = np.asarray(point) - BASE
        heading = np.arctan2(direction[1], direction[0])
        return yaw(heading + np.pi / 3 + offset) * DOWN

    def capture(self, role):
        return mujoco_frame(self.model, self.data, self.renderers[role], role, depth=self.depth)

    def preview_rgb(self, role):
        return mujoco_frame(self.model, self.data, self.renderers[role], role)

    def observe(self):
        return self.capture("top"), self.capture("wrist")

    def read_pose(self):
        position = self.data.site_xpos[self.site].copy()
        rotation = Rotation.from_matrix(self.data.site_xmat[self.site].reshape(3, 3))
        return Pose(tuple(position), tuple(rotation.as_quat(scalar_first=True)))

    def solve(self, position, orientation, seed, *, position_tolerance=.0014):
        mj, model, data = self.mj, self.model, self.scratch
        target = orientation.as_matrix()
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        q = np.asarray(seed).copy()
        for _ in range(100):
            data.qpos[:6] = q
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            rotation_error = Rotation.from_matrix(target @ data.site_xmat[self.site].reshape(3, 3).T).as_rotvec()
            offset = position - data.site_xpos[self.site]
            if np.linalg.norm(offset) < position_tolerance and np.linalg.norm(rotation_error) < .045:
                return q
            mj.mj_jacSite(model, data, jp, jr, self.site)
            jac = np.vstack((jp[:, :6], .13 * jr[:, :6]))
            eps = np.r_[offset, .13 * rotation_error]
            update = jac.T @ np.linalg.solve(jac @ jac.T + .0018**2 * np.eye(6), eps)
            q = np.clip(q + max(.08, min(1., .19 / max(np.linalg.norm(update), 1e-9))) * update,
                        self.ranges[:, 0], self.ranges[:, 1])
        return None

    def ik_goals(self, position, orientation):
        tried = []
        for seed in (self.data.qpos[:6], (0, 1.1, 1.1, 0, 0, 0), (0, 1.9, 1.7, 0, 0, 0),
                     (0, 2.8, 2.4, 0, 0, 0), (-1.4, 1.2, 1.8, 0, .5, -1), (1.4, 1.2, 1.8, 0, -.5, 1)):
            goal = self.solve(position, orientation, seed)
            if goal is not None and all(np.linalg.norm(goal - other) > .08 for other in tried):
                tried.append(goal)
                yield goal

    def find_ik(self, position, orientation):
        return next(self.ik_goals(position, orientation), None)

    def set_joints(self, data, joints):
        data.qpos[:6] = joints
        if self.held is not None:
            self.mj.mj_kinematics(self.model, data)
            tcp = Rotation.from_matrix(data.site_xmat[self.site].reshape(3, 3))
            local_position, local_rotation = self.part_offset
            address = self.model.jnt_qposadr[self.model.body_jntadr[self.held]]
            data.qpos[address:address + 3] = data.site_xpos[self.site] + tcp.apply(local_position)
            data.qpos[address + 3:address + 7] = (tcp * local_rotation).as_quat(scalar_first=True)
        self.mj.mj_forward(self.model, data)

    def blocking_contacts(self, data, contacted_part=None):
        for contact in data.contact[:data.ncon]:
            if contact.dist >= -.0005:
                continue
            ga, gb = contact.geom
            a, b = self.model.geom_bodyid[ga], self.model.geom_bodyid[gb]
            if not (a in self.robot_bodies or b in self.robot_bodies or self.held in (a, b)):
                continue
            if contact.dist >= -.0015 and (
                (ga in self.fingertip_geoms and b in (self.held, contacted_part))
                or (gb in self.fingertip_geoms and a in (self.held, contacted_part))
            ):
                continue
            yield int(ga), int(gb), int(a), int(b), float(contact.dist)

    def collision_label(self, contact):
        ga, gb, a, b, distance = contact
        def label(geom, body):
            return self.model.geom(geom).name or self.model.body(body).name or "workcell"
        return f"{label(ga, a)} ↔ {label(gb, b)} ({-1000 * distance:.1f} mm overlap)"

    def collision(self, data, contacted_part=None):
        hit = next(self.blocking_contacts(data, contacted_part), None)
        return None if hit is None else self.collision_label(hit)

    @staticmethod
    def joint_samples(start, goal):
        count = max(6, int(np.ceil(np.max(np.abs(goal - start)) / .016)))
        return np.linspace(start, goal, count + 1)

    def sweep(self, start, goal, *, contacted_part=None):
        data = self.collision_scratch
        np.copyto(data.qpos, self.data.qpos)
        for joints in self.joint_samples(start, goal):
            self.set_joints(data, joints)
            hit = self.collision(data, contacted_part)
            if hit:
                return hit
        return None

    def cartesian_route(self, initial, position, orientation, contacted_part):
        tcp = self.read_pose()
        start = np.asarray(tcp.xyz)
        rotate = Slerp([0., 1.], Rotation.concatenate(
            [Rotation.from_quat(tcp.wxyz, scalar_first=True), orientation]))
        count = max(2, int(np.ceil(np.linalg.norm(position - start) / .018)))
        route = []
        q = initial
        for progress in np.linspace(0., 1., count + 1)[1:]:
            next_q = self.solve(start + progress * (position - start), rotate(progress), q)
            if next_q is None or self.sweep(q, next_q, contacted_part=contacted_part):
                return None
            route.append(next_q)
            q = next_q
        return route

    def move(self, position, orientation, *, pace=6, grasp_part=None):
        initial = self.data.qpos[:6].copy()
        part = self.model.body(grasp_part).id if grasp_part is not None else None
        hit = None
        route = None
        for goal in self.ik_goals(position, orientation):
            hit = self.sweep(initial, goal, contacted_part=part)
            if not hit:
                route = [goal]
                break
        if route is None and hit:
            route = self.cartesian_route(initial, position, orientation, part)
        if route is None:
            if hit:
                raise Failed(f"Blocked path: {hit}")
            raise Failed(f"YAM IK could not reach {np.round(position, 3).tolist()}")
        for goal in route:
            count = max(2, int(np.ceil(pace / len(route))))
            if self.on_pose is not None:
                count = max(count, int(np.ceil(1.5 * np.max(np.abs(goal - initial)) / .045)))
            for t in np.linspace(0., 1., count + 1)[1:]:
                smooth = t * t * (3. - 2. * t)
                self.set_joints(self.data, initial + smooth * (goal - initial))
                if self.on_pose is not None:
                    self.on_pose(self)
            initial = goal

    def set_jaws(self, target, part):
        data = self.collision_scratch
        np.copyto(data.qpos, self.data.qpos)
        start = float(self.data.qpos[6])
        safe = start
        for opening in np.linspace(start, target, 41)[1:]:
            data.qpos[6:8] = opening
            self.mj.mj_forward(self.model, data)
            hits = list(self.blocking_contacts(data, part))
            if hits:
                # The selected part may stop the pads during closure.
                if target < start and all(
                    (ga in self.fingertip_geoms and b == part)
                    or (gb in self.fingertip_geoms and a == part)
                    for ga, gb, a, b, _ in hits
                ):
                    break
                raise Failed(f"Blocked gripper: {self.collision_label(hits[0])}")
            safe = opening
        self.data.qpos[6:8] = safe
        self.mj.mj_forward(self.model, self.data)

    def grasp(self, name):
        part = self.model.body(name).id
        self.set_jaws(.005, part)
        tool = Rotation.from_matrix(self.data.site_xmat[self.site].reshape(3, 3))
        object_rot = Rotation.from_quat(self.data.xquat[part], scalar_first=True)
        self.part_offset = (tool.inv().apply(self.data.xpos[part] - self.data.site_xpos[self.site]),
                            tool.inv() * object_rot)
        self.held = part

    def prepare_grasp(self, opening):
        self.set_jaws(opening, None)
        self.grasp_opening = opening

    def release(self):
        self.set_jaws(self.grasp_opening, self.held)
        self.held = None
        self.part_offset = None

    def calibrate(self):
        start = perf_counter()
        top = self.capture("top")
        reference, measured = [], []
        for xy in REHEARSAL_CORNERS:
            hit = nearby(top, REHEARSAL_LANDMARK, np.r_[xy, TABLE + .0027], 30)
            if hit is not None:
                reference.append(xy)
                measured.append(image_to_plane(top, hit, TABLE + .0027)[:2])
        if len(measured) < 3:
            raise Failed("fixture calibration needs three visible landmarks")
        fit = fixture_fit(reference, measured)
        if fit.rms_m > .004:
            raise Failed("fixture landmark fit exceeds 4 mm")
        return fit, perf_counter() - start


@contextmanager
def open_workcell(profile="nominal", *, depth=False, on_pose=None, calibration=None):
    import mujoco

    xml, assets = build_scene(PROFILES[profile], rehearsal_markers=True)
    if calibration is not None:
        root = fromstring(xml)
        calibration.apply_to_yam(root)
        xml = tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml, assets)
    data = mujoco.MjData(model)
    with mujoco_renderers(model) as renderer:
        yield YamRehearsal(mujoco, model, data, renderer, depth=depth, on_pose=on_pose)


def recipe():
    return json.loads((ASSETS / "fuse_recipe.json").read_text())


def seat_target(part, fit):
    target = np.array(part["target"])
    target[:2] = fit.apply_xy(target[:2])
    turn = part["yaw"] + fit.yaw_rad
    return target, turn


def as_calibration(fit, seconds):
    return {"xy_mm": (1000 * fit.translation).tolist(), "yaw_deg": float(np.rad2deg(fit.yaw_rad)),
            "rms_mm": 1000 * fit.rms_m, "seconds": seconds}


def run_fuse(station, *, mode="rgb", on_event=None, advisor=None, limit=19):
    """Run the 19 placements in the practice twin. Detections gate advancement."""
    from .core import Runner

    class RehearsalRunner(Runner):
        def __init__(self):
            self.advisor = advisor
            self.escalation_after = 2
            self.on_event = on_event
            self.station = station

    transitions = RehearsalRunner()
    results = []
    fit, seconds = station.calibrate()
    calibration = as_calibration(fit, seconds)
    if on_event is not None:
        on_event({"state": "calibration", "calibration": calibration})
    home = np.array((0., -.135, 1.141))

    def emit(state):
        transitions.emit(report, state)

    for part in recipe()[:limit]:
        report = {"step": part["name"].replace("_", " ").title(), "advance": False}
        results.append(report)
        try:
            emit("locate")
            start = np.array(part["source"])
            local = np.array(part["marker_local"])
            optical = LARGE_ROD_MARKER if part["kind"] == "rod_down" else PART_MARKER
            source_rot = Rotation.from_quat(part["quaternion"], scalar_first=True)
            prior = start + source_rot.apply(local)
            frame = station.capture("top")
            hit = nearby(frame, optical, prior, 20)
            if hit is None:
                raise Failed("source part marker is not visible")
            observed = image_to_plane(frame, hit, prior[2])
            start += observed - prior
            offset = np.array((0., 0., part["grasp_height"]))
            if part["kind"] in {"insulator", "midplane", "trigger", "fitting"}:
                offset[0] = -local[0] if part["kind"] == "midplane" else local[0]
                offset[2] = local[2] + .013
            if part["kind"].startswith("electrode"):
                offset[2] += .010
            pick = start + source_rot.apply(offset)
            target, angle = seat_target(part, fit)
            end_rot = yaw(angle)
            seat = target + end_rot.apply(offset)
            outward = part["outward"]
            outward = None if outward is None else yaw(fit.yaw_rad).apply(outward)
            preseat = seat + (.047 * UP if outward is None else .039 * outward)
            height = max(pick[2], preseat[2], TABLE + .16) + .03
            if part["kind"].startswith("rod"):
                height = max(height, TABLE + .17 + offset[2])
            pick_high = np.r_[pick[:2], height]
            target_high = np.r_[preseat[:2], height]
            for turn in (0, -15, 15, -30, 30, -45, 45, -60, 60, -90, 90, 120, -120, 180):
                placing_rotation = station.tool_down(seat, np.deg2rad(turn))
                pick_rotation = source_rot * end_rot.inv() * placing_rotation
                waypoints = ((pick_high, pick_rotation), (pick, pick_rotation), (target_high, placing_rotation),
                             (preseat, placing_rotation), (seat, placing_rotation))
                if all(station.find_ik(point, orient) is not None for point, orient in waypoints):
                    break
            else:
                raise Failed(f"no single-arm wrist orientation for the pickup and seat of {report['step']}")

            emit("grasp")
            compact = part["kind"].startswith("rod") or part["kind"] in {"trigger", "fitting"}
            station.prepare_grasp(.018 if compact else .045)
            station.move(pick_high, pick_rotation)
            station.move(pick, pick_rotation, grasp_part=part["name"])
            station.grasp(part["name"])
            station.move(pick_high, pick_rotation)
            emit("align")
            station.move(target_high, placing_rotation)
            station.move(preseat, placing_rotation)
            emit("mate")
            station.move(seat, placing_rotation)
            emit("release")
            station.release()
            station.move(preseat, placing_rotation)
            station.move(target_high, placing_rotation)
            emit("verify")
            marker = target + end_rot.apply(local)
            measured = None
            for attempt, shift in enumerate(((.03, -.105, .165), (-.095, -.095, .17), (.09, -.095, .19))):
                if attempt:
                    action = transitions.recovery(report, "seat_not_verified", ("stop", "rescan"), station.observe())
                    if action != "rescan":
                        break
                    emit("verify")
                scan = marker + shift
                rotation = station.tool_down(scan)
                try:
                    station.move(scan, rotation)
                except Failed:
                    continue
                measured = measure(station.observe(), marker, mode, optical)
                if measured is not None:
                    delta = measured - marker
                    if np.linalg.norm(delta[:2]) < .013 and abs(delta[2]) < .013:
                        report["rgb_delta_m"] = delta.tolist()
                        break
                    measured = None
            if measured is None:
                raise Failed("seating could not be verified from calibrated images")
            report["advance"] = True
            emit("complete")
            try:
                station.move(home, station.tool_down(home), pace=3)
            except Failed:
                pass
        except Failed as exc:
            report["failure"] = str(exc)
            emit("blocked")
            break
    return {"passed": len(results) == limit and all(r["advance"] for r in results),
            "calibration": calibration, "steps": results, "sensor": mode}
