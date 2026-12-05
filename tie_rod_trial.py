"""Insert a pre-grasped tie rod with robosuite OSC and MuJoCo contact."""

import argparse
from contextlib import ExitStack, closing
from pathlib import Path
from xml.etree.ElementTree import SubElement

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from robosuite.controllers import load_composite_controller_config

from bore_selection import BoreSize, HoleObservation, HoleRequest, require_open_hole
from fuse_demo import part_pose, seat
from fuse_scene import (
    PIECES, SCALE, TABLE_Z, TIE_BORE_RADII, TIE_BORE_SEGMENTS, TIE_ROD_SHAFT_RADIUS,
    FuseAssemblyPractice, vector,
)
from insertion_skills import (
    BorePose, InsertionFailed, InsertSettings, LowAlignmentSettings, PoseSource, run_insertion,
)
from wrist_bore import WristFrame, estimate_bore


ARM = 0
ROD_INDEX = 6  # Pick a bore reachable by the left Panda.
ROD = PIECES[ROD_INDEX][0]
TOP = "upper_insulator"
RECEIVERS = ("lower_insulator", "midplane", TOP)
UP = np.array((0.0, 0.0, 1.0))
STACK_TOP = SCALE * (TABLE_Z + 97.5)
STACK_SHIFT = np.array((0.0026, -0.0018, 0.0))
TIP_FROM_TCP = 0.133
WRIST = "robot0_eye_in_hand"
EXPECTED_SEAT = seat(ROD_INDEX)[0][2]
DEPTH = STACK_TOP - EXPECTED_SEAT - 0.0004
ROD_REQUEST = HoleRequest(
    ROD_INDEX - 4, BoreSize.SMALL if PIECES[ROD_INDEX][1] == "rod_up" else BoreSize.LARGE
)
TIE_RODS = tuple(name for name, kind, _, _ in PIECES if kind in {"rod_up", "rod_down"})


def nominal_bore(slot: int = ROD_REQUEST.slot) -> BorePose:
    if not 1 <= slot <= len(TIE_BORE_RADII):
        raise ValueError(f"unknown tie-rod hole {slot}")
    center, _, _ = seat(slot + 4)
    return BorePose(np.array((center[0], center[1], STACK_TOP)), UP)


class TieRodTrialEnv(FuseAssemblyPractice):
    def _load_model(self):
        super()._load_model()
        for index in range(5):
            body = self.model.worldbody.find(f"./body[@name='{PIECES[index][0]}']")
            position, yaw, _ = seat(index)
            body.set("pos", vector(position + STACK_SHIFT))
            body.set("quat", vector(part_pose(position, yaw)[3:]))
            body.remove(body.find("freejoint"))
        hand = self.model.worldbody.find("./body//body[@name='robot0_right_hand']")
        SubElement(
            self.model.equality, "weld", name="trial_grasp", body1=hand.attrib["name"],
            body2=ROD, active="false", solref="0.004 1",
        )
        for body in hand.iter("body"):
            SubElement(self.model.contact, "exclude", body1=body.attrib["name"], body2=ROD)


def make_trial():
    config = load_composite_controller_config(robot="Panda")
    config["body_parts"]["right"].update(input_type="absolute", input_ref_frame="world", kp=220)
    return TieRodTrialEnv(
        robots=["Panda", "Panda"],
        controller_configs=config,
        base_types="NullMount",
        initialization_noise=None,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
        hard_reset=False,
        control_freq=40,
        seed=42,
    )


def reset_arm_pose(sim, robot, site: int, position: np.ndarray, rotation: np.ndarray) -> None:
    """Find a reachable reset configuration before loading the rod."""
    model, data = sim.model._model, sim.data._data
    addresses = np.array(robot._ref_joint_pos_indexes)
    joint_ids = [model.joint(name).id for name in robot.robot_model.joints]
    lower, upper = model.jnt_range[joint_ids].T
    initial = data.qpos[addresses].copy()

    def error(joints):
        data.qpos[addresses] = joints
        sim.forward()
        current = data.site_xmat[site].reshape(3, 3)
        angle_error = Rotation.from_matrix(rotation @ current.T).as_rotvec()
        return np.r_[position - data.site_xpos[site], 0.20 * angle_error, 0.002 * (joints - initial)]

    result = least_squares(error, initial, bounds=(lower, upper), diff_step=0.001, max_nfev=100)
    if np.linalg.norm(error(result.x)[:3]) > 0.001:
        raise RuntimeError("trial reset pose is outside the reachable workspace")


class MujocoInsertionArm:
    def __init__(self, env):
        self.env = env
        self.sim = env.sim
        self.model, self.data = self.sim.model._model, self.sim.data._data
        self.robot = env.robots[ARM]
        self.site = self.robot.eef_site_id["right"]
        self.rod = self.model.body(ROD).id
        self.receivers = {self.model.body(name).id for name in RECEIVERS}
        self.joint = self.model.joint(f"{ROD}_free").qposadr[0]
        self.weld = self.model.equality("trial_grasp").id
        self.tool_bodies = {self.model.eq_obj1id[self.weld], self.rod}
        for body, parent in enumerate(self.model.body_parentid):
            if parent in self.tool_bodies:
                self.tool_bodies.add(body)
        self.width = env.action_dim // len(env.robots)
        self.action = np.empty(env.action_dim)
        self.x_axis = self.data.site_xmat[self.site].reshape(3, 3)[:, 0].copy()

    def rotation(self, outward: np.ndarray) -> np.ndarray:
        z_axis = -outward
        x_axis = self.x_axis - np.dot(self.x_axis, z_axis) * z_axis
        x_axis /= np.linalg.norm(x_axis)
        return np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))

    def preload(self, tip: np.ndarray) -> None:
        rotation = self.rotation(UP)
        reset_arm_pose(self.sim, self.robot, self.site, tip + UP * TIP_FROM_TCP, rotation)
        tip = self.tip_position()
        self.data.qpos[self.joint:self.joint + 7] = part_pose(tip, 0)
        self.sim.forward()
        hand = self.model.eq_obj1id[self.weld]
        hand_rotation = self.data.xmat[hand].reshape(3, 3)
        self.model.eq_data[self.weld, 3:6] = hand_rotation.T @ (tip - self.data.xpos[hand])
        self.model.eq_data[self.weld, 6:10] = Rotation.from_matrix(hand_rotation.T).as_quat(scalar_first=True)
        self.data.eq_active[self.weld] = True
        self.sim.forward()
        for index, robot in enumerate(self.env.robots):
            site = robot.eef_site_id["right"]
            self.action[index * self.width:(index + 1) * self.width] = np.r_[
                self.data.site_xpos[site],
                Rotation.from_matrix(self.data.site_xmat[site].reshape(3, 3)).as_rotvec(),
                1.0 if index == ARM else -1.0,
            ]

    def tip_position(self) -> np.ndarray:
        rotation = self.data.site_xmat[self.site].reshape(3, 3)
        return self.data.site_xpos[self.site] + rotation[:, 2] * TIP_FROM_TCP

    def rod_position(self) -> np.ndarray:
        return self.data.xpos[self.rod].copy()

    def release_and_retreat(self, outward: np.ndarray) -> None:
        start = self.tip_position()
        self.data.eq_active[self.weld] = False
        self.action[(ARM + 1) * self.width - 1] = -1.0
        for distance in np.r_[np.linspace(0, 0.028, 14), np.repeat(0.028, 26)]:
            self.command_tip(start + outward * distance, outward)

    def command_tip(self, position: np.ndarray, outward: np.ndarray) -> float:
        rotation = self.rotation(outward)
        self.action[ARM * self.width:ARM * self.width + 6] = np.r_[
            position + outward * TIP_FROM_TCP, Rotation.from_matrix(rotation).as_rotvec(),
        ]
        self.env.step(self.action)
        total = 0.0
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact[:self.data.ncon]):
            a, b = self.model.geom_bodyid[contact.geom]
            if (a in self.tool_bodies and b in self.receivers) or (b in self.tool_bodies and a in self.receivers):
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                total += np.linalg.norm(wrench[:3])
        return total


class GroundTruthBore:
    def __init__(self, arm: MujocoInsertionArm, request: HoleRequest = ROD_REQUEST):
        self.arm = arm
        self.request = request

    def pose(self) -> BorePose:
        fixture = self.arm.model.body(TOP).id
        local = nominal_bore(self.request.slot).mouth - seat(3)[0]
        rotation = self.arm.data.xmat[fixture].reshape(3, 3)
        return BorePose(self.arm.data.xpos[fixture] + rotation @ local, rotation @ UP)

    def estimate(self) -> BorePose:
        pose = self.pose()
        radius = TIE_BORE_RADII[self.request.slot - 1] * SCALE
        occupied = False
        for name in TIE_RODS:
            if name == ROD:
                continue
            position = self.arm.data.xpos[self.arm.model.body(name).id]
            delta = pose.mouth - position
            depth = delta @ pose.outward
            offset = np.linalg.norm(delta - depth * pose.outward)
            if 0.005 < depth < 0.150 and offset < radius:
                occupied = True
                break
        size = BoreSize.SMALL if self.request.slot <= 4 else BoreSize.LARGE
        return require_open_hole(self.request, HoleObservation(self.request.slot, size, pose, occupied))


class WristBore:
    def __init__(
        self, arm: MujocoInsertionArm, request: HoleRequest, renderer: mujoco.Renderer,
        depth: bool, preview: Path | None,
    ):
        self.arm = arm
        self.request = request
        self.renderer = renderer
        self.depth = depth
        self.preview = preview

    def estimate(self) -> BorePose:
        camera = self.arm.model.camera(WRIST).id
        renderer = self.renderer
        renderer.update_scene(self.arm.data, camera=WRIST)
        rgb = renderer.render().copy()
        depth = None
        if self.depth:
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
        focal = 0.5 * rgb.shape[0] / np.tan(np.deg2rad(self.arm.model.cam_fovy[camera] / 2))
        frame = WristFrame(
            rgb, self.arm.data.cam_xpos[camera].copy(),
            self.arm.data.cam_xmat[camera].reshape(3, 3).copy(), focal, depth,
        )
        if self.preview:
            Image.fromarray(rgb).save(self.preview)
        radius = TIE_BORE_RADII[0 if self.request.size == BoreSize.SMALL else -1] * SCALE
        try:
            target, pixel = estimate_bore(frame, nominal_bore(self.request.slot), radius)
        except InsertionFailed as error:
            raise InsertionFailed(
                f"wrist RGB could not confirm an open {self.request.size.value} hole "
                f"at slot {self.request.slot:02d}: {error}"
            ) from error
        if self.preview:
            image = Image.fromarray(rgb)
            overlay = ImageDraw.Draw(image)
            x, y = pixel
            overlay.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(255, 187, 55), width=2)
            overlay.point((x, y), fill=(255, 187, 55))
            image.save(self.preview)
        return require_open_hole(
            self.request, HoleObservation(self.request.slot, self.request.size, target, occupied=False)
        )


def verify_seated(arm: MujocoInsertionArm, actual: BorePose) -> tuple[float, float]:
    displacement = actual.mouth - arm.rod_position()
    depth = float(displacement @ actual.outward)
    lateral = float(np.linalg.norm(displacement - depth * actual.outward))
    bore_inradius = TIE_BORE_RADII[ROD_REQUEST.slot - 1] * np.cos(np.pi / TIE_BORE_SEGMENTS)
    radial_clearance = (bore_inradius - TIE_ROD_SHAFT_RADIUS) * SCALE
    if abs(depth - DEPTH) > 0.0015 or lateral > radial_clearance:
        raise RuntimeError(f"rod missed seat: depth={depth * 1000:.2f} mm, offset={lateral * 1000:.2f} mm")
    if arm.data.eq_active[arm.weld] or np.linalg.norm(arm.data.cvel[arm.rod]) > 0.015:
        raise RuntimeError("rod did not remain seated after release")
    return depth, lateral


class OffsetPose:
    def __init__(self, source: PoseSource, millimeters: float):
        self.source = source
        self.offset = np.array((millimeters / 1000, 0.0, 0.0))

    def estimate(self) -> BorePose:
        target = self.source.estimate()
        return BorePose(target.mouth + self.offset, target.outward)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", choices=("ground-truth", "wrist-rgb"), default="ground-truth")
    parser.add_argument("--depth", action="store_true", help="Let the wrist estimator refine the known plane with depth")
    parser.add_argument("--wrist-image", type=Path, help="Write the raw wrist frame and the selected bore")
    parser.add_argument("--bias-mm", type=float, default=0.0, help="Add a lateral pose error for a simulated trial")
    parser.add_argument("--no-low-align", action="store_true", help="Disable shallow-contact recovery for comparison")
    parser.add_argument(
        "--case", choices=("open", "fitted", "wrong-size"), default="open",
        help="Exercise the preflight with a clear bore, a fitted rod, or a size mismatch",
    )
    args = parser.parse_args()
    if args.pose != "wrist-rgb" and (args.depth or args.wrist_image):
        parser.error("--depth and --wrist-image require --pose wrist-rgb")
    with ExitStack() as stack:
        env = make_trial()
        stack.callback(env.close)
        env.reset()
        arm = MujocoInsertionArm(env)
        request = HoleRequest(6, ROD_REQUEST.size) if args.case == "wrong-size" else ROD_REQUEST
        initial_tip = nominal_bore(request.slot).mouth + np.array((-0.004, 0.002, 0.040))
        arm.preload(initial_tip)
        if args.case == "fitted":
            occupant = arm.model.joint("tie_rod_01_free").qposadr[0]
            arm.data.qpos[occupant:occupant + 7] = part_pose(seat(ROD_INDEX)[0] + STACK_SHIFT, 0)
            arm.sim.forward()
        oracle = GroundTruthBore(arm, request)
        source: PoseSource = oracle
        if args.pose == "wrist-rgb":
            renderer = stack.enter_context(closing(mujoco.Renderer(arm.model, width=480, height=480)))
            source = WristBore(arm, request, renderer, args.depth, args.wrist_image)
        if args.bias_mm:
            source = OffsetPose(source, args.bias_mm)
        low = None if args.no_low_align else LowAlignmentSettings()
        settings = InsertSettings(depth=DEPTH, low_alignment=low)

        def report_recenter(offset: np.ndarray) -> None:
            print(f"low alignment recentered {1000 * np.linalg.norm(offset):.2f} mm", flush=True)

        try:
            estimate, force = run_insertion(arm, source, settings, on_recenter=report_recenter)
        except InsertionFailed as error:
            if args.case == "open" or arm.data.time != 0:
                raise
            print(f"{args.case}: rejected before motion ({error})")
            return
        if args.case != "open":
            raise RuntimeError(f"{args.case} test should have been rejected before motion")
        arm.release_and_retreat(estimate.outward)
        actual = oracle.pose()
        depth, lateral = verify_seated(arm, actual)
        error = np.linalg.norm(estimate.mouth - actual.mouth)
        print(
            f"{ROD} seated: depth={1000 * depth:.2f} mm, bore error={1000 * error:.2f} mm, "
            f"lateral error={1000 * lateral:.2f} mm, peak contact={force:.2f} N, released"
        )


if __name__ == "__main__":
    main()
