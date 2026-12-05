"""Replay the public assembly choreography with privileged MuJoCo state."""

import argparse
from contextlib import closing, nullcontext
from math import cos, pi, sin, sqrt
from xml.etree.ElementTree import SubElement

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from fuse_scene import (
    PIECES, SCALE, SIDE_ANGLES, TABLE_Z, TIE_ANGLES, geom, point_camera, workcell_arena,
)


FPS = 24
FRAME_SIZE = (960, 768)
UP = np.array((0.0, 0.0, 1.0))
GRASP_HEIGHT = {
    "electrode_lower": 30, "insulator": 31, "midplane": 1.75, "electrode_upper": 41,
    "rod_up": 87, "rod_down": 77, "trigger": 6, "fitting": 9,
}
STACK_BOTTOM = (12, 12, 53, 56.5, 62.5)
SIDE_BOTTOM = (48.75, 48.75, 23.5, 23.5, 68, 68)
BASES = ((-420, -90), (420, 90))
ARM_COLORS = ((0.69, 0.80, 0.92, 1), (0.88, 0.84, 0.74, 1))
JOINT_COLOR = (0.22, 0.27, 0.32, 1)


def radial(angle):
    angle *= pi / 180
    return np.array((cos(angle), sin(angle), 0))


def seat(index):
    if index < 5:
        return SCALE * (TABLE_Z + STACK_BOTTOM[index]) * UP, 0.0, None
    if index < 13:
        outward = radial(TIE_ANGLES[index - 5])
        z = 13.375 if index < 9 else 6.375
        return SCALE * (66 * outward + (TABLE_Z + z) * UP), 0.0, None
    side = index - 13
    angle = SIDE_ANGLES[side]
    outward = radial(angle)
    radius = 84 if index < 15 else 87
    return SCALE * (radius * outward + (TABLE_Z + SIDE_BOTTOM[side]) * UP), angle * pi / 180, outward


def yaw_matrix(yaw):
    return Rotation.from_rotvec(yaw * UP).as_matrix()


def part_pose(position, yaw):
    return np.r_[position, cos(yaw / 2), 0, 0, sin(yaw / 2)]


def smooth(t):
    return t**3 * (10 + t * (-15 + 6 * t))


def interpolate(start, end, t):
    return start + smooth(t) * (end - start)


def replay_model():
    arena = workcell_arena()
    for idx, ((x, y), color) in enumerate(zip(BASES, ARM_COLORS)):
        geom(arena.worldbody, "cylinder", (46, 50), (x, y, TABLE_Z + 50), color)
        geom(arena.worldbody, "cylinder", (31, 18), (x, y, TABLE_Z + 116), JOINT_COLOR)
        for label, shape, size, tint in (
            ("shoulder", "sphere", (22,), JOINT_COLOR),
            ("upper", "capsule", (16, 150), color),
            ("elbow", "sphere", (21,), JOINT_COLOR),
            ("forearm", "capsule", (13, 145), color),
            ("wrist", "sphere", (15,), JOINT_COLOR),
            ("palm", "box", (24, 12, 6), color),
            ("jaw_a", "box", (3.8, 8, 12), JOINT_COLOR),
            ("jaw_b", "box", (3.8, 8, 12), JOINT_COLOR),
        ):
            body = SubElement(arena.worldbody, "body", name=f"arm{idx}_{label}", mocap="true")
            geom(body, shape, size, (0, 0, 0), tint, visual=True)

    camera = arena.worldbody.find("./camera[@name='agentview']")
    surface = SCALE * TABLE_Z
    point_camera(camera, (0.50, -1.28, surface + 1.29), (0, 0, surface + 0.19), 47)
    visual = arena.root.find("visual")
    SubElement(visual, "global", offwidth=str(FRAME_SIZE[0]), offheight=str(FRAME_SIZE[1]))
    return mujoco.MjModel.from_xml_string(arena.get_xml())


def arm_pose(model, data, index, target, yaw, opening):
    shoulder = SCALE * np.array((*BASES[index], TABLE_Z + 140))
    wrist = target + 40 * SCALE * UP
    offset = wrist - shoulder
    distance = np.linalg.norm(offset)
    upper, lower = 300 * SCALE, 290 * SCALE
    if not abs(upper - lower) < distance < upper + lower:
        raise ValueError(f"Illustrated arm {index} cannot reach {target} ({distance:.3f} m from shoulder)")
    axis = offset / distance
    side = UP - np.dot(UP, axis) * axis
    if np.linalg.norm(side) < 0.001:
        side = np.array((0.0, 1.0, 0.0))
    side /= np.linalg.norm(side)
    along = (upper**2 - lower**2 + distance**2) / (2 * distance)
    elbow = shoulder + along * axis + sqrt(upper**2 - along**2) * side

    def place(label, position, quaternion=(1, 0, 0, 0)):
        idx = model.body(f"arm{index}_{label}").mocapid[0]
        data.mocap_pos[idx] = position
        data.mocap_quat[idx] = quaternion

    def link(label, start, end):
        direction = end - start
        direction /= np.linalg.norm(direction)
        turn_axis = np.cross(UP, direction)
        angle = np.arctan2(np.linalg.norm(turn_axis), np.dot(UP, direction))
        if np.linalg.norm(turn_axis) < 1e-8:
            turn_axis = np.array((1.0, 0.0, 0.0))
        turn_axis /= np.linalg.norm(turn_axis)
        rotation = Rotation.from_rotvec(angle * turn_axis).as_quat(scalar_first=True)
        place(label, (start + end) / 2, rotation)

    place("shoulder", shoulder)
    link("upper", shoulder, elbow)
    place("elbow", elbow)
    link("forearm", elbow, wrist)
    place("wrist", wrist)
    hand = part_pose(target, yaw)[3:]
    place("palm", target + 22 * SCALE * UP, hand)
    jaw_axis = yaw_matrix(yaw)[:, 0]
    place("jaw_a", target + opening * jaw_axis, hand)
    place("jaw_b", target - opening * jaw_axis, hand)


def frames(writer, renderer, data, title, detail, camera="agentview"):
    if writer is None:
        return
    renderer.update_scene(data, camera=camera)
    image = Image.fromarray(renderer.render())
    hud = ImageDraw.Draw(image)
    hud.rectangle((0, 0, image.width, 65), fill=(17, 22, 29))
    hud.text((20, 10), title, fill=(249, 249, 251), font_size=22)
    hud.text((20, 38), detail, fill=(171, 199, 219), font_size=15)
    writer.send(image.tobytes())


def play(model, data, renderer=None, writer=None):
    home = [SCALE * np.array((x * 0.60, y * 0.60, TABLE_Z + 235)) for x, y in BASES]
    for index, position in enumerate(home):
        arm_pose(model, data, index, position, 0.0, 0.027)
    mujoco.mj_forward(model, data)

    settled = {}
    for _ in range(FPS):
        frames(writer, renderer, data, "Fuse assembly practice", "19 placements · scripted privileged-state replay")

    for index, (name, kind, _, start_yaw) in enumerate(PIECES):
        arm = index % 2
        address = model.joint(f"{name}_free").qposadr[0]
        joint = data.qpos[address:address + 7]
        origin = joint[:3].copy()
        target, end_yaw, outward = seat(index)
        start_offset = GRASP_HEIGHT[kind] * SCALE * UP
        if kind in {"insulator", "midplane"}:
            inward = np.array((1.0 if index % 2 == 0 else -1.0, 0.0, 0.0))
            start_offset += SCALE * 60 * inward
        pickup = origin + start_offset
        preseat = target + (0.075 * outward if outward is not None else 0.062 * UP)
        cruise_z = max(origin[2], preseat[2]) + 0.115
        lift = origin.copy()
        lift[2] = cruise_z
        across = preseat.copy()
        across[2] = cruise_z
        title = f"{index + 1:02d} / {len(PIECES)}  ·  {name.replace('_', ' ').title()}"
        side = ("Left", "Right")[arm]
        angle_delta = (end_yaw - start_yaw + pi) % (2 * pi) - pi
        base = SCALE * np.array((*BASES[arm], TABLE_Z))
        pick_heading = np.arctan2(*(pickup - base)[[1, 0]])

        def move(phase, start, end, count, carry=False, rotation=(0.0, 0.0), fingers=(0.027, 0.027)):
            for tick in range(1, count + 1):
                t = tick / count
                point = interpolate(start, end, t)
                turn = interpolate(*rotation, t)
                holding_yaw = start_yaw + turn
                arm_target = point + yaw_matrix(turn) @ start_offset if carry else point
                arm_pose(model, data, arm, arm_target, pick_heading + turn, interpolate(*fingers, t))
                if carry:
                    joint[:] = part_pose(point, holding_yaw)
                mujoco.mj_forward(model, data)
                frames(writer, renderer, data, title, f"{side} arm  ·  {phase}")

        hover = pickup + 0.08 * UP
        move("Approach", home[arm], hover, 10)
        move("Descend", hover, pickup, 7)
        grip = 0.011 if kind in {"rod_up", "rod_down", "trigger", "fitting"} else 0.019
        move("Close gripper", pickup, pickup, 4, fingers=(0.027, grip))
        closed = (grip, grip)
        rotated = (angle_delta, angle_delta)
        move("Lift", origin, lift, 7, carry=True, fingers=closed)
        move("Transfer", lift, across, 14, carry=True, rotation=(0.0, angle_delta), fingers=closed)
        move("Align", across, preseat, 9, carry=True, rotation=rotated, fingers=closed)
        phase = "Side insertion" if outward is not None else "Seat from above"
        move(phase, preseat, target, 8, carry=True, rotation=rotated, fingers=closed)
        settled[address] = part_pose(target, end_yaw)
        joint[:] = settled[address]
        at_seat = target + yaw_matrix(angle_delta) @ start_offset
        move("Open gripper", at_seat, at_seat, 4, rotation=rotated, fingers=(grip, 0.027))
        clear = at_seat + 0.10 * UP
        if outward is not None:
            clear += 0.08 * outward
        move("Clear fixture", at_seat, clear, 7, rotation=rotated)
        move("Retreat", clear, home[arm], 9, rotation=(angle_delta, 0.0))
        print(f"{index + 1:02d}: {name} seated", flush=True)

    assert len(settled) == 19
    for address, pose in settled.items():
        assert np.allclose(data.qpos[address:address + 7], pose)
    final_camera = mujoco.MjvCamera()
    final_camera.lookat[:] = (0, 0, SCALE * (TABLE_Z + 50))
    final_camera.distance = 0.63
    final_camera.azimuth = 120
    final_camera.elevation = -24
    for _ in range(2 * FPS):
        frames(writer, renderer, data, "Assembly complete", "19 / 19 verified poses · simulator-state check", final_camera)
    print("19/19 verified poses and all gripper paths within illustrated reach.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="Write the RGB overview replay to an MP4")
    args = parser.parse_args()
    context = nullcontext()
    if args.video:
        from imageio_ffmpeg import write_frames

        context = closing(write_frames(args.video, FRAME_SIZE, fps=FPS, codec="libx264", quality=8))
    model = replay_model()
    data = mujoco.MjData(model)
    rendering = nullcontext()
    if args.video:
        rendering = closing(mujoco.Renderer(model, width=FRAME_SIZE[0], height=FRAME_SIZE[1]))
    with rendering as renderer, context as writer:
        if writer is not None:
            writer.send(None)
        play(model, data, renderer, writer)


if __name__ == "__main__":
    main()
