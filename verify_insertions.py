"""Check aligned and offset insertion paths against the practice collision meshes."""

import mujoco
import numpy as np

from fuse_demo import UP, part_pose, replay_model, seat
from fuse_scene import BOSS_DEPTH, PIECES, SCALE


RECEIVERS = ("lower_insulator", "midplane", "upper_insulator")
SIDE_RECEIVERS = ("midplane", "midplane", "lower_insulator", "lower_insulator",
                  "upper_insulator", "upper_insulator")


def place(model, data, name, position, yaw):
    address = model.joint(f"{name}_free").qposadr[0]
    data.qpos[address:address + 7] = part_pose(position, yaw)


def deepest_contact(model, data, moving, receivers):
    depth = 0.0
    for item in data.contact[:data.ncon]:
        first, second = model.geom_bodyid[item.geom]
        if (first == moving and second in receivers) or (second == moving and first in receivers):
            depth = max(depth, -item.dist)
    return depth


def sweep(model, data, index, receivers, offset):
    name = PIECES[index][0]
    target, yaw, outward = seat(index)
    approach = 0.15 * UP if outward is None else 0.065 * outward
    # Stop just before shoulder seating. This verifies clearance through the opening.
    start = 0.002 / np.linalg.norm(approach)
    worst = 0.0
    moving = model.body(name).id
    for fraction in np.linspace(1, start, 56):
        place(model, data, name, target + fraction * approach + offset, yaw)
        mujoco.mj_forward(model, data)
        worst = max(worst, deepest_contact(model, data, moving, receivers))
    return worst


def settle_registration(model, data):
    """Lower the top boss through a free middle plate into the fixed lower socket."""
    lower_position, _, _ = seat(1)
    place(model, data, RECEIVERS[0], lower_position, 0)
    targets = [seat(index)[0] for index in (2, 3)]
    place(model, data, RECEIVERS[1], targets[0] + (0.0011, -0.0006, 0.00012), np.deg2rad(-0.65))
    place(
        model, data, RECEIVERS[2],
        targets[1] + (-0.0014, 0.00085, BOSS_DEPTH * SCALE + 0.004), np.deg2rad(0.85),
    )
    gravity = model.opt.gravity.copy()
    damping = model.dof_damping.copy()
    fixed = np.ones(model.nq, dtype=bool)
    stationary = np.ones(model.nv, dtype=bool)
    joints = []
    model.opt.gravity[:] = 0
    try:
        for name, acceleration in zip(RECEIVERS[1:], (0.8, 4.0)):
            joint = model.joint(f"{name}_free")
            qpos_start, qvel_start = joint.qposadr[0], joint.dofadr[0]
            pose = slice(qpos_start, qpos_start + 7)
            motion = slice(qvel_start, qvel_start + 6)
            fixed[pose] = False
            stationary[motion] = False
            body = model.body(name).id
            mass = model.body_mass[body]
            model.dof_damping[motion] = (mass * 17, mass * 17, mass * 17, 0.018, 0.018, 0.008)
            data.xfrc_applied[body, 2] = -mass * acceleration
            joints.append((name, pose, qvel_start, body))

        rest = data.qpos.copy()
        mujoco.mj_forward(model, data)
        for _ in range(650):
            mujoco.mj_step(model, data)
            for _, pose, qvel_start, _ in joints:
                qw, qx, qy, qz = data.qpos[pose][3:]
                yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                data.qpos[pose][3:] = part_pose((0, 0, 0), yaw)[3:]
                data.qvel[qvel_start + 3:qvel_start + 5] = 0
            data.qpos[fixed] = rest[fixed]
            data.qvel[stationary] = 0

        off_spec = []
        for (name, pose, _, _), target in zip(joints, targets):
            dx, dy, dz = data.qpos[pose][:3] - target
            qw, _, _, qz = data.qpos[pose][3:]
            yaw = abs(np.degrees(2 * np.arctan2(qz, qw)))
            print(
                f"{name} seated: offset={np.hypot(dx, dy) * 1000:.3f} mm, "
                f"height error={dz * 1000:.3f} mm, yaw={yaw:.3f} deg", flush=True,
            )
            if np.hypot(dx, dy) >= 0.0008 or abs(dz) >= 0.00045 or yaw >= 0.6:
                off_spec.append(name)
        assert not off_spec, f"Did not seat: {', '.join(off_spec)}"
    finally:
        for _, _, _, body in joints:
            data.xfrc_applied[body] = 0
        model.opt.gravity[:] = gravity
        model.dof_damping[:] = damping


def main():
    model = replay_model()
    data = mujoco.MjData(model)
    settle_registration(model, data)
    installed_rods = []
    for index in range(5, len(PIECES)):
        names = RECEIVERS if index < 13 else (SIDE_RECEIVERS[index - 13],)
        if index < 13:
            names += tuple(installed_rods)
        receivers = {model.body(name).id for name in names}
        name = PIECES[index][0]
        _, _, outward = seat(index)
        tangent = np.array((1.0, 0.0, 0.0)) if outward is None else np.cross(UP, outward)
        aligned = sweep(model, data, index, receivers, np.zeros(3))
        offset = sweep(model, data, index, receivers, 0.009 * tangent)
        print(f"{name}: aligned={aligned * 1000:.3f} mm, offset={offset * 1000:.3f} mm", flush=True)
        assert aligned < 0.0001, f"{name} encounters a collision along the aligned path"
        assert offset > 0.0002, f"{name} misses the receiver even when offset"
        if index < 13:
            position, yaw, _ = seat(index)
            place(model, data, name, position, yaw)
            installed_rods.append(name)
        else:
            data.qpos[model.joint(f"{name}_free").qposadr[0] + 2] += 1
    print("14 aligned paths clear and 14 offset paths blocked.")


if __name__ == "__main__":
    main()
