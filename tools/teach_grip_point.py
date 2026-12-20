"""Hand-teach the brass plate grip point for tools/real_brass_lift.py.

The arm floats in gravity compensation while the gripper holds open. Guide the open jaws
around the plate rim at the grip depth, press Enter, then guide the arm back to rest.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get("FUSE_SIM_DIR", ROOT.parent / "hackathon-base" / "sim"))
sys.path[:0] = [str(ROOT), str(SIM)]

from yam_sim import kinematics as kin, spec  # noqa: E402

OPEN = .55
OUT = ROOT / "outputs/real-brass-pickup/taught-grip.json"


def main():
    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.robots.utils import ArmType, GripperType
    from yam_sim.backends import mac_can
    mac_can.install()
    mac_can.clear_motor_errors(spec.REAL_CAN_CHANNEL)
    robot = get_yam_robot(channel=spec.REAL_CAN_CHANNEL, arm_type=ArmType.YAM, gripper_type=GripperType.LINEAR_4310,
                          zero_gravity_mode=True)
    kp, kd = np.zeros(7), np.array(robot._grav_comp_kd, float).copy()
    kp[6], kd[6] = robot._kp[6], robot._kd[6]
    stop, target = threading.Event(), {"g": float(robot.get_observations()["gripper_pos"][0])}

    def hold_gripper():
        while not stop.is_set():
            obs = robot.get_observations()
            target["g"] += np.clip(OPEN - target["g"], -.5 / 30, .5 / 30)
            pos = np.r_[obs["joint_pos"][:6], target["g"]]
            robot.command_joint_state({"pos": pos, "vel": np.zeros(7), "kp": kp, "kd": kd})
            time.sleep(1 / 30)

    worker = threading.Thread(target=hold_gripper, daemon=True)
    worker.start()
    try:
        input("\nArm floats (gravity comp), jaws opening. Guide the open jaws straight down around the plate rim\n"
              "at the grip depth (rim about 1 cm between the pads, pads across the plate's faces), hold still,\n"
              "then press Enter: ")
        qs = []
        for _ in range(15):
            qs.append(np.asarray(robot.get_observations()["joint_pos"], float)[:6])
            time.sleep(1 / 30)
        q = np.mean(qs, axis=0)
        xyz, rot = kin.fk(q)
        fingers = rot[:, 0] * [1, 1, 0]
        normal = fingers / np.linalg.norm(fingers)
        tilt = float(np.rad2deg(np.arccos(np.clip(-rot[2, 2], -1, 1))))
        taught = {"grip_xyz": xyz.tolist(), "normal": normal.tolist(), "q": q.tolist(),
                  "tool_tilt_from_vertical_deg": tilt, "time": time.time()}
        OUT.write_text(json.dumps(taught, indent=2) + "\n")
        print(json.dumps(taught))
        input("\nRecorded. Guide the arm back to its rest position, let it settle, then press Enter (motors release): ")
    finally:
        stop.set()
        worker.join(timeout=1)
        robot.close()
        print(f"taught grip: {OUT}")


if __name__ == "__main__":
    main()
