"""Run the brass plate pickup of tools/run_brass_stack.py:stack() through `lift` on the real YAM.

Same waypoints and gripper commands as the sim routine. The holder pose comes from the
top-camera measurement, and the MuJoCo pad-contact check is replaced by jaw stall plus
wrist RGB. Each phase waits for Enter. After `lift` the arm holds the plate and waits.

    python tools/real_brass_lift.py --dry-run --yes      i2rt sim robot, no hardware
    python tools/real_brass_lift.py                      real arm, stepwise
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get("FUSE_SIM_DIR", ROOT.parent / "hackathon-base" / "sim"))
sys.path[:0] = [str(ROOT), str(SIM)]

from tools.run_electrode_placement import build_loaded_spec  # noqa: E402
from yam_sim import kinematics as kin, scene, spec  # noqa: E402

HZ = 30.
GRIP_Z = .086425          # stack(): rim grasp height above the mat
DISC_CENTER_Z = .0505     # arrange_loaded_fixtures: disc center height in the cradle
DISC_R, DISC_HALF_T = .045925, .003015
OPEN, CLOSED = .55, .02   # stack() gripper commands, 0 closed .. 1 open (95 mm)
MAX_TRACK_RAD = np.deg2rad(15.)
MAX_BIAS_RAD = np.deg2rad(8.)
BIAS_GAIN = 1.5           # 1/s integral action on joint error (gravity sag)
MAX_FEEDBACK_AGE_S = .2
WRIST_URL = "http://127.0.0.1:8091/stream"


class Abort(Exception):
    pass


class Servo:
    """Owns all commands: ref + integral sag correction, with tracking and feedback checks."""

    def __init__(self, robot, real):
        self.robot, self.real = robot, real
        self.lock = threading.Lock()
        q, g = self.read()
        self.ref_q, self.ref_g = q.copy(), g
        self.bias = np.zeros(6)
        self.fault = None
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def read(self):
        obs = self.robot.get_observations()
        return np.asarray(obs["joint_pos"], float)[:6], float(np.asarray(obs["gripper_pos"]).ravel()[0])

    def feedback_problem(self):
        if not self.real:
            return None
        chain = self.robot.motor_chain
        if not chain.running:
            return "motor communication chain stopped"
        age = time.time() - min(float(s.timestamp) for s in chain.read_states())
        return f"motor feedback {age*1000:.0f} ms old" if age > MAX_FEEDBACK_AGE_S else None

    def run(self):
        while not self.stop.is_set():
            q, g = self.read()
            with self.lock:
                err = self.ref_q - q
                if self.fault is None:
                    problem = self.feedback_problem()
                    worst = int(np.argmax(np.abs(err)))
                    if problem is None and abs(err[worst]) > MAX_TRACK_RAD:
                        problem = f"joint{worst+1} tracking error {np.rad2deg(err[worst]):+.2f} deg"
                    if problem:
                        self.fault = problem
                        self.ref_q = q.copy()
                        err = np.zeros(6)
                self.bias = np.clip(self.bias + BIAS_GAIN * err / HZ, -MAX_BIAS_RAD, MAX_BIAS_RAD)
                cmd = np.r_[self.ref_q + self.bias, self.ref_g]
                self.samples.append({"t": time.time(), "q": q.tolist(), "ref": self.ref_q.tolist(),
                                     "bias": self.bias.tolist(), "g": g, "ref_g": self.ref_g})
            self.robot.command_joint_pos(cmd)
            time.sleep(1 / HZ)

    def set(self, q=None, g=None):
        with self.lock:
            if self.fault:
                raise Abort(self.fault)
            if q is not None:
                self.ref_q = np.asarray(q, float).copy()
            if g is not None:
                self.ref_g = float(g)

    def clear_fault(self):
        with self.lock:
            self.fault = None

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)


class Pickup:
    def __init__(self, servo, holder, base_from_plane, wrist, out, real, confirm, taught=None,
                 *, approach_clearance=.090, lift_clearance=.094, staging_inset=0.):
        self.servo, self.real, self.out, self.confirm = servo, real, out, confirm
        self.events = []
        self.wrist = wrist
        self.approach_clearance = approach_clearance
        self.lift_clearance = lift_clearance
        self.staging_inset = staging_inset
        if taught is not None:
            self.start, self.normal = np.array(taught["grip_xyz"]), np.array(taught["normal"])
        else:
            cx, cy = holder["center_m"]
            yaw = np.deg2rad(holder["yaw_deg"])
            center_height = holder.get("plate_center_height_m", DISC_CENTER_Z)
            grip_height = center_height + GRIP_Z - DISC_CENTER_Z
            self.start = (base_from_plane @ np.r_[cx, cy, grip_height, 1.])[:3]
            self.normal = base_from_plane[:3, :3] @ np.r_[np.cos(yaw), np.sin(yaw), 0.]
        self.down = kin.tool_rotation(np.pi / 2, np.arctan2(-self.normal[0], self.normal[1]))
        self.disc_center = self.start + [0., 0., DISC_CENTER_Z - GRIP_Z]
        self.holding = False

    def phase(self, name, **metrics):
        self.events.append({"phase": name, "time": time.time(), **metrics})
        print(json.dumps(self.events[-1]), flush=True)

    def gate(self, name, what):
        print(f"\n== {name}: {what}")
        if self.confirm:
            input("   Enter = run all phases through lift  (Ctrl-C = stop and hold) ")
            self.confirm = False

    def q_now(self):
        return self.servo.read()[0]

    def plan(self, target, rotation, speed=.02):
        q = self.q_now()
        point, orientation = kin.fk(q)
        turn = Slerp([0, 1], Rotation.from_matrix([orientation, rotation]))
        angle = (Rotation.from_matrix(orientation).inv() * Rotation.from_matrix(rotation)).magnitude()
        n = max(1, int(np.ceil(np.linalg.norm(target - point) / (speed / HZ))), int(np.ceil(angle / (.15 / HZ))))
        path, seed = [], self.servo.ref_q.copy()
        for f in np.linspace(0., 1., n + 1)[1:]:
            xyz = (1 - f) * point + f * np.asarray(target)
            nxt, ok = kin.ik(xyz, turn(f).as_matrix(), seed, max_iters=100)
            if not ok:
                raise Abort(f"no IK near {np.round(xyz, 4).tolist()}")
            if np.abs(nxt - seed).max() > .05:
                raise Abort(f"IK jumped {np.rad2deg(np.abs(nxt - seed).max()):.1f} deg near {np.round(xyz, 4).tolist()}")
            path.append(nxt)
            seed = nxt
        return path

    def follow(self, path):
        for q in path:
            self.servo.set(q=q)
            time.sleep(1 / HZ)

    def settle(self, target, verify, timeout=6.):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            self.servo.set()
            error = float(np.linalg.norm(kin.fk(self.q_now())[0] - target))
            if error <= verify:
                return error
            time.sleep(.1)
        raise Abort(f"arm missed waypoint {np.round(target, 4).tolist()} by {error*1000:.1f} mm")

    def move(self, target, rotation, verify):
        self.follow(self.plan(np.asarray(target, float), rotation))
        return self.settle(np.asarray(target, float), verify)

    def joint_move(self, q_target, speed=.15):
        start = self.servo.ref_q.copy()
        n = max(1, int(np.abs(q_target - start).max() / (speed / HZ)))
        self.follow([start + (q_target - start) * i / n for i in range(1, n + 1)])

    def grip(self, opening, rate=.5):
        g0 = self.servo.ref_g
        for g in np.linspace(g0, opening, max(2, int(abs(opening - g0) / (rate / HZ))))[1:]:
            self.servo.set(g=g)
            time.sleep(1 / HZ)
        time.sleep(1.)
        return self.servo.read()[1]

    def jaw_stall(self, lo, hi):
        g1 = self.servo.read()[1]
        time.sleep(.3)
        g2 = self.servo.read()[1]
        return lo <= g2 <= hi and abs(g2 - g1) < .01, g2

    def plate_in_tcp(self):
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        u = np.cross([0., 0., 1.], self.normal)
        u /= np.linalg.norm(u)
        pts = [self.disc_center + o * self.normal + DISC_R * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * [0, 0, 1.])
               for o in (-DISC_HALF_T, DISC_HALF_T)]
        xyz, rot = kin.fk(self.q_now())
        return (np.vstack(pts) - xyz) @ rot

    def wrist_brass_fraction(self, plate_tcp, name):
        if self.wrist is None:
            return None
        frame = grab_wrist()
        k, d, tcp_from_cam = self.wrist
        cam = (plate_tcp - tcp_from_cam[:3, 3]) @ tcp_from_cam[:3, :3]
        cam = cam[cam[:, 2] > .01]
        if len(cam) < 10:
            raise Abort("plate is not in front of the wrist camera")
        uv, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), k, d)
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(uv[:, 0].astype(np.int32)), 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        brass = (hsv[..., 0] >= 10) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 70)
        inside = mask.astype(bool)
        fraction = float(brass[inside].mean()) if inside.any() else 0.
        vis = frame.copy()
        cv2.polylines(vis, [cv2.convexHull(uv[:, 0].astype(np.int32))], True, (0, 0, 255), 2)
        vis[brass & inside] = (.5 * vis[brass & inside] + [0, 127, 0]).astype(np.uint8)
        cv2.imwrite(str(self.out / f"wrist-{name}.jpg"), vis)
        return fraction

    def run(self, args):
        pre = self.start + [0, 0, self.approach_clearance]
        mid = self.start + [0, 0, .040]
        lift = self.start + [0, 0, self.lift_clearance]
        self.phase("plan", grip_point=self.start.round(4).tolist(), normal=self.normal.round(3).tolist())
        self.gate("home", "joint move to the HOME pose, gripper open")
        self.joint_move(np.asarray(spec.HOME[:6], float))
        self.grip(float(spec.HOME[6]))
        self.settle(kin.fk(np.asarray(spec.HOME[:6], float))[0], .008)
        self.gate("approach", f"TCP to {1000*self.approach_clearance:.0f} mm above the grip point at 2 cm/s, pointing down")
        if self.staging_inset:
            self.move(pre - [self.staging_inset, 0, 0], self.down, .006)
        self.phase("approach", error_mm=self.move(pre, self.down, .005) * 1000)
        self.gate("open", f"gripper to {OPEN}")
        self.phase("open", gripper=self.grip(OPEN))
        self.gate("descend", "TCP down to 40 mm above, then to the grip point, at 2 cm/s")
        self.move(mid, self.down, .005)
        self.phase("descend", error_mm=self.move(self.start, self.down, .005) * 1000)
        self.gate("grip", f"close gripper to {CLOSED}")
        self.grip(CLOSED)
        stalled, g = self.jaw_stall(args.stall_lo, args.stall_hi)
        self.holding = True
        plate_tcp = self.plate_in_tcp()
        before = self.wrist_brass_fraction(plate_tcp, "gripped")
        self.phase("grip", gripper=g, jaw_stall=stalled, wrist_brass_fraction=before)
        if self.real and not stalled:
            raise Abort(f"jaws did not stall on the plate: gripper {g:.3f}, expected {args.stall_lo}..{args.stall_hi}")
        self.gate("lift", f"TCP up {1000*self.lift_clearance:.0f} mm at 2 cm/s")
        error = self.move(lift, self.down, .006)
        stalled, g = self.jaw_stall(args.stall_lo, args.stall_hi)
        after = self.wrist_brass_fraction(plate_tcp, "lifted")
        rgb_ok = None if before is None else bool(before >= .15 and after >= .6 * before)
        self.phase("lift", error_mm=error * 1000, gripper=g, jaw_stall=stalled,
                   wrist_brass_fraction=after, wrist_rgb_held=rgb_ok)
        if self.real and not (stalled and rgb_ok):
            raise Abort("grip check failed after lift: " +
                        f"jaw_stall={stalled} (gripper {g:.3f}), wrist_rgb_held={rgb_ok} ({before} -> {after})")
        return pre

    def put_back_and_rest(self):
        pre = self.start + [0, 0, self.approach_clearance]
        if self.holding:
            print("\n== put back: lower into the holder, open, retract")
            self.move(self.start, self.down, .006)
            self.grip(OPEN)
            self.holding = False
        xyz = kin.fk(self.q_now())[0]
        near = np.linalg.norm(xyz[:2] - pre[:2])
        if near < .02:
            self.move(pre, self.down, .01)
            if self.staging_inset:
                self.move(pre - [self.staging_inset, 0, 0], self.down, .01)
        elif near < .12:
            self.move(xyz + [0, 0, .05], self.down, .01)
        self.joint_move(np.asarray(spec.HOME[:6], float))
        self.joint_move(np.zeros(6))
        self.servo.set(g=0.)
        time.sleep(1.)


def grab_wrist(timeout=3.):
    with urllib.request.urlopen(WRIST_URL, timeout=timeout) as r:
        data, until = b"", time.monotonic() + timeout
        while time.monotonic() < until:
            data += r.read(65536)
            s = data.find(b"\xff\xd8")
            e = data.find(b"\xff\xd9", s)
            if s >= 0 and e > s:
                frame = cv2.imdecode(np.frombuffer(data[s:e + 2], np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    return cv2.rotate(frame, cv2.ROTATE_180)
    raise Abort("no wrist camera frame")


def geometry(station, holder_file):
    load = lambda name: json.loads((station / name).read_text())
    calibration = load("cameras.json")
    _, base_from_plane = build_loaded_spec(scene, load("table.json"), calibration, load("loaded-fixtures.json"),
                                           ROOT / "outputs/official-asset-bank")
    wrist = calibration["cameras"]["wrist"]
    k = np.array(wrist["intrinsics"], float)
    d = np.array(wrist["distortion"], float) * [1, 1, -1, -1, 1]
    holder = json.loads(holder_file.read_text())
    return holder.get("brass_holder", holder), base_from_plane, (k, d, np.array(calibration["tcp_from_wrist"]))


def menu():
    while True:
        try:
            choice = input("\nHolding.  p + Enter = put the plate back (if held), retract, rest, exit\n"
                           "          x + Enter = exit NOW: motors released, the arm falls\n> ").strip().lower()
        except KeyboardInterrupt:
            print("\n(holding)")
            continue
        if choice in ("p", "x"):
            return choice


def hold_after(servo, report, exc):
    if servo.fault is None:
        servo.set(q=servo.read()[0])
    report.setdefault("stops", []).append(str(exc) or "stopped by user")
    print(f"\nSTOPPED: {report['stops'][-1]}. Holding the measured pose.")
    servo.clear_fault()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--holder", type=Path, default=ROOT / "outputs/real-brass-pickup/holder-measure/holder_fit.json")
    parser.add_argument("--grip", type=Path, help="taught grip point from tools/teach_grip_point.py (overrides --holder)")
    parser.add_argument("--station", type=Path, default=ROOT / "event-assets/fuse-station")
    parser.add_argument("--stall-lo", type=float, default=.035)
    parser.add_argument("--stall-hi", type=float, default=.15)
    parser.add_argument("--clearance-mm", type=float, help="override both approach and lift heights")
    parser.add_argument("--staging-inset-mm", type=float, default=0., help="turn down at this X inset before approaching")
    parser.add_argument("--dry-run", action="store_true", help="i2rt sim robot, no hardware, no camera checks")
    parser.add_argument("--yes", action="store_true", help="do not wait for Enter (dry run only)")
    args = parser.parse_args()
    if args.yes and not args.dry_run:
        sys.exit("--yes is only allowed with --dry-run")
    if args.clearance_mm is not None and not 40. <= args.clearance_mm <= 100.:
        parser.error("--clearance-mm must be between 40 and 100")
    if not 0. <= args.staging_inset_mm <= 100.:
        parser.error("--staging-inset-mm must be between 0 and 100")

    holder, base_from_plane, wrist = geometry(args.station, args.holder)
    out = ROOT / "outputs/real-brass-pickup" / time.strftime("run-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.robots.utils import ArmType, GripperType
    if not args.dry_run:
        from yam_sim.backends import mac_can
        mac_can.install()
        mac_can.clear_motor_errors(spec.REAL_CAN_CHANNEL)
    robot = get_yam_robot(channel=spec.REAL_CAN_CHANNEL, arm_type=ArmType.YAM, gripper_type=GripperType.LINEAR_4310,
                          zero_gravity_mode=False, sim=args.dry_run)
    servo = Servo(robot, real=not args.dry_run)
    taught = json.loads(args.grip.read_text()) if args.grip else None
    clearance = None if args.clearance_mm is None else args.clearance_mm / 1000.
    pickup = Pickup(servo, holder, base_from_plane, None if args.dry_run else wrist, out,
                    real=not args.dry_run, confirm=not args.yes, taught=taught,
                    approach_clearance=.090 if clearance is None else clearance,
                    lift_clearance=.094 if clearance is None else clearance,
                    staging_inset=args.staging_inset_mm / 1000.)
    report = {"holder": holder, "taught_grip": taught, "dry_run": args.dry_run, "events": pickup.events}
    report["passed"] = report["rested"] = False
    try:
        try:
            pickup.run(args)
            report["passed"] = True
        except (Abort, KeyboardInterrupt) as exc:
            hold_after(servo, report, exc)
        while True:
            if not args.yes and menu() == "x":
                break
            try:
                pickup.put_back_and_rest()
                report["rested"] = True
                break
            except (Abort, KeyboardInterrupt) as exc:
                hold_after(servo, report, exc)
    finally:
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (out / "samples.json").write_text(json.dumps(servo.samples))
        servo.close()
        robot.close()
        print(f"report: {out / 'report.json'}")


if __name__ == "__main__":
    main()
