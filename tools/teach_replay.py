"""Teach the brass plate pickup by hand, then replay it.

    python tools/teach_replay.py teach            arm floats; record waypoints and gripper steps
    python tools/teach_replay.py replay           one Enter, then the recorded sequence
    python tools/teach_replay.py replay --dry-run i2rt sim robot

Teach keys (then Enter):  (empty) record waypoint with the measured jaw opening
                          c record a squeeze-close step here    o record an open step here
                          u undo last               d done
Arm and gripper are both in damp mode: move the jaws by hand. Steps save after each key.
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get("FUSE_SIM_DIR", ROOT.parent / "hackathon-base" / "sim"))
sys.path[:0] = [str(ROOT / "tools"), str(ROOT), str(SIM)]

from real_brass_lift import Abort, Servo, hold_after  # noqa: E402
from yam_sim import kinematics as kin, spec  # noqa: E402

OPEN, CLOSED = .55, .02
HZ = 30.
DEFAULT_FILE = ROOT / "outputs/real-brass-pickup/waypoints.json"
EXIT = threading.Event()


class ExitToRest(Exception):
    pass


def read_lines(lines):
    for line in sys.stdin:
        cmd = line.strip().lower()
        if cmd == "exit":
            EXIT.set()
        lines.put(cmd)


def check_exit(stoppable):
    if stoppable and EXIT.is_set():
        raise ExitToRest


def connect(dry_run, floating):
    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.robots.utils import ArmType, GripperType
    if not dry_run:
        from yam_sim.backends import mac_can
        mac_can.install()
        mac_can.clear_motor_errors(spec.REAL_CAN_CHANNEL)
    return get_yam_robot(channel=spec.REAL_CAN_CHANNEL, arm_type=ArmType.YAM, gripper_type=GripperType.LINEAR_4310,
                         zero_gravity_mode=floating, sim=dry_run)


def teach(path):
    robot = connect(False, True)
    kp, kd = np.zeros(7), np.array(robot._grav_comp_kd, float).copy()
    kd[6] = robot._kd[6]
    stop = threading.Event()

    def float_arm():
        while not stop.is_set():
            obs = robot.get_observations()
            pos = np.r_[obs["joint_pos"][:6], np.asarray(obs["gripper_pos"]).ravel()[0]]
            robot.command_joint_state({"pos": pos, "vel": np.zeros(7), "kp": kp, "kd": kd})
            time.sleep(1 / HZ)

    worker = threading.Thread(target=float_arm, daemon=True)
    worker.start()
    steps = []
    try:
        print(__doc__.split("Teach keys")[1])
        while True:
            key = input(f"[{len(steps)} steps] > ").strip().lower()
            obs = [robot.get_observations() for _ in range(10)]
            q = np.mean([np.asarray(o["joint_pos"], float)[:6] for o in obs], axis=0)
            g = float(np.mean([np.asarray(o["gripper_pos"]).ravel()[0] for o in obs]))
            if key == "":
                steps.append({"q": q.tolist(), "g": g})
                print("  waypoint", np.round(np.rad2deg(q), 1).tolist(), "tcp", np.round(kin.fk(q)[0], 3).tolist(),
                      "jaws", round(g, 3))
            elif key in ("o", "c"):
                steps.append({"q": q.tolist(), "g": OPEN if key == "o" else CLOSED})
                print("  gripper step:", "open" if key == "o" else "squeeze close", "(jaws now", round(g, 3), ")")
            elif key == "u" and steps:
                print("  removed", steps.pop())
            elif key == "d":
                break
            path.write_text(json.dumps({"steps": steps, "time": time.time()}, indent=2) + "\n")
        path.write_text(json.dumps({"steps": steps, "time": time.time()}, indent=2) + "\n")
        print(f"saved {len(steps)} steps to {path}")
        input("Guide the arm back to rest, let it settle, then press Enter (motors release): ")
    finally:
        stop.set()
        worker.join(timeout=1)
        robot.close()


def joint_move(servo, q_target, speed, stoppable=True):
    start = servo.ref_q.copy()
    n = max(1, int(np.abs(q_target - start).max() / (speed / HZ)))
    for i in range(1, n + 1):
        check_exit(stoppable)
        servo.set(q=start + (q_target - start) * i / n)
        time.sleep(1 / HZ)
    until = time.monotonic() + 2.
    while time.monotonic() < until and np.abs(servo.read()[0] - q_target).max() > np.deg2rad(.5):
        check_exit(stoppable)
        servo.set()
        time.sleep(.05)


def grip(servo, opening, rate=.5):
    g0 = servo.ref_g
    for g in np.linspace(g0, opening, max(2, int(abs(opening - g0) / (rate / HZ))))[1:]:
        check_exit(True)
        servo.set(g=g)
        time.sleep(1 / HZ)
    time.sleep(1.)
    return servo.read()[1]


def gripper_commands(steps, squeeze):
    """Taught jaw opening per step, with every grip closed `squeeze` times the taught opening until it reopens."""
    commands, held, previous = [], None, None
    for step in steps:
        g = float(step["g"])
        if held is not None and g > held + .05:
            held = None
        elif held is None and previous is not None and g < previous - .05:
            held = g
        commands.append(g if held is None else held * step.get("squeeze", squeeze))
        previous = g
    return commands


def parse_sequence(arg):
    """`path[:N][:squeeze=S][:speed=X]`: repeat N times, grip at S times the taught opening instead of --squeeze,
    move at X times --speed."""
    path, *fields = arg.split(":")
    opts = dict(f.split("=", 1) if "=" in f else ("n", f) for f in fields)
    unknown = set(opts) - {"n", "squeeze", "speed"}
    if unknown:
        sys.exit(f"{arg}: unknown option {sorted(unknown)}")
    extra = {k: float(opts[k]) for k in ("squeeze", "speed") if k in opts}
    return Path(path), int(opts.get("n", 1)), extra


def load_steps(files, loops=1):
    return [{**step, **extra} for _ in range(loops) for path, n, extra in files
            for step in json.loads(path.read_text())["steps"] * n]


def replay(files, dry_run, yes, speed, loops=1, squeeze=0., full_force=True):
    steps = load_steps(files, loops)
    g_cmds = gripper_commands(steps, squeeze)
    robot = connect(dry_run, False)
    if full_force and hasattr(robot, "_limit_gripper_force"):
        robot._limit_gripper_force = -1.0  # get_yam_robot caps a stalled grip at 50 N; lift the cap
    servo = Servo(robot, real=not dry_run)
    out = ROOT / "outputs/real-brass-pickup" / time.strftime("replay-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    report = {"waypoints": [{"file": str(path), "n": n, **extra} for path, n, extra in files], "dry_run": dry_run, "events": []}
    lines, rest_now = queue.Queue(), False
    try:
        if not yes:
            threading.Thread(target=read_lines, args=(lines,), daemon=True).start()
            print(f"\n{len(steps)} steps at {speed} rad/s. Enter = run all  (exit + Enter = stop and go to rest, "
                  "Ctrl-C = stop and hold) ", end="", flush=True)
            lines.get()
        try:
            for i, step in enumerate(steps):
                q, g = np.asarray(step["q"], float), g_cmds[i]
                joint_move(servo, q, speed * step.get("speed", 1.))
                if abs(g - servo.ref_g) > .01:
                    measured = grip(servo, g)
                else:
                    measured = servo.read()[1]
                tcp = kin.fk(servo.read()[0])[0]
                event = {"step": i, "g_taught": float(step["g"]), "g_cmd": g, "g_measured": measured, "tcp": np.round(tcp, 4).tolist(),
                         "tcp_target": np.round(kin.fk(q)[0], 4).tolist()}
                report["events"].append(event)
                print(json.dumps(event), flush=True)
            report["completed"] = True
        except ExitToRest:
            print("exit: going to rest", flush=True)
            report["exit_after_step"] = len(report["events"]) - 1
            rest_now = True
        except (Abort, KeyboardInterrupt) as exc:
            hold_after(servo, report, exc)
        while not yes:
            if not rest_now:
                while not lines.empty():
                    lines.get()
                print("\nHolding.  r or exit + Enter = joint move to rest, exit   x + Enter = release motors NOW\n> ",
                      end="", flush=True)
                try:
                    key = lines.get()
                except KeyboardInterrupt:
                    continue
                if key == "x":
                    break
                rest_now = key in ("r", "exit")
            if rest_now:
                rest_now = False
                try:
                    joint_move(servo, np.zeros(6), speed, stoppable=False)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("teach", "replay"))
    parser.add_argument("--file", nargs="+", default=[str(DEFAULT_FILE)],
                        help="teach: one file. replay: one or more `path[:N][:squeeze=S][:speed=X]`, run in order")
    parser.add_argument("--speed", type=float, default=.3, help="max joint speed, rad/s")
    parser.add_argument("--loops", type=int, default=1, help="replay the taught sequence this many times back to back")
    parser.add_argument("--squeeze", type=float, default=0., help="grip at this fraction of the taught jaw opening "
                        "(0 = command fully closed: full force, the jaws stall on the part)")
    parser.add_argument("--keep-force-limit", action="store_true", help="keep i2rt's 50 N stalled-grip cap")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true", help="no prompts (dry run only)")
    args = parser.parse_args()
    if args.yes and not args.dry_run:
        sys.exit("--yes is only allowed with --dry-run")
    if args.mode == "teach":
        if args.dry_run:
            sys.exit("teach needs the real arm")
        if len(args.file) != 1:
            sys.exit("teach takes one --file")
        teach(Path(args.file[0]))
    else:
        replay([parse_sequence(f) for f in args.file], args.dry_run, args.yes, args.speed, args.loops, args.squeeze, not args.keep_force_limit)


if __name__ == "__main__":
    main()
