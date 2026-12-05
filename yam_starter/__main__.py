import argparse
from importlib import import_module
import json
from pathlib import Path

from .core import Runner, triangulate


def load_factory(spec):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("backend must be demo or module:factory")
    return getattr(import_module(module), name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a shared RGB-verified manipulation recipe.")
    parser.add_argument("--backend", default="demo", help="demo, fuse, fuse-contact, or a module:factory")
    parser.add_argument("--execute", action="store_true", help="Allow motion with an explicit external backend")
    parser.add_argument("--observe-only", action="store_true", help="Inspect top and wrist RGB without motion")
    parser.add_argument("--gripper-open-mm", type=float, default=60.)
    parser.add_argument("--gripper-closed-mm", type=float, default=0.)
    parser.add_argument("--profile", choices=("nominal", "shifted"), default="nominal")
    parser.add_argument("--contact-jams", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--sensor", choices=("rgb", "depth"), default="rgb")
    parser.add_argument("--through", type=int, choices=range(1, 20), default=19)
    parser.add_argument("--recovery-model", help="Send recovery images to this Codex CLI vision model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    advisor = None
    if args.recovery_model:
        from .recovery_agent import codex_advisor
        advisor = codex_advisor(args.recovery_model)
    if args.backend == "fuse-contact":
        from .contact_trial import open_contact_trial, run_contact_trial
        from .fuse_workcell import as_calibration
        with open_contact_trial(args.profile, depth=args.sensor == "depth") as station:
            if args.observe_only:
                fit, seconds = station.calibrate()
                report = {"mode": "observe_only", "calibration": as_calibration(fit, seconds)}
            else:
                report = run_contact_trial(station, jams=args.contact_jams, advisor=advisor, mode=args.sensor)
        return write_report(report, args.output)
    if args.backend == "fuse":
        from .fuse_workcell import as_calibration, open_workcell, run_fuse
        with open_workcell(args.profile, depth=args.sensor == "depth") as station:
            if args.observe_only:
                fit, seconds = station.calibrate()
                report = {"mode": "observe_only", "calibration": as_calibration(fit, seconds)}
            else:
                report = run_fuse(station, mode=args.sensor, limit=args.through, advisor=advisor)
        return write_report(report, args.output)
    if args.backend == "demo":
        from .demo import demo_station
        open_backend = demo_station
    else:
        open_backend = load_factory(args.backend)
    with open_backend() as (station, bounds, steps):
        runner = Runner(station, bounds, gripper_open_m=args.gripper_open_mm / 1000,
                        gripper_closed_m=args.gripper_closed_mm / 1000, advisor=advisor,
                        sensor_mode=args.sensor, escalation_after=2)
        if args.observe_only or (args.backend != "demo" and not args.execute):
            frames = runner.observe()
            objects = {}
            for step in steps:
                point = triangulate(frames, step.marker)
                objects[step.name] = point.tolist() if point is not None else None
            report = {"mode": "observe_only", "views": [list(frame.rgb.shape) for frame in frames],
                      "objects_world_m": objects}
        else:
            report = runner.run(steps)
    return write_report(report, args.output)


def write_report(report, output):
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered)
    else:
        print(rendered, end="")
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
