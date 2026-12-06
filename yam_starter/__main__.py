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
    parser.add_argument("--backend", default="demo", help="demo, fuse, fuse-contact, peg-contact, or a module:factory")
    parser.add_argument("--execute", action="store_true", help="Allow motion with an explicit external backend")
    parser.add_argument("--observe-only", action="store_true", help="Inspect top and wrist RGB without motion")
    parser.add_argument("--calibration", type=Path, help="Load camera calibration JSON for the built-in Fuse simulator")
    parser.add_argument("--gripper-open-mm", type=float, default=60.)
    parser.add_argument("--gripper-closed-mm", type=float, default=0.)
    parser.add_argument("--profile", choices=("nominal", "shifted"), default="nominal")
    parser.add_argument("--contact-jams", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--contact-rod", default="tie_rod_01", help="Rod preset or 'all' for the fuse-contact backend")
    parser.add_argument("--contact-grip", choices=("standard", "recovery"), default="standard",
                        help="Grasp setup for the Fuse contact trial")
    parser.add_argument("--compose-recovery", action="store_true", help="Let the model compose a Fuse simulation recovery")
    parser.add_argument("--recovery-skill", type=Path, help="Replay a saved composed skill in a Fuse contact trial")
    parser.add_argument("--sensor", choices=("rgb", "depth"), default="rgb")
    parser.add_argument("--through", type=int, choices=range(1, 20), default=19)
    parser.add_argument("--recovery-model", help="Send recovery images to this Codex CLI vision model")
    parser.add_argument("--recovery-effort", choices=("low", "medium", "high"))
    parser.add_argument("--recovery-keychain", action="store_true", help="Use the macOS Keychain recovery API key")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.calibration and args.backend not in {"fuse", "fuse-contact"}:
        parser.error("--calibration requires a built-in Fuse backend")
    calibration = None
    if args.calibration:
        from .sim_calibration import SimCalibration

        try:
            calibration = SimCalibration.load(args.calibration)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if (args.compose_recovery or args.recovery_skill) and (args.backend != "fuse-contact" or args.contact_rod == "all"):
        parser.error("composed recoveries run in a single Fuse contact trial")
    if (args.compose_recovery or args.recovery_skill) and args.sensor != "rgb":
        parser.error("composed recoveries require RGB verification")
    if args.recovery_skill and args.recovery_model:
        parser.error("select either a saved recovery skill or a recovery model")
    if args.compose_recovery and not (args.recovery_model or args.recovery_skill):
        parser.error("--compose-recovery requires a recovery model or a saved skill")
    if args.contact_grip == "recovery" and (args.backend != "fuse-contact" or args.contact_rod != "tie_rod_01"):
        parser.error("the recovery grip is qualified for the single Tie Rod 01 contact trial")

    advisor = None
    if args.recovery_model:
        from .recovery_agent import codex_advisor
        advisor = codex_advisor(args.recovery_model, effort=args.recovery_effort, keychain=args.recovery_keychain)
    if args.recovery_skill:
        try:
            skill = json.loads(args.recovery_skill.read_text())
        except (OSError, ValueError) as exc:
            parser.error(f"could not read recovery skill: {exc}")

        def advisor(_evidence, _frames):
            return {"action": "compose_skill", "reason": "replay saved skill", "skill": skill}
    if args.backend == "peg-contact":
        from .contact_trial import run_contact_trial
        from .fuse_workcell import as_calibration
        from .peg_workcell import PLACEMENT, open_peg_workcell
        if args.sensor != "rgb":
            parser.error("peg-contact uses top and wrist RGB")
        with open_peg_workcell(args.profile) as station:
            if args.observe_only:
                fit, seconds = station.calibrate()
                report = {"mode": "observe_only", "calibration": as_calibration(fit, seconds)}
            else:
                report = run_contact_trial(station, part=PLACEMENT, jams=0, advisor=advisor, seating_tolerance_m=.002)
        return write_report(report, args.output)
    if args.backend == "fuse-contact":
        from .contact_trial import (CONTACT_RODS, RECOVERY_ROD, ROD_SEQUENCE, SEQUENCE_RODS,
                                    open_contact_trial, run_contact_sequence, run_contact_trial)
        from .fuse_workcell import as_calibration
        sequence = args.contact_rod == "all"
        config = SEQUENCE_RODS[ROD_SEQUENCE[0]] if sequence else CONTACT_RODS.get(args.contact_rod)
        if args.contact_grip == "recovery":
            config = RECOVERY_ROD
        if config is None:
            parser.error(f"--contact-rod must be 'all' or one of {', '.join(CONTACT_RODS)}")
        if sequence and (args.sensor != "rgb" or args.observe_only):
            parser.error("the contact sequence requires RGB execution")
        with open_contact_trial(args.profile, depth=args.sensor == "depth", config=config, sequence=sequence,
                                calibration=calibration) as station:
            if sequence:
                report = run_contact_sequence(station, advisor=advisor)
            elif args.observe_only:
                fit, seconds = station.calibrate()
                report = {"mode": "observe_only", "calibration": as_calibration(fit, seconds)}
            else:
                tolerance = .002 if args.contact_grip == "recovery" else .003
                report = run_contact_trial(station, jams=args.contact_jams, advisor=advisor, mode=args.sensor,
                                           seating_tolerance_m=tolerance,
                                           compose_recovery=args.compose_recovery or args.recovery_skill is not None,
                                           recovery_source="saved_skill" if args.recovery_skill else "model")
        return write_report(report, args.output)
    if args.backend == "fuse":
        from .fuse_workcell import as_calibration, open_workcell, run_fuse
        with open_workcell(args.profile, depth=args.sensor == "depth", calibration=calibration) as station:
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
