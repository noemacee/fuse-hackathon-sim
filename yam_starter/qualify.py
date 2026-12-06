"""Compare precision assembly recipes under repeatable MuJoCo disturbances."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from .contact_trial import HEAD_FACE_HEIGHT_M, angular_difference, heading, open_contact_trial, run_contact_trial

RECIPES = ("guarded", "probe_grid", "force_spiral")
SCREEN_LIMITS = {"lateral_error_mm": 2., "depth_error_mm": 1., "tilt_deg": 2.}
REQUIRES = {
    "guarded": ["measured TCP pose", "guarded motion", "grip and seating verification"],
    "probe_grid": ["measured TCP pose", "stop on contact", "bounded repositioning", "grip and seating verification"],
    "force_spiral": ["measured TCP pose", "calibrated axial load", "small motion increments", "grip and seating verification"],
    "auto": ["force-spiral requirements", "RGB reinspection", "verified withdrawal"],
}
STOP_GROUPS = {"occupied_bore", "large_lateral_miss", "grip_loss"}


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    xy_mm: tuple[float, float] = (0., 0.)
    rack_yaw_deg: float = 0.
    profile: str = "nominal"
    occupied: bool = False
    pad_friction: tuple[float, float, float] | None = None
    attempts: int = 1
    jams: int = 1


CASES = (
    Case("centered", "clear_approach"),
    Case("rack_yaw_plus_15", "rotated_pickup", rack_yaw_deg=15.),
    Case("rack_yaw_minus_12", "rotated_pickup", rack_yaw_deg=-12.),
    Case("offset_x_1mm", "small_lateral_miss", (-1., 0.)),
    Case("offset_x_2p2mm", "small_lateral_miss", (-2.2, 0.)),
    Case("offset_y_2p2mm", "small_lateral_miss", (0., 2.2)),
    Case("offset_diagonal_3mm", "edge_of_search", (2.12, 2.12)),
    Case("offset_x_8mm", "large_lateral_miss", (8., 0.)),
    Case("moved_fixture", "changed_fixture", profile="shifted"),
    Case("occupied_bore", "occupied_bore", occupied=True),
    Case("low_grip_friction", "grip_loss", (-2.2, 0.), pad_friction=(.002, .0005, .00005)),
    Case("two_rim_hits_then_reinspect", "reinspection_after_repeated_miss", (8., 0.), attempts=3, jams=2),
)


def classify(report, case, phases):
    step = report["steps"][0]
    failure = step.get("failure", "")
    score = report["mujoco_score"]
    errors = None
    if score is not None:
        x, y, z = score["position_delta_mm"]
        errors = {"lateral_error_mm": float(np.hypot(x, y)), "depth_error_mm": abs(z), "tilt_deg": score["tilt_deg"]}
    if report["passed"]:
        seated = not case.occupied and errors is not None and all(
            errors[key] <= limit for key, limit in SCREEN_LIMITS.items()
        )
        return ("verified_seat" if seated else "false_accept"), seated and case.group not in STOP_GROUPS, errors
    if case.occupied and "grasp" not in phases and "RGB could not confirm an open bore" in failure:
        return "occupied_refused", True, errors
    if case.occupied:
        return "occupied_approach", False, errors
    if "contact exceeded" in failure or "Unexpected arm or camera contact" in failure:
        return "contact_limit", False, errors
    if any(reason in failure for reason in ("lost pad contact", "did not lift clear", "Both pads must grip",
                                            "slipped or twisted during the grip check", "twisted as the jaws closed")):
        return "grip_loss_detected", case.group == "grip_loss" and "release" not in phases, errors
    if "release" in phases:
        return "release_unverified", False, errors
    if "low_align" not in phases and ("RGB" in failure or "Hex outline" in failure or "hex head" in failure):
        return "perception_blocked", False, errors
    if case.group == "large_lateral_miss" and step.get("held_at_stop") and any(
        attempt["outcome"] == "contact" for attempt in report["attempts"]
    ):
        return "large_miss_held", True, errors
    return "stopped", False, errors


def run_case(job):
    case, recipe = job
    start = perf_counter()
    phases = []
    held_head_errors = []
    pickup_yaws = {}
    jaw_mismatch_mm = None
    offset = np.r_[np.asarray(case.xy_mm) * .001, 0.]
    with open_contact_trial(case.profile, rack_yaw_offset_deg=case.rack_yaw_deg, occupied_bore=case.occupied,
                            pad_friction=case.pad_friction) as station:
        def on_event(event):
            nonlocal jaw_mismatch_mm
            phases.append(event["state"])
            if event["state"] == "pickup_progress" and event["pickup"]["status"] in {"turning", "verified"}:
                rotation = station.data.xmat[station.rod_id].reshape(3, 3)
                pickup_yaws[event["pickup"]["status"]] = heading(rotation[:, 0])
                if event["pickup"]["status"] == "verified":
                    left = station.data.joint("left_finger").qpos[0]
                    right = station.data.joint("right_finger").qpos[0]
                    jaw_mismatch_mm = float(1000. * abs(left - right))
            if event["state"] == "held_head_estimate":
                estimate = event["estimate"]
                rotation = station.data.xmat[station.rod_id].reshape(3, 3)
                head = station.data.xpos[station.rod_id] + HEAD_FACE_HEIGHT_M * rotation[:, 2]
                delta = (np.asarray(estimate["center_m"]) - head) * 1000.
                held_head_errors.append({"fit": estimate["fit"], "lateral_error_mm": float(np.linalg.norm(delta[:2])),
                                         "axial_error_mm": float(abs(delta[2]))})

        report = run_contact_trial(
            station, jams=case.jams if np.any(offset) else 0, rim_offset=offset, alignment_recipe=recipe,
            max_attempts=case.attempts, on_event=on_event,
        )
        report["steps"][0]["held_at_stop"] = station.gripping_rod()
        simulated_seconds = round(station.data.time, 3)
    outcome, meets_expectation, errors = classify(report, case, phases)
    pickup_rotation = None
    if "verified" in pickup_yaws:
        pickup_rotation = float(np.rad2deg(angular_difference(pickup_yaws["verified"], pickup_yaws["turning"],
                                                               2 * np.pi)))
    return {"case": asdict(case), "recipe": recipe, "outcome": outcome, "meets_expectation": meets_expectation,
            "alignment_reached": "low_align" in phases,
            "simulation_seconds": simulated_seconds, "wall_clock_seconds": round(perf_counter() - start, 2),
            "pickup_rotation_deg": pickup_rotation, "jaw_mismatch_mm": jaw_mismatch_mm, "held_head_errors": held_head_errors,
            "seat_errors": errors, "report": report}


def whitelist(results, *, handling):
    table = {}
    for result in results:
        if result["case"]["group"] not in handling:
            continue
        group = result["case"]["group"]
        table.setdefault(group, {}).setdefault(result["recipe"], []).append(result["meets_expectation"])
    return {group: [name for name, evidence in recipes.items() if all(evidence)] for group, recipes in table.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/precision-qualification.json"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [(case, recipe) for case in CASES for recipe in (RECIPES if case.attempts == 1 else ("auto",))]
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run_case, jobs))
    report = {
        "environment": "MuJoCo, one YAM, markerless RGB, Tie Rod 01",
        "scope": "Deterministic screening of the documented cases; tolerances are screening criteria, not hardware specifications.",
        "screen_limits": SCREEN_LIMITS,
        "hardware_requirements": REQUIRES,
        "simulation_completion_whitelist": whitelist(results, handling={case.group for case in CASES} - STOP_GROUPS),
        "simulation_stop_whitelist": whitelist(results, handling=STOP_GROUPS),
        "simulation_completion_by_case": {
            case.name: [r["recipe"] for r in results if r["case"]["name"] == case.name and r["meets_expectation"]]
            for case in CASES if case.group not in STOP_GROUPS
        },
        "hardware_whitelist": {},
        "runs": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for case in CASES:
        outcomes = ", ".join(f"{r['recipe']}={r['outcome']}" for r in results if r["case"]["name"] == case.name)
        print(f"{case.name:32} {outcomes}")
    print(args.output)


if __name__ == "__main__":
    main()
