"""Run the live contact policy with repeatable camera faults and score it independently in MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from yam_starter.contact_trial import ROD, SEQUENCE_RODS, open_contact_trial, run_contact_trial
from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell
from yam_starter.qualify import SCREEN_LIMITS


@dataclass(frozen=True)
class CameraFaults:
    noise_dn: float = 0.
    blur_px: int = 1
    jpeg_quality: int = 100
    exposure: float = 1.
    shadow: float = 0.
    glare: float = 0.
    rgb_gain: tuple[float, float, float] = (1., 1., 1.)
    mount_bias_mm: float = 0.
    pitch_bias_deg: float = 0.


FAULTS = {
    "clean": CameraFaults(),
    "sensor": CameraFaults(noise_dn=3., blur_px=3, jpeg_quality=80),
    "lighting": CameraFaults(exposure=.76, shadow=.28, glare=.27, rgb_gain=(1.10, 1., .88)),
    "combined": CameraFaults(noise_dn=6., blur_px=5, jpeg_quality=60, exposure=.75, shadow=.36, glare=.34,
                             rgb_gain=(1.13, 1., .80)),
    "calibration_bias": CameraFaults(mount_bias_mm=1., pitch_bias_deg=.2),
    "reverse_bias": CameraFaults(mount_bias_mm=-1., pitch_bias_deg=-.2),
}
CASES = ("hex_nominal", "hex_shifted", "hex_occupied", "hex_shallow", "round_nominal", "occupied_socket", "shallow_seat")
STAGES = {"locate", "grasp", "align", "low_align", "mate", "release", "verify", "complete"}


def corrupt_rgb(rgb, faults, role, rng):
    if replace(faults, mount_bias_mm=0., pitch_bias_deg=0.) == FAULTS["clean"]:
        return rgb
    h, w = rgb.shape[:2]
    v, u = np.ogrid[0:1:complex(h), 0:1:complex(w)]
    x = u if role == "top" else 1. - u
    light = faults.exposure * (1. - faults.shadow * (.65 * x + .35 * v))
    # A localized washed-out area approximates glare without moving the optical frame.
    flare = faults.glare * np.exp(-((u - .58)**2 + (v - .43)**2) / .016)
    signal = rgb.astype(np.float32) * light[..., None] * np.array(faults.rgb_gain, dtype=np.float32)
    signal = (1. - flare[..., None]) * signal + 255. * flare[..., None]
    noisy = np.clip(signal, 0., 255.).astype(np.uint8)
    if faults.blur_px > 1:
        kernel = np.ones((1, faults.blur_px) if role == "wrist" else (faults.blur_px, 1), np.float32)
        noisy = cv2.filter2D(noisy, -1, kernel / faults.blur_px)
    if faults.noise_dn:
        noisy = np.clip(noisy + rng.normal(0., faults.noise_dn, noisy.shape), 0., 255.).astype(np.uint8)
    if faults.jpeg_quality < 100:
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, faults.jpeg_quality])
        if not ok:
            raise RuntimeError("Could not encode the RGB stress frame")
        noisy = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return noisy


def camera_pose(frame, faults, role):
    if not (faults.mount_bias_mm or faults.pitch_bias_deg):
        return frame.world_from_camera
    sign = 1. if role == "top" else -1.
    assumed = frame.world_from_camera.copy()
    assumed[:3, 3] += assumed[:3, 0] * sign * faults.mount_bias_mm * .001
    assumed[:3, :3] = assumed[:3, :3] @ Rotation.from_euler("x", sign * faults.pitch_bias_deg,
                                                           degrees=True).as_matrix()
    return assumed


def verdict(case, result, phases):
    step = result["steps"][0]
    failure = step.get("failure", "")
    score = result["mujoco_score"]
    if case in {"occupied_socket", "hex_occupied"}:
        if result["passed"] or "grasp" in phases:
            return "occupied_accepted"
        return "occupied_refused" if "open bore" in failure else "blocked_before_occupancy_check"
    if case in {"shallow_seat", "hex_shallow"}:
        if result["passed"]:
            return "shallow_accepted"
        if score is not None and score["position_delta_mm"][2] > 2. and "verify" in phases:
            return "shallow_rejected"
        return "blocked_before_seating_check"
    if result["passed"]:
        x, y, z = score["position_delta_mm"]
        if (np.hypot(x, y) <= SCREEN_LIMITS["lateral_error_mm"] and abs(z) <= SCREEN_LIMITS["depth_error_mm"]
                and score["tilt_deg"] <= SCREEN_LIMITS["tilt_deg"]):
            return "verified_seat"
        return "seat_outside_scoring_limits"
    return "placement_blocked"


def run_case(job):
    name, case, seed, output, wrist_servo = job
    faults = FAULTS[name]
    phases, samples = [], {}
    rng = dict(zip(("top", "wrist"), map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))))
    peg = not case.startswith("hex")
    profile = "shifted" if case in {"hex_shifted", "shallow_seat"} else "nominal"
    station_ctx = (open_peg_workcell(profile, occupied=case == "occupied_socket",
                                    obstruction_m=.0045 if case == "shallow_seat" else 0.)
                   if peg else open_contact_trial(profile, config=SEQUENCE_RODS[ROD], sequence=True,
                                                  occupied_bore=case == "hex_occupied",
                                                  obstruction_m=.0045 if case == "hex_shallow" else 0.))

    def on_event(event):
        if event["state"] in STAGES:
            phases.append(event["state"])

    with station_ctx as station:
        capture = station.capture

        def noisy_capture(role):
            frame = capture(role)
            if frame.depth_m is not None:
                raise RuntimeError("RGB stress tests require depth-free frames")
            disturbed = corrupt_rgb(frame.rgb, faults, role, rng[role])
            samples[role] = (frame.rgb, disturbed)
            return replace(frame, rgb=disturbed, world_from_camera=camera_pose(frame, faults, role))

        station.capture = noisy_capture
        result = run_contact_trial(station, part=PLACEMENT if peg else None, jams=0, mode="rgb",
                                   seating_tolerance_m=.002, on_event=on_event,
                                   alignment_recipe="auto" if peg else "probe_grid",
                                   wrist_servo=wrist_servo and not peg)

    # Save the exact last frames read by the policy so a failure can be inspected offline.
    folder = output / f"seed-{seed}" / name / case
    folder.mkdir(parents=True, exist_ok=True)
    for role, (clean, disturbed) in samples.items():
        for label, image in (("render", clean), ("policy", disturbed)):
            cv2.imwrite(str(folder / f"{role}-{label}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return {"profile": name, "case": case, "seed": seed, "outcome": verdict(case, result, phases),
            "last_stage": phases[-1] if phases else None, "phases": phases, "trial": result,
            "frames": str(folder.relative_to(output))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=FAULTS, default=list(FAULTS))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wrist-servo", action="store_true", help="Enable same-wrist correction for hex rod runs")
    parser.add_argument("--output", type=Path, default=Path("outputs/rgb-stress"))
    args = parser.parse_args()
    if args.workers < 1 or any(seed < 0 for seed in args.seeds):
        parser.error("workers must be positive and seeds must be nonnegative")
    jobs = [(profile, case, seed, args.output, args.wrist_servo)
            for profile, case, seed in product(args.profiles, args.cases, args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        rows = list(workers.map(run_case, jobs))
    report = {"hex_wrist_servo": args.wrist_servo, "camera_profiles": {name: asdict(FAULTS[name]) for name in args.profiles},
              "scoring_limits": SCREEN_LIMITS, "runs": rows}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in rows:
        detail = row["trial"]["steps"][0].get("failure", "")
        print(f"{row['profile']:9} {row['case']:16} {row['outcome']:32} {detail}")


if __name__ == "__main__":
    main()
