"""Measure the fixed RGB empty-bore gate under new views and lights."""

import argparse
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from yam_starter.contact_trial import observe_open_bore
from yam_starter.core import Failed
from yam_starter.fuse_workcell import camera_axes, project, seat_target, yaw
from yam_starter.peg_workcell import CONFIG, PLACEMENT, open_peg_workcell

TILTS = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70)
AZIMUTHS = (0, 90, 180, 270)
LIGHTS = {
    "baseline": (1., None),
    "dim": (.22, None),
    "bright": (2.2, None),
    "overhead": (1., (0., 0., .80)),
    "grazing": (1., (.65, 0., .15)),
}


def classify_socket(station, occupied):
    try:
        fit, _ = station.calibrate()
    except Failed as exc:
        return {"outcome": "registration_blocked", "reason": str(exc)}, None
    target, _ = seat_target(PLACEMENT, fit)
    prior = np.r_[target[:2], CONFIG.bore_height_m]
    frame = station.capture("top")
    if frame.depth_m is not None:
        raise ValueError("The occupancy sweep requires a top RGB frame without depth")
    try:
        mouth = observe_open_bore(frame, prior, radius_m=CONFIG.bore_radius_m,
                                  clear_center=CONFIG.round_tip, max_core_ratio=CONFIG.max_bore_core_ratio)
    except Failed as exc:
        outcome = "correct_block" if occupied else "false_block"
        return {"outcome": outcome, "reason": str(exc)}, (frame, prior, None)
    outcome = "false_clear" if occupied else "correct_clear"
    return {"outcome": outcome}, (frame, prior, mouth)


def set_light(model, original, center, setting):
    positions, directions, diffuse, specular = original
    gain, offset = LIGHTS[setting]
    model.light_pos[:] = positions
    model.light_dir[:] = directions
    model.light_diffuse[:] = diffuse * gain
    model.light_specular[:] = specular * gain
    if offset is not None:
        model.light_pos[0] = center + offset
        model.light_dir[0] = -np.asarray(offset) / np.linalg.norm(offset)
        model.light_diffuse[1:] = 0.
        model.light_specular[1:] = 0.


def set_view(camera, original, center, tilt, azimuth):
    position, quaternion = original
    if tilt is None:
        camera.pos, camera.quat = position, quaternion
        return
    tilt, azimuth = np.deg2rad([tilt, azimuth])
    direction = [np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)]
    position = center + np.linalg.norm(position - center) * np.asarray(direction)
    right, up = np.fromstring(camera_axes(position, center), sep=" ").reshape(2, 3)
    axes = np.column_stack((right, up, np.cross(right, up)))
    camera.pos, camera.quat = position, Rotation.from_matrix(axes).as_quat(scalar_first=True)


def save_crop(path, sample):
    frame, prior, mouth = sample
    pixel = project(frame, prior)
    if pixel is None:
        return
    u, v = np.rint(pixel).astype(int)
    patch = frame.rgb[max(v - 25, 0):v + 26, max(u - 25, 0):u + 26]
    if not patch.size:
        return
    image = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_RGB2BGR), None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    if mouth is not None:  # The white ring marks the accepted mouth center.
        du, dv = np.rint(project(frame, mouth) - [max(u - 25, 0), max(v - 25, 0)]).astype(int) * 6
        cv2.circle(image, (du, dv), 7, (255, 255, 255), 1)
    cv2.imwrite(str(path), image)


def run_sweep(output, tilts):
    views = [(None, None), *((tilt, angle) for tilt in tilts for angle in (AZIMUTHS if tilt else (0,)))]
    rows = []
    examples = set()
    for profile, occupied in product(("nominal", "shifted"), (False, True)):
        with open_peg_workcell(profile, occupied=occupied) as station:
            model = station.model
            camera = model.camera("top")
            original_view = (camera.pos.copy(), camera.quat.copy())
            original_lights = tuple(array.copy() for array in (
                model.light_pos, model.light_dir, model.light_diffuse, model.light_specular,
            ))
            fixture = station.sim_profile
            center = yaw(np.deg2rad(fixture.yaw_deg)).apply(PLACEMENT["target"]) + [*fixture.xy, 0.]
            center[2] = CONFIG.bore_height_m  # Used to aim the simulated camera only.
            for light in LIGHTS:
                set_light(model, original_lights, center, light)
                for tilt, azimuth in views:
                    set_view(camera, original_view, center, tilt, azimuth)
                    station.mj.mj_forward(model, station.data)
                    row, sample = classify_socket(station, occupied)
                    row.update(profile=profile, occupied=occupied, light=light, tilt_deg=tilt, azimuth_deg=azimuth)
                    rows.append(row)
                    key = (profile, light, row["outcome"])
                    if row["outcome"] in {"false_clear", "false_block"} and key not in examples:
                        examples.add(key)
                        crop = output.parent / f"{output.stem}-{profile}-{light}-{row['outcome']}.png"
                        save_crop(crop, sample)
                        row["crop"] = crop.name
    return {"sensor": "top RGB", "max_bore_core_ratio": CONFIG.max_bore_core_ratio,
            "lighting": LIGHTS, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/bright-socket-rgb-sweep.json"))
    parser.add_argument("--tilts", type=int, nargs="+", default=(0, *TILTS), help="Degrees off vertical")
    args = parser.parse_args()
    if any(not 0 <= tilt < 90 for tilt in args.tilts):
        parser.error("tilts must be between 0 and 89 degrees")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run_sweep(args.output, args.tilts)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
