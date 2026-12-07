"""Refit the overhead camera to the saved fixed table without moving the arm."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tools.measure_official_table import CORNERS, detect, seeded_tag, xy_rotation
from tools.official_fuse_preview import read_image
from tools.solve_apriltag_rig import solve_board_pose


def refit(table, images, seeds):
    camera = table["overhead_work_surface_projection"]
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    groups = {}
    for image in images:
        if list(image.shape[1::-1]) != camera["resolution_px"]:
            raise ValueError("The overhead RGB mode changed. Measure its intrinsics in the new mode first.")
        observations = detect(image, dictionary)
        for quad in seeds:
            tag = seeded_tag(image, quad, dictionary)
            if tag is not None:
                observations.setdefault(*tag)
        for tag, corners in observations.items():
            if str(tag) in table["tags"]:
                groups.setdefault(tag, []).append(corners)
    if len(groups) < 3:
        raise ValueError("Show at least three fixed AprilTags to the overhead camera")
    pixels = {tag: np.median(samples, axis=0) for tag, samples in groups.items()}
    points = {}
    for tag in pixels:
        x, y, yaw = table["tags"][str(tag)]
        xy = CORNERS * table["black_square_m"] @ xy_rotation(yaw).T + [x, y]
        points[tag] = np.c_[xy, np.zeros(4)]

    def solve(ids):
        return solve_board_pose(np.vstack([points[tag] for tag in ids]), np.vstack([pixels[tag] for tag in ids]), camera)

    def project(pose, xyz):
        rvec, _ = cv2.Rodrigues(pose[:3, :3])
        pixels_out, _ = cv2.projectPoints(xyz, rvec, pose[:3, 3],
                                           np.asarray(camera["intrinsics"]), np.asarray(camera["distortion"]))
        return pixels_out[:, 0]

    pose, rms = solve(pixels)
    heldout = {}
    if len(pixels) >= 4:
        for withheld in pixels:
            validation_pose, _ = solve([tag for tag in pixels if tag != withheld])
            errors = project(validation_pose, points[withheld]) - pixels[withheld]
            heldout[withheld] = float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))
    table["camera_from_plane"]["top"] = pose.tolist()
    fit = {"tags": sorted(pixels), "rms_px": rms, "heldout_tag_rms_px": heldout,
           "corners_px": {tag: corners.tolist() for tag, corners in pixels.items()}}
    table["overhead_refit"] = fit
    overlay = images[-1].copy()
    for tag, corners in points.items():
        cv2.polylines(overlay, [np.rint(project(pose, corners)).astype(np.int32)], True, (235, 75, 60), 2)
        cv2.polylines(overlay, [np.rint(pixels[tag]).astype(np.int32)], True, (80, 245, 140), 2)
    return fit, overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed-corners", type=Path)
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    table = json.loads(args.table.read_text())
    seeds = json.loads(args.seed_corners.read_text()) if args.seed_corners else []
    images = [read_image("http://127.0.0.1:8090/stream") for _ in range(6)]
    fit, overlay = refit(table, images, seeds)
    args.output.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
    if args.overlay:
        cv2.imwrite(str(args.overlay), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print({key: value for key, value in fit.items() if key != "corners_px"})


if __name__ == "__main__":
    main()
