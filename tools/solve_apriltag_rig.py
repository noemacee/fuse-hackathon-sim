"""Estimate camera-to-robot transforms from a fixed AprilTag board and paired wrist RGB/TCP poses."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from yam_starter.core import Failed

TAG_FAMILY = cv2.aruco.DICT_APRILTAG_36h11


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation).reshape(3)
    return result


def tag_corners(tag):
    x, y = tag["center_m"]
    half = tag["size_m"] / 2.
    return np.array([[x - half, y + half, 0.], [x + half, y + half, 0.],
                     [x + half, y - half, 0.], [x - half, y - half, 0.]])


def read_image(root, filename):
    image = cv2.imread(str(root / filename), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise Failed(f"Could not read calibration image {filename}")
    return image


def detect_board_corners(image, tags):
    dictionary = cv2.aruco.getPredefinedDictionary(TAG_FAMILY)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(image)
    matches = {} if ids is None else {
        int(tag_id): pixels.reshape(4, 2) for tag_id, pixels in zip(ids.ravel(), corners)
        if str(tag_id) in tags
    }
    if len(matches) < 2 or len(matches) != sum(str(tag_id) in tags for tag_id in ids.ravel()):
        raise Failed("Board pose needs two distinct known tags, each visible once")
    return matches


def board_observation(image, camera, tags):
    matches = detect_board_corners(image, tags)
    points = np.vstack([tag_corners(tags[str(tag_id)]) for tag_id in matches])
    pixels = np.vstack(list(matches.values()))
    return solve_board_pose(points, pixels, camera)


def solve_board_pose(points, pixels, camera):
    intrinsics = np.asarray(camera["intrinsics"], dtype=float)
    distortion = np.asarray(camera.get("distortion", []), dtype=float)
    success, rvec, tvec = cv2.solvePnP(points, pixels, intrinsics, distortion)
    if not success:
        raise Failed("Could not solve the observed board pose")
    camera_from_board = transform(Rotation.from_rotvec(rvec.ravel()).as_matrix(), tvec)
    if np.any((points @ camera_from_board[:3, :3].T + camera_from_board[:3, 3])[:, 2] <= 0.):
        raise Failed("Solved board lies behind the camera")
    projected, _ = cv2.projectPoints(points, rvec, tvec, intrinsics, distortion)
    rms = np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - pixels)**2, axis=1)))
    return camera_from_board, float(rms)


def pose_delta(reference, measured):
    angle = Rotation.from_matrix(reference[:3, :3].T @ measured[:3, :3]).magnitude()
    return {"translation_mm": float(1000. * np.linalg.norm(measured[:3, 3] - reference[:3, 3])),
            "rotation_deg": float(np.rad2deg(angle))}


def solve_dataset(manifest, root, observe=None):
    if observe is None:
        def observe(image, camera):
            return board_observation(image, camera, manifest["tags"])
    views = manifest["wrist_views"]
    if len(views) < 8:
        raise Failed("Provide at least eight wrist views, including two held out for validation")
    training = [index for index, view in enumerate(views) if not view.get("holdout")]
    holdout = [index for index, view in enumerate(views) if view.get("holdout")]
    if len(training) < 6 or len(holdout) < 2:
        raise Failed("Provide at least six training views and two held-out views")
    robot = np.array([transform(Rotation.from_quat(v["wxyz"], scalar_first=True).as_matrix(), v["xyz"])
                      for v in views])
    rotations = robot[training, :3, :3]
    changes = Rotation.from_matrix(rotations[0].T @ rotations).as_rotvec()
    if np.linalg.svd(changes, compute_uv=False)[1] < np.deg2rad(5.):
        raise Failed("Wrist views need varied rotations about at least two axes")

    top_image = read_image(root, manifest["top_image"])
    wrist_images = [read_image(root, view["image"]) for view in views]
    if any(image.shape != wrist_images[0].shape for image in wrist_images):
        raise Failed("Wrist calibration images must all use the same resolution")
    top, top_rms = observe(top_image, manifest["top"])
    observed, reprojection = zip(*(observe(image, manifest["wrist"]) for image in wrist_images))
    observed = np.array(observed)
    r, t = cv2.calibrateHandEye(rotations, robot[training, :3, 3],
                                observed[training, :3, :3], observed[training, :3, 3],
                                method=cv2.CALIB_HAND_EYE_PARK)
    if not np.isfinite(r).all() or not np.isfinite(t).all():
        raise Failed("Hand-eye solve did not produce a finite transform")
    tcp_from_wrist = transform(r, t)
    board_poses = robot @ tcp_from_wrist @ observed
    base_from_board = transform(Rotation.from_matrix(board_poses[training, :3, :3]).mean().as_matrix(),
                                board_poses[training, :3, 3].mean(axis=0))
    cameras = {role: {"intrinsics": manifest[role]["intrinsics"], "resolution_px": list(image.shape[::-1])}
               for role, image in (("top", top_image), ("wrist", wrist_images[0]))}
    return {"cameras": cameras, "tcp_from_wrist": tcp_from_wrist.tolist(),
            "base_from_top": (base_from_board @ np.linalg.inv(top)).tolist(),
            "base_from_board": base_from_board.tolist(),
            "top_reprojection_rms_px": top_rms,
            "wrist_reprojection_rms_px": list(reprojection),
            "held_out_board_deltas": [{"image": views[index]["image"],
                                       **pose_delta(base_from_board, board_poses[index])} for index in holdout]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSON manifest with image paths relative to the manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = solve_dataset(json.loads(args.dataset.read_text()), args.dataset.parent)
    except Failed as exc:
        parser.exit(1, f"{exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
