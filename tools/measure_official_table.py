"""Fit individually taped AprilTags on the same table plane from the live RGB pair."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tools.calibrate_official_rig import joints, tcp_pose
from tools.official_fuse_preview import read_image


ROLES = {"top": 8090, "wrist": 8091}
CORNERS = np.array([[-.5, .5], [.5, .5], [.5, -.5], [-.5, -.5]])


def detect(rgb, dictionary):
    parameters = cv2.aruco.DetectorParameters()
    parameters.adaptiveThreshWinSizeMax = 71
    parameters.errorCorrectionRate = .9
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found = {}
    for scale in (1., .7, .85):
        image = gray if scale == 1. else cv2.resize(gray, None, fx=scale, fy=scale)
        corners, ids, _ = detector.detectMarkers(image)
        if ids is not None:
            for tag, corner in zip(ids.ravel(), corners):
                found.setdefault(int(tag), corner.reshape(4, 2).astype(float) / scale)
    return found


def transform(rotation, position):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def xy_rotation(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, -sin], [sin, cos]])


def unproject(pixels, intrinsics, distortion, camera_from_plane):
    rays = cv2.undistortPoints(np.asarray(pixels, dtype=float).reshape(-1, 1, 2), intrinsics, distortion)
    rays = np.column_stack((rays[:, 0], np.ones(len(rays))))
    r, t = camera_from_plane[:3, :3], camera_from_plane[:3, 3]
    origin = -r.T @ t
    directions = rays @ r
    return origin[:2] - origin[2] * directions[:, :2] / directions[:, 2, None]


def solve(observations, cameras, width):
    square = CORNERS * width
    object_points = np.column_stack((square, np.zeros(4)))
    matrix = {role: np.array(cameras[role]["intrinsics"]) for role in ROLES}
    distortion = {role: np.array(cameras[role]["distortion"]) for role in ROLES}
    all_ids = sorted(observations["top"])
    shared = set(all_ids) & set(observations["wrist"])
    if len(all_ids) < 3 or len(shared) < 2:
        raise ValueError("Need at least three overhead tags and two shared tags visible")
    anchor = min(shared)
    other = [tag for tag in all_ids if tag != anchor]
    # The previous overhead fit extrapolates poorly to the far edges. Fit a
    # work-surface projection here and keep the wrist intrinsics as measured.
    matrix["top"][:2, :2] = np.eye(2) * 1100.
    distortion["top"] = np.array([-.28, .10, 0., 0., 0.])
    initial = {}
    for role in ROLES:
        ok, r, t = cv2.solvePnP(object_points, observations[role][anchor], matrix[role], distortion[role])
        if not ok:
            raise ValueError(f"Could not initialize {role} camera pose")
        initial[role] = np.r_[r.ravel(), t.ravel()]
    first_pose = {role: transform(Rotation.from_rotvec(params[:3]).as_matrix(), params[3:])
                  for role, params in initial.items()}
    shared_tag = next(tag for tag in other if tag in shared)
    baseline = [unproject(observations[r][shared_tag], matrix[r], distortion[r], first_pose[r]).mean(0) for r in ROLES]
    scale = np.linalg.norm(baseline[1]) / np.linalg.norm(baseline[0])
    yaw = np.arctan2(*baseline[1][::-1]) - np.arctan2(*baseline[0][::-1])
    tag_initial = {anchor: np.zeros(3)}
    for tag in other:
        role = "wrist" if tag in shared else "top"
        xy = unproject(observations[role][tag], matrix[role], distortion[role], first_pose[role])
        if role == "top":
            xy = xy @ xy_rotation(yaw).T * scale
        edge = xy[1] - xy[0]
        tag_initial[tag] = np.r_[xy.mean(0), np.arctan2(edge[1], edge[0])]

    def points(pose):
        return np.c_[square @ xy_rotation(pose[2]).T + pose[:2], np.zeros(4)]

    order = [anchor, shared_tag]
    ok, r, t = cv2.solvePnP(np.vstack([points(tag_initial[tag]) for tag in order]),
                            np.vstack([observations["top"][tag] for tag in order]),
                            matrix["top"], distortion["top"])
    if ok:
        initial["top"] = np.r_[r.ravel(), t.ravel()]
    parameters = np.r_[initial["top"], initial["wrist"], np.concatenate([tag_initial[t] for t in other]), 1.1, -.28, .10]

    def tags(parameters):
        return {anchor: np.zeros(3), **dict(zip(other, parameters[12:-3].reshape(-1, 3)))}

    def top_lens(parameters):
        k = matrix["top"].copy()
        focal, k1, k2 = parameters[-3:]
        k[:2, :2] = np.eye(2) * focal * 1000
        return k, np.array([k1, k2, 0., 0., 0.])

    def errors(parameters):
        layout = tags(parameters)
        for i, role in enumerate(ROLES):
            rv, tv = parameters[i*6:i*6+3], parameters[i*6+3:i*6+6]
            for tag, corners in observations[role].items():
                if tag not in layout:
                    continue
                k, d = top_lens(parameters) if role == "top" else (matrix[role], distortion[role])
                projected, _ = cv2.projectPoints(points(layout[tag]), rv, tv, k, d)
                yield role, tag, projected[:, 0] - corners

    lo = np.r_[np.full(len(parameters) - 3, -np.inf), .65, -.65, -.15]
    hi = np.r_[np.full(len(parameters) - 3, np.inf), 2.0, .1, .30]
    fit = least_squares(lambda p: np.concatenate([e.ravel() for _, _, e in errors(p)]), parameters,
                        bounds=(lo, hi), loss="soft_l1", f_scale=2., max_nfev=400)
    poses = {role: transform(Rotation.from_rotvec(fit.x[i*6:i*6+3]).as_matrix(), fit.x[i*6+3:i*6+6])
             for i, role in enumerate(ROLES)}
    residuals = {f"{role}/{tag}": float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
                 for role, tag, error in errors(fit.x)}
    k_top, d_top = top_lens(fit.x)
    return tags(fit.x), poses, residuals, {**cameras["top"], "intrinsics": k_top.tolist(),
                                         "distortion": d_top.tolist()}


def seeded_tag(rgb, pixels, dictionary):
    corners = np.asarray(pixels, dtype=np.float32)
    patch_corners = np.float32([[0, 0], [159, 0], [159, 159], [0, 159]])
    homography = cv2.getPerspectiveTransform(corners, patch_corners)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    patch = cv2.warpPerspective(gray, homography, (160, 160))
    _, bw = cv2.threshold(patch, 0, 255, cv2.THRESH_OTSU)
    bits = (bw.reshape(8, 20, 8, 20).mean((1, 3)) > 128).astype(np.uint8)
    ok, tag, _ = dictionary.identify(bits[1:-1, 1:-1], .6)
    if not ok:
        return None
    canonical = cv2.aruco.generateImageMarker(dictionary, tag, 8) > 0
    rotation = int(np.argmin([np.count_nonzero(np.rot90(bits, i) != canonical) for i in range(4)]))
    return tag, np.roll(corners, -rotation, axis=0).astype(float)


def capture(dictionary, folder, seeds):
    frames, observations = {}, {}
    original_q = joints()
    for role, port in ROLES.items():
        best, collected = {}, {}
        for _ in range(8):
            rgb = read_image(f"http://127.0.0.1:{port}/stream")
            tags = detect(rgb, dictionary)
            for corners in seeds.get(role, []):
                result = seeded_tag(rgb, corners, dictionary)
                if result is not None:
                    tags.setdefault(*result)
            for tag, corners in tags.items():
                collected.setdefault(tag, []).append(corners)
            if len(tags) > len(best):
                frames[role], best = rgb, tags
        if not best:
            raise ValueError(f"No AprilTags visible in {role}")
        observations[role] = {tag: np.median(values, axis=0) for tag, values in collected.items()}
        print(f"{role} tags: {sorted(observations[role])}", flush=True)
    if np.max(np.abs(joints() - original_q)) > .003:
        raise ValueError("The arm changed pose during capture")
    for role, rgb in frames.items():
        cv2.imwrite(str(folder / f"{role}-reference.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return observations, original_q


def measure_mat(pixels, tags, camera, camera_from_plane):
    points = unproject(pixels, np.asarray(camera["intrinsics"]), np.asarray(camera["distortion"]), camera_from_plane)
    heading = np.asarray(tags["3"])[:2] - np.asarray(tags["0"])[:2]
    yaw = np.arctan2(heading[1], heading[0])
    local = points @ xy_rotation(yaw)
    low = np.array([local[0, 0], local[3, 1]])
    high = np.array([local[1, 0], local[2, 1]])
    return {"center_m": (xy_rotation(yaw) @ ((low + high) / 2)).tolist(),
            "size_m": (high - low).tolist(), "yaw_rad": float(yaw), "edge_picks_px": np.asarray(pixels).tolist()}


def preview_cameras(overhead, wrist, corners, edge_pixels):
    top_k = np.asarray(overhead["intrinsics"])
    pixels = np.vstack([*corners.values(), *edge_pixels])
    xy = cv2.undistortPoints(pixels[:, None], top_k, np.asarray(overhead["distortion"]))[:, 0]
    low, high = xy.min(0), xy.max(0)
    size = np.asarray(overhead["resolution_px"])
    focal = .91 * min(size / (high - low))
    top_k[:2, :2] = np.eye(2) * focal
    top_k[:2, 2] = (size - 1) / 2 - focal * (low + high) / 2

    wrist_k = np.asarray(wrist["intrinsics"])
    size = np.asarray(wrist["resolution_px"])
    zoom = .77
    wrist_k[:2, :2] *= zoom
    wrist_k[:2, 2] = zoom * wrist_k[:2, 2] + (1 - zoom) * (size - 1) / 2
    return {"top": {**overhead, "rectified_intrinsics": top_k.tolist()},
            "wrist": {**wrist, "rectified_intrinsics": wrist_k.tolist(), "rotate_180": True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--tag-mm", type=float, required=True)
    parser.add_argument("--seed-corners", type=Path, help="Image-space quadrilaterals that must decode as AprilTags")
    parser.add_argument("--mat-edges-px", type=float, nargs=8, metavar="PIXEL",
                        help="Four pixel pairs in the overhead view: left, right, far, and near edge")
    parser.add_argument("--clear-mat", action="store_true", help="Keep the official parts and tray in a staging area")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    cameras = json.loads(args.intrinsics.read_text())["cameras"]
    seeds = json.loads(args.seed_corners.read_text()) if args.seed_corners else {}
    observed, q = capture(dictionary, args.output, seeds)
    width = args.tag_mm / 1000
    tags, poses, errors, overhead = solve(observed, cameras, width)
    patterns = {}
    for tag in tags:
        image = cv2.aruco.generateImageMarker(dictionary, int(tag), 256)
        cv2.imwrite(str(args.output / f"tag-{tag}.png"), cv2.copyMakeBorder(image, 32, 32, 32, 32,
                    cv2.BORDER_CONSTANT, value=255))
        patterns[tag] = (cv2.aruco.generateImageMarker(dictionary, int(tag), 8) > 0).astype(int).tolist()
    result = {"black_square_m": width, "tags": {tag: pose.tolist() for tag, pose in tags.items()},
              "patterns": patterns,
              "camera_from_plane": {role: pose.tolist() for role, pose in poses.items()},
              "overhead_work_surface_projection": overhead,
              "observed_corners_px": {role: {tag: c.tolist() for tag, c in values.items()}
                                      for role, values in observed.items()},
              "fit_rms_px": errors, "q": q.tolist(), "tcp": tcp_pose(args.official.resolve(), q)}
    edges = np.asarray(args.mat_edges_px or []).reshape(-1, 2)
    if len(edges):
        result["mat"] = measure_mat(edges, {str(tag): pose for tag, pose in tags.items()}, overhead, poses["top"])
    result["clear_mat"] = args.clear_mat
    result["preview_cameras"] = preview_cameras(overhead, cameras["wrist"], observed["top"], edges)
    (args.output / "preview-cameras.json").write_text(json.dumps({"cameras": result["preview_cameras"]}, indent=2) + "\n")
    (args.output / "table.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"tags": result["tags"], "fit_rms_px": errors}, indent=2))


if __name__ == "__main__":
    main()
