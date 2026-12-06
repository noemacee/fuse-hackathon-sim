"""Rehearse the same RGB/TCP AprilTag calibration in MuJoCo and an independent pinhole scene."""

import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tools.solve_apriltag_rig import TAG_FAMILY, board_observation, pose_delta, solve_dataset, tag_corners, transform
from yam_starter.fuse_workcell import camera_axes, xyz
from yam_starter.peg_workcell import SOCKET_DEPTH, add_socket
from yam_starter.rgb_station import mujoco_frame

LAYOUTS = {
    "wide-100mm": {"0": {"center_m": [-.074, -.012], "size_m": .100},
                   "2": {"center_m": [.075, .026], "size_m": .100}},
    "compact-50mm": {"0": {"center_m": [-.064, 0.], "size_m": .050},
                     "2": {"center_m": [.057, .024], "size_m": .050}},
}
WRIST_POSITIONS = [(-.15, -.18, .38), (.12, -.19, .41), (.11, .16, .44), (-.14, .15, .41),
                   (.03, -.21, .37), (-.04, .09, .34), (.17, -.03, .39), (-.16, -.04, .40),
                   (.07, .15, .37), (.15, -.14, .42)]
BORES = {"check_bore": [.155, -.065, 0.]}


def look_at(position, target):
    right, up = np.fromstring(camera_axes(position, target), sep=" ").reshape(2, 3)
    return transform(np.column_stack((right, -up, -np.cross(right, up))), position)


def markers(tags, pixels):
    dictionary = cv2.aruco.getPredefinedDictionary(TAG_FAMILY)
    return {tag_id: cv2.aruco.generateImageMarker(dictionary, int(tag_id), pixels)
            for tag_id in tags}


def pinhole_image(base_from_camera, base_from_board, k, tags, patterns):
    camera_from_board = np.linalg.inv(base_from_camera) @ base_from_board
    rvec = Rotation.from_matrix(camera_from_board[:3, :3]).as_rotvec()
    tvec = camera_from_board[:3, 3]
    gray = np.full((600, 960), 217, dtype=np.uint8)
    angles = np.linspace(0., 2. * np.pi, 48, endpoint=False)
    radial = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
    for bore in BORES.values():
        for radius, level in ((.024, 172), (.008, 35)):
            pixels, _ = cv2.projectPoints(bore + radius * radial, rvec, tvec, k, None)
            cv2.fillConvexPoly(gray, np.rint(pixels.reshape(-1, 2)).astype(np.int32), level)
    for tag_id, pattern in patterns.items():
        pixels, _ = cv2.projectPoints(tag_corners(tags[tag_id]), rvec, tvec, k, None)
        edge = len(pattern) - .5
        source = np.float32([[-.5, -.5], [edge, -.5], [edge, edge], [-.5, edge]])
        warp = cv2.getPerspectiveTransform(source, pixels.reshape(4, 2).astype(np.float32))
        cv2.warpPerspective(pattern, warp, (gray.shape[1], gray.shape[0]), dst=gray,
                            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.GaussianBlur(gray, (5, 5), .75)


def add_board(root, base_from_board, tags, bores):
    asset = root.find("asset")
    SubElement(asset, "material", name="white", rgba=".95 .95 .95 1", emission="1")
    SubElement(asset, "material", name="black", rgba=".015 .015 .015 1", emission="1")
    world = SubElement(root, "worldbody")
    board = SubElement(world, "body", pos=xyz(base_from_board[:3, 3]), quat=xyz(
        Rotation.from_matrix(base_from_board[:3, :3]).as_quat(scalar_first=True)))
    corners = np.vstack([tag_corners(tag) for tag in tags.values()])[:, :2]
    low, high = corners.min(axis=0), corners.max(axis=0)
    margin = .15 * max(tag["size_m"] for tag in tags.values())
    SubElement(board, "geom", type="box", size=xyz(np.r_[(high - low) / 2. + margin, .002]),
               pos=xyz(np.r_[(high + low) / 2., -.0022]), material="white")
    for tag_id, pattern in markers(tags, 8).items():
        spec = tags[tag_id]
        cell = spec["size_m"] / len(pattern)
        x, y = spec["center_m"]
        for row, col in np.argwhere(pattern == 0):
            pos = (x + (col - 3.5) * cell, y - (row - 3.5) * cell, -.0001)
            SubElement(board, "geom", type="box", size=xyz((cell / 2., cell / 2., .0001)),
                       pos=xyz(pos), material="black")
    for index, bore in enumerate(bores.values()):
        add_socket(board, asset, np.asarray(bore) - [0., 0., SOCKET_DEPTH], obstruction_m=0.,
                   name=f"calibration_socket_{index}")


def mujoco_images(base_from_board, views, tags):
    import mujoco

    root = Element("mujoco")
    visual = SubElement(root, "visual")
    SubElement(visual, "global", offwidth="960", offheight="600")
    SubElement(root, "asset")
    world = SubElement(root, "worldbody")
    add_board(root, base_from_board, tags, BORES)
    for index, view in enumerate(views):
        opengl = view[:3, :3] @ np.diag((1., -1., -1.))
        SubElement(world, "camera", name=f"view_{index}", pos=xyz(view[:3, 3]),
                   xyaxes=xyz(opengl[:, :2].T.flatten()), fovy="52" if index else "54")
    model = mujoco.MjModel.from_xml_string(tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=600, width=960) as renderer:
        for index in range(len(views)):
            frame = mujoco_frame(model, data, renderer, f"view_{index}")
            yield cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), frame.intrinsics


def rehearse(engine, folder, tags):
    folder.mkdir(parents=True, exist_ok=True)
    shifted = engine == "pinhole"
    board = transform(Rotation.from_euler("xyz", [3, -6, 17] if shifted else [0, 0, -8],
                                         degrees=True).as_matrix(), [.085, -.045, .07] if shifted else [0, 0, 0])
    mount = transform(Rotation.from_euler("xyz", [-8, 4, 13] if shifted else [3, -5, -9],
                                         degrees=True).as_matrix(), [-.041, .016, .060] if shifted else [.022, .035, .047])
    center = board[:3, 3]
    top = look_at(center + ([.23, -.23, .77] if shifted else [-.06, .04, .69]), center + [.008, 0., 0.])
    wrist = [look_at(center + np.array(p) + ([.025, -.027, .019] if shifted else [0, 0, 0]), center)
             for p in WRIST_POSITIONS]
    views = [top, *wrist]
    if shifted:
        top_k = np.array([[686., 0, 467.], [0, 655., 312.], [0, 0, 1.]])
        wrist_k = np.array([[735., 0, 484.], [0, 710., 294.], [0, 0, 1.]])
        patterns = markers(tags, 160)
        images = ((pinhole_image(view, board, k, tags, patterns), k)
                  for view, k in zip(views, [top_k, *([wrist_k] * len(wrist))]))
    else:
        images = mujoco_images(board, views, tags)
    manifest = {"tags": tags, "bores_in_board_m": BORES, "top_image": "top.png", "wrist_views": []}
    for index, (image, k) in enumerate(images):
        role = "wrist" if index else "top"
        name = f"wrist-{index:02d}.png" if index else "top.png"
        cv2.imwrite(str(folder / name), image)
        manifest[role] = {"intrinsics": k.tolist()}
        local = np.linalg.inv(views[index]) @ board
        bore_pixels = {}
        for bore_name, point in BORES.items():
            projected, _ = cv2.projectPoints(np.array([point]), Rotation.from_matrix(local[:3, :3]).as_rotvec(),
                                             local[:3, 3], k, None)
            bore_pixels[bore_name] = projected.reshape(2).tolist()
        if index:
            tcp = views[index] @ np.linalg.inv(mount)
            manifest["wrist_views"].append({"image": name, "xyz": tcp[:3, 3].tolist(),
                                            "wxyz": Rotation.from_matrix(tcp[:3, :3]).as_quat(scalar_first=True).tolist(),
                                            "holdout": index > 8, "bore_pixels": bore_pixels})
        else:
            manifest["top_bore_pixels"] = bore_pixels

    (folder / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    fit = solve_dataset(manifest, folder)
    (folder / "calibration.json").write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n")
    errors = {key: pose_delta(truth, np.asarray(fit[key])) for key, truth in
              (("tcp_from_wrist", mount), ("base_from_top", top), ("base_from_board", board))}
    check_point = np.array([.124, -.065, .025, 1.])
    target_error = np.linalg.norm(((np.asarray(fit["base_from_board"]) - board) @ check_point)[:3]) * 1000.
    moved = board @ transform(Rotation.from_euler("z", 8., degrees=True).as_matrix(), [.021, -.028, 0.])
    if shifted:
        moved_rgb = pinhole_image(top, moved, top_k, tags, patterns)
    else:
        moved_rgb, _ = next(mujoco_images(moved, [top], tags))
    cv2.imwrite(str(folder / "top-moved.png"), moved_rgb)
    top_from_moved, _ = board_observation(moved_rgb, manifest["top"], tags)
    base_from_moved = np.asarray(fit["base_from_top"]) @ top_from_moved
    moved_error = np.linalg.norm(((base_from_moved - moved) @ check_point)[:3]) * 1000.
    return {"errors": errors, "target_error_mm": float(target_error),
            "target_after_fixture_move_mm": float(moved_error),
            "worst_held_out_board_error_mm": max(v["translation_mm"] for v in fit["held_out_board_deltas"]),
            "worst_corner_rms_px": max(fit["top_reprojection_rms_px"], *fit["wrist_reprojection_rms_px"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/apriltag-rehearsal"))
    args = parser.parse_args()
    reports = {layout: {engine: rehearse(engine, args.output / layout / engine, tags)
                        for engine in ("mujoco", "pinhole")} for layout, tags in LAYOUTS.items()}
    metrics = ("target_error_mm", "target_after_fixture_move_mm", "worst_held_out_board_error_mm")
    for cases in reports.values():
        for run in cases.values():
            run["within_rehearsal_budget"] = all(run[key] < 2. for key in metrics)
    report = {"passed": all(run["within_rehearsal_budget"] for run in reports["wide-100mm"].values()),
              "rehearsal_budget_mm": 2., "layouts": reports}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
