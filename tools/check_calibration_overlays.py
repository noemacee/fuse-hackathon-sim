"""Compare held-out RGB views with a MuJoCo scene built from the solved calibration JSON."""

import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from tools.rehearse_apriltags import add_board
from tools.solve_apriltag_rig import detect_board_corners, tag_corners
from yam_starter.core import Failed
from yam_starter.fuse_workcell import project
from yam_starter.rgb_station import mujoco_frame, mujoco_renderers
from yam_starter.sim_calibration import SimCalibration


def overlay(image, predictions, observed_tags, bore_pixels):
    result = image.copy()
    cyan, pink = (190, 234, 45), (204, 66, 235)
    for tag_id, corners in predictions["tags"].items():
        if tag_id in observed_tags:
            cv2.polylines(result, [np.rint(observed_tags[tag_id]).astype(np.int32)], True, pink, 1, cv2.LINE_AA)
        cv2.polylines(result, [np.rint(corners).astype(np.int32)], True, cyan, 1, cv2.LINE_AA)
    for name, pixel in predictions["bores"].items():
        if name in bore_pixels:
            cv2.circle(result, tuple(np.rint(bore_pixels[name]).astype(int)), 8, pink, 1, cv2.LINE_AA)
        cv2.drawMarker(result, tuple(np.rint(pixel).astype(int)), cyan, cv2.MARKER_CROSS, 21, 1, cv2.LINE_AA)
    return result


def compare_view(frame, source, spec, calibration, tags, bores, annotations):
    k = spec.intrinsics
    distortion = np.asarray(source.get("distortion", []), dtype=float)
    observed, bore_pixels = source["rgb"], {name: np.asarray(pixel, dtype=float) for name, pixel in annotations.items()}
    if observed.shape[:2][::-1] != spec.resolution or frame.rgb.shape[:2][::-1] != spec.resolution:
        raise Failed("Source or rendered dimensions did not match the calibration")
    if bore_pixels.keys() - bores.keys():
        raise Failed("A bore annotation has no matching board-frame point")
    if distortion.size:
        observed = cv2.undistort(observed, k, distortion)
        bore_pixels = {name: cv2.undistortPoints(pixel.reshape(1, 1, 2), k, distortion, P=k).reshape(2)
                       for name, pixel in bore_pixels.items()}

    def project_board(point):
        world = calibration.base_from_board @ np.r_[point, 1.]
        pixel = project(frame, world[:3])
        if pixel is None:
            raise Failed("A predicted calibration point is behind its camera")
        return pixel

    predictions = {
        "tags": {int(tag_id): np.asarray([project_board(p) for p in tag_corners(tag)]) for tag_id, tag in tags.items()},
        "bores": {name: project_board(point) for name, point in bores.items()},
    }
    measured_tags = detect_board_corners(observed, tags)
    rendered_tags = detect_board_corners(frame.rgb, tags)
    tag_errors = np.concatenate([np.linalg.norm(predictions["tags"][tag_id] - corners, axis=1)
                                 for tag_id, corners in measured_tags.items()])
    render_errors = [np.linalg.norm(predictions["tags"][tag_id] - corners, axis=1)
                     for tag_id, corners in rendered_tags.items()]
    report = {
        "held_out_tag_rms_px": float(np.sqrt(np.mean(tag_errors**2))),
        "simulation_tag_max_px": float(np.max(render_errors)),
        "bore_pixel_errors": {name: float(np.linalg.norm(predictions["bores"][name] - pixel))
                              for name, pixel in bore_pixels.items()},
    }
    left = overlay(observed, predictions, measured_tags, bore_pixels)
    right = overlay(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), predictions, {}, {})
    panels = np.hstack((left, right))
    header = np.full((36, panels.shape[1], 3), 28, dtype=np.uint8)
    for label, x in (("Reference RGB | pink measured, cyan projected", 12), ("MuJoCo | imported calibration", left.shape[1] + 12)):
        cv2.putText(header, label, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (232, 232, 232), 1, cv2.LINE_AA)
    return report, np.vstack((header, panels))


def replay(calibration, manifest, dataset_dir, output):
    tags = manifest["tags"]
    bores = manifest.get("bores_in_board_m", {})
    root = Element("mujoco")
    visual = SubElement(root, "visual")
    widths, heights = zip(calibration.top.resolution, calibration.wrist.resolution)
    SubElement(visual, "global", offwidth=str(max(widths)), offheight=str(max(heights)))
    SubElement(root, "asset")
    base = SubElement(root, "worldbody")
    tcp = SubElement(base, "body", name="calibrated_tcp")
    calibration.add_cameras(base, tcp)
    add_board(root, calibration.base_from_board, tags, bores)
    model = mujoco.MjModel.from_xml_string(tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    views = [("top", manifest["top_image"], None, manifest.get("top_bore_pixels", {}))]
    views.extend(("wrist", view["image"], view, view.get("bore_pixels", {}))
                 for view in manifest["wrist_views"] if view.get("holdout"))
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    with mujoco_renderers(model) as renderers:
        for index, (role, image, pose, annotations) in enumerate(views):
            spec = getattr(calibration, role)
            if pose is not None:
                tcp_body = model.body("calibrated_tcp")
                tcp_body.pos[:] = pose["xyz"]
                tcp_body.quat[:] = pose["wxyz"]
            mujoco.mj_forward(model, data)
            frame = mujoco_frame(model, data, renderers[role], role)
            rgb = cv2.imread(str(dataset_dir / image), cv2.IMREAD_COLOR)
            if rgb is None:
                raise Failed(f"Could not read reference image {image}")
            report, panels = compare_view(frame, {**manifest[role], "rgb": rgb}, spec, calibration, tags, bores, annotations)
            name = f"{index:02d}-{role}-overlay.png"
            cv2.imwrite(str(output / name), panels)
            rows.append({"view": image, "image": name, **report})
    return {"views": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/calibration-overlays"))
    args = parser.parse_args()
    try:
        result = replay(SimCalibration.load(args.calibration), json.loads(args.dataset.read_text()),
                        args.dataset.parent, args.output)
    except (Failed, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
