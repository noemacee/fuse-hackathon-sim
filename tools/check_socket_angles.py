"""Measure automatic inner-socket alignment on RGB renders of rotated MuJoCo screws."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np

from tools.render_screw_bank import FOV, SIZE, camera, model_xml, render_views
from tools.screw_head_pose import detect_head_pose

ANGLES_DEG = (0, 11, 23, 37, 49, 58)
ERROR_LIMIT_DEG = 5.


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    view = camera(90, 0)
    focal = .5 * SIZE / np.tan(np.deg2rad(FOV / 2))
    intrinsics = np.array([[focal, 0, SIZE / 2], [0, focal, SIZE / 2], [0, 0, 1.]])
    rows, tiles = [], []
    for angle in ANGLES_DEG:
        scene = ElementTree.fromstring(model_xml([view]))
        screw = scene.find(".//geom[@name='screw']")
        yaw = np.deg2rad(angle)
        # Turn the shaft down and then rotate the screw around the fixed camera's view axis.
        screw.set("quat", f"0 {np.cos(yaw / 2)} {np.sin(yaw / 2)} 0")
        screw.set("pos", "0 0 .86")
        image, mask, _ = next(render_views([view], ElementTree.tostring(scene, encoding="unicode")))
        image[mask == 0] = (224, 220, 218)
        # The zero-yaw socket has a flat normal along +X, which projects down the image.
        expected = (90 - angle) % 60
        try:
            pose = detect_head_pose(image, intrinsics)
            estimated = pose["flat_yaw_deg"]
            error = abs((estimated - expected + 30) % 60 - 30)
            cv2.polylines(image, [np.rint(pose["hex"]).astype(np.int32)], True, (255, 225, 40), 2)
            for line in pose["flats"]:
                a, b = np.rint(line).astype(int)
                cv2.line(image, tuple(a), tuple(b), (50, 175, 255), 3, cv2.LINE_AA)
            label = f"yaw {angle} deg | error {error:.1f} deg"
        except ValueError:
            estimated, error = None, None
            label = f"yaw {angle} deg | no fit"
        rows.append({"mujoco_yaw_deg": angle, "expected_flat_deg": expected,
                     "estimated_flat_deg": estimated, "error_deg": error})
        tile = cv2.resize(image, (280, 280), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .5, (26, 26, 26), 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(str(output / "alignment.png"), np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:]))))
    (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row)
    return all(row["error_deg"] is not None and row["error_deg"] <= ERROR_LIMIT_DEG for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/inner-socket-angles"))
    args = parser.parse_args()
    raise SystemExit(0 if run(args.output) else 1)
