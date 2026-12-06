"""Pair stationary real YAM poses with a fixed printed ChArUco board."""

import argparse
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

import cv2
import numpy as np

from tools.calibrate_official_rgb import PORTS, target
from tools.official_fuse_preview import read_image
from tools.solve_apriltag_rig import solve_board_pose, solve_dataset
from yam_starter.core import Failed


def joints():
    with urlopen("http://127.0.0.1:8095/state", timeout=2) as reply:
        return np.asarray(json.load(reply)["q"][:6], dtype=float)


def observe_board(board, detector, gray, camera):
    if list(gray.shape[::-1]) != camera["resolution_px"]:
        raise Failed("Frame resolution differs from its intrinsics")
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 10:
        raise Failed("Show at least 10 ChArUco corners")
    obj, img = board.matchImagePoints(corners, ids)
    return solve_board_pose(obj.reshape(-1, 3), img.reshape(-1, 2), camera)


def frame(role):
    rgb = read_image(f"http://127.0.0.1:{PORTS[role]}/stream")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def tcp_pose(official, q):
    program = (
        "import json, sys; from scipy.spatial.transform import Rotation; "
        "from yam_sim.kinematics import fk; p, r = fk(json.loads(sys.argv[1])); "
        "print(json.dumps({'xyz': p.tolist(), 'wxyz': Rotation.from_matrix(r).as_quat(scalar_first=True).tolist()}))"
    )
    output = subprocess.check_output([str(official / ".venv/bin/python"), "-c", program, json.dumps(q.tolist())],
                                     cwd=official, text=True, timeout=5)
    return json.loads(output)


def capture(path, intrinsics, official, holdout):
    board, detector = target()
    dataset_path = path / "dataset.json"
    manifest = json.loads(dataset_path.read_text()) if dataset_path.exists() else {
        **intrinsics, "top_image": "top.png", "wrist_views": []}
    if any(manifest[role] != intrinsics[role] for role in PORTS):
        raise Failed("Camera intrinsics differ from those already used in this dataset")
    before = joints()
    views = manifest["wrist_views"]
    required = ("top", "wrist") if not views else ("wrist",)
    images = {role: frame(role) for role in required}
    if np.max(np.abs(joints() - before)) > .002:
        raise Failed("Joint feedback changed during capture. Wait for the arm to settle.")
    if any(np.max(np.abs(np.asarray(view["q"]) - before)) < np.deg2rad(2) for view in views):
        raise Failed("Choose a different wrist pose")
    for role, img in images.items():
        _, rms = observe_board(board, detector, img, manifest[role])
        print(f"{role} board reprojection RMS {rms:.2f} px")
    filename = f"wrist-{len(views) + 1:02}.png"
    views.append({**tcp_pose(official, before), "q": before.tolist(), "image": filename, "holdout": holdout})
    path.mkdir(parents=True, exist_ok=True)
    for role, img in images.items():
        if not cv2.imwrite(str(path / (filename if role == "wrist" else manifest["top_image"])), img):
            raise Failed(f"Could not save {role} image")
    dataset_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved view {len(views)}{' (held out)' if holdout else ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    cap = actions.add_parser("capture")
    cap.add_argument("--intrinsics", type=Path, required=True)
    cap.add_argument("--official", type=Path, required=True)
    cap.add_argument("--holdout", action="store_true")
    solve = actions.add_parser("solve")
    solve.add_argument("--square-mm", type=float, required=True)
    solve.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "capture":
            intrinsics = json.loads(args.intrinsics.read_text())["cameras"]
            capture(args.dataset, intrinsics, args.official.resolve(), args.holdout)
        else:
            board, detector = target(args.square_mm / 1000)
            manifest = json.loads((args.dataset / "dataset.json").read_text())

            def observe(gray, camera):
                return observe_board(board, detector, gray, camera)

            result = solve_dataset(manifest, args.dataset, observe)
            result["wrist_image_orientation"] = "raw-left"
            with args.output.open("x") as out:
                json.dump(result, out, indent=2, allow_nan=False)
                out.write("\n")
            print(json.dumps(result["held_out_board_deltas"], indent=2))
    except (Failed, OSError, ValueError, subprocess.SubprocessError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
