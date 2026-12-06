"""Capture ChArUco correspondences from the official read-only RGB streams."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np

from tools.official_fuse_preview import read_image


PORTS = {"top": 8090, "wrist": 8091}
MIN_VIEWS = 12
OUTLINE = np.array([[[.03, .03], [.12, .03], [.12, .18], [.03, .18]]], np.float32)


def target(square_m=.030):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((5, 7), square_m, square_m / 2, dictionary)
    return board, cv2.aruco.CharucoDetector(board)


def footprint(record):
    obj = np.asarray(record["objects"], dtype=np.float32).reshape(-1, 3)
    img = np.asarray(record["pixels"], dtype=np.float32).reshape(-1, 2)
    homography, _ = cv2.findHomography(obj[:, :2], img)
    if homography is None:
        return None
    return cv2.perspectiveTransform(OUTLINE, homography)[0] / record["resolution_px"]


def capture(port, path, deadline, role):
    board, detector = target()
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    resolution = records[0]["resolution_px"] if records else None
    footprints = [footprint(record) for record in records]
    with path.open("a") as out:
        while time.monotonic() < deadline:
            rgb = read_image(f"http://127.0.0.1:{port}/stream")
            height, width = rgb.shape[:2]
            if resolution is not None and [width, height] != resolution:
                raise ValueError(f"{role}: camera resolution differs from the saved dataset")
            resolution = [width, height]
            corners, ids, _, _ = detector.detectBoard(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            if ids is not None and len(ids) >= 10:
                obj, img = board.matchImagePoints(corners, ids)
                record = {"resolution_px": resolution, "objects": obj.tolist(), "pixels": img.tolist()}
                candidate = footprint(record)
                if candidate is not None and all(np.sqrt(np.mean((candidate - prev) ** 2)) > .025 for prev in footprints):
                    footprints.append(candidate)
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    print(f"{role}: {len(footprints)} distinct views ({len(ids)} corners)", flush=True)
            time.sleep(.35)


def fit(path):
    if not path.is_file():
        raise ValueError(f"{path.name}: capture this camera first")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) < MIN_VIEWS:
        raise ValueError(f"{path.name}: {len(records)} distinct views, need at least {MIN_VIEWS}")
    size = tuple(records[0]["resolution_px"])
    if any(tuple(record["resolution_px"]) != size for record in records):
        raise ValueError(f"{path.name}: resolution changed during capture")
    obj = [np.array(r["objects"], np.float32).reshape(-1, 3) for r in records]
    pix = [np.array(r["pixels"], np.float32).reshape(-1, 2) for r in records]
    train = [i for i in range(len(records)) if i % 4 != 3]
    _, k, d, _, _ = cv2.calibrateCamera([obj[i] for i in train], [pix[i] for i in train], size, None, None)
    heldout_errors = []
    for i in range(3, len(records), 4):
        ok, rvec, tvec = cv2.solvePnP(obj[i], pix[i], k, d)
        if not ok:
            raise ValueError(f"{path.name}: could not project held-out view {i + 1}")
        projected, _ = cv2.projectPoints(obj[i], rvec, tvec, k, d)
        heldout_errors.append(float(np.sqrt(np.mean(np.sum((projected[:, 0] - pix[i]) ** 2, axis=1)))))
    rms, k, d, _, _ = cv2.calibrateCamera(obj, pix, size, None, None)
    return {"resolution_px": size, "intrinsics": k.tolist(), "distortion": d.ravel().tolist(),
            "views": len(records), "fit_rms_px": rms, "heldout_view_rms_px": heldout_errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--capture", metavar="SECONDS", type=float)
    action.add_argument("--fit", type=Path, metavar="CAMERAS_JSON")
    parser.add_argument("--role", choices=PORTS)
    args = parser.parse_args()
    roles = (args.role,) if args.role else PORTS
    if args.capture is not None:
        args.dataset.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + args.capture
        with ThreadPoolExecutor() as pool:
            tasks = [pool.submit(capture, PORTS[role], args.dataset / f"{role}.jsonl", deadline, role) for role in roles]
            for task in tasks:
                task.result()
    else:
        try:
            cameras = {role: fit(args.dataset / f"{role}.jsonl") for role in roles}
        except (ValueError, cv2.error) as exc:
            parser.exit(1, f"{exc}\n")
        with args.fit.open("x") as out:
            json.dump({"cameras": cameras}, out, indent=2, allow_nan=False)
            out.write("\n")
        for role, camera in cameras.items():
            print(f"{role}: {camera['views']} views, fit RMS {camera['fit_rms_px']:.2f} px, "
                  f"held-out RMS {np.round(camera['heldout_view_rms_px'], 2)} px")


if __name__ == "__main__":
    main()
