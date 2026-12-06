"""Local RGB reference enrollment and recognition from a browser camera."""

import argparse
import base64
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from tools.screw_head_pose import detect_head_pose


MIN_OUTLINE_PX = 32


class OutlineError(ValueError):
    def __init__(self, message, contour):
        super().__init__(message)
        self.outline = contour[:, 0].tolist()


def describe_contour(contour, shape):
    x, y, width, height = cv2.boundingRect(contour)
    if x < 3 or y < 3 or x + width > shape[1] - 3 or y + height > shape[0] - 3:
        raise OutlineError("The detected outline touches the crop edge. Move the screw inward.", contour)
    mask = np.zeros(shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
    points = np.argwhere(mask)[:, ::-1].astype(float)
    center = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(points.T))
    axis = vectors[:, -1]
    basis = np.array([axis, [-axis[1], axis[0]]])
    projected = (points - center) @ basis.T
    long, short = np.ptp(projected, axis=0)
    if long < MIN_OUTLINE_PX:
        raise OutlineError(
            f"The highlighted outline measures {long:.0f} px. The detector needs {MIN_OUTLINE_PX} px of connected outline.",
            contour,
        )
    # Center and rotate the silhouette, using one scale for both axes.
    transform = basis * (90 / max(long, short))
    normalized = cv2.warpAffine(mask, np.column_stack((transform, 48 - transform @ center)),
                                (97, 97), flags=cv2.INTER_NEAREST)
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180)
    return normalized, contour, center, angle


def outline_candidates(frame, background):
    if frame.shape != background.shape:
        raise ValueError("Camera resolution changed. Capture the empty background again.")
    delta = cv2.subtract(cv2.GaussianBlur(frame, (5, 5), 0),
                         cv2.GaussianBlur(background, (5, 5), 0), dtype=cv2.CV_16S)
    exposure_shift = np.median(delta[::8, ::8], axis=(0, 1))
    difference = np.abs(delta - exposure_shift).max(axis=2)
    kernel = np.ones((5, 5), np.uint8)
    failure = None
    found = False
    for threshold in (28, 18, 12, 8):
        mask = cv2.morphologyEx((difference > threshold).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = sorted((c for c in contours if cv2.contourArea(c) >= 180),
                            key=cv2.contourArea, reverse=True)
        valid = 0
        for contour in candidates[:4]:
            try:
                observation = describe_contour(contour, mask.shape)
            except OutlineError as exc:
                if failure is None:
                    failure = exc
            else:
                found = True
                yield observation
                valid += 1
                if valid == 2:
                    break
    if found:
        return
    if failure is not None:
        raise failure
    raise ValueError("The camera found no clear outline in the crop. Try more contrast behind the screw.")


def describe(frame, background):
    return next(outline_candidates(frame, background))


def similarity(mask, reference):
    return max(float(np.count_nonzero(mask & candidate) / np.count_nonzero(mask | candidate))
               for candidate in (reference, reference[::-1, ::-1]))


ROTATIONS = np.arange(0, 360, 6)


@lru_cache(maxsize=48)
def rotated_bank(reference_bytes):
    reference = np.frombuffer(reference_bytes, dtype=np.uint8).reshape(97, 97)
    variants = []
    for angle in ROTATIONS:
        matrix = cv2.getRotationMatrix2D((48, 48), int(angle), 1.)
        variants.append(cv2.warpAffine(reference, matrix, (97, 97), flags=cv2.INTER_NEAREST))
    masks = np.stack(variants)
    return masks, np.count_nonzero(masks, axis=(1, 2))


def match_entry(mask, entry):
    reference = np.asarray(entry["mask"], dtype=np.uint8)
    if "shaft_offset_deg" not in entry:
        score = max(similarity(mask, reference), similarity(mask, reference[::-1]))
        _, _, width, height = cv2.boundingRect(mask)
        return score, 0 if height / width <= .78 else None

    offset = entry["shaft_offset_deg"]
    variants, areas = rotated_bank(reference.tobytes())
    intersection = np.count_nonzero(mask & variants, axis=(1, 2))
    scores = intersection / (np.count_nonzero(mask) + areas - intersection)
    best = int(np.argmax(scores))
    separation = np.abs((ROTATIONS - ROTATIONS[best] + 90) % 180 - 90)
    ambiguous = scores[best] - scores[separation >= 30].max() < .025
    return float(scores[best]), None if offset is None or ambiguous else offset - ROTATIONS[best]


def recognize(frame, background, bank):
    entries = [entry for entry in bank if entry.get("use_for_match", True)]
    if not entries:
        raise ValueError("No active references in the asset bank.")
    scores = {}
    for mask, contour, center, angle in outline_candidates(frame, background):
        for entry in entries:
            name = entry["name"]
            score, offset = match_entry(mask, entry)
            if name not in scores or score > scores[name][0]:
                scores[name] = (score, offset, contour, center, angle, entry.get("shaft_offset_deg") is not None)
    ranked = sorted(scores, key=lambda name: scores[name][0], reverse=True)
    name = ranked[0]
    score, offset, contour, center, angle, has_shaft_reference = scores[name]
    if score < .76:
        raise OutlineError(f"Closest outline matched {score:.0%}. Recognition needs 76%.", contour)
    if len(ranked) > 1 and score - scores[ranked[1]][0] < .06:
        raise OutlineError("Ambiguous match between saved parts.", contour)
    if offset is None and has_shaft_reference:
        raise OutlineError("Several shaft angles fit this outline. Keep the shaft visible.", contour)
    return {"name": name, "score": score, "outline": contour[:, 0].tolist(),
            "center": center.tolist(), "shaft_angle": None if offset is None else (angle + offset) % 180}


class CameraServer(ThreadingHTTPServer):
    def __init__(self, port, bank_dir):
        self.bank_dir = bank_dir
        bank_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(("127.0.0.1", port), CameraHandler, bind_and_activate=True)

    def entries(self):
        return [json.loads(path.read_text()) for path in sorted(self.bank_dir.glob("*.json"))]


class CameraHandler(BaseHTTPRequestHandler):
    def send(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def json(self, status, value):
        self.send(status, json.dumps(value).encode(), "application/json")

    def do_GET(self):
        if self.path == "/":
            page = Path(__file__).with_suffix(".html").read_bytes()
            self.send(200, page, "text/html; charset=utf-8")
        elif self.path == "/bank":
            self.json(200, [entry["name"] for entry in self.server.entries()])
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return
        if self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 2_000_000:
                raise ValueError("Invalid image request size.")
            body = json.loads(self.rfile.read(length))
            frame, background = (decode(body[key]) for key in ("frame", "background"))
            name = body["name"].strip()
            if not 0 < len(name) <= 60:
                raise ValueError("Enter an asset name of up to 60 characters.")
            mask, contour, center, angle = describe(frame, background)
            x, y, width, height = cv2.boundingRect(contour)
            _, photo = cv2.imencode(".jpg", frame[y:y + height, x:x + width])
            entry = {"name": name, "mask": mask.tolist(), "shaft_angle": angle,
                     "center_px": center.tolist(), "crop_jpeg": base64.b64encode(photo).decode()}
            key = uuid4().hex
            temp = self.server.bank_dir / f"{key}.tmp"
            temp.write_text(json.dumps(entry))
            temp.replace(temp.with_suffix(".json"))
            self.json(200, {"saved": name, "outline": contour[:, 0].tolist()})
        except OutlineError as exc:
            self.json(400, {"error": str(exc), "outline": exc.outline})
        except (ValueError, KeyError, TypeError) as exc:
            self.json(400, {"error": str(exc)})

    def do_PUT(self):
        if self.path not in ("/match", "/head"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 2_000_000:
                raise ValueError("Invalid image request size.")
            body = json.loads(self.rfile.read(length))
            frame = decode(body["frame"])
            if self.path == "/head":
                result = head_pose(frame, body)
            else:
                result = recognize(frame, decode(body["background"]), self.server.entries())
            self.json(200, result)
        except OutlineError as exc:
            self.json(400, {"error": str(exc), "outline": exc.outline})
        except (ValueError, KeyError, TypeError) as exc:
            self.json(400, {"error": str(exc)})

    def log_message(self, *_):
        pass


def decode(encoded):
    pixels = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8)
    frame = cv2.imdecode(pixels, cv2.IMREAD_COLOR) if pixels.size else None
    if frame is None:
        raise ValueError("Invalid camera frame.")
    return frame


def head_pose(frame, body):
    focal, cx, cy = np.asarray(body["intrinsics"], dtype=float)
    if not np.isfinite([focal, cx, cy]).all() or not 20 <= focal < 10000:
        raise ValueError("Invalid camera intrinsics.")
    intrinsics = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.]])
    normal, corners, selected_flat = None, None, None
    if body.get("previous") is not None:
        normal = np.asarray(body["previous"]["normal_camera"], dtype=float)
        corners = np.asarray(body["previous"]["corners"], dtype=float)
        selected_flat = body["previous"].get("selected_flat")
        if not isinstance(selected_flat, int) or selected_flat not in range(6):
            selected_flat = None
        if (normal.shape != (3,) or not np.isfinite(normal).all() or
                corners.shape != (6, 2) or not np.isfinite(corners).all()):
            raise ValueError("Invalid previous head pose.")
    return detect_head_pose(frame, intrinsics, normal, corners, selected_flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--bank", type=Path,
                        default=Path(__file__).resolve().parents[1] / "outputs" / "screw-assets")
    args = parser.parse_args()
    with CameraServer(args.port, args.bank) as server:
        print(f"Open http://127.0.0.1:{args.port}/  (asset bank: {args.bank})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
