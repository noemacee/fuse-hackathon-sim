"""Estimate a bore center from calibrated wrist RGB, with optional metric depth."""

from dataclasses import dataclass

import cv2
import numpy as np

from insertion_skills import BorePose, InsertionFailed


@dataclass(frozen=True)
class WristFrame:
    rgb: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray
    focal_px: float
    depth: np.ndarray | None = None

    @property
    def center(self) -> np.ndarray:
        return (np.array(self.rgb.shape[1::-1]) - 1) / 2

    def project(self, position: np.ndarray) -> np.ndarray:
        x, y, z = self.rotation.T @ (position - self.origin)
        if z >= 0:
            raise InsertionFailed("the expected bore is behind the wrist camera")
        return self.center + self.focal_px * np.array((x, -y)) / -z

    def ray(self, pixel: np.ndarray) -> np.ndarray:
        x, y = (pixel - self.center) / self.focal_px
        return self.rotation @ np.array((x, -y, -1))


def shows_open_aperture(gray: np.ndarray, center, axes, angle: float) -> bool:
    """Check for a dark interior and a visible rim, including at the center."""
    y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
    dx, dy = x - center[0], y - center[1]
    cosine, sine = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    u = 2 * (cosine * dx + sine * dy) / axes[0]
    v = 2 * (-sine * dx + cosine * dy) / axes[1]
    rho = np.hypot(u, v)
    core = gray[rho < 0.37]
    inside = gray[(rho > 0.53) & (rho < 0.84)]
    lip = gray[(rho > 1.07) & (rho < 1.34)]
    if min(core.size, inside.size, lip.size) < 5:
        return False
    inner = float(np.median(inside))
    rim = np.percentile(lip, 65)
    center = np.percentile(core, 75)
    # A fitted shaft can leave a dark annulus, and a recessed cap can look
    # darker than the rim. An open aperture must also be dark at its center.
    return rim - inner >= 24 and center <= 0.52 * rim and center - inner <= 26


def find_bore(frame: WristFrame, prior: BorePose, radius: float) -> tuple[np.ndarray, float]:
    """Segment a dark opening and select the ellipse matching the projection prior."""
    expected = frame.project(prior.mouth)
    basis = np.eye(3)[np.argmin(np.abs(prior.outward))]
    tangent = np.cross(prior.outward, basis)
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(prior.outward, tangent)
    rim = np.array([
        frame.project(prior.mouth + radius * (np.cos(angle) * tangent + np.sin(angle) * bitangent))
        for angle in np.arange(24) * np.pi / 12
    ], dtype=np.float32)
    expected_area = cv2.contourArea(rim)
    if expected_area < 12:
        raise InsertionFailed("the expected bore is too small to resolve")
    expected_axes = cv2.fitEllipse(rim)[1]
    expected_aspect = min(expected_axes) / max(expected_axes)
    radius_px = float(np.sqrt(expected_area / np.pi))
    half_width = max(17, int(3.0 * radius_px))
    max_center_shift = radius_px * (0.008 / radius)
    x0, y0 = np.maximum(0, expected.astype(int) - half_width)
    x1, y1 = np.minimum(frame.rgb.shape[1::-1], expected.astype(int) + half_width + 1)
    crop = frame.rgb[y0:y1, x0:x1]
    if crop.shape[0] < 9 or crop.shape[1] < 9:
        raise InsertionFailed("bore search region is outside the wrist camera")
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    threshold, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    candidates = []
    # A dark hole may touch the cast shadow at Otsu's global split. Search
    # darker levels as well, selecting by projected size, shape, and location.
    for level in threshold * np.linspace(0.42, 1.0, 8):
        _, foreground = cv2.threshold(blur, level, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(foreground, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if len(contour) < 5 or not 0.58 * expected_area < area < 1.35 * expected_area:
                continue
            center, axes, angle = cv2.fitEllipse(contour)
            aspect = min(axes) / max(axes)
            if aspect < 0.48 * expected_aspect:
                continue
            pixel = np.array(center) + (x0, y0)
            distance = np.linalg.norm(pixel - expected)
            if distance > max_center_shift or not shows_open_aperture(gray, center, axes, angle):
                continue
            score = distance / half_width + abs(np.log(area / expected_area)) + abs(np.log(aspect / expected_aspect))
            candidates.append((score, pixel))
    if not candidates:
        raise InsertionFailed("no clear opening of the expected size in the selected wrist region")
    _, pixel = min(candidates, key=lambda candidate: candidate[0])
    return pixel, radius_px


def estimate_bore(frame: WristFrame, prior: BorePose, radius: float) -> tuple[BorePose, np.ndarray]:
    pixel, radius_px = find_bore(frame, prior, radius)
    plane = prior.mouth
    if frame.depth is not None:
        around_rim = []
        for angle in np.arange(20) * np.pi / 10:
            sample = np.round(pixel + 1.55 * radius_px * np.array((np.cos(angle), np.sin(angle)))).astype(int)
            x, y = sample
            if not (0 <= y < frame.depth.shape[0] and 0 <= x < frame.depth.shape[1]):
                continue
            distance = frame.depth[y, x]
            if not np.isfinite(distance) or distance <= 0:
                continue
            world = frame.origin + distance * frame.ray(sample)
            height = (world - plane) @ prior.outward
            if abs(height) <= 0.012:
                around_rim.append(height)
        if len(around_rim) >= 6:
            plane = plane + np.median(around_rim) * prior.outward
            x, y = np.round(pixel).astype(int)
            center_depth = frame.depth[y, x]
            if np.isfinite(center_depth) and center_depth > 0:
                center = frame.origin + center_depth * frame.ray(pixel)
                if (center - plane) @ prior.outward >= -0.002:
                    raise InsertionFailed("depth shows a surface across the expected opening")
    ray = frame.ray(pixel)
    incidence = ray @ prior.outward
    if abs(incidence) < 0.15:
        raise InsertionFailed("view is too shallow to recover bore position")
    distance = ((plane - frame.origin) @ prior.outward) / incidence
    if distance <= 0:
        raise InsertionFailed("detected bore does not intersect the estimated fixture plane")
    return BorePose(frame.origin + distance * ray, prior.outward), pixel
