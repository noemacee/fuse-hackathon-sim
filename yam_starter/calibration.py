"""Register a rigid, planar fixture from known calibration landmarks."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class FixtureFit:
    yaw_rad: float
    translation: np.ndarray
    rms_m: float
    seconds: float

    def apply_xy(self, xy):
        c, s = np.cos(self.yaw_rad), np.sin(self.yaw_rad)
        return np.asarray(xy) @ np.array([[c, s], [-s, c]]) + self.translation


def fixture_fit(reference_xy, measured_xy):
    started = perf_counter()
    reference, measured = map(lambda points: np.asarray(points, dtype=float), (reference_xy, measured_xy))
    if (reference.shape != measured.shape or reference.ndim != 2 or reference.shape[1] != 2
            or len(reference) < 3 or not np.isfinite([reference, measured]).all()):
        raise ValueError("calibration requires at least three matched finite XY points")
    a, b = reference - reference.mean(axis=0), measured - measured.mean(axis=0)
    if np.linalg.matrix_rank(a) < 2 or np.linalg.matrix_rank(b) < 2:
        raise ValueError("calibration landmarks must be non-collinear")
    u, _, vh = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.linalg.det(u @ vh)
    rotate = u @ vh
    offset = measured.mean(axis=0) - reference.mean(axis=0) @ rotate
    error = np.linalg.norm(reference @ rotate + offset - measured, axis=1)
    return FixtureFit(float(np.arctan2(rotate[0, 1], rotate[0, 0])), offset,
                      float(np.sqrt(np.mean(error**2))), perf_counter() - started)


def image_to_plane(frame, pixel, z):
    origin = frame.world_from_camera[:3, 3]
    ray = frame.world_from_camera[:3, :3] @ np.linalg.solve(frame.intrinsics, np.r_[pixel, 1.])
    if abs(ray[2]) < 1e-6 or (z - origin[2]) / ray[2] <= 0:
        raise ValueError("calibration plane lies outside the camera ray")
    return origin + ((z - origin[2]) / ray[2]) * ray
