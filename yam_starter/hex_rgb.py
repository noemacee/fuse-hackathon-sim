"""Fit unmarked rod tips in calibrated RGB."""

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares

from .calibration import image_to_plane
from .core import Failed, Frame

HEX_PERIOD = np.pi / 3
GRID_M = .00025
HELD_HEIGHT_WEIGHT = .6
PARTIAL_HELD_HEIGHT_WEIGHT = .2


@dataclass(frozen=True)
class TipObservation:
    pixel: np.ndarray
    yaw_rad: float | None
    center: np.ndarray
    fit: str


def _project(frame, points):
    camera = frame.world_from_camera
    rays = ((points - camera[:3, 3]) @ camera[:3, :3]) @ frame.intrinsics.T
    if np.any(rays[..., 2] <= 0):
        raise Failed("The RGB tip search area is behind the camera")
    return rays[..., :2] / rays[..., 2:3]


def _sample(image, uv):
    x, y = np.moveaxis(uv.astype(np.float32), -1, 0)
    return cv2.remap(image, x.copy(), y.copy(), cv2.INTER_LINEAR)


def observe_round_tip(frame: Frame, prior, *, radius_m: float, estimate_height=False, bright_face=False,
                      search_m=None, grid_step_m=.00025) -> TipObservation:
    """Locate a round end face by fitting its calibrated projection."""
    angles = np.linspace(0., 2. * np.pi, 24, endpoint=False)
    radial, _ = _normals(angles)
    span = (.0025 if estimate_height else .005) if search_m is None else search_m
    offsets = np.arange(-span, span + .0001, grid_step_m)
    heights = np.arange(-.006, .0011, .0005) if estimate_height else (0.,)
    centers = np.asarray(prior) + np.array(list(product(offsets, offsets, heights)))
    rings = (radius_m * np.array((.78, .94, 1.06, 1.22)))[:, None, None] * radial[None, :, :]
    points = centers[:, None, None, :] + np.pad(rings, ((0, 0), (0, 0), (0, 1)))[None, :, :, :]
    pixels = _project(frame, points)
    h, w = frame.rgb.shape[:2]
    valid = ((pixels >= 0.) & (pixels < [w - 1, h - 1])).all(axis=(1, 2, 3))
    centers, pixels = centers[valid], pixels[valid]
    if not len(centers):
        raise Failed("Round tip search area is outside the RGB image")
    samples = _sample(frame.rgb, pixels.reshape(-1, len(angles), 2)).astype(float)
    inner, edge_in, edge_out, outer = np.moveaxis(samples.reshape(-1, 4, len(angles), 3), 1, 0)
    inside = np.linalg.norm(edge_in - inner, axis=-1)
    exterior = np.linalg.norm(outer - edge_out, axis=-1)
    if bright_face:
        contrast = ((inner + edge_in - edge_out - outer) * .5).mean(axis=-1)
        score = np.median(contrast - .45 * inside - .2 * exterior, axis=1)
        score[np.median(inner.mean(axis=-1), axis=1) < 110.] = -np.inf
    else:
        contrast = np.linalg.norm(edge_out - edge_in, axis=-1)
        score = np.median(np.minimum(contrast, 60.) - .45 * inside - .2 * exterior, axis=1)
    score -= 450. * np.linalg.norm(centers[:, :2] - np.asarray(prior)[:2], axis=1)
    score -= 100. * abs(centers[:, 2] - prior[2])
    best = int(np.argmax(score))
    if score[best] < 6.:
        raise Failed("RGB could not resolve a round rod tip near the expected location")
    center = centers[best]
    return TipObservation(_project(frame, center), None, center, "round_tip")


def _normals(angles):
    normal = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    tangent = normal[..., [1, 0]] * [-1., 1.]
    return normal, tangent


def _score(image, candidates, radius_m, origin_m, interior_weight=.45):
    normal, tangent = _normals(candidates[:, 2, None] + (np.arange(6) + .5) * HEX_PERIOD)
    radius = radius_m * candidates[:, 3, None, None, None]
    edge = candidates[:, None, None, :2] + normal[:, :, None, :] * (np.cos(np.pi / 6) * radius)
    edge = edge + tangent[:, :, None, :] * np.linspace(-.38, .38, 7)[None, None, :, None] * radius

    def colors(offset):
        i = np.rint((edge + offset * normal[:, :, None, :] - origin_m) / GRID_M).astype(np.int32)
        return image[i[..., 1], i[..., 0]]

    inner, near_inner, near_outer, outer = map(colors, (-.0012, -.00055, .00055, .0012))
    contrast = np.linalg.norm((outer + near_outer - inner - near_inner) * .5, axis=-1)
    interior_gradient = np.linalg.norm(inner - near_inner, axis=-1)
    face = np.median(inner, axis=(1, 2))
    interior_error = np.linalg.norm(inner - face[:, None, None, :], axis=-1)
    sides = (np.minimum(contrast, 55.) - .3 * np.minimum(interior_gradient, 55.)
             - interior_weight * np.minimum(interior_error, 55.)).mean(axis=-1)
    sides.sort(axis=1)
    return sides[:, 1:].mean(axis=1)


def _edge_profiles(image, candidate, radius_m, origin_m, edge_search_m=.0018):
    normal, tangent = _normals(candidate[2] + (np.arange(6) + .5) * HEX_PERIOD)
    apothem = radius_m * np.cos(np.pi / 6)
    along = np.linspace(-.31, .31, 9) * radius_m
    offsets = np.linspace(-edge_search_m, edge_search_m, 25)
    edge = candidate[:2] + normal[:, None, :] * (apothem * candidate[3])
    edge = edge + tangent[:, None, :] * along[None, :, None]
    points = edge[:, :, None, :] + normal[:, None, None, :] * offsets[None, None, :, None]
    uv = ((points - origin_m) / GRID_M).reshape(-1, len(offsets), 2)
    return _sample(image, uv), normal, along, offsets, apothem


def _refine(image, candidate, radius_m, origin_m, edge_search_m=.0018):
    strips, normal, along, offsets, apothem = _edge_profiles(image, candidate, radius_m, origin_m, edge_search_m)
    contrast = np.linalg.norm(strips[:, 2:] - strips[:, :-2], axis=-1)
    strength = contrast.max(axis=1)
    usable = strength > 2.
    if np.count_nonzero(usable.reshape(6, -1).sum(axis=1) >= 4) < 4:
        raise Failed("RGB did not resolve enough hex edges")
    displacement = offsets[contrast.argmax(axis=1) + 1]
    jacobian = np.column_stack((np.repeat(normal, len(along), axis=0), -np.tile(along, 6),
                                np.full(len(strips), apothem)))
    shift = least_squares(
        lambda x: (jacobian[usable] @ x - displacement[usable]) * np.sqrt(strength[usable]),
        np.zeros(4), loss="soft_l1", f_scale=.0015,
    ).x
    if np.linalg.norm(shift[:2]) > .002 or abs(shift[2]) > .2 or abs(shift[3]) > .2:
        raise Failed("Hex outline fit was inconsistent")
    return candidate + shift


def _refine_gripped_head(image, candidate, radius_m, origin_m, yaw_hint_rad):
    fitted = candidate.copy()
    fitted[2] = yaw_hint_rad
    strips, normal, along, offsets, apothem = _edge_profiles(image, fitted, radius_m, origin_m)
    center = np.rint((fitted[:2] - origin_m) / GRID_M).astype(int)
    u, v = center
    face = np.median(image[v-4:v+5, u-4:u+5].reshape(-1, 3), axis=0)
    inside = np.linalg.norm(strips[:, :-2] - face, axis=-1)
    outside = np.linalg.norm(strips[:, 2:] - face, axis=-1)
    strength = (outside - inside) - .5 * inside
    peaks = strength.argmax(axis=1)
    weight = strength.max(axis=1)
    measured = offsets[peaks + 1]
    design = np.column_stack((np.repeat(normal, len(along), axis=0), np.full(len(strips), apothem)))
    usable = weight > 3.

    def supported(samples):
        return np.count_nonzero(samples.reshape(6, -1).sum(axis=1) >= 4) >= 3

    if not supported(usable):
        raise Failed("Wrist RGB could not confirm the held hex on enough faces")
    adjustment = least_squares(
        lambda x: (design[usable] @ x - measured[usable]) * np.sqrt(weight[usable]), np.zeros(3),
        bounds=([-.0015, -.0015, -.12], [.0015, .0015, .12]), loss="soft_l1", f_scale=.001,
    ).x
    inliers = usable & (np.abs(design @ adjustment - measured) < .0006)
    if not supported(inliers) or np.linalg.matrix_rank(design[inliers]) < 3:
        raise Failed("Visible faces disagreed on the held hex position")
    fitted[[0, 1, 3]] += adjustment
    return fitted


def fit_planar_hex(image, radius_m, origin_m, offsets, angles, scales, fine_scales,
                   *, minimum_score=13., interior_weight=.45, edge_search_m=.0018, grip_yaw=None):
    """Fit the six edges in an RGB image sampled on the GRID_M plane."""
    grid = np.array(list(product(offsets, offsets, angles, scales)))
    scores = _score(image, grid, radius_m, origin_m, interior_weight)
    best = grid[scores.argmax()]
    shift = np.arange(-3, 4) * GRID_M
    grid = best + np.array(list(product(shift, shift, np.deg2rad(np.arange(-5., 5.1, 1.)), fine_scales)))
    scores = _score(image, grid, radius_m, origin_m, interior_weight)
    best = int(scores.argmax())
    if scores[best] < minimum_score:
        raise Failed("RGB could not resolve a hex head near the expected location")
    candidate = grid[best]
    try:
        return _refine(image, candidate, radius_m, origin_m, edge_search_m), "full_outline", float(scores[best])
    except Failed:
        if grip_yaw is None:
            raise
        fit = _refine_gripped_head(image, candidate, radius_m, origin_m, grip_yaw)
        return fit, "grip_constrained", float(scores[best])


def observe_hex_head(frame: Frame, prior, *, radius_m: float, estimate_height: bool = False,
                     yaw_hint_rad: float | None = None) -> TipObservation:
    """Fit a horizontal hex face near a calibrated 3D search prior."""
    prior = np.asarray(prior)
    span = radius_m * 1.35 + .011
    offsets = np.arange(-span, span + GRID_M, GRID_M)
    x, y = np.meshgrid(offsets, offsets)
    points = prior + np.stack((x, y, np.zeros_like(x)), axis=-1)
    uv = _project(frame, points)
    h, w = frame.rgb.shape[:2]
    if np.any(uv < 0.) or np.any(uv[..., 0] >= w - 1) or np.any(uv[..., 1] >= h - 1):
        raise Failed("The hex-head search area leaves the RGB image")
    image = _sample(frame.rgb, uv).astype(np.float32)

    planar = np.arange(-3, 4) * .001 if estimate_height else np.arange(-7, 8) * .001
    scales = 1. + np.linspace(-.06, .06, 5) if estimate_height else (1.,)
    angles = (np.deg2rad(np.arange(0., 60., 5.)) if yaw_hint_rad is None else
              yaw_hint_rad + np.deg2rad(np.arange(-6., 7., 3.)))
    finer_scales = np.arange(-3, 4) * .008 if estimate_height else (0.,)
    fit, method, _ = fit_planar_hex(image, radius_m, offsets[0], planar, angles, scales, finer_scales,
                                   grip_yaw=yaw_hint_rad if estimate_height else None)
    dx, dy, angle, scale = fit
    on_plane = prior + [dx, dy, 0.]
    pixel = _project(frame, on_plane)
    if estimate_height:
        camera_z = frame.world_from_camera[2, 3]
        height = camera_z + (prior[2] - camera_z) / scale
        if abs(height - prior[2]) > .008:
            raise Failed("RGB measured a slipped or occluded hex head")
        # The jaws can hide two edges, so regularize monocular scale toward the grasp height.
        if yaw_hint_rad is not None:
            weight = PARTIAL_HELD_HEIGHT_WEIGHT if method == "grip_constrained" else HELD_HEIGHT_WEIGHT
            height = prior[2] + weight * (height - prior[2])
        on_plane = image_to_plane(frame, pixel, height)
    return TipObservation(pixel, float(angle % HEX_PERIOD), on_plane, method)
