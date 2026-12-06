"""Fit the socket head in camera coordinates from the visible rim and hex socket."""

import cv2
import numpy as np

from yam_starter.core import Failed
from yam_starter.hex_rgb import GRID_M, fit_planar_hex

# Socket radius in units of the outer head diameter.
PHI = np.linspace(0, 2 * np.pi, 6, endpoint=False)
HEX = np.column_stack((.209 * np.cos(PHI), .209 * np.sin(PHI), np.zeros(6)))
RIM_PHI = np.linspace(0, 2 * np.pi, 60, endpoint=False)
RIM = np.column_stack((.5 * np.cos(RIM_PHI), .5 * np.sin(RIM_PHI), np.zeros(60)))
AXES = np.array([[0, 0, 0], [.40, 0, 0], [0, .40, 0], [0, 0, -.54]])


def project(points, rotation, translation, intrinsics):
    pixels, _ = cv2.projectPoints(points, rotation, translation, intrinsics, None)
    return pixels.reshape(-1, 2)


def fit_head_pose(corners, intrinsics, previous_normal=None, previous_flat=None):
    corners = np.asarray(corners, dtype=np.float64)
    if corners.shape != (6, 2) or not np.isfinite(corners).all():
        raise ValueError("No complete hex socket in view.")
    contour = corners.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour) or abs(cv2.contourArea(contour)) < 80:
        raise ValueError("The socket is too small or incomplete. Show the head closer.")
    width = np.ptp(corners, axis=0).max()
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        HEX, corners, intrinsics, None, flags=cv2.SOLVEPNP_IPPE,
    )
    fits = []
    for rotation, translation in zip(rotations, translations, strict=True):
        normal = -cv2.Rodrigues(rotation)[0][:, 2]
        projected = project(HEX, rotation, translation, intrinsics)
        error = np.linalg.norm(projected - corners, axis=1).mean()
        if translation[2, 0] <= 0 or normal[2] > -.25 or error > max(1.5, .075 * width):
            continue
        fits.append((error, normal, rotation, translation, projected))
    if not fits:
        raise ValueError("The measured corners do not fit the socket.")
    fits.sort(key=lambda fit: fit[0])
    plausible = [fit for fit in fits if fit[0] <= fits[0][0] + .7]
    best = plausible[0] if previous_normal is None else max(plausible, key=lambda fit: fit[1] @ previous_normal)
    error, normal, rotation, translation, projected = best
    tilt = np.degrees(np.arccos(np.clip(-normal[2], -1., 1.)))
    alternate = next((fit for fit in plausible if normal @ fit[1] < .90), None)
    alternate_axis = None if alternate is None else project(AXES[[0, 3]], alternate[2], alternate[3], intrinsics).tolist()
    directions = np.roll(projected, -1, axis=0) - projected
    angles = np.arctan2(directions[:, 1], directions[:, 0]) + np.pi / 2
    flat_yaw = (np.degrees(np.angle(np.exp(6j * angles).mean())) / 6) % 60
    selected = int(np.argmin(np.abs(np.sin(angles)))) if previous_flat is None else previous_flat
    flats = [projected[[i % 6, (i + 1) % 6]].tolist() for i in (selected, selected + 3)]
    return {"corners": corners.tolist(), "hex": projected.tolist(),
            "rim": project(RIM, rotation, translation, intrinsics).tolist(),
            "axes": project(AXES, rotation, translation, intrinsics).tolist(),
            "flat_yaw_deg": float(flat_yaw), "flats": flats, "selected_flat": selected,
            "alternate_normal_axis": alternate_axis,
            "normal_camera": normal.tolist(), "tilt_deg": float(tilt), "reprojection_px": float(error)}


PATCH_CENTER = 64.
PATCH_RADIUS = 53.
PATCH_SIZE = 129
SAMPLE_PHI = np.linspace(0, 2 * np.pi, 72, endpoint=False)


def ellipse_candidates(gray, edges):
    kernel = np.ones((5, 5), np.uint8)
    masks = [cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)]
    masks.extend((gray > level).astype(np.uint8) for level in range(25, 230, 18))
    height, width = gray.shape
    candidates = {}
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if len(contour) < 12 or not 500 < cv2.contourArea(contour) < gray.size * .50:
                continue
            center, diameters, angle = cv2.fitEllipse(contour)
            if not np.isfinite([*center, *diameters, angle]).all():
                continue
            small, large = diameters
            if small < 28 or small / large < .40 or large > min(width, height) * .88:
                continue
            phi = np.deg2rad(angle)
            transform = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            uv = (contour[:, 0, :] - center) @ transform / (.5 * np.array(diameters))
            residual = np.median(np.abs(np.linalg.norm(uv, axis=1) - 1))
            coverage = np.count_nonzero(np.bincount(
                ((np.arctan2(uv[:, 1], uv[:, 0]) + np.pi) * 12 / (2 * np.pi)).astype(int),
                minlength=12,
            ))
            if residual > .11 or coverage < 10:
                continue
            for scale in (1., 1.25):  # outer rim and the dark ring seen in the phone photo
                radius = np.array(diameters) * (.5 * scale)
                key = tuple(np.rint(np.r_[center, radius] / 5).astype(int))
                quality = residual + .02 * (12 - coverage)
                if key not in candidates or quality < candidates[key][0]:
                    candidates[key] = (quality, np.asarray(center), transform, radius)
    return sorted(candidates.values(), key=lambda candidate: candidate[0])[:28]


def socket_in_ellipse(frame, center, transform, radius):
    matrix = transform * (radius / PATCH_RADIUS)
    mapping = np.column_stack((matrix, center - matrix @ np.full(2, PATCH_CENTER)))
    patch = cv2.warpAffine(frame, mapping, (PATCH_SIZE, PATCH_SIZE),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 8, 26)
    distances, edge_ids = cv2.distanceTransformWithLabels(
        255 - edges, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    rim_points = np.rint(PATCH_CENTER + PATCH_RADIUS * np.column_stack((np.cos(SAMPLE_PHI), np.sin(SAMPLE_PHI)))).astype(int)
    rim_hits = distances[rim_points[:, 1], rim_points[:, 0]] < 3.0
    rim_support = np.mean(rim_hits)
    if rim_support < .80 or np.any(rim_hits.reshape(6, -1).mean(axis=1) < .40):
        return None
    radius_m = 2 * PATCH_RADIUS * .209 * GRID_M
    try:
        fitted, _, contrast = fit_planar_hex(
            patch.astype(np.float32), radius_m, -PATCH_CENTER * GRID_M,
            np.arange(-4, 5, 2) * GRID_M, np.deg2rad(np.arange(0., 60., 5.)),
            np.linspace(.83, 1.17, 5), (-.03, 0., .03), minimum_score=7.,
            interior_weight=.08, edge_search_m=.0009,
        )
    except Failed:
        return None
    xy = np.column_stack((np.cos(PHI + fitted[2]), np.sin(PHI + fitted[2])))
    hexagon = PATCH_CENTER + (fitted[:2] + radius_m * fitted[3] * xy) / GRID_M
    adjacent = np.roll(hexagon, -1, axis=0)
    vectors = adjacent - hexagon
    normals = vectors[:, [1, 0]] * [-1., 1.]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    samples = np.rint(hexagon[:, None] + np.linspace(.17, .83, 9)[None, :, None] * vectors[:, None]).astype(int)
    indices = (samples[..., 1], samples[..., 0])
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gradients = np.column_stack((gx[edges > 0], gy[edges > 0]))
    gradients /= np.maximum(1., np.linalg.norm(gradients, axis=1, keepdims=True))
    directions = np.zeros((int(edge_ids.max()) + 1, 2), np.float32)
    directions[edge_ids[edges > 0]] = gradients
    agreement = np.abs((directions[edge_ids[indices]] * normals[:, None]).sum(axis=2))
    support = ((distances[indices] < 2.8) & (agreement > .88)).mean(axis=1)
    established = support >= .55
    if np.count_nonzero(established[:3] & established[3:]) < 2 or support.mean() < .52:
        return None
    corners = (hexagon - PATCH_CENTER) @ matrix.T + center
    return float(support.mean() + .24 * rim_support + .003 * contrast), corners


def refine_socket_edges(corners, gx, gy):
    """Refine the projected hex against directionally consistent source-image edges."""
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    tangents = sides / lengths[:, None]
    normals = tangents[:, [1, 0]] * [-1., 1.]
    along = np.linspace(.20, .80, 13)
    search = np.clip(lengths * .14, 2., 8.)
    offsets = search[:, None] * np.linspace(-1., 1., 19)
    points = corners[:, None, None] + sides[:, None, None] * along[None, :, None, None]
    pixels = points + normals[:, None, None] * offsets[:, None, :, None]
    x, y = np.moveaxis(pixels.reshape(-1, len(offsets[0]), 2).astype(np.float32), -1, 0)
    gradients = np.stack([cv2.remap(component, x.copy(), y.copy(), cv2.INTER_LINEAR)
                          for component in (gx, gy)], axis=-1).reshape(6, len(along), -1, 2)
    contrast = np.abs((gradients * normals[:, None, None]).sum(axis=-1))
    alignment = contrast / np.maximum(1., np.linalg.norm(gradients, axis=-1))
    merit = np.minimum(contrast, 110.) * alignment ** 3 - 12. * np.abs(offsets[:, None] / search[:, None, None])
    peak = merit.argmax(axis=2)
    lines = []
    for i in range(6):
        sample = np.arange(len(along))
        supported = (contrast[i, sample, peak[i]] > 15.) & (alignment[i, sample, peak[i]] > .87)
        if supported.sum() < 8:
            return None
        observations = pixels[i, sample[supported], peak[i, supported]].astype(np.float32)
        vx, vy, px, py = cv2.fitLine(observations, cv2.DIST_HUBER, 0, .01, .01).ravel()
        direction = np.array([vx, vy])
        if abs(direction @ tangents[i]) < .97:
            return None
        line_normal = np.array([-vy, vx])
        lines.append((line_normal, line_normal @ [px, py]))
    fitted = []
    for i in range(6):
        matrix = np.stack((lines[i - 1][0], lines[i][0]))
        if abs(np.linalg.det(matrix)) < .25:
            return None
        fitted.append(np.linalg.solve(matrix, [lines[i - 1][1], lines[i][1]]))
    return np.asarray(fitted)


def detect_head_pose(frame, intrinsics, previous_normal=None, previous_corners=None, previous_flat=None):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 18, 54)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    fits = []
    for quality, center, transform, radius in ellipse_candidates(gray, edges):
        if np.any(center - radius.max() < 0) or np.any(center + radius.max() >= gray.shape[::-1]):
            continue
        candidate = socket_in_ellipse(frame, center, transform, radius)
        if candidate is not None:
            score, corners = candidate
            refined = refine_socket_edges(corners, gx, gy)
            if refined is not None:
                corners = refined
            fits.append((score - quality, corners))
    for _, corners in sorted(fits, key=lambda fit: fit[0], reverse=True):
        tracked_flat = None
        if previous_corners is not None:
            center_shift = np.linalg.norm(corners.mean(axis=0) - previous_corners.mean(axis=0))
            if center_shift < np.ptp(corners, axis=0).max() * .55:
                permutations = [np.roll(corners, shift, axis=0) for shift in range(6)]
                corners = min(permutations, key=lambda p: np.linalg.norm(p - previous_corners))
                movement = np.linalg.norm(corners - previous_corners, axis=1).mean()
                if movement < .16 * np.ptp(corners, axis=0).max():
                    corners = .65 * corners + .35 * previous_corners
                    tracked_flat = previous_flat
        try:
            return fit_head_pose(corners, intrinsics, previous_normal, tracked_flat)
        except ValueError:
            continue
    raise ValueError("Head pose unavailable. Show the socket and rim clearly to the camera.")
