"""Bounded lateral search with an axial load target at the bore entrance."""

import numpy as np

from .core import Failed

SEARCH_RADIUS_M = .004
SPIRAL_PITCH_M = .0007
LATERAL_STEP_M = .00014
AXIAL_TARGET_N = .045
PAUSE_LOAD_N = .15
ENTRY_TRAVEL_M = .0026
MAX_SEARCH_STEPS = 260


def spiral_offsets():
    pitch = SPIRAL_PITCH_M / (2. * np.pi)
    angle = 0.
    while pitch * angle <= SEARCH_RADIUS_M:
        yield pitch * angle * np.array([np.cos(angle), np.sin(angle)])
        angle += LATERAL_STEP_M / np.hypot(pitch, pitch * angle)


def contact_spiral(station, orient, on_progress):
    """Search around measured first contact using force and TCP feedback."""
    start = np.asarray(station.read_pose().xyz)
    xy = start[:2].copy()
    z = float(start[2])
    offsets = iter(spiral_offsets())
    peak = 0.
    burst = 0
    for _ in range(MAX_SEARCH_STEPS):
        axial, _, _ = station.forces()
        measured = np.asarray(station.read_pose().xyz)
        if axial < PAUSE_LOAD_N and start[2] - measured[2] >= ENTRY_TRAVEL_M:
            return measured[:2].copy(), measured[:2] - start[:2], {
                "steps": burst, "peak_axial_n": peak, "entry_travel_mm": float(1000. * (start[2] - measured[2])),
            }
        if axial <= PAUSE_LOAD_N:
            offset = next(offsets, None)
            if offset is None:
                break
            xy = start[:2] + offset
        z += float(np.clip((axial - AXIAL_TARGET_N) * .0009, -.00024, .00025))
        z = float(np.clip(z, start[2] - .0045, start[2] + .0015))
        load = station.fine_contact_step(np.r_[xy, z], orient)
        peak = max(peak, load)
        burst += 1
        if not station.gripping_rod():
            raise Failed("The rod lost pad contact during the lateral search")
        if burst % 6 == 1:
            on_progress(measured[:2] - start[:2], axial)
    return None, None, {"steps": burst, "peak_axial_n": peak, "entry_travel_mm": None}
