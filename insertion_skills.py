"""Compose guarded alignment and insertion independently of camera and robot APIs."""

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class BorePose:
    mouth: np.ndarray
    outward: np.ndarray


@dataclass(frozen=True)
class LowAlignmentSettings:
    radius: float = 0.003
    probe_depth: float = 0.003
    entry_window: float = 0.006
    contact_threshold: float = 0.35
    stalled_updates: int = 12
    dwell_updates: int = 10
    seed: int = 0


@dataclass(frozen=True)
class InsertSettings:
    depth: float
    clearance: float = 0.018
    motion_step: float = 0.003
    position_tolerance: float = 0.0014
    force_limit: float = 15.0
    max_updates: int = 360
    low_alignment: LowAlignmentSettings | None = None


class InsertionArm(Protocol):
    def tip_position(self) -> np.ndarray: ...

    def command_tip(self, position: np.ndarray, outward: np.ndarray) -> float:
        """Send one controller update and return the latest contact force in newtons."""
        ...


class PoseSource(Protocol):
    def estimate(self) -> BorePose: ...


class InsertionFailed(RuntimeError):
    pass


def align(arm: InsertionArm, target: BorePose, settings: InsertSettings) -> None:
    """High alignment: approach the estimated bore while staying above contact."""
    align_point = target.mouth + target.outward * settings.clearance
    for _ in range(settings.max_updates):
        current = arm.tip_position()
        error = align_point - current
        distance = np.linalg.norm(error)
        if distance <= settings.position_tolerance:
            return
        waypoint = current + min(1.0, settings.motion_step / distance) * error
        if arm.command_tip(waypoint, target.outward) > settings.force_limit:
            raise InsertionFailed("unexpected contact during alignment")
    raise InsertionFailed("alignment did not converge")


def align_low(
    arm: InsertionArm, target: BorePose, settings: InsertSettings, search: LowAlignmentSettings,
) -> tuple[BorePose, float]:
    """Probe beside a shallow obstruction while keeping axial feed and force bounded."""
    axis = target.outward
    basis = np.eye(3)[np.argmin(np.abs(axis))]
    tangent = np.cross(axis, basis)
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(axis, tangent)
    phase = np.random.default_rng(search.seed).uniform(0, 2 * np.pi)
    probe_depth = min(search.probe_depth, settings.depth)
    probe = target.mouth - axis * probe_depth
    peak_force = 0.0

    def probe_offset(shift: np.ndarray, tolerance: float) -> np.ndarray | None:
        nonlocal peak_force
        waypoint = probe + shift
        for _ in range(search.dwell_updates):
            force = arm.command_tip(waypoint, axis)
            peak_force = max(peak_force, force)
            if force > settings.force_limit:
                raise InsertionFailed(f"low alignment force exceeded limit ({force:.2f} N)")
            current = arm.tip_position()
            achieved_depth = (target.mouth - current) @ axis
            correction = current - target.mouth + achieved_depth * axis
            if (
                achieved_depth >= probe_depth - min(0.00065, probe_depth / 2)
                and np.linalg.norm(correction - shift) <= tolerance
                and np.linalg.norm(correction) <= search.radius
            ):
                return correction
        return None

    for ring in (0.34, 0.67, 1.0):
        for angle in phase + np.arange(8) * np.pi / 4:
            shift = search.radius * ring * (np.cos(angle) * tangent + np.sin(angle) * bitangent)
            correction = probe_offset(shift, settings.position_tolerance)
            if correction is not None:
                return BorePose(target.mouth + correction, axis), peak_force
    raise InsertionFailed(f"low alignment exhausted the {1000 * search.radius:.1f} mm search radius")


def insert(
    arm: InsertionArm, target: BorePose, settings: InsertSettings,
    *, on_recenter: Callable[[np.ndarray], None] | None = None,
) -> float:
    """Feed along the estimated axis while checking tracking error and contact."""
    peak_force = 0.0
    depth = -settings.clearance
    stalled = 0
    recovered = False
    for _ in range(settings.max_updates):
        point = target.mouth - target.outward * depth
        force = arm.command_tip(point, target.outward)
        peak_force = max(peak_force, force)
        if force > settings.force_limit:
            raise InsertionFailed(f"insertion force exceeded limit ({force:.2f} N)")
        current = arm.tip_position()
        if np.linalg.norm(point - current) > settings.position_tolerance:
            search = settings.low_alignment
            if (
                search is not None and not recovered and 0 < depth <= search.entry_window
                and force >= search.contact_threshold
                and (target.mouth - current) @ target.outward <= search.entry_window
            ):
                stalled += 1
                if stalled >= search.stalled_updates:
                    previous = target
                    target, search_force = align_low(arm, target, settings, search)
                    if on_recenter is not None:
                        on_recenter(target.mouth - previous.mouth)
                    peak_force = max(peak_force, search_force)
                    depth = min(search.probe_depth, settings.depth)
                    recovered = True
            else:
                stalled = 0
            continue
        stalled = 0
        if depth >= settings.depth:
            return peak_force
        depth = min(settings.depth, depth + settings.motion_step)
    achieved = (target.mouth - arm.tip_position()) @ target.outward
    error = np.linalg.norm(point - arm.tip_position())
    raise InsertionFailed(
        f"insertion stalled at depth={1000 * achieved:.2f}/{1000 * depth:.2f} mm, "
        f"tracking error={1000 * error:.2f} mm, peak contact={peak_force:.2f} N"
    )


def run_insertion(
    arm: InsertionArm, perception: PoseSource, settings: InsertSettings,
    *, on_recenter: Callable[[np.ndarray], None] | None = None,
) -> tuple[BorePose, float]:
    target = perception.estimate()
    align(arm, target, settings)
    return target, insert(arm, target, settings, on_recenter=on_recenter)
