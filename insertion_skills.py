"""Compose guarded alignment and insertion independently of camera and robot APIs."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class BorePose:
    mouth: np.ndarray
    outward: np.ndarray


@dataclass(frozen=True)
class InsertSettings:
    depth: float
    clearance: float = 0.018
    motion_step: float = 0.003
    position_tolerance: float = 0.0014
    force_limit: float = 15.0
    max_updates: int = 360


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


def insert(arm: InsertionArm, target: BorePose, settings: InsertSettings) -> float:
    """Feed along the estimated axis while checking tracking error and contact."""
    peak_force = 0.0
    depth = -settings.clearance
    for _ in range(settings.max_updates):
        point = target.mouth - target.outward * depth
        force = arm.command_tip(point, target.outward)
        peak_force = max(peak_force, force)
        if force > settings.force_limit:
            raise InsertionFailed(f"insertion force exceeded limit ({force:.2f} N)")
        if np.linalg.norm(point - arm.tip_position()) > settings.position_tolerance:
            continue
        if depth >= settings.depth:
            return peak_force
        depth = min(settings.depth, depth + settings.motion_step)
    achieved = (target.mouth - arm.tip_position()) @ target.outward
    error = np.linalg.norm(point - arm.tip_position())
    raise InsertionFailed(
        f"insertion stalled at depth={1000 * achieved:.2f}/{1000 * depth:.2f} mm, "
        f"tracking error={1000 * error:.2f} mm, peak contact={peak_force:.2f} N"
    )


def run_insertion(arm: InsertionArm, perception: PoseSource, settings: InsertSettings) -> tuple[BorePose, float]:
    target = perception.estimate()
    align(arm, target, settings)
    return target, insert(arm, target, settings)
