"""Validate the recipe's target before handing a pose to the insertion skill."""

from dataclasses import dataclass
from enum import Enum

from insertion_skills import BorePose, InsertionFailed


class BoreSize(Enum):
    SMALL = "small"
    LARGE = "large"


@dataclass(frozen=True)
class HoleRequest:
    slot: int
    size: BoreSize


@dataclass(frozen=True)
class HoleObservation:
    slot: int
    size: BoreSize
    pose: BorePose
    occupied: bool


def require_open_hole(request: HoleRequest, observation: HoleObservation) -> BorePose:
    if request.slot != observation.slot:
        raise InsertionFailed(f"expected hole {request.slot:02d}, got {observation.slot:02d}")
    if request.size != observation.size:
        raise InsertionFailed(
            f"hole {request.slot:02d} is {observation.size.value}, expected {request.size.value}"
        )
    if observation.occupied:
        raise InsertionFailed(f"hole {request.slot:02d} is already fitted")
    return observation.pose
