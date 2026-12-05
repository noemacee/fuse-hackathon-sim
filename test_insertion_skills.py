import cv2
import numpy as np
import pytest

from bore_selection import BoreSize, HoleObservation, HoleRequest, require_open_hole
from insertion_skills import BorePose, InsertionFailed, InsertSettings, align, insert
from wrist_bore import WristFrame, estimate_bore


class IdealArm:
    def __init__(self, force: float = 0):
        self.tip = np.array((0.09, 0.01, 0.0))
        self.force = force

    def tip_position(self):
        return self.tip.copy()

    def command_tip(self, position, outward):
        self.tip = position.copy()
        return self.force


def test_skill_inserts_along_the_supplied_axis():
    arm = IdealArm()
    pose = BorePose(np.zeros(3), np.array((1.0, 0, 0)))
    settings = InsertSettings(depth=0.04)
    align(arm, pose, settings)
    assert np.linalg.norm(arm.tip_position() - (settings.clearance, 0, 0)) <= settings.position_tolerance
    assert insert(arm, pose, settings) == 0
    assert arm.tip_position() == pytest.approx((-settings.depth, 0, 0))


def test_insertion_stops_on_contact_limit():
    arm = IdealArm(force=20)
    with pytest.raises(InsertionFailed, match="force exceeded"):
        insert(arm, BorePose(np.zeros(3), np.array((0, 0, 1))), InsertSettings(depth=0.04))


@pytest.mark.parametrize("use_depth", [False, True])
def test_wrist_rgb_estimates_center_and_optionally_refines_depth(use_depth):
    rgb = np.full((201, 201, 3), 190, dtype=np.uint8)
    cv2.circle(rgb, (106, 97), 10, (22, 22, 22), -1)
    depth = np.full(rgb.shape[:2], 0.195) if use_depth else None
    if depth is not None:
        depth[90:105, 98:114] = 0.24
    frame = WristFrame(rgb, np.array((0, 0, 0.20)), np.eye(3), 200, depth)
    pose, pixel = estimate_bore(frame, BorePose(np.zeros(3), np.array((0, 0, 1))), 0.010)
    assert pixel == pytest.approx((106, 97), abs=0.5)
    assert pose.mouth[:2] == pytest.approx((0.006, 0.003), abs=0.0005)
    assert pose.mouth[2] == pytest.approx(0.005 if use_depth else 0)


@pytest.mark.parametrize(
    ("slot", "size", "occupied", "message"),
    [
        (7, BoreSize.SMALL, False, "expected hole 02"),
        (2, BoreSize.LARGE, False, "expected small"),
        (2, BoreSize.SMALL, True, "already fitted"),
    ],
)
def test_recipe_rejects_wrong_slot_size_or_occupancy(slot, size, occupied, message):
    pose = BorePose(np.zeros(3), np.array((0, 0, 1)))
    with pytest.raises(InsertionFailed, match=message):
        require_open_hole(HoleRequest(2, BoreSize.SMALL), HoleObservation(slot, size, pose, occupied))


@pytest.mark.parametrize(("hole_radius", "shaft_radius", "shade"), [(18, 0, 22), (10, 4, 22), (10, 0, 125)])
def test_wrist_rgb_rejects_oversized_or_filled_opening(hole_radius, shaft_radius, shade):
    rgb = np.full((201, 201, 3), 190, dtype=np.uint8)
    cv2.circle(rgb, (105, 98), hole_radius, (shade, shade, shade), -1)
    if shaft_radius:
        cv2.circle(rgb, (105, 98), shaft_radius, (239, 239, 239), -1)
    frame = WristFrame(rgb, np.array((0, 0, 0.20)), np.eye(3), 200)
    with pytest.raises(InsertionFailed, match="expected size"):
        estimate_bore(frame, BorePose(np.zeros(3), np.array((0, 0, 1))), 0.010)
