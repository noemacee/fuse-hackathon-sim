from dataclasses import replace

import cv2
import numpy as np
import pytest

from yam_starter.core import (Bounds, Frame, Insert, Marker, Pose, Runner, Step,
                              find_marker, triangulate)

TOP = np.array([0., 0., .8])
WRIST = np.array([.16, 0., .65])
K = np.array([[380., 0., 159.5], [0., 380., 119.5], [0., 0., 1.]])
MARK = Marker((145, 140, 100), (165, 255, 255))
SOURCE = np.array([-.06, 0., .025])
SEAT = np.array([.07, .025, .028])
Q = (1., 0., 0., 0.)
LIMITS = Bounds((-.25, -.25, .005), (.25, .25, .45))
STEP = Step("practice", MARK, tuple(SEAT), -.012, (.013, .012), hover=.10)


def view(origin, point):
    world_from_camera = np.eye(4)
    world_from_camera[:3, :3] = np.diag([1., -1., -1.])
    world_from_camera[:3, 3] = origin
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    if point is not None:
        local = world_from_camera[:3, :3].T @ (point - origin)
        pixel = K @ (local / local[2])
        cv2.circle(rgb, tuple(np.rint(pixel[:2]).astype(int)), 5, (255, 0, 255), -1)
    return Frame(rgb, K, world_from_camera)


class Station:
    starts = 0
    move_fault = False
    contact_step = None

    def __init__(self, misses=0, high=False):
        self.pose = Pose((0., 0., .20), Q)
        self.position = SOURCE.copy()
        self.held = False
        self.width = .06
        self.misses = misses
        self.high = high
        self.stops = 0
        self.frames = []
        self.moves = []

    def read_pose(self):
        return self.pose

    def move_pose(self, pose):
        self.moves.append(pose)
        if not self.move_fault:
            self.pose = pose
            if self.held:
                self.position = np.asarray(pose.xyz) + [0., 0., .012]
        return True

    def set_gripper(self, opened):
        if opened:
            if self.held:
                self.position = np.asarray(self.pose.xyz) + [0., 0., .012 + .035 * self.high]
            self.held, self.width = False, .06
        elif self.misses:
            self.misses -= 1
            self.width = .0
        else:
            self.held, self.width = True, .028

    def jaw_width_m(self):
        return self.width

    def capture(self, role):
        self.frames.append(role)
        return view(TOP if role == "top" else WRIST, self.position)

    def stop(self):
        self.stops += 1


def test_two_rgb_views_estimate_position_and_reject_missing_view():
    frames = [view(TOP, SOURCE), view(WRIST, SOURCE)]
    assert np.linalg.norm(triangulate(frames, MARK) - SOURCE) < .003
    assert find_marker(view(TOP, None), MARK) is None
    assert triangulate([frames[0], view(WRIST, None)], MARK) is None
    assert triangulate([frames[0], frames[0]], MARK) is None


def test_verified_step_uses_upstream_hover_grasp_and_both_rgb_views():
    station = Station()
    result = Runner(station, LIMITS).run([STEP])
    assert result["passed"]
    assert {"top", "wrist"} == set(station.frames)
    assert result["steps"][0]["skills"]["grasp"]["route"] == "held"
    assert result["steps"][0]["skills"]["target_hover"]["route"] == "above"


def test_partial_seating_never_advances():
    station = Station(high=True)
    result = Runner(station, LIMITS).run([STEP, replace(STEP, name="next")])
    assert len(result["steps"]) == 1
    assert not result["passed"]
    assert result["steps"][0]["failure"] == "placement_unverified"


def test_empty_grasp_relocalizes_before_bounded_retry():
    station = Station(misses=1)
    result = Runner(station, LIMITS).run([STEP])
    assert result["passed"]
    assert result["steps"][0]["recovery"]["action"] == "retry_grasp"
    assert result["steps"][0]["skills"]["grasp_retry"]["route"] == "held"


def test_unknown_recovery_action_stops_and_motion_refusal_stops():
    station = Station(misses=1)
    advisor = lambda evidence, frames: {"action": "invent_a_move"}
    report = Runner(station, LIMITS, advisor=advisor).run([STEP])
    assert not report["passed"] and station.stops == 1
    assert report["steps"][0]["recovery"]["action"] == "stop"
    station = Station()
    station.move_fault = True
    report = Runner(station, LIMITS).run([STEP])
    assert not report["passed"] and station.stops == 1


def test_insertion_needs_native_contact_before_any_motion():
    station = Station()
    insert = Insert((.07, .025, .035), (0., 0., -1.),
                    Pose((0., 0., -.065), (0., 1., 0., 0.)), .008, .007)
    result = Runner(station, LIMITS).run([replace(STEP, insertion=insert)])
    assert result["steps"][0]["failure"] == "contact_control_unavailable"
    assert not station.moves


def test_contact_jam_withdraws_and_reobserves_before_retry():
    class GuardedStation(Station):
        def __init__(self, invalid=False):
            super().__init__()
            self.samples = 0
            self.withdrawn = False
            self.invalid = invalid

        def contact_step(self, pose):
            self.samples += 1
            if self.invalid:
                return None
            self.move_pose(pose)
            return "stalled" if self.samples == 5 else "reached"

        def withdraw_pose(self, pose):
            self.withdrawn = True
            return self.move_pose(pose)

    opening_checks = []
    mouth = np.array((.065, .025, .09))

    def observe_opening(frames):
        opening_checks.append(tuple(f.rgb.shape for f in frames))
        return mouth

    spec = Insert(tuple(mouth), (0., 0., -1.), Pose((0., 0., -.04), (0., 1., 0., 0.)),
                  .008, .007, observe_opening)
    step = replace(STEP, expected_marker=(.065, .025, .134), insertion=spec)
    station = GuardedStation()
    report = Runner(station, LIMITS).run([step])
    assert report["passed"], report
    assert station.withdrawn and len(opening_checks) == 2
    assert report["steps"][0]["recovery"]["action"] == "withdraw_and_retry"

    station = GuardedStation(invalid=True)
    report = Runner(station, LIMITS).run([step])
    assert report["steps"][0]["failure"] == "contact_controller_failed"
    assert station.held and not station.withdrawn


def test_observation_only_cli_with_external_station(monkeypatch, capsys):
    from contextlib import nullcontext
    import json

    import yam_starter.__main__ as cli

    station = Station()
    monkeypatch.setattr(cli, "load_factory", lambda spec: lambda: nullcontext((station, LIMITS, [STEP])))
    assert cli.main(["--backend", "example:station"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "observe_only"
    assert report["objects_world_m"]["practice"] is not None
    assert not station.moves


def test_camera_rig_converts_wrist_mount_to_world():
    from yam_starter.rgb_station import Camera, RgbStation

    station = Station()
    mount = np.eye(4)
    mount[:3, 3] = (.12, -.01, .08)
    source = Camera(lambda: np.zeros((8, 10, 3), dtype=np.uint8), K, mount)
    rig = RgbStation(station, top=source, wrist=source)
    assert np.allclose(rig.capture("top").world_from_camera[:3, 3], mount[:3, 3])
    assert np.allclose(rig.capture("wrist").world_from_camera[:3, 3], mount[:3, 3] + station.pose.xyz)
    with pytest.raises(ValueError, match="unknown camera role"):
        rig.capture("side")


def test_rgb_lift_check_can_replace_missing_jaw_telemetry():
    class RgbOnlyStation(Station):
        jaw_width_m = None

    held = Runner(RgbOnlyStation(), LIMITS).run([STEP])
    assert held["passed"] and held["steps"][0]["rgb_grasp_verified"]
    missed = Runner(RgbOnlyStation(misses=1), LIMITS).run([STEP])
    assert missed["steps"][0]["failure"] == "grasp_not_rgb_verified"
