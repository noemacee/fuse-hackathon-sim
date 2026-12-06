import numpy as np
import pytest


@pytest.mark.parametrize("profile", ["nominal", "shifted"])
def test_new_peg_seats_with_top_and_wrist_rgb(profile):
    from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell
    from yam_starter.contact_trial import run_contact_trial

    views = set()
    with open_peg_workcell(profile) as station:
        capture = station.capture

        def rgb_only(role):
            frame = capture(role)
            assert frame.depth_m is None
            views.add(role)
            return frame

        station.capture = rgb_only
        assert not any(np.allclose(station.model.geom(i).rgba, [.98, .89, .025, 1.])
                       for i in range(station.model.ngeom))
        report = run_contact_trial(station, part=PLACEMENT, jams=0, mode="rgb", seating_tolerance_m=.002)

    assert views == {"top", "wrist"}
    assert report["passed"], report
    step = report["steps"][0]
    assert step["empty_bore_verified"] and step["pickup_verified"]
    dx, dy, dz = report["mujoco_score"]["position_delta_mm"]
    assert np.hypot(dx, dy) < 1.5
    assert abs(dz) < 1.


@pytest.mark.parametrize("profile", ["nominal", "shifted"])
def test_new_workcell_refuses_an_occupied_socket(profile):
    from yam_starter.contact_trial import run_contact_trial
    from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell

    phases = []
    with open_peg_workcell(profile, occupied=True) as station:
        report = run_contact_trial(station, part=PLACEMENT, jams=0, on_event=lambda event: phases.append(event["state"]))

    assert not report["passed"]
    assert "RGB could not confirm an open bore" in report["steps"][0]["failure"]
    assert "grasp" not in phases


def test_new_workcell_rejects_a_peg_that_stops_short():
    from yam_starter.contact_trial import run_contact_trial
    from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell

    with open_peg_workcell("shifted", obstruction_m=.0045) as station:
        report = run_contact_trial(station, part=PLACEMENT, jams=0, seating_tolerance_m=.002)

    assert not report["passed"]
    assert report["steps"][0]["failure"] == "Fresh views did not verify seating"
    assert report["mujoco_score"]["position_delta_mm"][2] > 4.


def test_small_lateral_probes_use_insertion_pose_accuracy():
    from yam_starter.contact_trial import GRID_POSE_TOLERANCE_M, run_contact_trial
    from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell

    lateral_probe_tolerances = []
    next_motion_is_probe = False

    def observe_event(event):
        nonlocal next_motion_is_probe
        if event["state"] == "alignment_progress" and event["alignment"]["status"] == "searching":
            next_motion_is_probe = True

    with open_peg_workcell("shifted") as station:
        drive = station.drive

        def trace_drive(*args, **kwargs):
            nonlocal next_motion_is_probe
            if next_motion_is_probe:
                lateral_probe_tolerances.append(kwargs.get("position_tolerance"))
                next_motion_is_probe = False
            return drive(*args, **kwargs)

        station.drive = trace_drive
        report = run_contact_trial(station, part=PLACEMENT, rim_offset=np.array([.002, 0., 0.]),
                                   seating_tolerance_m=.002, on_event=observe_event)

    assert report["passed"], report
    assert lateral_probe_tolerances and all(t == GRID_POSE_TOLERANCE_M for t in lateral_probe_tolerances)


@pytest.mark.parametrize("profile", ["nominal", "shifted"])
@pytest.mark.parametrize("xy_mm", [(-2., 0.), (2., 0.), (0., -2.), (0., 2.), (2.12, 2.12)])
def test_rgb_insertion_seats_after_a_local_miss(profile, xy_mm):
    from yam_starter.contact_trial import run_contact_trial
    from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell

    with open_peg_workcell(profile) as station:
        report = run_contact_trial(station, part=PLACEMENT, jams=1, rim_offset=np.r_[np.asarray(xy_mm) * .001, 0.],
                                   seating_tolerance_m=.002)

    assert report["passed"], report
    dx, dy, dz = report["mujoco_score"]["position_delta_mm"]
    assert np.hypot(dx, dy) < 1.5
    assert abs(dz) < 1.


@pytest.mark.parametrize("profile", ["nominal", "shifted"])
def test_rgb_insertion_stops_after_two_rim_hits_shift_the_grip(profile):
    from yam_starter.contact_trial import run_contact_trial
    from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell

    phases = []
    with open_peg_workcell(profile) as station:
        report = run_contact_trial(station, part=PLACEMENT, jams=2, seating_tolerance_m=.002,
                                   on_event=lambda event: phases.append(event["state"]))
        assert station.gripping_rod()

    assert not report["passed"]
    assert len(report["attempts"]) == 2 and all(attempt["withdrawal_verified"] for attempt in report["attempts"])
    assert "before insertion retry" in report["steps"][0]["failure"]
    assert "release" not in phases


def test_rgb_insertion_rejects_a_resolved_tip_that_shifted_after_withdrawal(monkeypatch):
    from dataclasses import replace
    from yam_starter import contact_trial as trial
    from yam_starter.peg_workcell import PLACEMENT, open_peg_workcell

    withdrawn = False
    measure = trial.measure_held_head

    def on_event(event):
        nonlocal withdrawn
        if event["state"] == "alignment_progress" and event["alignment"]["status"] == "rechecking":
            withdrawn = True

    def shifted_tip(station, frame=None):
        tcp, tip = measure(station, frame)
        if withdrawn:
            tip = replace(tip, center=tip.center - [0., 0., .010])
        return tcp, tip

    monkeypatch.setattr(trial, "measure_held_head", shifted_tip)
    with open_peg_workcell() as station:
        report = trial.run_contact_trial(station, part=PLACEMENT, jams=1, on_event=on_event)
        assert station.gripping_rod()

    assert not report["passed"]
    assert len(report["attempts"]) == 1 and report["attempts"][0]["withdrawal_verified"]
    assert report["steps"][0]["failure"] == "The rod shifted in the gripper after contact; insertion retry blocked"
