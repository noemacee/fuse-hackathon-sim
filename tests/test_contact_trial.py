import numpy as np
import pytest


def test_contact_trial_rejects_a_placement_for_another_rod():
    from types import SimpleNamespace
    from yam_starter.contact_trial import CONTACT_RODS, run_contact_trial

    station = SimpleNamespace(config=CONTACT_RODS["tie_rod_01"])
    with pytest.raises(ValueError, match="Placement name must match the configured rod"):
        run_contact_trial(station, part={"name": "tie_rod_05"})


def test_rgb_sequence_stops_before_pickup_when_first_bore_is_occupied():
    from yam_starter.contact_trial import ROD_SEQUENCE, SEQUENCE_RODS, open_contact_trial, run_contact_sequence

    first = ROD_SEQUENCE[0]
    phases = []
    with open_contact_trial(config=SEQUENCE_RODS[first], sequence=True, occupied_bore=True) as station:
        report = run_contact_sequence(station, on_event=lambda event: phases.append(event["state"]))

    assert report["sensor"] == "rgb"
    assert report["completed"] == 0
    assert [result["rod"] for result in report["results"]] == [first]
    assert "RGB could not confirm an open bore" in report["results"][0]["steps"][0]["failure"]
    assert "grasp" not in phases


def test_rgb_sequence_does_not_advance_when_a_released_rod_reads_high(monkeypatch):
    from yam_starter import contact_trial

    first = contact_trial.ROD_SEQUENCE[0]

    def short_seat(frames, expected, mode, *, config):
        assert mode == "rgb"
        assert all(frame.depth_m is None for frame in frames)
        return expected + [0., 0., .004]

    monkeypatch.setattr(contact_trial, "observe_seated_head", short_seat)
    with contact_trial.open_contact_trial(config=contact_trial.SEQUENCE_RODS[first], sequence=True) as station:
        report = contact_trial.run_contact_sequence(station)

    assert report["completed"] == 0
    assert [result["rod"] for result in report["results"]] == [first]
    assert report["results"][0]["mujoco_score"] is not None
    assert report["results"][0]["steps"][0]["failure"] == "Fresh views did not verify seating"


@pytest.mark.parametrize("occupied", [True, False], ids=["occupied", "shallow"])
def test_wrist_servo_preserves_rgb_rejection_gates(monkeypatch, occupied):
    from yam_starter import contact_trial

    first = contact_trial.ROD_SEQUENCE[0]
    config = contact_trial.SEQUENCE_RODS[first]

    def short_seat(frames, expected, mode, *, config):
        assert mode == "rgb"
        assert all(frame.depth_m is None for frame in frames)
        return expected + [0., 0., .004]

    monkeypatch.setattr(contact_trial, "observe_seated_head", short_seat)
    events = []
    with contact_trial.open_contact_trial(config=config, sequence=True, occupied_bore=occupied) as station:
        report = contact_trial.run_contact_trial(station, jams=0, mode="rgb", seating_tolerance_m=.002,
                                                alignment_recipe="probe_grid", wrist_servo=True,
                                                on_event=events.append)

    step = report["steps"][0]
    assert not report["passed"], report
    if occupied:
        assert "RGB could not confirm an open bore" in step["failure"]
        assert all(event["state"] != "grasp" for event in events)
    else:
        assert step["held_head_estimates"]
        assert report["mujoco_score"] is not None
        assert step["failure"] == "Fresh views did not verify seating"


@pytest.mark.parametrize("profile", ["nominal", "shifted"])
def test_round_tip_rod_seats_with_rgb(profile):
    from yam_starter.contact_trial import CONTACT_RODS, open_contact_trial, recipe, run_contact_trial

    config = CONTACT_RODS["tie_rod_05"]
    placement = next(part for part in recipe() if part["name"] == config.rod)
    views = set()
    with open_contact_trial(profile, config=config) as station:
        capture = station.capture

        def rgb_only(role):
            frame = capture(role)
            assert frame.depth_m is None
            views.add(role)
            return frame

        station.capture = rgb_only
        report = run_contact_trial(station, part=placement, jams=0, mode="rgb")

    assert views == {"top", "wrist"}
    assert report["passed"], report
    assert report["steps"][0]["pickup_alignment"]["tip_fit"] == "round_tip"
    dx, dy, dz = report["mujoco_score"]["position_delta_mm"]
    assert np.hypot(dx, dy) < 2.
    assert abs(dz) < 1.
    assert report["mujoco_score"]["tilt_deg"] < 2.


def test_round_tip_trial_refuses_an_occupied_bore_before_pickup():
    from yam_starter.contact_trial import CONTACT_RODS, open_contact_trial, run_contact_trial

    events = []
    with open_contact_trial(config=CONTACT_RODS["tie_rod_05"], occupied_bore=True) as station:
        report = run_contact_trial(station, jams=0, on_event=events.append)

    assert not report["passed"]
    assert "RGB could not confirm an open bore" in report["steps"][0]["failure"]
    assert "grasp" not in {event["state"] for event in events}


def test_contact_trial_recovers_after_measured_rim_hit():
    from yam_starter.contact_trial import open_contact_trial, run_contact_trial

    with open_contact_trial() as station:
        assert not station.gripping_rod()
        assert not any(station.model.eq_type == station.mj.mjtEq.mjEQ_WELD)
        report = run_contact_trial(station, jams=1)
    attempts = report["attempts"]
    assert attempts[0]["outcome"] == "contact"
    assert attempts[0]["peak_axial_n"] > 0
    assert attempts[0]["withdrawal_verified"]
    assert report["passed"], report
    assert report["steps"][0]["pickup_verified"]
    assert report["steps"][0]["advance"]


@pytest.mark.parametrize("compose", [False, True])
def test_repeated_measured_contacts_escalate_with_force_and_images(compose):
    from yam_starter.contact_trial import FORCE_TRIGGER_N, RECOVERY_ROD, open_contact_trial, run_contact_trial

    calls = []
    skill = {"name": "RGB check before re-entry",
             "steps": ["withdraw_axially", "verify_open_bore_rgb", "verify_held_rod_rgb", "return_to_approach"]}

    def advisor(evidence, frames):
        assert station.gripping_rod()
        assert all(frame.depth_m is None for frame in frames)
        calls.append((evidence, len(frames)))
        if compose:
            return {"action": "compose_skill", "reason": "Check the open bore and held rod", "skill": skill}
        return {"action": "withdraw_and_retry", "reason": "Rod is held above the opening"}

    with open_contact_trial(config=RECOVERY_ROD) as station:
        report = run_contact_trial(station, jams=2, advisor=advisor, mode="rgb", seating_tolerance_m=.002,
                                   compose_recovery=compose)
        assert not station.gripping_rod()
    assert report["passed"], report
    assert len(calls) == 1
    evidence, views = calls[0]
    assert evidence["failure_count"] == 2
    assert evidence["contact"]["peak_axial_n"] >= FORCE_TRIGGER_N
    assert evidence["contact"]["contact_body"] == "upper_insulator"
    assert views == 2
    step = report["steps"][0]
    assert step["recovery"]["via"] == "model"
    first, second, final = report["attempts"]
    assert all(attempt["withdrawal_verified"] and attempt["rgb_opening_verified"] for attempt in (first, second))
    assert final["outcome"] == "in_bore"
    if compose:
        assert step["recovery"]["skill"] == skill
        assert step["recovery"]["seating_verified"]
        assert second["executed_recovery_steps"] == skill["steps"]
        assert second["held_rod_rgb_fit"]
    dx, dy, dz = step["rgb_delta_m"]
    assert np.hypot(dx, dy) < .003
    assert abs(dz) < .002


def test_low_alignment_recovers_a_small_rim_miss_without_escalating():
    from yam_starter import contact_trial
    from yam_starter.contact_search import ENTRY_TRAVEL_M, SEARCH_RADIUS_M

    events = []
    with contact_trial.open_contact_trial() as station:
        report = contact_trial.run_contact_trial(
            station, jams=1, rim_offset=contact_trial.FINE_ALIGNMENT_OFFSET, on_event=events.append,
        )

    assert report["passed"], report
    assert len(report["attempts"]) == 1
    attempt = report["attempts"][0]
    search = attempt["contact_search"]
    assert search["entry_travel_mm"] >= 1000 * ENTRY_TRAVEL_M
    assert 0 < np.linalg.norm(attempt["low_alignment_offsets_mm"][-1]) <= 1000 * SEARCH_RADIUS_M
    assert [e["state"] for e in events if e["state"] in {"align", "low_align", "mate", "recovery"}] == [
        "align", "low_align", "mate",
    ]
    statuses = [e["alignment"]["status"] for e in events if e["state"] == "alignment_progress"]
    assert statuses[0] == "probing"
    assert set(statuses[1:-2]) == {"spiraling"}
    assert statuses[-2:] == ["spiral_entry", "engaged"]
    assert next(e for e in events if e["state"] == "contact")["contact"]["peak_axial_n"] >= contact_trial.FORCE_TRIGGER_N


@pytest.mark.parametrize("rack_yaw", [-12., 0., 15.])
def test_wrist_rgb_grips_hex_flats_and_lifts_without_twisting(rack_yaw):
    from yam_starter.contact_trial import angular_difference, heading, open_contact_trial, run_contact_trial

    events = []
    rod_yaws = []
    turn_poses = []
    with open_contact_trial(rack_yaw_offset_deg=rack_yaw) as station:
        def verify_open_approach(current):
            for contact in current.data.contact[:current.data.ncon]:
                a, b = current.model.geom_bodyid[contact.geom]
                assert not (a == current.rod_id and b in current.robot_bodies)
                assert not (b == current.rod_id and a in current.robot_bodies)

        def observe_event(event):
            events.append(event)
            if event["state"] == "pickup_progress" and event["pickup"]["status"] == "approaching":
                station.on_pose = verify_open_approach
            if event["state"] == "pickup_progress" and event["pickup"]["status"] in {"turning", "gripping"}:
                turn_poses.append(np.array(station.read_pose().xyz))
                assert min(station.data.qpos[6:8]) > .020
            if event["state"] == "pickup_progress" and event["pickup"]["status"] in {"turning", "verified"}:
                rod = station.data.xmat[station.rod_id].reshape(3, 3)
                rod_yaws.append(heading(rod[:, 0]))
        close_jaws = station.move_jaws

        def record_grasp_pose(opening):
            if opening < 0:
                turn_poses.append(np.array(station.read_pose().xyz))
                station.on_pose = None
            close_jaws(opening)

        station.move_jaws = record_grasp_pose
        report = run_contact_trial(station, jams=0, on_event=observe_event)

    assert report["passed"], report
    step = report["steps"][0]
    pickup = step["pickup_alignment"]
    assert pickup["hex_yaw_deg"] == pytest.approx(28.5 + rack_yaw, abs=3.)
    assert abs(pickup["wrist_turn_deg"]) <= 30.
    assert abs(pickup["jaw_flat_error_deg"]) < 4.
    assert pickup["head_shift_mm"] < 1.
    assert pickup["transfer_height_head_shift_mm"] < 3.5
    assert abs(np.rad2deg(angular_difference(rod_yaws[1], rod_yaws[0], 2 * np.pi))) < 3.
    assert step["transfer_wrist_turn_deg"] < 30.
    assert np.linalg.norm(turn_poses[1] - turn_poses[0]) < .002
    assert np.linalg.norm(turn_poses[2][:2] - turn_poses[1][:2]) < .002
    assert turn_poses[1][2] - turn_poses[2][2] == pytest.approx(.012, abs=.002)
    assert [e["pickup"]["status"] for e in events if e["state"] == "pickup_progress"] == [
        "observing", "approaching", "turning", "gripping", "verified",
    ]


@pytest.mark.parametrize("rack_yaw_offset_deg", [-27., -12., 0., 15., 25., 36.])
def test_unmarked_wrist_outline_recovers_hex_angle(rack_yaw_offset_deg):
    from yam_starter.contact_trial import HEAD_FACE_HEIGHT_M, HEX_RADIUS_M, ROD, open_contact_trial, recipe
    from yam_starter.hex_rgb import observe_hex_head

    part = next(part for part in recipe() if part["name"] == ROD)
    prior = np.asarray(part["source"]) + [0., 0., HEAD_FACE_HEIGHT_M]
    with open_contact_trial(rack_yaw_offset_deg=rack_yaw_offset_deg) as station:
        assert station.mj.mj_name2id(station.model, station.mj.mjtObj.mjOBJ_GEOM, f"cal_marker_{ROD}") == -1
        frame = station.capture("wrist")
        head = observe_hex_head(frame, prior, radius_m=HEX_RADIUS_M)
        actual_rotation = station.data.xmat[station.rod_id].reshape(3, 3)
        actual_yaw = np.arctan2(actual_rotation[1, 0], actual_rotation[0, 0])
        actual_center = station.data.xpos[station.rod_id] + HEAD_FACE_HEIGHT_M * actual_rotation[:, 2]
        yaw_error_deg = abs((np.rad2deg(head.yaw_rad - actual_yaw) + 30.) % 60. - 30.)
        assert yaw_error_deg < 3.
        assert np.linalg.norm(head.center[:2] - actual_center[:2]) < .0015


def test_empty_bore_does_not_look_like_a_seated_hex_head():
    from yam_starter.contact_trial import HEAD_FACE_HEIGHT_M, ROD, observe_seated_head, open_contact_trial, recipe

    part = next(part for part in recipe() if part["name"] == ROD)
    expected = np.asarray(part["target"]) + [0., 0., HEAD_FACE_HEIGHT_M]
    with open_contact_trial() as station:
        scan = expected + [.03, -.105, .165]
        station.move(scan, station.tool_down(scan))
        seen = observe_seated_head(station.observe(), expected, "rgb")
    assert seen is None or np.linalg.norm(seen[:2] - expected[:2]) >= .003 or abs(seen[2] - expected[2]) >= .003
