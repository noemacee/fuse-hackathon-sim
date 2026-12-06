import pytest

from yam_starter.qualify import Case, classify, run_case, whitelist


def test_seating_acceptance_requires_independent_depth_measurement():
    report = {
        "passed": True,
        "steps": [{}],
        "mujoco_score": {"position_delta_mm": [0., 0., 4.], "tilt_deg": 0.},
    }
    outcome, accepted, _ = classify(report, Case("short_seat", "clear_approach"), ["release"])
    assert outcome == "false_accept"
    assert not accepted


def test_recipe_group_requires_every_variant_to_pass():
    results = [
        {"case": {"group": "lateral"}, "recipe": "probe_grid", "meets_expectation": accepted}
        for accepted in (True, False)
    ]
    assert whitelist(results, handling={"lateral"}) == {"lateral": []}


def test_held_hex_at_rotated_pickup_reaches_verified_seat():
    case = Case("rack_yaw_minus_12", "rotated_pickup", rack_yaw_deg=-12.)
    result = run_case((case, "probe_grid"))

    assert result["outcome"] == "verified_seat", result["report"]
    assert result["alignment_reached"]
    fit = result["held_head_errors"][0]
    assert fit["fit"] in {"full_outline", "grip_constrained"}
    assert fit["lateral_error_mm"] < 2.
    assert fit["axial_error_mm"] < 2.
    assert abs(result["pickup_rotation_deg"]) < 3.


def test_low_alignment_reinspects_bore_and_recovers_lateral_miss():
    result = run_case((Case("lateral_reinspection", "small_lateral_miss", (-1., 0.)), "probe_grid"))

    assert result["outcome"] == "verified_seat", result["report"]
    attempt, = result["report"]["attempts"]
    assert attempt["wrist_reinspection"]["correction_mm"] == pytest.approx(attempt["low_alignment_offsets_mm"][-1], abs=.01)


@pytest.mark.parametrize("offset", [(0., 2.2), (2.12, 2.12)])
def test_probe_grid_seats_at_lateral_offsets(offset):
    result = run_case((Case("lateral_offset", "small_lateral_miss", offset), "probe_grid"))

    assert result["outcome"] == "verified_seat", result["report"]
