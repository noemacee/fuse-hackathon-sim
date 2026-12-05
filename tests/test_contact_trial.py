def test_contact_trial_recovers_after_measured_rim_hit():
    from yam_starter.contact_trial import open_contact_trial, run_contact_trial

    with open_contact_trial() as station:
        report = run_contact_trial(station, jams=1)
    attempts = report["attempts"]
    assert attempts[0]["outcome"] == "contact"
    assert attempts[0]["peak_normal_n"] > 0
    assert attempts[0]["withdrawal_verified"]
    assert report["passed"], report
    assert report["steps"][0]["advance"]


def test_repeated_measured_contacts_escalate_with_force_and_images():
    from yam_starter.contact_trial import open_contact_trial, run_contact_trial

    calls = []

    def advisor(evidence, frames):
        calls.append((evidence, len(frames)))
        return {"action": "withdraw_and_retry", "reason": "Rod is held above the opening"}

    with open_contact_trial() as station:
        report = run_contact_trial(station, jams=2, advisor=advisor)
    assert report["passed"], report
    assert len(calls) == 1
    evidence, views = calls[0]
    assert evidence["failure_count"] == 2
    assert evidence["contact"]["peak_normal_n"] >= 3.0
    assert evidence["contact"]["contact_body"] == "upper_insulator"
    assert views == 2
    assert report["steps"][0]["recovery"]["via"] == "model"
