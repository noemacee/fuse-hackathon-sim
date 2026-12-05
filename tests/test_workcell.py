import numpy as np

from yam_starter.core import Frame, Runner
from yam_starter.calibration import fixture_fit
from test_runner import LIMITS, STEP, Station


def test_fixture_fit_corrects_translation_and_yaw():
    reference = np.array([[-.15, -.15], [.15, -.15], [.15, .15], [-.15, .15]])
    angle = np.deg2rad(7)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = reference @ rotation.T + [.015, -.012]
    fit = fixture_fit(reference, moved)
    assert np.allclose(fit.apply_xy(reference), moved)
    assert fit.rms_m < 1e-8


def test_repeated_failure_escalates_at_same_checkpoint():
    calls = []

    def advisor(evidence, frames):
        calls.append(evidence)
        return {"action": "stop", "reason": "observed second miss"}

    station = Station(misses=2)
    events = []
    report = Runner(station, LIMITS, advisor=advisor, escalation_after=2, on_event=events.append).run([STEP])
    assert not report["passed"]
    assert len(calls) == 1 and calls[0]["failure_count"] == 2
    assert report["steps"][0]["recovery"]["action"] == "stop"
    assert events[-1]["state"] == "blocked"
    assert "recovery" in {event["state"] for event in events}


def test_rgb_frame_can_also_carry_registered_metric_depth():
    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    frame = Frame(rgb, np.eye(3), np.eye(4), np.full((4, 5), .25))
    assert frame.depth_m.shape == frame.rgb.shape[:2]


def test_depth_backprojects_registered_camera_pixels():
    from dataclasses import replace
    from yam_starter.core import depth_position
    from test_runner import MARK, SOURCE, TOP, WRIST, view

    frames = []
    for origin in (TOP, WRIST):
        frame = view(origin, SOURCE)
        frames.append(replace(frame, depth_m=np.full(frame.rgb.shape[:2], origin[2] - SOURCE[2])))
    assert np.linalg.norm(depth_position(frames, MARK) - SOURCE) < .003


def test_dashboard_routes_same_policy_to_sim_and_real_adapter():
    from contextlib import nullcontext
    from yam_starter.console import Session

    def factory():
        return nullcontext((Station(), LIMITS, [STEP]))

    session = Session(real=factory, sim=factory)
    session.process("preview")
    assert session.snapshot()["steps"] == [STEP.name]
    assert session.frames["top"].startswith(b"\xff\xd8")
    session.submit({"command": "run"})
    assert session.jobs.get_nowait() == "run"
    session.process("run")
    assert session.snapshot()["status"] == "complete"
    assert session.snapshot()["completed"] == 1
    session.submit({"command": "mode", "mode": "real"})
    assert session.jobs.get_nowait() == "mode"
    session.process("mode")
    assert session.snapshot()["status"] == "observe-only"
    assert not session.snapshot()["can_run"]


def test_fixture_registration_on_moved_yam_scene():
    from yam_starter.fuse_workcell import open_workcell

    with open_workcell("shifted", depth=True) as station:
        fit, elapsed = station.calibrate()
        assert np.allclose(fit.translation, [.013, -.011], atol=.002)
        assert np.isclose(np.rad2deg(fit.yaw_rad), 4.5, atol=.5)
        assert fit.rms_m < .001
        assert elapsed > 0
        assert station.capture("wrist").depth_m.shape == (630, 840)


def test_shifted_fuse_rehearsal_checks_every_placement():
    from yam_starter.fuse_workcell import open_workcell, run_fuse

    events = []
    with open_workcell("shifted", depth=True) as station:
        report = run_fuse(station, mode="depth", on_event=events.append)
    assert report["passed"], report["steps"][-1]
    assert len(report["steps"]) == 19
    assert events[0]["state"] == "calibration"
    assert sum(event["state"] == "complete" for event in events) == 19


def test_dashboard_http_cameras_and_local_actions():
    from functools import partial
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    import pytest

    from yam_starter.console import Handler, Session

    session = Session()
    session.frames = {"top": b"jpeg", "wrist": b"jpeg"}
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, session)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            dashboard = urlopen(url + "/", timeout=3).read()
            assert b"Policy graph" in dashboard and b'id="sensor"' in dashboard
            assert b'id="calibrate"' not in dashboard and b'id="profile"' not in dashboard
            assert urlopen(url + "/frame/top?v=1", timeout=3).read() == b"jpeg"
            assert b'"mode": "sim"' in urlopen(url + "/api/state", timeout=3).read()
            request = Request(url + "/api/action", data=b'{"command":"run"}',
                              headers={"Content-Type": "application/json"})
            assert urlopen(request, timeout=3).status == 202
            assert session.jobs.get_nowait() == "run"
            with pytest.raises(HTTPError) as error:
                denied = Request(url + "/api/action", data=b'{"command":"stop"}',
                                 headers={"Content-Type": "application/json", "Origin": "https://example.test"})
                urlopen(denied, timeout=3)
            assert error.value.code == 403 and not session.stop.is_set()
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_dashboard_recovery_keeps_source_and_distinguishes_model_call():
    from yam_starter.console import Session

    station = Station(misses=2)
    session = Session(model="test-astra")
    session.publish = lambda _, **kwargs: None
    snapshots = []

    def on_event(event):
        session.phase(station, event)
        snapshots.append(session.snapshot())

    runner = Runner(station, LIMITS, escalation_after=2, on_event=on_event,
                    advisor=lambda *_: {"action": "stop", "reason": "Part moved"})
    assert not runner.run([STEP])["passed"]
    traces = [s for s in snapshots if s["phase"] == "recovery"]
    assert traces[0]["recovery"]["via"] == "local"
    assert traces[0]["recovery_from"] == "grasp"
    assert any(s["recovery"]["status"] == "consulting" and s["recovery"]["attempt"] == 2 for s in traces)
    assert session.snapshot()["recovery"]["reason"] == "Part moved"
