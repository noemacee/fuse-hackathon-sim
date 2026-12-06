import numpy as np
import pytest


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


def test_contact_scene_registers_from_geometry_without_simulator_color_dots():
    from yam_starter.contact_trial import open_contact_trial

    with open_contact_trial("shifted", sequence=True) as station:
        fit, _ = station.calibrate()
        assert np.allclose(fit.translation, [.013, -.011], atol=.0015)
        assert np.isclose(np.rad2deg(fit.yaw_rad), 4.5, atol=.5)
        for geom_id in range(station.model.ngeom):
            geom = station.model.geom(geom_id)
            assert not geom.name.startswith("cal_marker_")
            assert not np.allclose(geom.rgba, [.98, .89, .025, 1.])


def test_shifted_fuse_rehearsal_verifies_only_unblocked_placements():
    from yam_starter.fuse_workcell import open_workcell, run_fuse

    events = []
    with open_workcell("shifted", depth=True) as station:
        report = run_fuse(station, mode="depth", on_event=events.append)
    steps = report["steps"]
    assert steps[0]["advance"], steps[0]
    assert events[0]["state"] == "calibration"
    assert sum(event["state"] == "complete" for event in events) == sum(s["advance"] for s in steps)
    if len(steps) < 19:
        assert not report["passed"]
        assert not steps[-1]["advance"]
        assert steps[-1]["failure"].startswith(("Blocked path:", "Blocked gripper:"))
        assert events[-1]["state"] == "blocked"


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
            assert b"Policy graph" in dashboard and b"Camera feeds" in dashboard
            assert all(f'id="{name}"'.encode() in dashboard for name in ("run", "pause", "stop", "speed"))
            assert b'data-mode="sim"' in dashboard and b'data-mode="real"' in dashboard
            assert all(f'id="{name}"'.encode() not in dashboard for name in ("sensor", "scenario", "contact-test", "ledger"))
            assert urlopen(url + "/frame/top?v=1", timeout=3).read() == b"jpeg"
            with urlopen(url + "/stream/cameras", timeout=3) as stream:
                assert stream.headers.get_content_type() == "text/event-stream"
                assert stream.readline().startswith(b"data: ")
            assert b'"mode": "sim"' in urlopen(url + "/api/state", timeout=3).read()
            speed = Request(url + "/api/action", data=b'{"command":"speed","speed":0.25}',
                            headers={"Content-Type": "application/json"})
            assert urlopen(speed, timeout=3).status == 202
            assert session.snapshot()["speed"] == .25 and session.jobs.empty()
            contact_test = Request(url + "/api/action", data=b'{"command":"contact_test","contact_test":"jam_recovery"}',
                                   headers={"Content-Type": "application/json"})
            assert urlopen(contact_test, timeout=3).status == 202
            assert session.snapshot()["contact_test"] == "jam_recovery" and session.jobs.empty()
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


def test_dashboard_pauses_at_boundary_and_stop_wakes_paused_run():
    from threading import Event, Thread

    from yam_starter.console import Session

    session = Session()
    session.submit({"command": "run"})
    for command in ("resume", "stop"):
        session.submit({"command": "pause"})
        done = Event()
        interrupted = Event()

        def motion_boundary():
            try:
                session.wait_for_simulation()
            except InterruptedError:
                interrupted.set()
            finally:
                done.set()

        worker = Thread(target=motion_boundary, daemon=True)
        worker.start()
        try:
            with session.motion_changed:
                assert session.motion_changed.wait_for(lambda: session.state["status"] == "paused", timeout=2)
            assert not done.is_set()
            session.submit({"command": command})
            assert done.wait(2)
            assert interrupted.is_set() == (command == "stop")
        finally:
            with session.motion_changed:
                if worker.is_alive():
                    session.stop.set()
                    session.motion_changed.notify_all()
            worker.join(timeout=2)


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


def test_wrist_camera_has_a_mesh_collision_hull():
    from yam_starter.fuse_workcell import open_workcell

    with open_workcell() as station:
        camera = station.model.geom("wrist_camera_mesh_hull")
        assert camera.contype[0] != 0
        assert int(camera.type[0]) == station.mj.mjtGeom.mjGEOM_MESH
        assert int(camera.bodyid[0]) == station.model.body("wrist_camera").id


def test_wrist_camera_renders_both_gripper_jaws():
    from yam_starter.fuse_workcell import open_workcell

    with open_workcell() as station:
        station.data.qpos[6:8] = .016
        station.mj.mj_forward(station.model, station.data)
        station.renderer.enable_segmentation_rendering()
        station.renderer.update_scene(station.data, camera="wrist")
        labels = station.renderer.render()
        visible_geoms = labels[..., 0][labels[..., 1] == station.mj.mjtObj.mjOBJ_GEOM]
        for name in ("left_finger", "right_finger"):
            body = station.model.body(name).id
            jaw_meshes = np.flatnonzero((station.model.geom_bodyid == body) &
                                       (station.model.geom_type == station.mj.mjtGeom.mjGEOM_MESH))
            assert np.isin(visible_geoms, jaw_meshes).any(), name


def test_collision_between_clear_endpoints_blocks_move_before_motion(monkeypatch):
    from xml.etree.ElementTree import SubElement, fromstring, tostring

    import mujoco
    from scipy.spatial.transform import Rotation

    from yam_starter.core import Failed
    from yam_starter.fuse_workcell import PROFILES, YamRehearsal, build_scene, open_workcell, xyz

    with open_workcell() as scene:
        initial = scene.data.qpos[:6].copy()
        goal = initial.copy()
        goal[0] += .65
        scratch = mujoco.MjData(scene.model)
        np.copyto(scratch.qpos, scene.data.qpos)
        scene.set_joints(scratch, (initial + goal) / 2)
        center = scratch.geom_xpos[scene.model.geom("d405").id].copy()

    xml, assets = build_scene(PROFILES["nominal"])
    root = fromstring(xml)
    SubElement(root.find("worldbody"), "geom", name="camera_test_obstacle", type="sphere",
               size=".007", pos=xyz(center), conaffinity="3")
    model = mujoco.MjModel.from_xml_string(tostring(root, encoding="unicode"), assets)
    updates = []
    data = mujoco.MjData(model)
    station = YamRehearsal(mujoco, model, data, None, on_pose=updates.append)
    assert station.sweep(initial, initial) is None
    assert station.sweep(goal, goal) is None
    assert "wrist_camera_mesh_hull" in station.sweep(initial, goal)
    monkeypatch.setattr(station, "ik_goals", lambda *_: iter([goal]))
    monkeypatch.setattr(station, "cartesian_route", lambda *_: None)
    with pytest.raises(Failed, match="Blocked path:.*camera_test_obstacle"):
        station.move(np.zeros(3), Rotation.identity())
    assert not updates
    assert np.array_equal(data.qpos[:6], initial)


def test_carried_part_collision_is_visible_to_the_planner():
    from yam_starter.fuse_workcell import open_workcell

    with open_workcell() as station:
        model, data = station.model, station.data
        carried = model.body("lower_electrode").id
        parked = model.body("upper_electrode").id
        a = model.jnt_qposadr[model.body_jntadr[carried]]
        b = model.jnt_qposadr[model.body_jntadr[parked]]
        data.qpos[a:a + 3] = data.qpos[b:b + 3]
        station.held = carried
        station.mj.mj_forward(model, data)
        assert any({item[2], item[3]} == {carried, parked} for item in station.blocking_contacts(data))
