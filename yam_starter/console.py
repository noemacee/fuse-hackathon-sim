"""Serve the local Fuse workcell dashboard and backend event stream."""

import argparse
from base64 import b64encode
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Condition, Event, Lock, Thread
from time import monotonic

import cv2

from .__main__ import load_factory
from .brass_pickup import PART_NAME, open_brass_pickup, run_brass_pickup
from .core import Runner
from .contact_trial import (
    DIAGONAL_ALIGNMENT_OFFSET, FINE_ALIGNMENT_OFFSET, RECOVERY_ROD, Y_ALIGNMENT_OFFSET, open_contact_trial,
    run_contact_trial,
)
from .fuse_workcell import PROFILE_NAMES, as_calibration, open_workcell, recipe, run_fuse
from .recovery_agent import codex_advisor

STATIC = Path(__file__).with_name("dashboard")
SIM_VIEW_HZ = 16
SIM_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
CONTACT_TEST_OFFSETS = {
    "fine_alignment": FINE_ALIGNMENT_OFFSET,
    "y_alignment": Y_ALIGNMENT_OFFSET,
    "diagonal_alignment": DIAGONAL_ALIGNMENT_OFFSET,
}


class Session:
    def __init__(self, real=None, *, sim=None, allow_hardware=False, model=None, gripper_open_m=.06,
                 gripper_closed_m=0., contact_jams=1, recovery_effort=None, recovery_keychain=False,
                 scenario="contact", contact_test="fine_alignment", camera_calibration=None, subtasks=None):
        self.real, self.sim, self.allow_hardware = real, sim, allow_hardware
        self.subtasks = subtasks
        self.task_catalog = {task["id"]: task for task in subtasks.catalog()} if subtasks else {}
        self.gripper_open_m, self.gripper_closed_m = gripper_open_m, gripper_closed_m
        self.advisor = codex_advisor(model, effort=recovery_effort, keychain=recovery_keychain) if model else None
        self.contact_jams = contact_jams
        self.camera_calibration = camera_calibration
        self.lock, self.stop = Lock(), Event()
        self.camera_changed = Condition(self.lock)
        self.motion_changed = Condition(self.lock)
        self.jobs = Queue()
        self.frames = {}
        self.pose_images = {}
        self.pose_view_index = 0
        self.frame_index = 0
        self.state = {
            "mode": "sim", "profile": "nominal", "sensor": "rgb", "status": "ready",
            "can_run": True, "steps": [PART_NAME] if scenario == "brass_pickup" else (
                ["Tie Rod 01"] if sim is None and scenario == "contact" else self.sim_steps()),
            "completed": 0, "phase": None, "step": None,
            "frame": 0, "calibration": None, "recovery": None, "message": "", "advisor": model,
            "recovery_from": None, "recovery_step": None,
            "station_kind": "Actuator-driven pickup and insertion" if sim is None else "Simulator adapter",
            "scenario": scenario if sim is None else "assembly", "last_contact": None, "alignment": None,
            "pickup": None, "live_pose": None, "camera_rotation_deg": 0, "control_page": None,
            "contact_test": contact_test,
            "supports_contact": sim is None,
            "speed": 0.5,
            "subtasks": list(self.task_catalog.values()), "subtask": next(iter(self.task_catalog), None),
            "subtask_slot": None, "visited_phases": [], "phase_metrics": {}, "running_subtask": False,
        }
        self.last_frame = 0.

    @staticmethod
    def sim_steps():
        return [p["name"].replace("_", " ").title() for p in recipe()]

    def snapshot(self):
        with self.lock:
            return self.state.copy()

    def assign(self, **changes):
        with self.lock:
            self.state.update(changes)

    def clear_frames(self):
        with self.camera_changed:
            self.frames = {}
            self.pose_images = {}
            self.state["frame"] = 0
            self.frame_index += 1
            self.camera_changed.notify_all()

    def submit(self, payload):
        command = payload.get("command")
        with self.lock:
            state = self.state
            if command == "speed":
                speed = payload.get("speed")
                if type(speed) not in (int, float) or speed not in SIM_SPEEDS:
                    raise ValueError("Unknown simulation speed.")
                if state["mode"] != "sim" or (self.sim is not None and self.subtasks is None):
                    raise ValueError("Speed control uses the built-in simulator.")
                state["speed"] = speed
                return
            if command in {"pause", "resume"}:
                if state["mode"] != "sim" or (self.sim is not None and not state["running_subtask"]):
                    raise ValueError("Pause uses the built-in simulator.")
                expected = "running" if command == "pause" else "paused"
                if state["status"] != expected:
                    raise ValueError(f"The simulation must be {expected} to {command}.")
                state["status"] = "pausing" if command == "pause" else "running"
                self.motion_changed.notify_all()
                return
            if command == "stop":
                if state["status"] not in {"running", "pausing", "paused"}:
                    raise ValueError("The policy is idle.")
                self.stop.set()
                state["status"] = "stopping"
                self.motion_changed.notify_all()
                return
            if state["status"] in {"running", "pausing", "paused", "stopping", "calibrating", "loading"}:
                raise ValueError("A workcell operation is already in progress.")
            if command in {"select_subtask", "run_subtask"}:
                task = self.task_catalog.get(payload.get("subtask"))
                if state["mode"] != "sim" or task is None:
                    raise ValueError("Choose an available simulation subtask.")
                if command == "select_subtask":
                    state.update(subtask=task["id"], phase=None, visited_phases=[], phase_metrics={},
                                 status="ready", message="")
                    return
                if not task["enabled"]:
                    raise ValueError(task.get("reason", "This subtask is unavailable."))
                slots = task.get("slots", [])
                slot = payload.get("slot", slots[0] if slots else None)
                if slots and (type(slot) is not int or slot not in slots):
                    raise ValueError("Choose an occupied rack slot.")
                self.stop.clear()
                state.update(subtask=task["id"], subtask_slot=slot, visited_phases=[], phase_metrics={},
                             phase=None, status="running", message="", running_subtask=True,
                             last_contact=None, recovery=None)
                self.jobs.put(command)
                return
            if command == "contact_test":
                test = payload.get("contact_test")
                if test not in (*CONTACT_TEST_OFFSETS, "jam_recovery"):
                    raise ValueError("Unknown contact test.")
                if state["mode"] != "sim" or state["scenario"] != "contact" or self.sim is not None:
                    raise ValueError("Contact tests use the built-in contact scenario.")
                state["contact_test"] = test
                return
            if command == "mode":
                mode = payload.get("mode")
                if mode not in {"sim", "real"}:
                    raise ValueError("Unknown station.")
                state.update(mode=mode, calibration=None, completed=0, phase=None, step=None,
                             recovery=None, recovery_from=None, recovery_step=None, frame=0, message="", sensor="rgb",
                             last_contact=None, alignment=None, pickup=None, live_pose=None,
                             camera_rotation_deg=0, control_page=None, visited_phases=[], phase_metrics={},
                             running_subtask=False)
                self.frames = {}
                self.pose_images = {}
                self.frame_index += 1
                self.camera_changed.notify_all()
            elif command == "setup":
                profile = payload.get("profile", state["profile"])
                sensor = payload.get("sensor", state["sensor"])
                scenario = payload.get("scenario", state["scenario"])
                if profile not in PROFILE_NAMES or sensor not in {"rgb", "depth"} or scenario not in {"assembly", "contact", "brass_pickup"}:
                    raise ValueError("Unknown calibration profile or perception mode.")
                if state["mode"] == "real" and "profile" in payload:
                    raise ValueError("The hardware calibration comes from its adapter.")
                if "scenario" in payload and (state["mode"] != "sim" or not state["supports_contact"]):
                    raise ValueError("The contact trial uses the built-in simulator.")
                state.update(profile=profile, sensor=sensor, scenario=scenario, calibration=None, completed=0,
                             phase=None, step=None, recovery=None, recovery_from=None, recovery_step=None, message="",
                             last_contact=None, alignment=None, pickup=None)
            elif command == "run":
                if not state["can_run"]:
                    raise ValueError("This station is observing only.")
                state.update(completed=0, phase=None, step=None, recovery=None,
                             recovery_from=None, recovery_step=None, message="", last_contact=None, alignment=None,
                             pickup=None)
                self.stop.clear()
            elif command == "calibrate":
                if state["mode"] != "sim":
                    raise ValueError("Measure hardware calibration through the station adapter.")
            else:
                raise ValueError("Unknown workcell action.")
            state["status"] = {"run": "running", "calibrate": "calibrating"}.get(command, "loading")
            self.jobs.put(command)

    def publish(self, station, *, force=False):
        now = monotonic()
        if not force and now - self.last_frame < .15:
            return
        latest = {}
        capture = getattr(station, "preview_rgb", station.capture)
        for role in ("top", "wrist"):
            frame = capture(role)
            bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
            if bgr.shape[1] > 720:
                bgr = cv2.resize(bgr, (720, round(bgr.shape[0] * 720 / bgr.shape[1])), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])
            if ok:
                latest[role] = encoded.tobytes()
        with self.camera_changed:
            self.frames = latest
            self.frame_index += 1
            self.state["frame"] = self.frame_index
            self.camera_changed.notify_all()
        self.last_frame = now

    def check_stop(self):
        if self.stop.is_set():
            raise InterruptedError("Stopped at a motion boundary.")

    def wait_for_simulation(self):
        with self.motion_changed:
            self.check_stop()
            if self.state["status"] == "pausing":
                self.state["status"] = "paused"
                self.motion_changed.notify_all()
            self.motion_changed.wait_for(lambda: self.state["status"] != "paused" or self.stop.is_set())
            self.check_stop()

    def phase(self, station, event):
        self.check_stop()
        if event["state"] == "contact":
            self.assign(last_contact=event["contact"])
            self.publish(station, force=True)
            return
        if event["state"] == "calibration":
            self.assign(calibration=event["calibration"])
            return
        if event["state"] == "alignment_progress":
            self.assign(alignment=event["alignment"])
            return
        if event["state"] == "pickup_progress":
            self.assign(pickup=event["pickup"])
            return
        if event["state"] == "held_head_estimate":
            return
        with self.lock:
            if event["state"] == "complete":
                self.state["completed"] += 1
                if (event.get("recovery") or {}).get("seating_verified"):
                    self.state["recovery"] = event["recovery"]
            if event["state"] == "align":
                self.state["alignment"] = None
            if event["state"] == "recovery":
                if self.state["phase"] != "recovery":
                    self.state["recovery_from"] = self.state["phase"]
                self.state.update(recovery=event["recovery"], recovery_step=event["step"])
            self.state.update(step=event["step"], phase=event["state"], message=event.get("failure") or "")
        self.publish(station, force=event["state"] in {"verify", "complete", "blocked"})

    def sim_job(self, command, settings):
        next_frame = monotonic()

        def on_pose(station):
            nonlocal next_frame
            self.stop.wait(max(0., next_frame - monotonic()))
            self.check_stop()
            self.publish(station, force=True)
            self.wait_for_simulation()
            next_frame = monotonic() + 1 / (SIM_VIEW_HZ * self.snapshot()["speed"])

        if settings["scenario"] == "brass_pickup":
            with open_brass_pickup(settings["profile"], on_pose=on_pose) as (station, part):
                self.assign(can_run=True, steps=[PART_NAME], station_kind="Brass electrode pickup")
                self.publish(station, force=True)
                if command == "run":
                    report = run_brass_pickup(station, part, partial(self.phase, station))
                    self.assign(status="complete" if report["passed"] else "blocked")
                else:
                    self.assign(status="ready")
            return

        contact = settings["scenario"] == "contact"
        opener = open_contact_trial if contact else open_workcell
        jam_recovery = contact and settings["contact_test"] == "jam_recovery"
        grip = {"config": RECOVERY_ROD} if jam_recovery else {}
        with opener(settings["profile"], depth=settings["sensor"] == "depth", on_pose=on_pose,
                    calibration=self.camera_calibration, **grip) as station:
            self.assign(can_run=True, steps=["Tie Rod 01"] if contact else self.sim_steps(),
                        station_kind="Actuator-driven pickup and insertion" if contact else "Kinematic rehearsal")
            if command == "run":
                run = run_fuse
                if contact:
                    test = settings["contact_test"]
                    if jam_recovery:
                        run = partial(run_contact_trial, jams=self.contact_jams, seating_tolerance_m=.002,
                                      compose_recovery=True)
                    else:
                        alignment = "auto" if test == "fine_alignment" else "probe_grid"
                        run = partial(run_contact_trial, jams=1, rim_offset=CONTACT_TEST_OFFSETS[test],
                                      alignment_recipe=alignment)
                self.publish(station, force=True)
                self.wait_for_simulation()
                report = run(station, mode=settings["sensor"], advisor=self.advisor, on_event=partial(self.phase, station))
                self.check_stop()
                self.assign(status="complete" if report["passed"] else "blocked")
            elif command == "calibrate":
                fit, seconds = station.calibrate()
                self.assign(calibration=as_calibration(fit, seconds), status="ready")
            else:
                self.assign(status="ready")
            self.publish(station, force=True)

    def adapter_job(self, command, settings):
        is_real = settings["mode"] == "real"
        factory = self.real if is_real else self.sim
        allowed = self.allow_hardware if is_real else True
        if factory is None:
            self.clear_frames()
            self.assign(status="disconnected", can_run=False, steps=[],
                        message="Supply a station factory with --real to connect the physical YAM.")
            return

        with factory() as (station, bounds, steps):
            steps = tuple(steps)
            allowed = allowed and not getattr(station, "preview_only", False)
            self.assign(can_run=allowed, steps=[step.name for step in steps],
                        camera_rotation_deg=getattr(station, "preview_rotation_deg", 0) if is_real else 0,
                        control_page=getattr(station, "control_page", None),
                        station_kind=getattr(station, "station_kind",
                                             "Hardware adapter" if is_real else "Simulator adapter"))
            self.publish(station, force=True)
            preview_pose = getattr(station, "preview_pose", None)
            if is_real and callable(preview_pose):
                pose = preview_pose()
                preview_views = getattr(station, "preview_pose_views", None)
                images = preview_views(pose) if callable(preview_views) else {}
                with self.lock:
                    if self.pose_images is not images:
                        self.pose_images = images
                        self.pose_view_index += 1
                    self.state["live_pose"] = dict(pose, view_revision=self.pose_view_index if images else None)
            try:
                if command == "run" and allowed:
                    runner = Runner(station, bounds, sensor_mode=settings["sensor"], advisor=self.advisor,
                                    escalation_after=2, on_event=partial(self.phase, station),
                                    gripper_open_m=self.gripper_open_m, gripper_closed_m=self.gripper_closed_m)
                    result = runner.run(steps)
                    if self.stop.is_set():
                        self.assign(status="stopped", phase=None)
                        return
                    self.assign(status="complete" if result["passed"] else "blocked")
                elif command == "calibrate":
                    calibrate = getattr(station, "calibrate", None)
                    if not callable(calibrate):
                        raise ValueError("The simulator adapter supplies its own calibrated frames.")
                    fit, seconds = calibrate()
                    self.assign(calibration=as_calibration(fit, seconds), status="ready")
                else:
                    status = self.snapshot()["status"]
                    if status not in {"complete", "blocked", "stopped"}:
                        recovered = {"message": ""} if status == "disconnected" else {}
                        runnable = allowed or (not is_real and self.subtasks is not None)
                        self.assign(status="ready" if runnable else "observe-only", **recovered)
            except InterruptedError:
                station.stop()
                raise

    def subtask_job(self, settings):
        previous_sim_time = None
        deadline = monotonic()

        def on_pose(trial):
            nonlocal previous_sim_time, deadline
            self.wait_for_simulation()
            sim_time = trial.data.time
            speed = self.snapshot()["speed"]
            now = monotonic()
            if previous_sim_time is not None:
                deadline = max(deadline, now - .05) + (sim_time - previous_sim_time) / speed
                self.stop.wait(max(0., deadline - now))
            previous_sim_time = sim_time
            self.wait_for_simulation()
            self.publish(trial)

        def on_phase(phase, **metrics):
            self.wait_for_simulation()
            with self.lock:
                visited = self.state["visited_phases"]
                self.state.update(phase=phase, phase_metrics=metrics,
                                  visited_phases=[*visited, phase] if phase not in visited else visited)

        passed, failure = self.subtasks.run(settings["subtask"], settings["subtask_slot"], on_pose=on_pose,
                                            on_phase=on_phase, on_end=lambda trial: self.publish(trial, force=True))
        self.check_stop()
        self.assign(status="complete" if passed else "blocked",
                    message=failure or ("" if passed else "The simulation score failed."))

    def process(self, command):
        settings = self.snapshot()
        try:
            if command == "run_subtask":
                self.subtask_job(settings)
            elif settings["mode"] == "sim" and self.sim is None:
                self.sim_job(command, settings)
            else:
                self.adapter_job(command, settings)
        except InterruptedError as exc:
            self.assign(status="stopped", phase=None, message=str(exc))
        except Exception as exc:
            adapter = self.real if settings["mode"] == "real" else self.sim
            if command == "preview" and adapter is not None:
                self.assign(status="disconnected", can_run=False, message=str(exc) or type(exc).__name__)
            else:
                self.assign(status="blocked", message=str(exc) or type(exc).__name__)
        finally:
            if command == "run_subtask":
                self.assign(running_subtask=False)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, session, *args, **kwargs):
        self.session = session
        super().__init__(*args, **kwargs)

    def respond(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def emit_json(self, data, status=200):
        self.respond(status, json.dumps(data).encode(), "application/json; charset=utf-8")

    def local_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origins = {f"http://{host}" for host in hosts}
        return self.headers.get("Host") in hosts and self.headers.get("Origin") in (None, *origins)

    def stream_cameras(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        revision = -1
        session = self.session
        self.connection.settimeout(5)
        try:
            while True:
                with session.camera_changed:
                    changed = session.camera_changed.wait_for(
                        lambda: revision != session.frame_index, timeout=4,
                    )
                    revision = session.frame_index
                    frames = session.frames.copy() if changed else {}
                if changed:
                    event = {role: b64encode(frame).decode("ascii") for role, frame in frames.items()}
                    payload = ("data: " + json.dumps(event) + "\n\n").encode()
                else:
                    payload = b": keepalive\n\n"
                self.wfile.write(payload)
                self.wfile.flush()
        except OSError:
            return

    def do_GET(self):
        if not self.local_request():
            self.emit_json({"error": "The workcell is local only."}, 403)
            return
        path = self.path.partition("?")[0]
        if path == "/api/state":
            self.emit_json(self.session.snapshot())
        elif path == "/stream/cameras":
            self.stream_cameras()
        elif path in {"/frame/top", "/frame/wrist"}:
            with self.session.lock:
                frame = self.session.frames.get(path.rsplit("/", 1)[-1])
            self.respond(200, frame, "image/jpeg") if frame else self.emit_json({"error": "No camera frame."}, 404)
        elif path in {"/pose/oblique", "/pose/side", "/pose/above"}:
            with self.session.lock:
                frame = self.session.pose_images.get(path.rsplit("/", 1)[-1])
            self.respond(200, frame, "image/jpeg") if frame else self.emit_json({"error": "No live pose view."}, 404)
        elif path in {"/", "/style.css", "/app.js"}:
            filename, content_type = {
                "/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
                "/app.js": ("app.js", "application/javascript"),
            }[path]
            self.respond(200, (STATIC / filename).read_bytes(), content_type + "; charset=utf-8")
        else:
            self.emit_json({"error": "Route not found."}, 404)

    def do_POST(self):
        if not self.local_request():
            self.emit_json({"error": "Workcell actions are local only."}, 403)
            return
        if self.path != "/api/action" or self.headers.get_content_type() != "application/json":
            self.emit_json({"error": "Expected a workcell JSON action."}, 400)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2048:
                raise ValueError("Invalid action length.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            self.session.submit(payload)
        except (ValueError, TypeError) as exc:
            self.emit_json({"error": str(exc)}, 400)
            return
        self.emit_json({"accepted": True}, 202)

    def log_message(self, *_):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--calibration", type=Path, help="Load camera calibration JSON for the built-in simulator")
    parser.add_argument("--sim", help="Event simulator context-manager factory, in module:factory form")
    parser.add_argument("--sim-subtasks", type=Path, metavar="STATION", help="Enable subtasks for a loaded station folder")
    parser.add_argument("--official-sim", type=Path, default=Path("../hackathon-base/sim"))
    parser.add_argument("--real", help="Event station context-manager factory, in module:factory form")
    parser.add_argument("--allow-hardware-motion", action="store_true")
    parser.add_argument("--preview-hz", type=int, choices=range(1, 16), metavar="1-15",
                        help="Refresh rate for a connected real preview")
    parser.add_argument("--gripper-open-mm", type=float, default=60.)
    parser.add_argument("--gripper-closed-mm", type=float, default=0.)
    parser.add_argument("--contact-jams", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--scenario", choices=("contact", "assembly", "brass_pickup"), default="contact")
    parser.add_argument("--contact-test", choices=(*CONTACT_TEST_OFFSETS, "jam_recovery"), default="fine_alignment")
    parser.add_argument("--recovery-model", help="Optional vision model id for recovery selection")
    parser.add_argument("--recovery-effort", choices=("low", "medium", "high"))
    parser.add_argument("--recovery-keychain", action="store_true", help="Use the macOS Keychain recovery API key")
    args = parser.parse_args(argv)
    if args.allow_hardware_motion and not args.real:
        parser.error("--allow-hardware-motion requires --real")
    if args.sim and args.calibration:
        parser.error("An external simulator adapter supplies its own camera configuration.")
    camera_calibration = None
    if args.calibration:
        from .sim_calibration import SimCalibration

        try:
            camera_calibration = SimCalibration.load(args.calibration)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    subtasks = None
    if args.sim_subtasks:
        from tools.sim_subtasks import SimSubtasks

        subtasks = SimSubtasks(args.official_sim, args.sim_subtasks, Path("event-assets/fuse-station"))
    session = Session(load_factory(args.real) if args.real else None,
                      sim=load_factory(args.sim) if args.sim else None,
                      allow_hardware=args.allow_hardware_motion, model=args.recovery_model,
                      gripper_open_m=args.gripper_open_mm / 1000, gripper_closed_m=args.gripper_closed_mm / 1000,
                      contact_jams=args.contact_jams, recovery_effort=args.recovery_effort,
                      recovery_keychain=args.recovery_keychain, scenario=args.scenario, contact_test=args.contact_test,
                      camera_calibration=camera_calibration, subtasks=subtasks)
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, session)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        print(f"YAM dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        session.process("preview")
        try:
            while True:
                try:
                    timeout = 1 / args.preview_hz if args.preview_hz else .9
                    command = session.jobs.get(timeout=timeout)
                except Empty:
                    state = session.snapshot()
                    connected = session.real if state["mode"] == "real" else session.sim
                    if connected is not None and state["status"] in {"ready", "observe-only", "disconnected"}:
                        session.process("preview")
                else:
                    session.process(command)
        except KeyboardInterrupt:
            server.shutdown()


if __name__ == "__main__":
    main()
