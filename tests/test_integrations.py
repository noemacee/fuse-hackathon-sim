from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import pytest

from yam_starter import __main__ as cli
from yam_starter.core import Failed, Runner
from yam_starter.demo import demo_station
from yam_starter.recovery_agent import codex_advisor
from yam_starter.rgb_station import Camera, RgbStation, open_cv_reader


def test_actual_mujoco_rgb_pipeline():
    with demo_station() as (station, bounds, steps):
        report = Runner(station, bounds).run(steps)
    assert report["passed"], report
    assert len(report["steps"]) == 2


def test_cli_execute_and_report(monkeypatch, tmp_path):
    from test_runner import LIMITS, STEP, Station

    with pytest.raises(ValueError, match="module:factory"):
        cli.load_factory("no_separator")
    station = Station()
    monkeypatch.setattr(cli, "load_factory", lambda spec: lambda: nullcontext((station, LIMITS, [STEP])))
    report = tmp_path / "reports" / "result.json"
    assert cli.main(["--backend", "example:station", "--execute", "--output", str(report)]) == 0
    assert json.loads(report.read_text())["passed"]
    assert station.moves



def test_advisor_sends_rgb_and_parses_schema(monkeypatch):
    from test_runner import SOURCE, TOP, WRIST, view

    evidence = {"views": ["top", "wrist"], "allowed_actions": ["stop", "rescan"]}

    def fake_command(command, **kwargs):
        assert command[command.index("--model") + 1] == "test-vision-model"
        schema = Path(command[command.index("--output-schema") + 1])
        assert json.loads(schema.read_text())["properties"]["action"]["enum"] == evidence["allowed_actions"]
        assert sum(value.endswith(".png") for value in command) == 2
        assert "rescan" in kwargs["input"]
        output = Path(command[command.index("--output-last-message") + 1])
        output.write_text('{"action":"rescan","reason":"refresh the view"}')

    monkeypatch.setattr("yam_starter.recovery_agent.subprocess.run", fake_command)
    advisor = codex_advisor("test-vision-model")
    decision = advisor(evidence, (view(TOP, SOURCE), view(WRIST, SOURCE)))
    assert decision["action"] == "rescan"


def test_recovery_skill_rejects_missing_checks_and_unknown_operations():
    from yam_starter.contact_trial import CONTACT_RECOVERY_OPERATIONS, STANDARD_WITHDRAWAL
    from yam_starter.recovery_agent import valid_recovery_skill

    def allowed(steps):
        return valid_recovery_skill({"name": "New recovery", "steps": steps},
                                    CONTACT_RECOVERY_OPERATIONS, STANDARD_WITHDRAWAL)

    assert allowed(["withdraw_axially", "verify_held_rod_rgb", "verify_open_bore_rgb", "return_to_approach"])
    assert not allowed(STANDARD_WITHDRAWAL)
    assert not allowed(["verify_held_rod_rgb", *STANDARD_WITHDRAWAL])
    assert not allowed(["withdraw_axially", "open_jaws", "verify_open_bore_rgb", "return_to_approach"])
    assert not allowed(["withdraw_axially", "verify_held_rod_rgb", "return_to_approach"])


def test_usb_rgb_conversion_and_pose_during_capture(monkeypatch):
    from test_runner import K, Station

    bgr = np.array([[[255, 0, 0]]], dtype=np.uint8)

    class Capture:
        opened = True
        released = False

        def isOpened(self):
            return self.opened

        def read(self):
            return not self.released, bgr

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr("yam_starter.rgb_station.cv2.VideoCapture", lambda _: capture)
    reader, release = open_cv_reader(0)
    assert np.array_equal(reader(), [[[0, 0, 255]]])
    release()
    with pytest.raises(Failed, match="frame_unavailable"):
        reader()
    capture.opened = False
    with pytest.raises(Failed, match="camera_unavailable"):
        open_cv_reader(0)

    station = Station()

    def moved_during_read():
        station.move_pose(type(station.pose)((.1, 0., .20), station.pose.wxyz))
        return bgr

    camera = Camera(moved_during_read, K, np.eye(4))
    rig = RgbStation(station, top=camera, wrist=camera)
    with pytest.raises(Failed, match="arm_moved_during_wrist_capture"):
        rig.capture("wrist")
