import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("i2rt")
pytest.importorskip("yam_sim")

ROOT = Path(__file__).resolve().parents[1]


def test_dry_run_reaches_lift_and_puts_the_plate_back():
    run = subprocess.run([sys.executable, "tools/real_brass_lift.py", "--dry-run", "--yes"], cwd=ROOT,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    report = Path(run.stdout.strip().splitlines()[-1].removeprefix("report: "))
    result = json.loads(report.read_text())
    assert result["passed"] and result["rested"]
    assert [e["phase"] for e in result["events"]] == ["plan", "approach", "open", "descend", "grip", "lift"]
    assert all(e["error_mm"] < 6 for e in result["events"] if "error_mm" in e)


def test_real_run_refuses_unattended_mode():
    run = subprocess.run([sys.executable, "tools/real_brass_lift.py", "--yes"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode != 0
    assert "--yes is only allowed with --dry-run" in run.stderr
