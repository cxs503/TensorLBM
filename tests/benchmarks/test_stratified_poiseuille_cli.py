"""Exercise the published m31256 CLI with a deliberately incomplete duration."""

import json
import subprocess
import sys
from pathlib import Path


def test_free_energy_short_replay_is_not_a_scientific_pass(tmp_path):
    root = Path(__file__).resolve().parents[2]
    runner = root / "benchmarks/LBM-MCMP-STRATIFIED-POISEUILLE/run.py"
    result_path = tmp_path / "free-energy.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--tau-f",
            "0.875",
            "--steps",
            "8",
            "--static-control",
            "--out",
            str(result_path),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert completed.returncode == 1, completed.stderr
    data = json.loads(result_path.read_text())
    assert data["model"] == "free_energy"
    assert data["verdict"] == "INCOMPLETE"
    assert data["driven"]["steps_total"] == data["static_control"]["steps_total"] == 8
    assert data["driven"]["finite"] and data["static_control"]["finite"]
    assert len(data["gates"]) == 5
