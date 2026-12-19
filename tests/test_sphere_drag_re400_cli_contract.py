"""Exercise actual report/receipt entrypoints with invalid synthetic inputs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1] / "benchmarks" / "LBM-SPHERE-DRAG-SN-RE400"


@pytest.mark.parametrize("script", ["make_verdict.py", "build_report.py"])
@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"Cd": 2.785, "Cd_ref": 2.785}, "embedded reference disagrees"),
        ({"re_eff": 320.0}, "arm is not at Re=400"),
        ({"D": 20}, "incorrect arm diameter"),
    ],
)
def test_cli_rejects_invalid_evidence_before_writing(tmp_path, script, changes, expected):
    def write_arm(diameter, updates):
        data = {
            "D": diameter,
            "re_eff": 400.0,
            "Cd": 0.6118966062415383,
            "Cd_ref": 0.6118966062415383,
            "diverged": False,
        }
        data.update(updates)
        path = tmp_path / f"d{diameter}.json"
        path.write_text(json.dumps(data))
        return str(path)

    output = tmp_path / "output.json"
    cmd = [
        sys.executable,
        str(CASE / script),
        "--d16",
        write_arm(16, changes),
        "--d20",
        write_arm(20, {}),
        "--out",
        str(output),
    ]
    if script == "build_report.py":
        cmd += ["--fig1", str(tmp_path / "not-needed.png")]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    assert result.returncode != 0
    assert expected in result.stderr
    assert not output.exists()
