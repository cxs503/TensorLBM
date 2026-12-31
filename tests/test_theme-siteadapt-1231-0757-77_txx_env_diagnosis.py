"""Tests for TXX environment diagnosis script.

These tests verify that the diagnosis script runs correctly and outputs valid JSON.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

# Add tools/ to path.
TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"


def test_script_runs_and_outputs_json(tmp_path):
    """Test that the script runs and outputs valid JSON."""
    cmd = [
        sys.executable,
        str(TOOLS_DIR / "theme-siteadapt-1231-0757-77_txx_env_diagnosis.py"),
        "--out-dir", str(tmp_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1, "Script should return 1 if modules are missing"

    # Check output JSON
    report_path = tmp_path / "env_diagnosis.json"
    assert report_path.exists(), "env_diagnosis.json not found"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "task" in report
    assert "modules" in report
    assert "missing_modules" in report
    assert "ok_modules" in report
    assert isinstance(report["modules"], list)
    assert isinstance(report["missing_modules"], list)
    assert isinstance(report["ok_modules"], list)


def test_missing_modules_reported(tmp_path):
    """Test that missing modules are correctly reported."""
    cmd = [
        sys.executable,
        str(TOOLS_DIR / "theme-siteadapt-1231-0757-77_txx_env_diagnosis.py"),
        "--out-dir", str(tmp_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    report = json.loads((tmp_path / "env_diagnosis.json").read_text(encoding="utf-8"))

    # Check that tensorlbm.suboff_wallmodel_cpu is missing
    assert "tensorlbm.suboff_wallmodel_cpu" in report["missing_modules"], \
        "tensorlbm.suboff_wallmodel_cpu should be missing"


def test_ok_modules_reported(tmp_path):
    """Test that ok modules are correctly reported."""
    cmd = [
        sys.executable,
        str(TOOLS_DIR / "theme-siteadapt-1231-0757-77_txx_env_diagnosis.py"),
        "--out-dir", str(tmp_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    report = json.loads((tmp_path / "env_diagnosis.json").read_text(encoding="utf-8"))

    # Check that tensorlbm.suboff_fast_cpu is ok
    assert "tensorlbm.suboff_fast_cpu" in report["ok_modules"], \
        "tensorlbm.suboff_fast_cpu should be ok"
