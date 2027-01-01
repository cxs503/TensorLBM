"""Tests for T11 wall-model baseline comparison script.

These tests run the comparison script with a small grid (L=12) to verify
the basic logic and ratio computation without taking too long.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
BASELINE_TOOL = TOOLS_DIR / "theme-siteadapt-1231-0757-77_t11_wall_model_baseline.py"
spec = importlib.util.spec_from_file_location("t11_wall_model_baseline", BASELINE_TOOL)
assert spec is not None and spec.loader is not None
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


@pytest.fixture
def tmp_out_dir(tmp_path):
    """Create a temporary output directory."""
    return tmp_path / "t11_test"


def test_run_case_wall_model(tmp_out_dir):
    """Test running the wall_model case with a small grid."""
    result = baseline.run_case(
        "test_wall_model",
        tmp_out_dir,
        wall_treatment="wall_model",
        nu_floor=0.001,
        L=12.0,
        P=2,  # Small P for container speed
        threads=4,
        warm=100,
        steps=500,
    )
    assert result.get("status") == "ok", f"wall_model case failed: {result}"
    assert "C_T" in result, "C_T not found in result"
    assert result["C_T"] > 0, "C_T should be positive"


def test_run_case_pure_bounceback(tmp_out_dir):
    """Test running the pure_bounceback case with a small grid."""
    result = baseline.run_case(
        "test_pure_bounceback",
        tmp_out_dir,
        wall_treatment="pure_bounceback",
        nu_floor=0.001,
        L=12.0,
        P=2,
        threads=4,
        warm=100,
        steps=500,
    )
    assert result.get("status") == "ok", f"pure_bounceback case failed: {result}"
    assert "C_T" in result, "C_T not found in result"
    assert result["C_T"] > 0, "C_T should be positive"


def test_ratio_comparison(tmp_out_dir):
    """Test that the wall_model C_T is larger than pure_bounceback C_T."""
    wm_result = baseline.run_case(
        "test_wall_model",
        tmp_out_dir,
        wall_treatment="wall_model",
        nu_floor=0.001,
        L=12.0,
        P=2,
        threads=4,
        warm=100,
        steps=500,
    )
    pb_result = baseline.run_case(
        "test_pure_bounceback",
        tmp_out_dir,
        wall_treatment="pure_bounceback",
        nu_floor=0.001,
        L=12.0,
        P=2,
        threads=4,
        warm=100,
        steps=500,
    )

    wm_ct = wm_result["C_T"]
    pb_ct = pb_result["C_T"]

    # Wall model should have higher drag due to slip condition
    ratio = wm_ct / pb_ct if pb_ct != 0 else float("inf")
    assert ratio > 1.0, f"wall_model C_T ({wm_ct}) should be > pure_bounceback C_T ({pb_ct})"
    # The ratio should be in a reasonable range (e.g., < 5 for L=12)
    assert ratio < 5.0, f"Ratio {ratio} seems too high for L=12"


def test_script_output_json(tmp_out_dir):
    """Test that the script produces valid JSON output."""
    # Run the script directly
    cmd = [
        sys.executable,
        str(BASELINE_TOOL),
        "--out-dir",
        str(tmp_out_dir),
        "--L",
        "12",
        "--P",
        "2",
        "--threads",
        "4",
        "--warm",
        "100",
        "--steps",
        "500",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"Script failed: {result.stderr}"

    # Check output JSON
    comparison_path = tmp_out_dir / "comparison.json"
    assert comparison_path.exists(), "comparison.json not found"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert "wall_model_C_T" in comparison
    assert "pure_bounceback_C_T" in comparison
    assert "ratio_wm_pb" in comparison
    assert "status" in comparison
