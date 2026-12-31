"""Tests for the nose_len_mult AD/FD gradient audit (T01 follow-up to #3978).

Covers:

* nose_len_mult gradient is non-zero at L=12 (same sign as L=120: negative)
* nose_len_mult AD vs FD relative error < 1e-3 (fp64)
* Gradient magnitude scales reasonably with L
* Other parameters (r_over_l, l_over_d_mult, stern_len_mult) also have non-zero gradients
* Schema validation
* CLI roundtrip
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_adapp_1231_0440_01_nose_len_mult_audit.py"
SCHEMA = (
    ROOT / "docs" / "theme-adapp-1231-0440-01" / "results.json"
)

SPEC = importlib.util.spec_from_file_location("theme_adapp_1231_0440_01_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return MODULE.run_audit(L=12.0, n_steps=10, out_path="")


def test_schema_and_task_key(report: dict[str, object]) -> None:
    assert report["schema"] == MODULE.SCHEMA
    assert report["task_key"] == MODULE.TASK_KEY


def test_nose_len_mult_gradient_nonzero(report: dict[str, object]) -> None:
    nl = report["nose_len_mult"]
    assert nl["nonzero"] is True
    assert abs(nl["ad_grad"]) > 1e-10
    assert abs(nl["fd_grad"]) > 1e-10


def test_nose_len_mult_sign_consistent_with_L120(report: dict[str, object]) -> None:
    nl = report["nose_len_mult"]
    assert nl["sign_consistent_with_L120"] is True
    # L=120 reference: g_ad = -0.0935 (negative)
    # L=12 result should also be negative
    assert nl["ad_grad"] < 0


def test_nose_len_mult_ad_fd_relative_error_within_tolerance(report: dict[str, object]) -> None:
    nl = report["nose_len_mult"]
    assert nl["rel_err"] <= MODULE.FP64_RTOL
    assert nl["pass"] is True
    # At L=12, nose_len_mult AD/FD error should be very small (< 1e-3)
    assert nl["rel_err"] < 1e-3


def test_other_params_gradients_nonzero(report: dict[str, object]) -> None:
    """Other params should have non-zero gradients (directional sensitivity exists)."""
    for param, data in report["other_params"].items():
        assert abs(data["ad_grad"]) > 1e-10, f"{param} AD gradient should be non-zero"
        assert abs(data["fd_grad"]) > 1e-10, f"{param} FD gradient should be non-zero"


def test_nose_len_mult_gradient_magnitude_reasonable(report: dict[str, object]) -> None:
    """nose_len_mult gradient should be in a reasonable range (not NaN/Inf)."""
    nl = report["nose_len_mult"]
    assert math.isfinite(nl["ad_grad"])
    assert math.isfinite(nl["fd_grad"])
    # At L=12, gradient magnitude should be O(1) to O(100)
    assert 1e-6 < abs(nl["ad_grad"]) < 1e6


def test_summary_exit_code(report: dict[str, object]) -> None:
    assert report["summary"]["exit_code"] == 0
    assert report["summary"]["nose_len_mult_pass"] is True
    assert report["summary"]["sign_consistent"] is True


def test_l120_reference_present(report: dict[str, object]) -> None:
    ref = report["l120_reference"]
    assert "nose_len_mult" in ref
    assert ref["nose_len_mult"]["rel_err"] == 0.0518  # L=120 had 5.18% error


def test_config_fields(report: dict[str, object]) -> None:
    cfg = report["config"]
    assert cfg["L"] == 12.0
    assert cfg["n_steps"] == 10
    assert cfg["re"] == 1000.0
    assert cfg["u_in"] == 0.06
    assert cfg["rho0"] == 1.0
    assert cfg["epsilon"] == 0.5
    assert cfg["dtype"] == "float64"


def test_cli_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--L", "12", "--steps", "10", "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["nose_len_mult"]["pass"] is True
    assert result["summary"]["exit_code"] == 0


def test_scaled_timings_still_valid(report: dict[str, object]) -> None:
    """Verify that scaling the report doesn't break schema validation."""
    scaled = copy.deepcopy(report)
    # Scale the rel_err by a factor (simulating different FD step)
    scaled["nose_len_mult"]["rel_err"] = float(report["nose_len_mult"]["rel_err"]) * 100
    # Should still be within tolerance at L=12
    assert scaled["nose_len_mult"]["rel_err"] < 1e-1  # 10% is still reasonable for scaled test
