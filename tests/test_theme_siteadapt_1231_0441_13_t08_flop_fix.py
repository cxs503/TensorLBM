"""Regression tests for the T08 FLOP-accounting fix (theme-siteadapt-1231-0441-13).

Verifies that:
1. The independent FLOP re-derivation reports the correct matrix shapes
   (P=(4,19), M=(19,29)) and the corrected per-cell FLOP (1261).
2. The corrected micro-benchmark reports ``steps_per_sec`` as the primary
   measured metric and ``theoretical_throughput_gflops`` with an explicit
   ``theoretical`` flag (calibration denominator, never a measured claim).
3. The corrected ``theoretical_throughput_gflops`` is strictly lower than the
   t08-claimed value (the 1834/cell constant overstates by 45.4%).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Ensure the source is importable
syssrc = os.path.join(os.path.dirname(__file__), "..", "src")
if syssrc not in sys.path:
    sys.path.insert(0, syssrc)

_REPO = Path(__file__).resolve().parents[1]
_VERIFY = _REPO / "benchmarks" / "theme-siteadapt-1231-0441-13_t08_flop_verify.py"
_CORRECTED = _REPO / "benchmarks" / "theme-siteadapt-1231-0441-13_t08_corrected_micro.py"


def _run_script(script: Path, *args: str) -> dict[str, object]:
    """Run a benchmark script and return its JSON output."""
    out = _REPO / "artifacts" / f"{script.stem}_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(script), *args, "--output", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, f"script failed: {result.stderr}"
    with out.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_flop_breakdown_shapes() -> None:
    """The independent re-derivation must report the real collision matrix shapes."""
    data = _run_script(_VERIFY, "--steps", "5", "--grid", "4")
    shapes = data["matrix_shapes"]
    assert shapes["P_shape"] == [4, 19], f"P shape {shapes['P_shape']} != (4, 19)"
    assert shapes["M_shape"] == [19, 29], f"M shape {shapes['M_shape']} != (19, 29)"
    assert shapes["actual_total_per_cell"] == 1261
    assert shapes["t08_claimed_per_cell"] == 1834


def test_flop_overestimate_ratio() -> None:
    """The 1834/cell constant must overstate the actual 1261/cell by 45.4%."""
    data = _run_script(_VERIFY, "--steps", "5", "--grid", "4")
    ratio = data["matrix_shapes"]["overestimate_ratio"]
    assert ratio == pytest.approx(1834.0 / 1261.0, rel=1e-9)
    assert ratio > 1.4, f"overestimate ratio {ratio} should be > 1.4"


def test_corrected_reports_measured_metric() -> None:
    """The corrected benchmark must report steps_per_sec as the primary metric."""
    data = _run_script(_CORRECTED, "--steps", "5", "--grid", "4")
    fp64 = data["fp64"]
    assert "steps_per_sec" in fp64, "measured steps_per_sec missing"
    assert fp64["steps_per_sec"] > 0, "steps_per_sec must be positive"
    assert fp64["theoretical"] is True, "theoretical flag must be True"
    assert fp64["flop_per_cell"] == 1261, "corrected FLOP constant must be 1261"


def test_corrected_lower_than_t08_claimed() -> None:
    """Corrected theoretical GFLOPS must be strictly below the t08-claimed value."""
    data = _run_script(_CORRECTED, "--steps", "5", "--grid", "4")
    fp64 = data["fp64"]
    corrected = fp64["theoretical_throughput_gflops"]
    # Recompute the t08-claimed value from the same elapsed time.
    n_cells = fp64["grid_size"] ** 3
    n_steps = fp64["steps"]
    t08_claimed = n_cells * 1834 * 2 * n_steps / fp64["elapsed_s"] / 1e9
    assert corrected < t08_claimed, (
        f"corrected {corrected} must be < t08-claimed {t08_claimed}"
    )
    # The ratio must match the 1261/1834 overestimate (within timing noise).
    ratio = t08_claimed / corrected
    assert ratio == pytest.approx(1834.0 * 2 / 1261.0, rel=0.05), (
        f"ratio {ratio} should be ~{1834.0 * 2 / 1261.0}"
    )


def test_bf16_present_or_skipped() -> None:
    """BF16 must either run or be explicitly skipped, never silently absent."""
    data = _run_script(_CORRECTED, "--steps", "5", "--grid", "4")
    assert "bf16" in data, "bf16 key missing from corrected output"
    bf16 = data["bf16"]
    assert ("steps_per_sec" in bf16) or ("skipped" in bf16) or ("error" in bf16), (
        "bf16 must report a result, a skip, or an error"
    )
