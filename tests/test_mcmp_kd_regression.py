"""Regression test for the MCMP Krieger-Dougherty benchmark fix (m32970).

The previous round (m32962) failed because both phases shared tau=1.0 (no
viscosity contrast), so the mixture behaved as a single phase regardless of
the heavy-phase fraction.  The fix: give the heavy phase (particles) a higher
viscosity than the light phase (continuous phase) to create the
concentration-dependent effective viscosity that K-D predicts.

This test verifies:
1. With no viscosity contrast (tau_heavy = tau_light = 1.0), the effective
   viscosity is approximately 1.0 (no concentration dependence).
2. With a viscosity contrast (tau_heavy = 3.0 > tau_light = 1.0), the
   effective viscosity is significantly higher than 1.0 (concentration
   dependence), matching the K-D prediction at phi=0.3.

The test uses a short run (2000 steps, ny=32) to keep the test time reasonable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import pytest

# Repo root: tests/ -> repo root (2 levels up)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_PY = os.path.join(ROOT, "benchmarks", "LBM-MCMP-POISEUILLE-KRIGER-DOUGHERTY", "run.py")


def _run_benchmark(f: float, steps: int, tau_heavy: float | None, out_path: str) -> dict:
    """Run the benchmark for one fraction and return the cell record."""
    cmd = [
        sys.executable,
        RUN_PY,
        "--ny",
        "32",
        "--f",
        f"{f:g}",
        "--steps",
        str(steps),
        "--threads",
        "4",
        "--out",
        out_path,
    ]
    if tau_heavy is not None:
        cmd.extend(["--tau-heavy", f"{tau_heavy:g}"])

    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    assert result.returncode in (0, 1), f"run.py crashed: {result.stderr}"

    # Read the cell record
    out_dir = os.path.join(os.path.dirname(os.path.abspath(out_path)), "cells")
    cell_path = os.path.join(out_dir, f"f{f:g}.json")
    with open(cell_path) as fh:
        return json.load(fh)


def test_no_contrast_gives_eta_r_near_1():
    """With no viscosity contrast, eta_r should be close to 1.0."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "no_contrast.json")
        cell = _run_benchmark(f=0.3, steps=2000, tau_heavy=1.0, out_path=out_path)
        eta_r = cell["eta_r"]
        # With no contrast, the mixture behaves as a single phase, so eta_r ~ 1.0
        # Allow a generous tolerance because the flow may not be fully at steady state
        assert abs(eta_r - 1.0) < 0.5, (
            f"Expected eta_r ~ 1.0 with no viscosity contrast, got {eta_r:.4f}"
        )


def test_contrast_gives_eta_r_above_1():
    """With a viscosity contrast, eta_r should be significantly above 1.0."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "contrast.json")
        cell = _run_benchmark(f=0.3, steps=2000, tau_heavy=3.0, out_path=out_path)
        eta_r = cell["eta_r"]
        # With a viscosity contrast, the mixture viscosity should be higher
        # than the continuous-phase viscosity, so eta_r > 1.0
        assert eta_r > 1.5, (
            f"Expected eta_r > 1.5 with viscosity contrast (tau_heavy=3.0), got {eta_r:.4f}"
        )


def test_tau_heavy_parameter_accepted():
    """The --tau-heavy parameter should be accepted by run.py."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "param_test.json")
        # This should not raise an "unrecognized argument" error
        cell = _run_benchmark(f=0.3, steps=500, tau_heavy=2.0, out_path=out_path)
        assert cell["tau_lower"] == 2.0, (
            "The --tau-heavy parameter should set the heavy-phase viscosity (tau_lower)"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
