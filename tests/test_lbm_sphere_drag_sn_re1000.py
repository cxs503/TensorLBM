"""Regression test for LBM-SPHERE-DRAG-SN-RE1000 (Re=1000 sphere drag).

R2 (m31247) root-cause fix: the R1 case.json ``suggested_command`` pointed at the
spec's D=40/u_in=0.5 configuration, whose Mach number (Ma=u/cs=0.87) exceeds the
standard D3Q19 BGK validity band and diverges (Cd=NaN).  The verified stable path
is the low-Mach variant D=24/u_in=0.05 (Ma=0.087, tau=0.5036) on the spec's
8D x 7D x 7D low-blockage domain, which reproduces the Schiller-Naumann reference
Cd=0.43828814 to +0.47% (within the 8% gate).

This test guards the case configuration so a future edit cannot silently point the
benchmark back at the diverging high-Mach spec config.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[1] / "benchmarks/LBM-SPHERE-DRAG-SN-RE1000"
CASE_JSON = CASE_DIR / "case.json"


def _load_case() -> dict:
    return json.loads(CASE_JSON.read_text())


def test_suggested_command_uses_low_mach_stable_config():
    """The suggested command must not point at the diverging D=40/u=0.5 spec config."""
    case = _load_case()
    cmd = case["suggested_command"]
    # The stable path is D=24 with u_in=0.05 (low Mach).  A D=40 default would
    # imply u_in=0.5 -> Ma=0.87 and diverge.
    assert "--D 24" in cmd, f"suggested_command must use D=24, got: {cmd}"
    assert "--ulb 0.05" in cmd, f"suggested_command must use u_in=0.05, got: {cmd}"
    assert "--D 40" not in cmd, f"suggested_command must not use the diverging D=40, got: {cmd}"


def test_params_are_low_mach_and_within_lbm_validity():
    """The case params must be a stable low-Mach configuration (Ma<0.1)."""
    case = _load_case()
    p = case["params"]
    D = p["D"]
    u_in = p["u_in"]
    nu = p["nu"]
    tau = p["tau"]
    # Re lock: Re = u*D/nu must equal 1000.
    assert math.isclose(u_in * D / nu, 1000.0, rel_tol=1e-9), (
        f"Re lock broken: u*D/nu = {u_in * D / nu}"
    )
    # tau lock: tau = 0.5 + 3*nu.
    assert math.isclose(tau, 0.5 + 3.0 * nu, rel_tol=1e-9), (
        f"tau lock broken: tau={tau}, 0.5+3*nu={0.5 + 3.0 * nu}"
    )
    # Mach number must be within the standard LBM validity (Ma<0.1).
    cs = 1.0 / math.sqrt(3.0)
    ma = u_in / cs
    assert ma < 0.1, f"Ma={ma:.3f} exceeds the standard LBM validity band (Ma<0.1)"
    # The reference Cd is Re-based and independent of the config choice.
    assert math.isclose(case["ref"][0]["value"], 0.438288140019997, rel_tol=1e-12)


def test_tolerance_gate_is_preserved():
    """The 8% tolerance gate must not be relaxed."""
    case = _load_case()
    assert case["tolerance"]["rel_tol"] == 0.08
    assert case["tolerance"]["quantity"] == "Cd"


def test_real_short_run_preserves_published_evidence(tmp_path):
    import subprocess
    import sys

    original = {name: (CASE_DIR / name).read_bytes() for name in ("verdict.json", "REPORT.md")}
    raw = tmp_path / "smoke.json"
    subprocess.run(
        [
            sys.executable,
            str(CASE_DIR / "run.py"),
            "--D",
            "8",
            "--Re",
            "1000",
            "--ulb",
            "0.05",
            "--steps",
            "10",
            "--threads",
            "1",
            "--sample",
            "1",
            "--window_frac",
            "0.5",
            "--out",
            str(raw),
        ],
        check=True,
        timeout=60,
    )
    output = tmp_path / "scored"
    command = [sys.executable, str(CASE_DIR / "gen_verdict.py"), "--result", str(raw), "--out-dir"]
    subprocess.run([*command, str(output)], check=True, timeout=30)
    verdict = json.loads((output / "verdict.json").read_text())
    assert verdict["verdict"] == "INCOMPLETE"
    assert verdict["got"]["window_steps"] == [6, 10]
    assert verdict["drag_matches_window_samples"]
    assert verdict["configuration_mismatches"]["dtype"] == {
        "expected": "float64",
        "observed": "float32",
    }
    rejected = subprocess.run([*command, str(CASE_DIR)], capture_output=True, text=True, timeout=30)
    assert rejected.returncode == 2
    assert "must protect the published evidence" in rejected.stderr
    assert {name: (CASE_DIR / name).read_bytes() for name in original} == original
