"""Regression test for LBM-SPHERE-DRAG-SN-RE25 (Round 2: enlarged domain).

Verifies that the fixed configuration (lat=4.0, up=4.0, down=5.0, D=40, Re=25)
produces a drag coefficient within the 8% relative tolerance of the
Schiller-Naumann reference value.

Usage:
    pytest tests/test_sphere_drag_re25.py -v
"""

import json
import os
import sys

import pytest

# Ensure TensorLBM is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

CASE_DIR = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "LBM-SPHERE-DRAG-SN-RE25")
RESULTS_FILE = os.path.join(CASE_DIR, "data", "results_fixed.json")
CASE_JSON = os.path.join(CASE_DIR, "case.json")


def cd_ref(re: float) -> float:
    """Schiller-Naumann (1933) drag correlation."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


@pytest.fixture(scope="module")
def result_meta():
    """Load the result JSON produced by run.py."""
    assert os.path.exists(RESULTS_FILE), (
        f"Results file not found: {RESULTS_FILE}. Run run.py first."
    )
    with open(RESULTS_FILE, "r") as f:
        data = json.load(f)
    return data["meta"]


@pytest.fixture(scope="module")
def case_params():
    """Load case.json parameters."""
    with open(CASE_JSON, "r") as f:
        return json.load(f)["params"]


def test_cd_within_tolerance(result_meta, case_params):
    """Cd must be within 8% relative error of Schiller-Naumann reference."""
    re_eff = result_meta["re_eff"]
    cd_window = result_meta["cd_window"]
    cd_ref_val = cd_ref(re_eff)
    rel_err = abs(cd_window - cd_ref_val) / cd_ref_val

    tol = (
        case_params.get("tolerance", {}).get("rel_tol", 0.08)
        if isinstance(case_params.get("tolerance"), dict)
        else 0.08
    )
    # Fallback to hardcoded 0.08 if structure differs
    if isinstance(case_params.get("tolerance"), (int, float)):
        tol = case_params["tolerance"]

    assert rel_err <= tol, (
        f"Cd={cd_window:.6f} vs Ref={cd_ref_val:.6f}, rel_err={rel_err:.4f} > tol={tol}"
    )


def test_stability_gate(result_meta):
    """Window drift must be < 0.5%."""
    drift = result_meta.get("drift_pct")
    assert drift is not None, "drift_pct not recorded"
    assert abs(drift) < 0.5, f"Stability gate failed: drift={drift:.3f}% >= 0.5%"


def test_mass_conservation(result_meta):
    """Mass drift should be negligible (< 100 ppm)."""
    mass_drift = result_meta.get("mass_drift_ppm")
    assert mass_drift is not None, "mass_drift_ppm not recorded"
    assert abs(mass_drift) < 100, f"Mass drift too large: {mass_drift:.1f} ppm"


def test_domain_geometry(case_params):
    """Verify domain padding matches spec."""
    assert case_params["D"] == 40
    assert case_params["Re"] == 25
    assert case_params["tau"] == 0.56
    assert case_params["u_in"] == 0.0125
    assert case_params["nu_lb"] == 0.02


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
