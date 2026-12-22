"""Tests for IBM Sphere Force Method Verification."""
import json
import pytest
from pathlib import Path

REPORT_PATH = Path("artifacts/ibm_sphere/verification_report.json")

@pytest.fixture
def report():
    if not REPORT_PATH.exists():
        pytest.skip("Report not found. Run verification first.")
    return json.loads(REPORT_PATH.read_text())

def test_drag_error_low_re(report):
    """C_D error <= 10% for Re <= 100."""
    low_re = [r for r in report["sphere_drag"] if r["Re"] <= 100]
    for r in low_re:
        assert r["error_pct"] <= 10.0, f"Re={r['Re']}: error={r['error_pct']}%"

def test_drag_error_high_re(report):
    """C_D error <= 15% for Re > 100."""
    high_re = [r for r in report["sphere_drag"] if r["Re"] > 100]
    for r in high_re:
        assert r["error_pct"] <= 15.0, f"Re={r['Re']}: error={r['error_pct']}%"

def test_convergence_order(report):
    """Convergence order >= 0.8."""
    p = report.get("convergence_order", 0)
    assert p >= 0.8, f"Convergence order {p} < 0.8"

def test_torque_error(report):
    """C_M error <= 10%."""
    err = report["torque"]["error_pct"]
    assert err <= 10.0, f"Torque error {err}% > 10%"

def test_mass_conservation(report):
    """Mass conservation <= 1e-12."""
    assert report["mass_conservation"]["pass"] is True
    assert report["mass_conservation"]["max_residual"] <= 1e-12
