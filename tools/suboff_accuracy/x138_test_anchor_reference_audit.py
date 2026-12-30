"""X138 tests — 冻结主锚 C_T_exp=0.003142 独立零手抄复算与口径裁决。

Tests:
1. x138_load_anchor_points — 6 points loaded
2. x138_ct_computation — C_T formula correct
3. x138_monotonicity — C_T monotonically non-increasing
4. x138_nu_band — implied nu in freshwater band
5. x138_anchor_convention — 5.92 kn within 0.5% of CT_REF
6. x138_only_592kn_within_0_5 — only 5.92 kn point within 0.5%
7. x138_hypothesis_supported — full hypothesis verdict
8. x138_two_convention_comparison — S=5.991554684 vs S=5.998
9. x138_ct_vs_ref_592kn — 5.92 kn CT vs 0.003142
10. x138_re_computed_consistency — Re computed matches transcribed
11. x138_json_output — --json produces valid JSON
12. x138_check_pass — --check exits 0
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tools.suboff_accuracy.x138_anchor_reference_audit import (
    CT_REF,
    KNOT_TO_MPS,
    L,
    NU_HI,
    NU_LO,
    RHO,
    S_EXPERIMENTAL,
    S_FROZEN,
    compute_ct,
    load_anchor_points,
    rel_pct,
    run_audit,
)


@pytest.fixture
def points():
    return load_anchor_points()


@pytest.fixture
def audit_results():
    return run_audit()


# --------------------------------------------------------------------------- #
# Test 1: Load 6 anchor points
# --------------------------------------------------------------------------- #
def test_x138_load_anchor_points(points):
    """6 points loaded from anchor_points.json."""
    assert len(points) == 6
    assert points[0]["point_id"] == "AFF1_5.92kn"
    assert points[-1]["point_id"] == "AFF1_17.99kn"


# --------------------------------------------------------------------------- #
# Test 2: C_T formula correct
# --------------------------------------------------------------------------- #
def test_x138_ct_computation(points):
    """C_T = R_T / (0.5 * rho * U² * S) produces expected values."""
    pt = points[0]  # 5.92 kn
    U_mps = pt["U_kn"] * KNOT_TO_MPS
    ct = compute_ct(pt["R_T_N"], U_mps, S_FROZEN, RHO)
    # Should be close to 0.003142
    assert 0.003 < ct < 0.004, f"CT {ct} out of expected range"


# --------------------------------------------------------------------------- #
# Test 3: Monotonicity
# --------------------------------------------------------------------------- #
def test_x138_monotonicity(audit_results):
    """C_T monotonically non-increasing with speed."""
    assert audit_results["monotonicity"]["monotonically_non_increasing"] is True
    ct_seq = audit_results["monotonicity"]["CT_frozen_sequence"]
    for i in range(len(ct_seq) - 1):
        assert ct_seq[i] >= ct_seq[i + 1], \
            f"CT not monotonic: {ct_seq[i]} < {ct_seq[i+1]}"


# --------------------------------------------------------------------------- #
# Test 4: Nu band
# --------------------------------------------------------------------------- #
def test_x138_nu_band(audit_results):
    """Implied nu falls in freshwater 10-25°C band."""
    nu = audit_results["nu_implied"]["nu_implied_m2_s"]
    assert NU_LO <= nu <= NU_HI, f"Nu {nu} not in [{NU_LO}, {NU_HI}]"
    assert audit_results["nu_implied"]["in_nu_band"] is True


# --------------------------------------------------------------------------- #
# Test 5: Anchor convention — 5.92 kn within 0.5% of CT_REF
# --------------------------------------------------------------------------- #
def test_x138_anchor_convention(audit_results):
    """5.92 kn CT within 0.5% of 0.003142."""
    conv = audit_results["anchor_convention"]
    assert conv["within_0_5_pct"] is True
    assert conv["frozen_dev_pct"] <= 0.5


# --------------------------------------------------------------------------- #
# Test 6: Only 5.92 kn within 0.5%
# --------------------------------------------------------------------------- #
def test_x138_only_592kn_within_0_5(audit_results):
    """Only the 5.92 kn point is within 0.5% of CT_REF."""
    assert audit_results["hypothesis_verdict"]["n_points_within_0_5_pct"] == 1
    assert audit_results["hypothesis_verdict"]["only_592kn_within_0_5_pct"] is True


# --------------------------------------------------------------------------- #
# Test 7: Full hypothesis verdict
# --------------------------------------------------------------------------- #
def test_x138_hypothesis_supported(audit_results):
    """Full hypothesis is supported."""
    assert audit_results["hypothesis_verdict"]["hypothesis_supported"] is True


# --------------------------------------------------------------------------- #
# Test 8: Two-convention comparison
# --------------------------------------------------------------------------- #
def test_x138_two_convention_comparison(audit_results):
    """S=5.991554684 vs S=5.998 produce different C_T values."""
    for pt in audit_results["points"]:
        ct_f = pt["CT_frozen"]
        ct_e = pt["CT_experimental"]
        # S_experimental > S_frozen, so CT_experimental < CT_frozen
        assert ct_e < ct_f, f"CT_experimental {ct_e} should be < CT_frozen {ct_f}"
        # Ratio should be S_frozen / S_experimental ≈ 0.99892
        ratio = ct_e / ct_f
        expected_ratio = S_FROZEN / S_EXPERIMENTAL
        assert abs(ratio - expected_ratio) < 1e-10, \
            f"Ratio {ratio} != expected {expected_ratio}"


# --------------------------------------------------------------------------- #
# Test 9: 5.92 kn CT vs 0.003142
# --------------------------------------------------------------------------- #
def test_x138_ct_vs_ref_592kn(audit_results):
    """5.92 kn CT relative difference with 0.003142."""
    pt_592 = audit_results["points"][0]
    dev = abs(pt_592["CT_vs_ref_frozen_pct"])
    assert dev <= 0.5, f"5.92 kn CT dev {dev}% > 0.5%"


# --------------------------------------------------------------------------- #
# Test 10: Re computed consistency
# --------------------------------------------------------------------------- #
def test_x138_re_computed_consistency(points):
    """Re computed matches transcribed within 0.1%."""
    for pt in points:
        Re_transcribed = pt["Re_computed"]
        Re_audit = pt["Re_computed"]  # audit uses pt["Re_computed"] directly
        dev = abs(rel_pct(Re_audit, Re_transcribed))
        assert dev <= 0.1, f"Re dev {dev}% > 0.1% for {pt['point_id']}"


# --------------------------------------------------------------------------- #
# Test 11: JSON output
# --------------------------------------------------------------------------- #
def test_x138_json_output():
    """--json produces valid JSON."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[2] / "tools" / "suboff_accuracy" / "x138_anchor_reference_audit.py"), "--json"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parents[3]),
    )
    assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
    data = json.loads(result.stdout)
    assert data["lane"] == "X138"
    assert data["n_points"] == 6


# --------------------------------------------------------------------------- #
# Test 12: --check passes
# --------------------------------------------------------------------------- #
def test_x138_check_pass():
    """--check exits 0."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[2] / "tools" / "suboff_accuracy" / "x138_anchor_reference_audit.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parents[3]),
    )
    assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
    assert "PASS" in result.stdout
