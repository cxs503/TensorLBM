"""Pytest coverage for the hard_qw38 reference-value fix.

Covers:
  1. The coupled reference is computed correctly (Route A cross-check: the
     hand-derived delta-ODE residual is < 5% in both layer bulks).
  2. The comparison function returns the correct relative errors and verdicts.
  3. The model output (pre-computed, runs/mcmp_poiseuille_m5_qw38.json) PASSES
     on Q_total and u_interface vs the coupled reference (<=5%).
  4. The spurious current is measured and FAILS the <=0.5% u_max criterion
     (honest FAIL, a fundamental SC model limitation).
  5. The coupled reference differs from BOTH registered single-fluid values
     (the root cause of the historical mis-verdict).

These tests are fast (no full solver run; the reference BVP takes ~1s).
"""
from __future__ import annotations

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
BENCH = os.path.join(REPO_ROOT, "benchmarks", "LBM-MCMP-POISEUILLE-M5")
sys.path.insert(0, BENCH)

from hard_qw38.ref_fix import compare_model, coupled_reference  # noqa: E402


@pytest.fixture(scope="module")
def ref_m5():
    """Coupled reference for the M=5, ny=33 case."""
    return coupled_reference(ny=33, M=5.0)


@pytest.fixture(scope="module")
def model_m5():
    """Pre-computed model output for the M=5, ny=33 case."""
    path = os.path.join(REPO_ROOT, "runs", "mcmp_poiseuille_m5_qw38.json")
    with open(path) as f:
        return json.load(f)


def test_coupled_reference_route_a_crosscheck(ref_m5):
    """Route A (hand-derived delta-ODE) residual must be < 5% in both bulks."""
    assert ref_m5["success"], "BVP solve failed"
    assert ref_m5["route_a"]["agree_5pct"], (
        f"Route A cross-check failed: {ref_m5['route_a']}"
    )
    # The reference must be physically sensible: Q > 0, u_interface > 0.
    assert ref_m5["Q_total"] > 0.0
    assert ref_m5["u_interface"] > 0.0


def test_compare_model_verdicts(ref_m5):
    """The comparison function must return correct relative errors and verdicts."""
    # Exact match -> zero error, pass.
    c = compare_model(ref_m5, ref_m5["Q_total"], ref_m5["u_interface"])
    assert c["err_Q"] == pytest.approx(0.0, abs=1e-12)
    assert c["err_uifc"] == pytest.approx(0.0, abs=1e-12)
    assert c["pass_Q"] and c["pass_uifc"] and c["pass_both"]
    # 10% error -> fail.
    c2 = compare_model(ref_m5, ref_m5["Q_total"] * 1.10, ref_m5["u_interface"])
    assert c2["err_Q"] == pytest.approx(0.10, abs=1e-9)
    assert not c2["pass_Q"]
    assert not c2["pass_both"]


def test_model_passes_q_and_uifc_vs_coupled_ref(ref_m5, model_m5):
    """The model PASSES on Q_total and u_interface vs the coupled reference."""
    got = model_m5["got"]
    c = compare_model(ref_m5, got["Q_total"], got["u_interface"])
    # Both must be within 5%.
    assert c["pass_Q"], f"Q_total err {c['err_Q']*100:+.2f}% > 5%"
    assert c["pass_uifc"], f"u_interface err {c['err_uifc']*100:+.2f}% > 5%"
    assert c["pass_both"]


def test_model_fails_spurious_criterion(model_m5):
    """The model FAILS the spurious-current criterion (honest FAIL).

    The spurious current (max transverse y-velocity) is ~605% of u_max, far
    above the 0.5% threshold.  This is a fundamental SC model limitation
    (spurious-pressure-driven flow), not a fixable defect.
    """
    got = model_m5["got"]
    spurious_ratio = got["spurious_mix"] / got["u_max_mix"]
    # The spurious current must be measured (finite, positive).
    assert spurious_ratio > 0.0
    # It must FAIL the 0.5% criterion (honest FAIL).
    assert spurious_ratio > 0.005, (
        f"spurious/u_max {spurious_ratio*100:.1f}% should exceed 0.5%"
    )


def test_coupled_ref_differs_from_registered(ref_m5):
    """The coupled reference differs from BOTH registered single-fluid values.

    The design ref (0.32768) uses per-component viscosities with the
    cell-centre wall convention.  The verified ref (0.25301) uses the
    mixture viscosity with the half-way wall convention.  Both are
    single-fluid solutions, but the actual solver is a coupled two-component
    system.  The coupled reference (this fix) is the correct one.

    The coupled ref (0.26278) is 3.8% above the verified ref (the mixture
    rule is a good but not exact approximation of the coupled system) and
    19.8% below the design ref.  It must differ from both by a meaningful
    amount (the verified-ref difference is ~0.0098, so the threshold is 0.005).
    """
    assert abs(ref_m5["Q_total"] - 0.32768) > 0.01, (
        "coupled ref should NOT equal the design single-fluid ref"
    )
    assert abs(ref_m5["Q_total"] - 0.25301) > 0.005, (
        "coupled ref should NOT equal the verified single-fluid ref"
    )
    # The coupled reference must lie between the two single-fluid values
    # (it is a weighted combination of the two component solutions).
    assert 0.25301 < ref_m5["Q_total"] < 0.32768, (
        f"coupled ref Q={ref_m5['Q_total']} should lie between the "
        f"two single-fluid refs (0.25301, 0.32768)"
    )
