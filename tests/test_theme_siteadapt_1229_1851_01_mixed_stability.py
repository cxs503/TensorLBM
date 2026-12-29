"""Error bounds and long-term stability of the BF16 mixed-precision GEMM
collision (SITE_ADAPT T07).

The measurement logic lives in
``benchmarks/theme_siteadapt_1229_1851_01_mixed_stability.py`` (single source
of truth, one-click reproduction).  This test asserts the pre-declared
first-principles bounds:

* single-step operator error (same input, route vs FP64 reference) is within
  ``10 x BF16 unit roundoff ~ 2e-2`` for both the plain and the conservative
  BF16 route;
* the conservative route passes the long-term stability gate (amplitude vs
  analytic within 5%, mass drift within 1e-6, effective viscosity within 10%
  of target, all finite);
* the *plain* BF16 route is characterised as NOT long-term stable (its
  systematic BF16 bias cancels the viscous decay).  This pins the known
  limitation of the experimental route; if the plain route is ever made
  stable this test must be revisited.

Runs on CPU with small grids (D2Q9 32^2 x 500 steps, D3Q19 16^3 x 300 steps).
"""

from __future__ import annotations

import pytest
import torch

from benchmarks.theme_siteadapt_1229_1851_01_mixed_stability import (
    SINGLE_STEP_BOUND,
    measure,
    single_step_ok,
    stability_gate,
)

_CASES = [("D2Q9", 32, 500, 0.8), ("D3Q19", 16, 300, 0.8)]
_CACHE: dict = {}


def _result(lattice: str, n: int, steps: int, tau: float) -> dict:
    key = (lattice, n, steps, tau)
    if key not in _CACHE:
        torch.set_num_threads(1)
        _CACHE[key] = measure(lattice, n, steps, tau)
    return _CACHE[key]


@pytest.mark.parametrize("lattice,n,steps,tau", _CASES)
def test_single_step_operator_error_bound(lattice, n, steps, tau):
    """Same-input operator error of the BF16 routes stays within the
    pre-declared first-principles bound (10 x BF16 unit roundoff)."""
    result = _result(lattice, n, steps, tau)
    for route in ("mixed_bf16", "mixed_bf16_conservative"):
        err = result["rows"][route]["single_step_op_rel_err"]
        assert err <= SINGLE_STEP_BOUND, "%s %s single-step op error %.3e exceeds bound %.3e" % (
            lattice,
            route,
            err,
            SINGLE_STEP_BOUND,
        )
        assert single_step_ok(result, route)
    # sanity: the FP32 GEMM route is far below the BF16 bound (isolates that
    # the measurement is dominated by operand precision, not by the harness)
    fp32 = result["rows"]["gemm_fp32"]["single_step_op_rel_err"]
    assert fp32 < 1.0e-5, "FP32 GEMM op error %.3e not at FP32 roundoff level" % fp32


@pytest.mark.parametrize("lattice,n,steps,tau", _CASES)
def test_conservative_route_long_term_stability(lattice, n, steps, tau):
    """The conservative BF16 route (mass/momentum restore) is long-term
    stable: amplitude tracks the analytic decay, mass is conserved to the
    FP32 level, and the effective viscosity matches the target."""
    result = _result(lattice, n, steps, tau)
    passed, violations = stability_gate(result, "mixed_bf16_conservative")
    assert passed, "conservative route failed stability gate: %s" % "; ".join(violations)
    row = result["rows"]["mixed_bf16_conservative"]
    assert row["finite"]
    # the gate compares against the FP32 GEMM reference route; assert the
    # agreement explicitly so a regression is visible even if the gate is
    # ever widened
    ref_amp = result["rows"]["gemm_fp32"]["amplitude"]
    assert abs(row["amplitude"] - ref_amp) / ref_amp <= 1.0e-2


@pytest.mark.parametrize("lattice,n,steps,tau", _CASES)
def test_plain_mixed_route_is_not_long_term_stable(lattice, n, steps, tau):
    """Characterisation of the known limitation: the plain BF16 route's
    systematic bias cancels the viscous decay, so it FAILS the stability
    gate (amplitude does not decay to the analytic value).  This is a
    documented negative result, not an acceptance of the plain route for
    production use."""
    result = _result(lattice, n, steps, tau)
    passed, violations = stability_gate(result, "mixed_bf16")
    assert not passed, (
        "plain mixed route unexpectedly passed the stability gate; "
        "revisit this characterisation test"
    )
    row = result["rows"]["mixed_bf16"]
    assert row["finite"], "instability must be a bias, not a NaN blow-up"
    # the bias cancels the decay: effective viscosity is far below target
    nu_eff = row.get("effective_viscosity")
    assert nu_eff is not None
    assert nu_eff < 0.5 * result["viscosity"], (
        "plain mixed nu_eff %.5f not far below target %.5f" % (nu_eff, result["viscosity"])
    )
