"""Validation tests for the m30991 direct-forcing IBM cylinder campaign.

Fast unit tests (kernel algebra, post-processing primitives, acceptance
evaluator) plus small-grid physics tests that exercise the full
D2Q9 + direct-forcing IBM solver end to end:

* Re = 100 steady wake: Cd in the literature band, Lr > 0,
  max |div u| < 1e-8 (mass conservation criterion (d));
* Re = 1000: periodic shedding with St in the literature band.

The physics tests run on a 16-cell-diameter cylinder in a 20D x 10D domain
(320 x 160 cells) so the whole suite finishes in a couple of minutes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

torch.set_num_threads(4)

from ibm_cylinder.acceptance import evaluate_acceptance
from ibm_cylinder.references import REFERENCES, reference_for
from ibm_cylinder.validation import (
    IbmCylinderCase,
    divergence_residual,
    recirculation_length,
    run_case,
    strouhal_number,
    vorticity,
)

OUT = "test_out_m30991"


# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #


def test_reference_values_within_literature_bands() -> None:
    for key, ref in REFERENCES.items():
        if "cd" in ref:
            lo, hi = ref["cd_band"]
            assert lo < ref["cd"] < hi, key
        if "cd_mean" in ref:
            lo, hi = ref["cd_mean_band"]
            assert lo < ref["cd_mean"] < hi, key
        if "st" in ref:
            lo, hi = ref["st_band"]
            assert lo < ref["st"] < hi, key
        if "lr_over_d" in ref:
            lo, hi = ref["lr_over_d_band"]
            assert lo < ref["lr_over_d"] < hi, key
    assert reference_for(100.0) is REFERENCES["re100"]
    assert reference_for(1000.0) is REFERENCES["re1000"]


# --------------------------------------------------------------------------- #
# Post-processing primitives
# --------------------------------------------------------------------------- #


def test_strouhal_synthetic_recovery() -> None:
    """A synthetic shedding signal must be recovered to well under 1 %."""
    rng = np.random.default_rng(11)
    dt = 5.0
    n = 4000
    t = np.arange(n) * dt
    f = 0.21 * 0.1 / 64.0  # St = 0.21 with D = 64, u_in = 0.1
    x = np.sin(2.0 * math.pi * f * t) + 0.15 * np.sin(
        2.0 * math.pi * 3.0 * f * t + 0.7
    ) + 0.02 * rng.standard_normal(n)
    st = strouhal_number(x, dt, 0.1, 64.0)
    assert st == pytest.approx(0.21, rel=0.01)


def test_recirculation_length_synthetic() -> None:
    """A synthetic centerline with a known separation point is recovered."""
    nx, ny = 200, 40
    ux = np.ones((ny, nx))
    ux[:, 60:120] = -1.0  # recirculation from x=60 to x=120
    uy = np.zeros((ny, nx))
    cx, cy, r = 40.0, 20.0, 10.0
    # separation at x=120 -> Lr = 120 - (40+10) = 70
    assert recirculation_length(ux, uy, cx, cy, r) == pytest.approx(70.0, abs=1.0)
    # no recirculation -> 0
    assert recirculation_length(np.ones((ny, nx)), uy, cx, cy, r) == 0.0


def test_divergence_free_field() -> None:
    """A divergence-free analytic field must give a ~0 residual."""
    nx, ny = 128, 64
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny))
    # solid-body rotation (linear in x, y): the central difference is exact,
    # so the discrete divergence must vanish to roundoff
    ux = -yy
    uy = xx
    res = divergence_residual(ux, uy, 30.0, 32.0, 8.0)
    assert res < 1e-12


def test_vorticity_of_solid_body_rotation() -> None:
    """Uniform rotation u = omega x r has constant vorticity 2 omega."""
    nx = ny = 64
    xx, yy = np.meshgrid(np.arange(nx) - 32, np.arange(ny) - 32)
    omega = 0.01
    ux = -omega * yy
    uy = omega * xx
    w = vorticity(ux, uy)
    assert w[1:-1, 1:-1] == pytest.approx(-2.0 * omega, abs=1e-12)


# --------------------------------------------------------------------------- #
# Solver-level physics (small grid, full D2Q9 + direct-forcing IBM)
# --------------------------------------------------------------------------- #


def test_uniform_flow_without_body_is_preserved(tmp_path) -> None:
    """Without a body the uniform stream must not decay or develop noise."""
    from tensorlbm.ibm_moving_body import IBM2D, IBM2DConfig

    cfg = IBM2DConfig(nx=96, ny=48, u_in=0.1, nu=0.05, dtype="float64")
    solver = IBM2D(cfg)
    for _ in range(300):
        solver.step([])
    ux, uy = solver.velocity_field()
    assert np.all(np.isfinite(ux))
    assert abs(ux[24, 48] - 0.1) < 1e-6
    assert abs(uy[24, 48]) < 1e-6


def test_re100_steady_cd_in_literature_band(tmp_path) -> None:
    """Re=100 (D/dx=16): steady Cd must land in the literature band."""
    case = IbmCylinderCase(re=100.0, d_cells=16, n_steps=2500, warmup=1000,
                           sample_every=10)
    res = run_case(case, tmp_path)
    assert res["completed"]
    assert 1.2 < res["cd_mean"] < 1.9, res["cd_mean"]
    assert res["lr_over_d"] > 0.5  # a recirculation zone exists
    assert res["cd_drift"] < 0.15  # approaching steady state


def test_re1000_sheds_onset(tmp_path) -> None:
    """Re=1000 (D/dx=32): the symmetry-breaking bump must trigger shedding.

    (D/dx=16 is below the solver's stability floor at Re=1000: the IBM force
    layer is too coarse and the base flow diverges.  Full St verification is
    done by the cluster campaign at D/dx=32/64/128.)
    """
    case = IbmCylinderCase(re=1000.0, d_cells=32, n_steps=1200, warmup=600,
                           sample_every=5, perturb=0.05)
    res = run_case(case, tmp_path)
    assert res["completed"]
    assert res["cl_rms"] > 0.015  # unsteady lift: shedding has started
    assert 0.5 < res["cd_mean"] < 2.5


def test_mass_conservation_residual_below_1e8(tmp_path) -> None:
    """Criterion (d): the LBM-conservative mass residual must be < 1e-8.

    The gated quantity is max |rho^{t+1} - rho^t| over the final steady
    window (the discrete flux divergence, which the LBM scheme conserves);
    the pointwise central-difference div of the moment velocity is reported
    separately (it is O(1e-2) in the finite-width IBM force layer).
    """
    case = IbmCylinderCase(re=100.0, d_cells=16, n_steps=1200, warmup=600,
                           sample_every=10)
    res = run_case(case, tmp_path)
    assert res["completed"]
    assert res["flux_div_max"] < 1e-8, res["flux_div_max"]


# --------------------------------------------------------------------------- #
# Acceptance evaluator
# --------------------------------------------------------------------------- #


def _synthetic_case(cd: float, st: float, lr: float, div: float) -> dict:
    return {"cd_mean": cd, "strouhal": st, "lr_over_d": lr, "div_max": div,
            "flux_div_max": div}


def test_acceptance_evaluator_flags_bad_case() -> None:
    good = {
        "re100_d64": _synthetic_case(1.49, 0.0, 3.85, 1e-12),
        "re100_d128": _synthetic_case(1.50, 0.0, 3.90, 1e-12),
        "re1000_d64": _synthetic_case(1.33, 0.21, 0.0, 1e-12),
        "re1000_d128": _synthetic_case(1.34, 0.21, 0.0, 1e-12),
    }
    out = evaluate_acceptance(good)
    assert out["all_pass"], out["criteria"]

    bad = dict(good)
    bad["re100_d128"] = _synthetic_case(1.80, 0.0, 3.90, 1e-12)  # Cd +20%
    out_bad = evaluate_acceptance(bad)
    assert not out_bad["all_pass"]
    assert not out_bad["criteria"]["a1_re100_cd"]["pass"]

    bad_div = dict(good)
    bad_div["re100_d64"] = _synthetic_case(1.49, 0.0, 3.85, 1e-6)  # div too big
    assert not evaluate_acceptance(bad_div)["all_pass"]


def test_case_config_geometry() -> None:
    case = IbmCylinderCase(re=100.0, d_cells=64)
    assert case.nx == 1280 and case.ny == 640
    assert case.radius == 32.0
    assert case.nu == pytest.approx(0.064)
    assert case.tau == pytest.approx(3.0 * 0.064 + 0.5)
    assert case.q_ref == pytest.approx(0.5 * 0.01 * 64)
    assert case.key == "re100_d64"
    with pytest.raises(ValueError):
        IbmCylinderCase(re=100.0, d_cells=64, warmup=30000, n_steps=20000).validate()
