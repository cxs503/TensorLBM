"""Verify the ``tensorlbm.d2q9_equilibrium`` pure-Python D2Q9 equilibrium helper.

This is the acceptance test for the re-opened PR #3659 deliverable
(round 3, m34849; round 2 m34835 was never merged).  The helper is a
first-class ``tensorlbm`` module (``src/tensorlbm/d2q9_equilibrium.py``)
rather than a repository-root ``solver.py`` (which conflicts with the
target repository layout, see the round-1 review in
``docs/m34810/report.md``).  The test checks the three
AgentBench T2-L1 criteria with an independent ``fractions.Fraction``
exact-rational reference, cross-validates against the torch-based
``tensorlbm.d2q9.equilibrium``, and locks the public-API export:

* C-DISTRIBUTION : max_abs_distribution_error  <= 1e-12
* C-DENSITY      : max_density_moment_error    <= 1e-12
* C-MOMENTUM     : max_momentum_moment_error   <= 1e-12

The reference arithmetic is fully independent of the candidate float
implementation (no shared constants, no shared code path).
"""

from __future__ import annotations

from fractions import Fraction

import pytest

import tensorlbm
from tensorlbm.d2q9_equilibrium import (
    CS2,
    DIRECTIONS,
    WEIGHTS,
    equilibrium,
    macroscopic,
)

# Exact rational weights: 4/9, 1/9 x4, 1/36 x4 (independent reference).
_REF_WEIGHTS = (
    Fraction(4, 9),
    Fraction(1, 9),
    Fraction(1, 9),
    Fraction(1, 9),
    Fraction(1, 9),
    Fraction(1, 36),
    Fraction(1, 36),
    Fraction(1, 36),
    Fraction(1, 36),
)


def _exact_equilibrium(rho: float, ux: float, uy: float) -> list[Fraction]:
    """Exact-rational D2Q9 equilibrium (independent reference)."""
    rho_f = Fraction(rho)
    ux_f = Fraction(ux)
    uy_f = Fraction(uy)
    speed_squared = ux_f * ux_f + uy_f * uy_f
    pops: list[Fraction] = []
    for w, (cx, cy) in zip(_REF_WEIGHTS, DIRECTIONS):
        cu = ux_f * cx + uy_f * cy
        pops.append(
            w * rho_f * (1 + 3 * cu + Fraction(9, 2) * cu * cu - Fraction(3, 2) * speed_squared)
        )
    return pops


def _states() -> list[tuple[float, float, float]]:
    """75 fixed states: rho in {0.5, 1, 2} x ux,uy in {-0.1..0.1}."""
    return [
        (rho, ux, uy)
        for rho in (0.5, 1.0, 2.0)
        for ux in (-0.1, -0.05, 0.0, 0.05, 0.1)
        for uy in (-0.1, -0.05, 0.0, 0.05, 0.1)
    ]


# ---------------------------------------------------------------------------
# Lattice constants
# ---------------------------------------------------------------------------


def test_weights_sum_to_one() -> None:
    """The nine weights must sum to exactly 1 (density-moment consistency)."""
    assert len(WEIGHTS) == 9
    assert abs(sum(WEIGHTS) - 1.0) < 1e-15


def test_weights_first_moments_vanish() -> None:
    """sum_i w_i c_i = (0, 0): the lattice is momentum-isotropic."""
    mx = sum(w * cx for w, (cx, _) in zip(WEIGHTS, DIRECTIONS))
    my = sum(w * cy for w, (_, cy) in zip(WEIGHTS, DIRECTIONS))
    assert abs(mx) < 1e-15
    assert abs(my) < 1e-15


def test_diagonal_weight_is_1_over_36() -> None:
    """The corrected lattice weights: diagonal directions carry 1/36, not 1/18."""
    for i in (5, 6, 7, 8):
        assert abs(WEIGHTS[i] - 1.0 / 36.0) < 1e-15


def test_cs2_is_one_third() -> None:
    """D2Q9 speed of sound squared is 1/3."""
    assert abs(CS2 - 1.0 / 3.0) < 1e-15


# ---------------------------------------------------------------------------
# Public API export
# ---------------------------------------------------------------------------


def test_public_api_export_resolves() -> None:
    """``tensorlbm.equilibrium_d2q9`` is the pure-Python equilibrium function."""
    assert tensorlbm.equilibrium_d2q9 is equilibrium
    assert "equilibrium_d2q9" in tensorlbm.__all__


def test_module_is_importable_via_package() -> None:
    """``import tensorlbm.d2q9_equilibrium`` reaches the module."""
    import importlib

    mod = importlib.import_module("tensorlbm.d2q9_equilibrium")
    assert mod.equilibrium is equilibrium
    assert mod.macroscopic is macroscopic


# ---------------------------------------------------------------------------
# Equilibrium correctness (T2-L1 criteria)
# ---------------------------------------------------------------------------


def test_equilibrium_returns_nine_populations() -> None:
    """zip(weights, directions) must not silently truncate to 8."""
    pops = equilibrium(1.0, 0.05, -0.03)
    assert len(pops) == 9


def test_c_distribution_max_abs_error() -> None:
    """C-DISTRIBUTION: every population matches the exact rational value."""
    worst = 0.0
    for rho, ux, uy in _states():
        got = equilibrium(rho, ux, uy)
        ref = _exact_equilibrium(rho, ux, uy)
        assert len(got) == len(ref) == 9
        for g, r in zip(got, ref):
            worst = max(worst, abs(g - float(r)))
    assert worst <= 1e-12, f"max_abs_distribution_error={worst:.3e} > 1e-12"


def test_c_density_moment_error() -> None:
    """C-DENSITY: sum_i f_i recovers rho to the same tolerance."""
    worst = 0.0
    for rho, ux, uy in _states():
        got = equilibrium(rho, ux, uy)
        ref = _exact_equilibrium(rho, ux, uy)
        density_err = abs(sum(got) - float(sum(ref)))
        worst = max(worst, density_err)
    assert worst <= 1e-12, f"max_density_moment_error={worst:.3e} > 1e-12"


def test_c_momentum_moment_error() -> None:
    """C-MOMENTUM: sum_i f_i c_i recovers rho*u to the same tolerance."""
    worst = 0.0
    for rho, ux, uy in _states():
        got = equilibrium(rho, ux, uy)
        ref = _exact_equilibrium(rho, ux, uy)
        for axis in (0, 1):
            g_mom = sum(g * c[axis] for g, c in zip(got, DIRECTIONS))
            r_mom = sum(float(r) * c[axis] for r, c in zip(ref, DIRECTIONS))
            worst = max(worst, abs(g_mom - r_mom))
    assert worst <= 1e-12, f"max_momentum_moment_error={worst:.3e} > 1e-12"


def test_positive_populations_in_lbm_regime() -> None:
    """All populations are positive for |u| <= 0.1 (Ma < 0.1, LBM regime)."""
    for rho, ux, uy in _states():
        for g in equilibrium(rho, ux, uy):
            assert g > 0.0


# ---------------------------------------------------------------------------
# Cross-validation against the torch-based d2q9 module
# ---------------------------------------------------------------------------


def test_cross_validation_against_torch_d2q9() -> None:
    """Pure-Python and torch ``equilibrium`` agree to float64 precision."""
    torch_equilibrium = tensorlbm.d2q9.equilibrium
    worst = 0.0
    for rho, ux, uy in _states():
        got = equilibrium(rho, ux, uy)
        ref = torch_equilibrium(
            __import__("torch").tensor(rho, dtype=__import__("torch").float64),
            __import__("torch").tensor(ux, dtype=__import__("torch").float64),
            __import__("torch").tensor(uy, dtype=__import__("torch").float64),
        )
        ref_list = [float(v) for v in ref.flatten()]
        assert len(ref_list) == 9
        for g, r in zip(got, ref_list):
            worst = max(worst, abs(g - r))
    assert worst <= 1e-12, f"torch-vs-pure max error={worst:.3e} > 1e-12"


# ---------------------------------------------------------------------------
# Macroscopic recovery and round-trip
# ---------------------------------------------------------------------------


def test_macroscopic_recovers_input() -> None:
    """``macroscopic(equilibrium(...))`` recovers (rho, ux, uy)."""
    for rho, ux, uy in _states():
        rho_got, ux_got, uy_got = macroscopic(equilibrium(rho, ux, uy))
        assert abs(rho_got - rho) < 1e-12
        assert abs(ux_got - ux) < 1e-12
        assert abs(uy_got - uy) < 1e-12


def test_macroscopic_rejects_wrong_length() -> None:
    """``macroscopic`` validates the population count."""
    with pytest.raises(ValueError, match="expected 9"):
        macroscopic([1.0, 2.0, 3.0])


def test_macroscopic_rejects_zero_density() -> None:
    """``macroscopic`` rejects a zero-total-density population set."""
    with pytest.raises(ValueError, match="zero total density"):
        macroscopic([0.0] * 9)
