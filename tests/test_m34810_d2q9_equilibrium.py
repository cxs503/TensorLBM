"""Verify the m34810 D2Q9 equilibrium helper against an exact rational reference.

This is the re-opened PR #3659 acceptance test.  The helper lives under
``development/evidence/m34810/solver.py`` (a repository-root ``solver.py``
conflicts with the target repository layout, see the PR review comment), so the
test loads it by explicit path and checks the three AgentBench T2-L1 criteria
with an independent ``fractions.Fraction`` exact-rational reference:

* C-DISTRIBUTION : max_abs_distribution_error  <= 1e-12
* C-DENSITY      : max_density_moment_error    <= 1e-12
* C-MOMENTUM     : max_momentum_moment_error   <= 1e-12

The reference arithmetic is fully independent of the candidate float
implementation (no shared constants, no shared code path).
"""

from __future__ import annotations

import importlib.util
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SOLVER_PATH = REPO / "development/evidence/m34810/solver.py"

# Standard D2Q9 lattice directions (same physical set as the helper).
_DIRECTIONS = (
    (0, 0),
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (1, -1),
)

# Exact rational weights: 4/9, 1/9 x4, 1/36 x4.
_WEIGHTS = (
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


def _load_solver():
    """Load the m34810 helper by explicit path (not on sys.path)."""
    spec = importlib.util.spec_from_file_location("m34810_solver", SOLVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _exact_equilibrium(rho: float, ux: float, uy: float) -> list[Fraction]:
    """Exact-rational D2Q9 equilibrium (independent reference)."""
    rho_f = Fraction(rho)
    ux_f = Fraction(ux)
    uy_f = Fraction(uy)
    speed_squared = ux_f * ux_f + uy_f * uy_f
    pops: list[Fraction] = []
    for w, (cx, cy) in zip(_WEIGHTS, _DIRECTIONS):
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


@pytest.fixture(scope="module")
def solver():
    return _load_solver()


def test_weights_sum_to_one(solver) -> None:
    """The nine weights must sum to exactly 1 (density-moment consistency)."""
    assert len(solver.WEIGHTS) == 9
    assert abs(sum(solver.WEIGHTS) - 1.0) < 1e-15


def test_weights_first_moments_vanish(solver) -> None:
    """sum_i w_i c_i = (0, 0): the lattice is momentum-isotropic."""
    mx = sum(w * cx for w, (cx, _) in zip(solver.WEIGHTS, solver.DIRECTIONS))
    my = sum(w * cy for w, (_, cy) in zip(solver.WEIGHTS, solver.DIRECTIONS))
    assert abs(mx) < 1e-15
    assert abs(my) < 1e-15


def test_equilibrium_returns_nine_populations(solver) -> None:
    """zip(WEIGHTS, DIRECTIONS) must not silently truncate to 8."""
    pops = solver.equilibrium(1.0, 0.05, -0.03)
    assert len(pops) == 9


def test_c_distribution_max_abs_error(solver) -> None:
    """C-DISTRIBUTION: every population matches the exact rational value."""
    worst = 0.0
    for rho, ux, uy in _states():
        got = solver.equilibrium(rho, ux, uy)
        ref = _exact_equilibrium(rho, ux, uy)
        assert len(got) == len(ref) == 9
        for g, r in zip(got, ref):
            worst = max(worst, abs(g - float(r)))
    assert worst <= 1e-12, f"max_abs_distribution_error={worst:.3e} > 1e-12"


def test_c_density_moment_error(solver) -> None:
    """C-DENSITY: sum_i f_i recovers rho to the same tolerance."""
    worst = 0.0
    for rho, ux, uy in _states():
        got = solver.equilibrium(rho, ux, uy)
        ref = _exact_equilibrium(rho, ux, uy)
        density_err = abs(sum(got) - float(sum(ref)))
        worst = max(worst, density_err)
    assert worst <= 1e-12, f"max_density_moment_error={worst:.3e} > 1e-12"


def test_c_momentum_moment_error(solver) -> None:
    """C-MOMENTUM: sum_i f_i c_i recovers rho*u to the same tolerance."""
    worst = 0.0
    for rho, ux, uy in _states():
        got = solver.equilibrium(rho, ux, uy)
        ref = _exact_equilibrium(rho, ux, uy)
        for axis in (0, 1):
            g_mom = sum(g * c[axis] for g, c in zip(got, _DIRECTIONS))
            r_mom = sum(float(r) * c[axis] for r, c in zip(ref, _DIRECTIONS))
            worst = max(worst, abs(g_mom - r_mom))
    assert worst <= 1e-12, f"max_momentum_moment_error={worst:.3e} > 1e-12"


def test_positive_populations_in_lbm_regime(solver) -> None:
    """All populations are positive for |u| <= 0.1 (Ma < 0.1, LBM regime)."""
    for rho, ux, uy in _states():
        for g in solver.equilibrium(rho, ux, uy):
            assert g > 0.0
