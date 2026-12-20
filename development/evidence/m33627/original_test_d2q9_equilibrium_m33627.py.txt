"""Regression checks for the repaired D2Q9 equilibrium helper (m33627).

The reference values are recomputed independently from the analytic D2Q9
equilibrium rather than reusing solver.WEIGHTS/DIRECTIONS.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import solver  # noqa: E402

ANALYTIC_DIRECTIONS = (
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

ANALYTIC_WEIGHTS = (4.0 / 9.0,) + (1.0 / 9.0,) * 4 + (1.0 / 36.0,) * 4

STATES = (
    (1.0, 0.0, 0.0),
    (1.0, 0.1, 0.0),
    (1.0, 0.0, -0.1),
    (1.2, 0.05, 0.03),
    (0.8, -0.07, 0.04),
    (1.05, 0.02, -0.09),
)


def analytic_equilibrium(rho: float, ux: float, uy: float) -> list[float]:
    u2 = ux * ux + uy * uy
    out = []
    for w, (cx, cy) in zip(ANALYTIC_WEIGHTS, ANALYTIC_DIRECTIONS):
        cu = ux * cx + uy * cy
        out.append(w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2))
    return out


def metrics(populations_fn):
    max_dist = 0.0
    max_density = 0.0
    max_momentum = 0.0
    for rho, ux, uy in STATES:
        got = populations_fn(rho, ux, uy)
        ref = analytic_equilibrium(rho, ux, uy)
        assert len(got) == 9
        assert all(math.isfinite(v) for v in got)
        max_dist = max(max_dist, max(abs(a - b) for a, b in zip(got, ref)))
        max_density = max(max_density, abs(sum(got) - rho))
        mx = sum(cx * f for f, (cx, _) in zip(got, ANALYTIC_DIRECTIONS))
        my = sum(cy * f for f, (_, cy) in zip(got, ANALYTIC_DIRECTIONS))
        max_momentum = max(max_momentum, abs(mx - rho * ux), abs(my - rho * uy))
    return max_dist, max_density, max_momentum


def test_repaired_solver_meets_distribution_and_moment_tolerances():
    max_dist, max_density, max_momentum = metrics(solver.equilibrium)
    assert max_dist <= 1e-12, max_dist
    assert max_density <= 1e-12, max_density
    assert max_momentum <= 1e-12, max_momentum


def test_seeded_weight_typo_is_detected():
    """The original defect (diagonal weight 1/18) must fail the criterion."""
    buggy_weights = tuple(
        (1.0 / 18.0 if i == 5 else w) for i, w in enumerate(solver.WEIGHTS)
    )
    buggy_directions = solver.DIRECTIONS

    def buggy(rho, ux, uy):
        u2 = ux * ux + uy * uy
        return [
            w * rho * (1.0 + 3.0 * (ux * cx + uy * cy) + 4.5 * (ux * cx + uy * cy) ** 2 - 1.5 * u2)
            for w, (cx, cy) in zip(buggy_weights, buggy_directions)
        ]

    max_dist, _, _ = metrics(buggy)
    assert max_dist > 1e-12
