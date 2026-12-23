"""D2Q9 equilibrium helper — corrected lattice weights.

Standalone, dependency-free reference implementation of the D2Q9 lattice
Boltzmann equilibrium distribution.  Given a density ``rho`` and a velocity
``(ux, uy)`` it returns the nine equilibrium populations

    f_i = w_i * rho * [1 + 3 (c_i . u) + 4.5 (c_i . u)^2 - 1.5 |u|^2]

with the standard D2Q9 weight set ``4/9, 1/9 x4, 1/36 x4`` (diagonal
directions carry ``1/36``, not ``1/18``).  The weight table sums to exactly
``1`` and its first moments vanish, so the density and momentum moments of the
returned populations match the inputs to machine precision.

This is the re-opened PR #3659 deliverable (original head ``agent/m33772``,
commit ``04652d3e``).  It is preserved as a mission evidence artifact under
``development/evidence/m34810/`` because a repository-root ``solver.py``
conflicts with ``docs/architecture/target_repository_layout.md`` and the
``src/tensorlbm`` sole-source boundary (see the PR review comment).
"""

from __future__ import annotations

DIRECTIONS = (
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

WEIGHTS = (
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
)


def equilibrium(rho: float, ux: float, uy: float) -> list[float]:
    """Return the nine D2Q9 equilibrium populations.

    Analytic formula:
        f_i = w_i * rho * [1 + 3*(c_i·u) + 4.5*(c_i·u)^2 - 1.5*|u|^2]
    """
    speed_squared = ux * ux + uy * uy
    populations: list[float] = []
    for weight, (cx, cy) in zip(WEIGHTS, DIRECTIONS):
        cu = ux * cx + uy * cy
        populations.append(
            weight * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * speed_squared)
        )
    return populations
