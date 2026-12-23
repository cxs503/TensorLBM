"""Pure-Python D2Q9 equilibrium distribution helper.

Standalone, dependency-free reference implementation of the D2Q9 lattice
Boltzmann equilibrium distribution.  Given a density ``rho`` and a velocity
``(ux, uy)`` it returns the nine equilibrium populations

    f_i = w_i * rho * [1 + 3 (c_i . u) + 4.5 (c_i . u)^2 - 1.5 |u|^2]

with the standard D2Q9 weight set ``4/9, 1/9 x4, 1/36 x4`` (diagonal
directions carry ``1/36``, not ``1/18``).  The weight table sums to exactly
``1`` and its first moments vanish, so the density and momentum moments of the
returned populations match the inputs to machine precision.

This module is the matured, mergeable form of the re-opened PR #3659
deliverable (original head ``agent/m33772``, commit ``04652d3e``).  The
original repository-root ``solver.py`` was closed because it conflicts with
``docs/architecture/target_repository_layout.md`` and the ``src/tensorlbm``
sole-source boundary; the round-1 evidence artifact is preserved under
``development/evidence/m34810/``.  This module lives inside the sole-source
boundary and is exported through the public ``tensorlbm`` API as
``tensorlbm.d2q9_equilibrium``.
"""

from __future__ import annotations

from typing import Sequence

# D2Q9 lattice directions (cx, cy) in the standard order: rest, then the four
# cardinal directions (E, N, W, S), then the four diagonal directions (NE, NW,
# SW, SE).
DIRECTIONS: tuple[tuple[int, int], ...] = (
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

# Standard D2Q9 weights: rest 4/9, cardinal 1/9 each, diagonal 1/36 each.
# The diagonal directions carry 1/36 (not 1/18); the table sums to exactly 1.
WEIGHTS: tuple[float, ...] = (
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

# Speed of sound squared for D2Q9: c_s^2 = 1/3.
CS2: float = 1.0 / 3.0


def equilibrium(rho: float, ux: float, uy: float) -> list[float]:
    """Return the nine D2Q9 equilibrium populations.

    Analytic formula:
        f_i = w_i * rho * [1 + 3*(c_i·u) + 4.5*(c_i·u)^2 - 1.5*|u|^2]

    Parameters
    ----------
    rho : float
        Macroscopic density.
    ux, uy : float
        Macroscopic velocity components.

    Returns
    -------
    list[float]
        The nine equilibrium populations in the same order as
        :data:`DIRECTIONS`.
    """
    speed_squared = ux * ux + uy * uy
    populations: list[float] = []
    for weight, (cx, cy) in zip(WEIGHTS, DIRECTIONS):
        cu = ux * cx + uy * cy
        populations.append(
            weight * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * speed_squared)
        )
    return populations


def macroscopic(f: Sequence[float]) -> tuple[float, float, float]:
    """Recover density and velocity from the nine D2Q9 populations.

    rho = sum_i f_i
    ux  = (sum_i f_i c_ix) / rho
    uy  = (sum_i f_i c_iy) / rho

    Parameters
    ----------
    f : Sequence[float]
        The nine populations in the same order as :data:`DIRECTIONS`.

    Returns
    -------
    tuple[float, float, float]
        The recovered ``(rho, ux, uy)``.
    """
    if len(f) != 9:
        raise ValueError(f"expected 9 populations, got {len(f)}")
    rho = sum(f)
    if rho == 0.0:
        raise ValueError("cannot recover velocity from zero total density")
    ux = sum(pop * cx for pop, (cx, _) in zip(f, DIRECTIONS)) / rho
    uy = sum(pop * cy for pop, (_, cy) in zip(f, DIRECTIONS)) / rho
    return rho, ux, uy


__all__ = ["DIRECTIONS", "WEIGHTS", "CS2", "equilibrium", "macroscopic"]
