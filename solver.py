"""D2Q9 equilibrium helper — corrected lattice weights."""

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
