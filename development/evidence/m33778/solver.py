"""D2Q9 equilibrium helper (repaired: diagonal lattice weights are 1/36)."""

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
    """Return the nine D2Q9 equilibrium populations."""
    speed_squared = ux * ux + uy * uy
    populations: list[float] = []
    for weight, (cx, cy) in zip(WEIGHTS, DIRECTIONS):
        cu = ux * cx + uy * cy
        populations.append(
            weight * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * speed_squared)
        )
    return populations
