"""Block-structured local refinement (nested, up to eight levels).

Status: **research prototype, not validated for paper results.**  The direct
Poisson solves and the hierarchy algebra are verified; the vorticity wall
condition and the level-to-level time coupling are not.  See ``docs/amr2d.md``.
"""

from .flow import AMRFlow, LevelState, arakawa_jacobian, laplacian  # noqa: F401
from .grid import Block, Hierarchy, make_block  # noqa: F401
from .poisson import (
    psi_channel,
    psi_periodic,
    psi_rect,  # noqa: F401
    velocity_from_psi,
)

__all__ = [
    "Block",
    "Hierarchy",
    "make_block",
    "psi_channel",
    "psi_periodic",
    "psi_rect",
    "velocity_from_psi",
    "AMRFlow",
    "LevelState",
    "arakawa_jacobian",
    "laplacian",
]
