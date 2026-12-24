"""Block-structured local refinement in two dimensions, up to eight levels.

Node-centred convention, matching :mod:`tensorlbm.amr2d.poisson`: a block owns
``nx * ny`` *interior* nodes with spacing ``h``; the ring of values half a cell
outside the block is the boundary data and is produced by the level above.  The
stream function, the vorticity and both velocity components all live on the same
nodes, which is what makes the block solve a single transform and the coupling
a single interpolation.

The hierarchy is *nested*: level ``l`` owns one rectangular block and block
``l+1`` sits inside block ``l`` with at least three fine cells of buffer.  With a
refinement factor of two that buffer guarantees that no fine block ever needs a
halo value from outside its parent's interior, so the 2:1 rule holds by
construction and no neighbour-neighbour communication is required.

``prolong``
    coarse -> fine.  Fine nodes at even offsets coincide with parent nodes and
    are copied; odd offsets fall halfway and are the arithmetic mean.  Exact for
    linear data, which is what keeps a smooth solution from kinking at a level
    boundary.

``restrict``
    fine -> coarse, the mean of the four fine nodes nearest each coarse node.
    Conservative for a cell average and the only place the fine solution feeds
    back.

Index conventions
-----------------
``Block.i0``/``j0`` are indices in the level grid: node ``(i, j)`` of the block
sits at ``((i0 + i) h, (j0 + j) h)``.  Origins are snapped to even indices so
that every fine node that is needed as a halo coincides either with a parent
node (even) or with a parent midpoint (odd).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class Block:
    level: int
    i0: int
    j0: int
    nx: int
    ny: int

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.ny, self.nx)

    def x0(self, dx: float) -> float:
        return self.i0 * dx

    def y0(self, dx: float) -> float:
        return self.j0 * dx

    def x1(self, dx: float) -> float:
        return (self.i0 + self.nx - 1) * dx

    def y1(self, dx: float) -> float:
        return (self.j0 + self.ny - 1) * dx


class Hierarchy:
    def __init__(self, blocks: List[Block], dx0: float,
                 domain: Tuple[float, float, float, float]):
        self.blocks = list(blocks)
        self.dx0 = float(dx0)
        self.domain = tuple(domain)
        self.nlevels = len(blocks)
        for l, b in enumerate(self.blocks):
            if b.level != l:
                raise ValueError(f"block {l} carries level {b.level}")
        self._check_alignment()
        self._check_nesting()

    # ------------------------------------------------------------------ basics
    def dx(self, l: int) -> float:
        return self.dx0 / 2.0 ** l

    def block(self, l: int) -> Block:
        return self.blocks[l]

    def shape(self, l: int) -> Tuple[int, int]:
        return self.blocks[l].shape

    def coords(self, l: int) -> Tuple[np.ndarray, np.ndarray]:
        b, h = self.blocks[l], self.dx(l)
        return (b.i0 + np.arange(b.nx)) * h, (b.j0 + np.arange(b.ny)) * h

    def halo_coords(self, l: int) -> Tuple[np.ndarray, np.ndarray]:
        b, h = self.blocks[l], self.dx(l)
        return (b.i0 - 1 + np.arange(b.nx + 2)) * h, (b.j0 - 1 + np.arange(b.ny + 2)) * h

    def levels_cells(self) -> List[int]:
        return [b.nx * b.ny for b in self.blocks]

    def total_cells(self) -> int:
        return int(sum(self.levels_cells()))

    def finest_resolution(self) -> float:
        return 2.0 ** (self.nlevels - 1)

    # ------------------------------------------------------------- validation
    def _check_alignment(self) -> None:
        for l in range(1, self.nlevels):
            b = self.blocks[l]
            if b.i0 % 2 or b.j0 % 2:
                raise ValueError(f"block {l} origin {(b.i0, b.j0)} is odd; it must "
                                 "coincide with parent nodes")

    def _check_nesting(self) -> None:
        for l in range(1, self.nlevels):
            a, b = self.blocks[l - 1], self.blocks[l]
            ha, hb = self.dx(l - 1), self.dx(l)
            # child halo nodes, in parent index space
            px0 = (b.i0 - 1) / 2.0 - a.i0
            px1 = (b.i0 + b.nx) / 2.0 - a.i0
            py0 = (b.j0 - 1) / 2.0 - a.j0
            py1 = (b.j0 + b.ny) / 2.0 - a.j0
            buf = 1.0
            if (px0 < buf or py0 < buf or px1 > a.nx - 1 - buf
                    or py1 > a.ny - 1 - buf):
                raise ValueError(
                    f"block {l} halo leaves block {l-1}: child needs parent "
                    f"indices x[{px0:.2f},{px1:.2f}] y[{py0:.2f},{py1:.2f}] "
                    f"parent {a.nx}x{a.ny}")

    # ------------------------------------------------------------ interpolation
    def prolong(self, l: int, coarse_field: np.ndarray, pad: int = 1) -> np.ndarray:
        """Halo-extended fine field ``(ny+2 pad, nx+2 pad)`` from the parent."""
        bp, bf = self.blocks[l - 1], self.blocks[l]
        qx = np.arange(bf.i0 - pad, bf.i0 + bf.nx + pad) / 2.0 - bp.i0
        qy = np.arange(bf.j0 - pad, bf.j0 + bf.ny + pad) / 2.0 - bp.j0
        ix = np.floor(qx).astype(int)
        iy = np.floor(qy).astype(int)
        tx = qx - ix
        ty = qy - iy
        ix = np.clip(ix, 0, bp.nx - 2)
        iy = np.clip(iy, 0, bp.ny - 2)
        f = coarse_field
        v00 = f[np.ix_(iy, ix)]
        v01 = f[np.ix_(iy, ix + 1)]
        v10 = f[np.ix_(iy + 1, ix)]
        v11 = f[np.ix_(iy + 1, ix + 1)]
        wx = tx[None, :]
        wy = ty[:, None]
        return ((1 - wx) * (1 - wy) * v00 + wx * (1 - wy) * v01
                + (1 - wx) * wy * v10 + wx * wy * v11)

    def restrict(self, l: int, fine_halo: np.ndarray,
                 coarse: np.ndarray) -> Tuple[np.ndarray, Tuple[slice, slice]]:
        """Full-weighting restriction of the fine block onto its parent.

        ``fine_halo`` is halo-extended ``(ny+2, nx+2)``; the weights are
        ``(1/4, 1/2, 1/4)`` applied along each axis, evaluated at the fine nodes
        that coincide with parent nodes.  The halo makes the restriction valid on
        the edge of the fine block too, so the parent gets a value on every
        covered node.
        """
        bp, bf = self.blocks[l - 1], self.blocks[l]
        if bf.i0 % 2 or bf.j0 % 2:
            raise ValueError("fine block is not aligned to parent nodes")
        ox = bf.i0 // 2 - bp.i0
        oy = bf.j0 // 2 - bp.j0
        f = fine_halo
        fx = 0.25 * f[:, :-2] + 0.5 * f[:, 1:-1] + 0.25 * f[:, 2:]
        fxy = 0.25 * fx[:-2, :] + 0.5 * fx[1:-1, :] + 0.25 * fx[2:, :]
        # fine offset k lives at halo index k+1; coarse coverage uses even k
        ncy, ncx = (bf.ny + 1) // 2, (bf.nx + 1) // 2
        avg = fxy[1::2, 1::2]
        if avg.shape[0] < ncy or avg.shape[1] < ncx:
            avg = np.pad(avg, ((0, max(0, ncy - avg.shape[0])),
                               (0, max(0, ncx - avg.shape[1]))), mode="edge")
        avg = avg[:ncy, :ncx]
        ny_c, nx_c = avg.shape
        ys = slice(oy, oy + ny_c)
        xs = slice(ox, ox + nx_c)
        coarse[ys, xs] = avg
        return coarse, (ys, xs)

    # ---------------------------------------------------------------- geometry
    def mask(self, l: int, inside) -> np.ndarray:
        x, y = self.coords(l)
        return inside(x[None, :], y[:, None])

    def halo_mask(self, l: int, inside) -> np.ndarray:
        x, y = self.halo_coords(l)
        return inside(x[None, :], y[:, None])

    def level_of_coarse_cells(self) -> np.ndarray:
        """Finest level that covers each level-0 node, as an image."""
        b0 = self.blocks[0]
        out = np.zeros(b0.shape, dtype=int)
        for l in range(1, self.nlevels):
            b = self.blocks[l]
            ys = slice(b.j0 // 2 ** l - b0.j0, (b.j0 + b.ny - 1) // 2 ** l + 1 - b0.j0)
            xs = slice(b.i0 // 2 ** l - b0.i0, (b.i0 + b.nx - 1) // 2 ** l + 1 - b0.i0)
            out[ys, xs] = l
        return out


def make_block(level: int, xc: float, yc: float, width: float, height: float,
               dx: float) -> Block:
    """Block covering ``width x height`` around ``(xc, yc)``, snapped to nodes."""
    nx = max(4, int(round(width / dx)) | 1)
    ny = max(4, int(round(height / dx)) | 1)
    i0 = int(round(xc / dx - 0.5 * (nx - 1)))
    j0 = int(round(yc / dx - 0.5 * (ny - 1)))
    if level > 0:
        i0 -= i0 % 2
        j0 -= j0 % 2
    return Block(level, i0, j0, nx, ny)
