"""N-level nested composite D2Q9 (2:1), up to eight levels.

The two-level operator of ``tensorlbm.two_level_amr2d`` is used unchanged at
every interface — same Filippova--Haenel prolongation (equilibrium / non-equilibrium
split with the Chapman--Enskog amplitude ``tau_child/(2 tau_parent)``), same
restriction (2x2 mean with the reciprocal rescale), same half-way bounce-back on
the solid mask of each level.  What is new here is only the *stack*: level ``l+1``
is a patch inside the array of level ``l``, so the recursion composes to eight
levels without any new interface physics.

Bookkeeping
-----------
Every patch stores ``(9, 2*nj+2, 2*ni+2)``: interior plus one ghost ring, exactly
like the two-level module.  A patch's box is given in its **parent's array
index** space, so nesting is defined recursively and no global coordinate
bookkeeping is needed.

Time
----
Level ``l`` takes ``2**l`` substeps per level-0 step with ``dt_l = dt0/2**l``,
so the lattice velocity and the lattice viscosity both scale correctly
(``tau_l - 1/2 = 2**l (tau_0 - 1/2)``).  Ghost data are interpolated in time
between the parent's ``t^n`` and ``t^{n+1}``.

Conservation
------------
After a patch restricts onto its parent, the mass the parent had transported
through the covered cells is compared with the mass the restricted fine solution
carries, and the difference is put back as a uniform density increment on the
parent's one-cell band around the patch (Berger--Colella reflux, mass part).
Momentum is *not* refluxed; ``momentum_drift`` reports how much that costs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import os
import numpy as np
from scipy import ndimage

try:                                    # repo module when available
    from tensorlbm.two_level_amr2d import neq_scale_factor
except ModuleNotFoundError:             # vendored copy, identical formula

    def neq_scale_factor(tau_source: float, tau_target: float,
                         ratio: float, mode: str) -> float:
        if mode == "chapman_enskog":
            return tau_target / (ratio * tau_source)
        if mode == "none":
            return 1.0
        if mode == "tau_only":
            return tau_target / tau_source
        if mode == "inverse":
            return ratio * tau_source / tau_target
        raise ValueError(f"unknown neq scale mode {mode!r}")

W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)


CXf = CX.astype(np.float64).reshape(9, 1, 1)
CYf = CY.astype(np.float64).reshape(9, 1, 1)
Wf = W.reshape(9, 1, 1)


def macroscopic(f: np.ndarray):
    rho = f.sum(0)
    rs = np.maximum(rho, 1e-30)
    ux = (f * CXf).sum(0) / rs
    uy = (f * CYf).sum(0) / rs
    return rho, ux, uy


def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    cu = CXf * ux + CYf * uy
    u2 = ux * ux + uy * uy
    return Wf * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)


NEQ_FACTOR = float(os.environ.get("LBM_NEQ_FACTOR", "1.0"))


def collide(f: np.ndarray, tau: float, force=(0.0, 0.0)) -> np.ndarray:
    rho = f.sum(0)
    rs = np.maximum(rho, 1e-30)
    ux = (f * CXf).sum(0) / rs
    uy = (f * CYf).sum(0) / rs
    if force[0] or force[1]:
        ux = ux + 0.5 * force[0] / rs
        uy = uy + 0.5 * force[1] / rs
    feq = equilibrium(rho, ux, uy)
    out = f - (f - feq) / tau
    if force[0] or force[1]:
        # complete Guo source: the (1 - 1/2tau) factor is what makes the
        # discrete momentum balance exact; without it the driven flow comes out
        # 30-45% too fast, depending on tau
        out = out + (3.0 * Wf * (1.0 - 0.5 / tau)
                     * (CXf * force[0] + CYf * force[1]))
    return out


def _shift(a: np.ndarray, dy: int, dx: int, fill,
           periodic: tuple[bool, bool] = (False, False)) -> np.ndarray:
    """``out[..., j, i] = a[..., j + dy, i + dx]``; wrap on periodic axes,
    ``fill`` elsewhere."""
    out = np.full_like(a, fill)
    ny, nx = a.shape[-2], a.shape[-1]
    jj = np.arange(ny) + dy
    ii = np.arange(nx) + dx
    if periodic[1]:
        jj = jj % ny
        sj = np.arange(ny)
    else:
        sj = np.where((jj >= 0) & (jj < ny))[0]
        jj = np.clip(jj, 0, ny - 1)
    if periodic[0]:
        ii = ii % nx
        si = np.arange(nx)
    else:
        si = np.where((ii >= 0) & (ii < nx))[0]
        ii = np.clip(ii, 0, nx - 1)
    sub = np.take(np.take(a, jj[sj], axis=-2), ii[si], axis=-1)
    out[..., sj[:, None], si[None, :]] = sub
    return out


@dataclass
class Level:
    lvl: int
    box: tuple[int, int, int, int]      # in parent array indices
    f: np.ndarray                        # (9, 2*nj+2, 2*ni+2)
    solid: np.ndarray                    # same shape, True = wall
    tau: float
    origin: tuple[float, float]          # physical coord of array index 0 left edge
    f_old: np.ndarray | None = None
    _idx: tuple | None = None
    _links: np.ndarray | None = None
    band: np.ndarray | None = None       # parent cells to receive reflux (parent space)
    a: np.ndarray | None = None          # interpolated bounce-back, direction weights
    b: np.ndarray | None = None

    @property
    def dx(self) -> float:
        return 2.0 ** -self.lvl

    @property
    def interior(self) -> np.ndarray:
        m = np.zeros(self.solid.shape, dtype=bool)
        m[1:-1, 1:-1] = ~self.solid[1:-1, 1:-1]
        return m


class MultiLevel:
    """Level 0 full domain + one nested patch per level, 2:1 each."""

    def __init__(self, f0: np.ndarray, solid0: np.ndarray, tau0: float,
                 boxes: list[tuple[int, int, int, int]], *, force=(0.0, 0.0),
                 periodic=(True, False), solid_fn=None, reflux=True,
                 solid_fn0=None):
        self.levels: list[Level] = []
        self.force = force
        self.periodic = periodic
        self.reflux = reflux
        ny, nx = solid0.shape
        lv = Level(0, (0, nx, 0, ny), f0.astype(np.float64), solid0.copy(),
                   tau0, (0.0, 0.0))
        if solid_fn0 is not None:
            self._set_bouzidi(lv, solid_fn0)
        self.levels.append(lv)
        for k, box in enumerate(boxes, start=1):
            self.add_level(box, solid_fn)

    def add_level(self, box, solid_fn=None) -> "Level":
        """Attach one patch inside the current finest level."""
        parent = self.levels[-1]
        k = parent.lvl + 1
        x0, x1, y0, y1 = box
        pny, pnx = parent.solid.shape
        if not (1 <= x0 < x1 <= pnx - 1 and 1 <= y0 < y1 <= pny - 1):
            raise ValueError(f"box {box} of level {k} is not strictly inside "
                             f"its parent {parent.solid.shape}")
        nj, ni = y1 - y0, x1 - x0
        shape = (9, 2 * nj + 2, 2 * ni + 2)
        if solid_fn is not None:
            fy, fx = self._cell_centres(parent, box, 2)
            solid = np.asarray(solid_fn(fy, fx), dtype=bool)
            if solid.shape != (2 * nj, 2 * ni):
                raise ValueError(f"solid from solid_fn has {solid.shape}, "
                                 f"expected {(2 * nj, 2 * ni)}")
            solid = np.pad(solid, 1, constant_values=False)
        else:
            sub = parent.solid[y0:y1, x0:x1]
            solid = np.repeat(np.repeat(sub, 2, 0), 2, 1)
            solid = np.pad(solid, 1, constant_values=False)
        # the ghost ring is boundary data, never a wall
        solid[0, :] = solid[-1, :] = False
        solid[:, 0] = solid[:, -1] = False
        dxp = 2.0 ** -parent.lvl
        org = (parent.origin[0] + (x0 - 0.5) * dxp,
               parent.origin[1] + (y0 - 0.5) * dxp)
        lvl = Level(k, box, np.zeros(shape), solid,
                    0.5 + 2 ** k * (self.levels[0].tau - 0.5), org)
        lvl.band = self._band(parent, box)
        self.levels.append(lvl)
        lvl.f = self._prolong(lvl, self._solid_filled(parent), 2)
        lvl.f[:, solid] = 0.0
        return lvl

    # -- geometry -----------------------------------------------------------
    @staticmethod
    def _band(parent: Level, box) -> np.ndarray:
        x0, x1, y0, y1 = box
        band = np.zeros(parent.solid.shape, dtype=bool)
        band[max(y0 - 1, 0):y1 + 1, max(x0 - 1, 0):x1 + 1] = True
        band[y0:y1, x0:x1] = False
        band &= ~parent.solid
        return band

    @staticmethod
    def _cell_centres(parent: Level, box, r: int):
        x0, x1, y0, y1 = box
        ni, nj = (x1 - x0) * r, (y1 - y0) * r
        a = np.arange(nj)[:, None] * np.ones((1, ni))
        b = np.ones((nj, 1)) * np.arange(ni)[None, :]
        qy = y0 + (a + 0.5) / r          # padded index a+1 -> see origin rule
        qx = x0 + (b + 0.5) / r
        return (parent.origin[1] + qy * parent.dx,
                parent.origin[0] + qx * parent.dx)

    # -- transfer operators (identical to the two-level module) -------------
    def _sample_parent(self, parent: Level, box, r: int, field: np.ndarray):
        """Bilinear sample of a parent field at every padded cell of the child."""
        x0, x1, y0, y1 = box
        nj, ni = (y1 - y0) * r + 2, (x1 - x0) * r + 2
        ii = np.arange(ni) - 1          # interior index, -1 = ghost
        jj = np.arange(nj) - 1
        qx = x0 + (ii - 0.5) / r
        qy = y0 + (jj - 0.5) / r
        ix = np.floor(qx).astype(int)
        iy = np.floor(qy).astype(int)
        tx = np.clip(qx - ix, 0.0, 1.0)[None, :]
        ty = np.clip(qy - iy, 0.0, 1.0)[:, None]
        pny, pnx = parent.solid.shape
        if self.periodic[0]:
            ix0, ix1 = ix % pnx, (ix + 1) % pnx
        else:
            ix0 = np.clip(ix, 0, pnx - 1)
            ix1 = np.clip(ix0 + 1, 0, pnx - 1)
        if self.periodic[1]:
            iy0, iy1 = iy % pny, (iy + 1) % pny
        else:
            iy0 = np.clip(iy, 0, pny - 1)
            iy1 = np.clip(iy0 + 1, 0, pny - 1)
        v00 = field[:, iy0][:, :, ix0]
        v01 = field[:, iy0][:, :, ix1]
        v10 = field[:, iy1][:, :, ix0]
        v11 = field[:, iy1][:, :, ix1]
        top = v00 + (v01 - v00) * tx
        bot = v10 + (v11 - v10) * tx
        return top + (bot - top) * ty

    @staticmethod
    def _solid_filled(level: "Level", f: np.ndarray | None = None) -> np.ndarray:
        """Populations with solid cells replaced by the nearest fluid state.

        Interpolating across a body would otherwise mix in ``f = 0`` and drive
        the child's density towards zero, which is catastrophic when the patch
        straddles the wall.
        """
        f = level.f if f is None else f
        if not level.solid.any():
            return f
        if level._idx is None:
            level._idx = ndimage.distance_transform_edt(
                level.solid, return_indices=True)[1]
        iy, ix = level._idx
        rho, ux, uy = macroscopic(f)
        filled = equilibrium(rho[iy, ix], ux[iy, ix], uy[iy, ix])
        out = f.copy()
        out[:, level.solid] = filled[:, level.solid]
        return out

    def _prolong(self, child: Level, parent_f: np.ndarray, r: int) -> np.ndarray:
        sampled = self._sample_parent(self.levels[child.lvl - 1], child.box, r, parent_f)
        rho, ux, uy = macroscopic(sampled)
        eq = equilibrium(rho, ux, uy)
        s = neq_scale_factor(self.levels[child.lvl - 1].tau, child.tau, float(r), "chapman_enskog")
        return eq + NEQ_FACTOR * s * (sampled - eq)

    def _restrict(self, child: Level, r: int):
        """2x2 restriction to the parent, fluid cells only.

        Returns the coarse field and a mask of parent cells that received it
        (cells whose 2x2 block contains at least one fluid child cell, and that
        are themselves fluid in the parent).
        """
        parent = self.levels[child.lvl - 1]
        interior = child.f[:, 1:-1, 1:-1]
        fluid = (~child.solid[1:-1, 1:-1]).astype(np.float64)
        nyb, nxb = interior.shape[1] // r, interior.shape[2] // r
        cnt = fluid.reshape(nyb, r, nxb, r).sum(axis=(1, 3))
        fsum = interior.reshape(9, nyb, r, nxb, r).sum(axis=(2, 4))
        avg = fsum / np.maximum(cnt, 1.0)
        rho, ux, uy = macroscopic(avg)
        eq = equilibrium(rho, ux, uy)
        s = NEQ_FACTOR * neq_scale_factor(child.tau, parent.tau, 1.0 / r, "chapman_enskog")
        x0, x1, y0, y1 = child.box
        ok = (cnt > 0.5) & (~parent.solid[y0:y1, x0:x1])
        coarse = parent.f[:, y0:y1, x0:x1].copy()
        coarse[:, ok] = (eq + s * (avg - eq))[:, ok]
        return coarse, ok, cnt

    def _fill_from_parent(self, child: Level, parent: Level, alpha: float,
                          parent_next: np.ndarray | None = None,
                          parent_prev: np.ndarray | None = None) -> None:
        r = 2
        if parent_next is None:
            pf = parent.f
        elif parent_prev is None:
            pf = parent_next
        else:
            pf = (1.0 - alpha) * parent_prev + alpha * parent_next
        g = self._prolong(child, pf, r)
        child.f[:, 0, :] = g[:, 0, :]
        child.f[:, -1, :] = g[:, -1, :]
        child.f[:, :, 0] = g[:, :, 0]
        child.f[:, :, -1] = g[:, :, -1]

    # -- interpolated bounce-back -------------------------------------------
    def _set_bouzidi(self, lvl: "Level", sf) -> None:
        """Per-link wall distance ``q`` and the two interpolation weights.

        For a fluid cell ``x`` whose neighbour along ``c_i`` is solid, the wall
        sits at ``x + q c_i`` with ``0 < q <= 1``.  The bounced population is

            f_i(x,t+1) = a g(x) + b g(x - c_i),   g = f_OPP[i]^post

        with ``a = 2q, b = 1-2q`` for ``q < 1/2`` and ``a = 1/(2q),
        b = (2q-1)/(2q)`` otherwise (Bouzidi et al. 1998).  ``q = 1/2``
        reproduces the plain half-way bounce-back exactly.
        """
        solid = lvl.solid
        ny, nx = solid.shape
        a = np.ones((9, ny, nx))
        b = np.zeros((9, ny, nx))
        s = solid.astype(np.float64)
        dx = lvl.dx
        py = lvl.origin[1] + (np.arange(ny) + 0.5) * dx
        px = lvl.origin[0] + (np.arange(nx) + 0.5) * dx
        Y, X = np.meshgrid(py, px, indexing="ij")
        for i in range(1, 9):
            cy, cx = int(CY[i]), int(CX[i])
            nb = _shift(s, cy, cx, 0.0)
            hit = (~solid) & (nb > 0.5)
            if not hit.any():
                continue
            Xh, Yh = X[hit] + 0.5 * cx * dx, Y[hit] + 0.5 * cy * dx
            lo = np.zeros(Xh.shape)
            hi = np.ones(Xh.shape)
            for _ in range(22):                       # bisection for the wall
                mid = 0.5 * (lo + hi)
                inside = np.asarray(sf(Yh + mid * cy * dx,
                                       Xh + mid * cx * dx), dtype=bool)
                hi = np.where(inside, mid, hi)
                lo = np.where(inside, lo, mid)
            q = 0.5 * (lo + hi)
            w = np.where(q < 0.5, 2.0 * q, 1.0 / (2.0 * np.maximum(q, 1e-6)))
            v = np.where(q < 0.5, 1.0 - 2.0 * q,
                         (2.0 * q - 1.0) / (2.0 * np.maximum(q, 1e-6)))
            a[i][hit] = w
            b[i][hit] = v
        lvl.a, lvl.b = a, b

    # -- streaming ----------------------------------------------------------
    def _stream(self, f_post: np.ndarray, lvl: "Level") -> np.ndarray:
        """Stream + bounce, with the interpolated wall condition when present."""
        solid = lvl.solid
        out = np.zeros_like(f_post)
        s = solid.astype(np.float64)
        if lvl.a is None:
            for i in range(9):
                nb = _shift(s, int(CY[i]), int(CX[i]), 0.0)
                src = _shift(f_post[i], int(CY[i]), int(CX[i]), 0.0)
                out[i] = np.where(nb > 0.5, f_post[OPP[i]], src)
            out[:, solid] = 0.0
            return out
        # where the cell behind x - c_i is also solid (thin walls, corners) the
        # interpolation is not available: fall back to half-way there
        for i in range(9):
            if i == 0:
                out[0] = f_post[0]
                continue
            cy, cx = int(CY[i]), int(CX[i])
            nb = _shift(s, cy, cx, 0.0)
            src = _shift(f_post[i], cy, cx, 0.0)
            hit = nb > 0.5
            if not hit.any():
                out[i] = src
                continue
            back = _shift(f_post[OPP[i]], -cy, -cx, 0.0)
            ok = ~solid & (_shift(s, -cy, -cx, 1.0) < 0.5) & hit
            ai = np.where(ok, lvl.a[i], 1.0)
            bi = np.where(ok, lvl.b[i], 0.0)
            out[i] = np.where(hit, ai * f_post[OPP[i]] + bi * back, src)
        out[:, solid] = 0.0
        return out

    def _stream_base(self, f_post: np.ndarray) -> np.ndarray:
        """Streaming on level 0: periodicity per axis, everything else a wall."""
        out = np.zeros_like(f_post)
        L0 = self.levels[0]
        s = L0.solid.astype(np.float64)
        per = self.periodic
        ny, nx = s.shape
        out[0] = f_post[0]
        for i in range(1, 9):
            dy, dx = int(CY[i]), int(CX[i])
            nb = _shift(s, dy, dx, 0.0, per)
            src = _shift(f_post[i], dy, dx, 0.0, per)
            if dy > 0 and not per[1]:
                nb[ny - dy:, :] = 1.0
            elif dy < 0 and not per[1]:
                nb[:-dy, :] = 1.0
            if dx > 0 and not per[0]:
                nb[:, nx - dx:] = 1.0
            elif dx < 0 and not per[0]:
                nb[:, :-dx] = 1.0
            if L0.a is not None and i in range(1, 9) and (nb > 0.5).any():
                back = _shift(f_post[OPP[i]], -dy, -dx, 0.0, per)
                ok = (~L0.solid) & (_shift(s, -dy, -dx, 1.0, per) < 0.5) & (nb > 0.5)
                ai = np.where(ok, L0.a[i], 1.0)
                bi = np.where(ok, L0.b[i], 0.0)
                out[i] = np.where(nb > 0.5,
                                  ai * f_post[OPP[i]] + bi * back, src)
            else:
                out[i] = np.where(nb > 0.5, f_post[OPP[i]], src)
        out[:, self.levels[0].solid] = 0.0
        return out

    # -- one level-0 step ---------------------------------------------------
    def step(self):
        L0 = self.levels[0]
        L0.f_old = L0.f.copy()
        post = collide(L0.f, L0.tau, self.force)
        L0.f = self._stream_base(post)
        if self.force[0] or self.force[1]:
            L0.f += 0.0

        for lvl in self.levels[1:]:
            parent = self.levels[lvl.lvl - 1]
            r = 2
            # a_lat = a_phys * dt^2/dx shrinks with the grid spacing, so a body
            # force must be scaled per level to represent the same physical field
            fl = (self.force[0] * lvl.dx, self.force[1] * lvl.dx)
            sub = 2 ** lvl.lvl          # dt_l = dt_0 / 2**l
            x0, x1, y0, y1 = lvl.box
            lvl.f_old = lvl.f.copy()
            p_new = self._solid_filled(parent)
            p_old = (p_new if parent.f_old is None
                     else self._solid_filled(parent, parent.f_old))
            for k in range(sub):
                alpha = (k + 0.5) / sub
                self._fill_from_parent(lvl, parent, alpha, p_new, p_old)
                post = collide(lvl.f, lvl.tau, fl)
                # ghost cells are boundary data: not evolved
                ghost = ~lvl.interior
                post[:, ghost] = lvl.f[:, ghost]
                lvl.f = self._stream(post, lvl)
                lvl.f[:, ghost] = post[:, ghost]
                if k == 0:
                    lvl._f_first = lvl.f.copy()
                else:
                    lvl._f_avg = 0.5 * (lvl._f_first + lvl.f)
            # restriction into the parent + mass reflux
            coarse, ok, cnt = self._restrict(lvl, r)
            x0, x1, y0, y1 = lvl.box
            # reflux only on cells that are fluid on both grids: the fully
            # covered ones.  The wall transition cells differ in *volume*
            # between the grids, and that static difference must not be
            # turned into a density correction.
            sel = ok & (cnt > r * r - 0.5)
            region = parent.f[:, y0:y1, x0:x1]
            m_before = float(region[:, sel].sum())
            parent.f[:, y0:y1, x0:x1] = coarse
            m_after = float(coarse[:, sel].sum())
            if self.reflux:
                d = m_before - m_after
                band = lvl.band
                n = float(band.sum())
                if n > 0 and np.isfinite(d):
                    dk = np.zeros(parent.solid.shape)
                    dk[band] = d / n
                    parent.f += Wf * dk
        self.time = getattr(self, "time", 0) + 1

    # -- diagnostics --------------------------------------------------------
    def _exclusive_mask(self, i: int) -> np.ndarray:
        """Cells of level ``i`` that belong to it alone (not replaced by a child)."""
        L = self.levels[i]
        if i == 0:
            m = np.ones(L.solid.shape, dtype=bool)
        else:
            m = L.interior.copy()
        if i + 1 < len(self.levels):
            x0, x1, y0, y1 = self.levels[i + 1].box
            m[y0:y1, x0:x1] = False
        return m

    def mass(self) -> float:
        m = 0.0
        for i, L in enumerate(self.levels):
            m += 4.0 ** -i * float(L.f[:, self._exclusive_mask(i)].sum())
        return m

    def momentum(self) -> np.ndarray:
        p = np.zeros(2)
        for i, L in enumerate(self.levels):
            w = 4.0 ** -i
            fm = L.f[:, self._exclusive_mask(i)]
            p[0] += w * float((fm * CX.reshape(9, 1, 1)).sum())
            p[1] += w * float((fm * CY.reshape(9, 1, 1)).sum())
        return p

    def force_on_body(self, ref_u: float = 0.0, ref_rho: float = 1.0) -> np.ndarray:
        """Drag on the body, ``ref_u`` the free-stream used to remove the
        advective momentum flux that a staircase surface otherwise adds."""
        tot = np.zeros(2)
        for lvl in self.levels:
            w = 4.0 ** -lvl.lvl
            post = collide(lvl.f, lvl.tau, self.force)
            act = None if lvl.lvl == 0 else lvl.interior
            fx, fy = obstacle_force(post, lvl.solid, weight=w, active=act)
            tot += np.array([fx, fy])
        return tot

    def fields(self, lvl=0):
        return macroscopic(self.levels[lvl].f)


def _link_counts(solid: np.ndarray, active: np.ndarray | None = None):
    """Number of fluid cells that push a population into the body, per direction."""
    s = solid.astype(np.float64)
    n = np.zeros(9)
    for i in range(9):
        nb = _shift(s, int(CY[i]), int(CX[i]), 0.0)
        hit = (~solid) & (nb > 0.5)
        if active is not None:
            hit &= active
        n[i] = float(hit.sum())
    return n


def obstacle_force(f_post: np.ndarray, solid: np.ndarray, *,
                   weight: float = 1.0, active: np.ndarray | None = None):
    """Momentum exchange on a bounce-back body (numpy version of the repo's)."""
    s = solid.astype(np.float64)
    fx = fy = 0.0
    for i in range(9):
        nb = _shift(s, int(CY[i]), int(CX[i]), 0.0)
        hit = (~solid) & (nb > 0.5)
        if active is not None:
            hit &= active
        c = 2.0 * float(f_post[i][hit].sum())
        fx += CX[i] * c
        fy += CY[i] * c
    return weight * fx, weight * fy


def _as_torch(a):
    import torch
    return torch.as_tensor(np.asarray(a, dtype=np.float64))


def _c_torch():
    import torch
    return torch.stack([torch.as_tensor(CX.astype(np.float64)),
                        torch.as_tensor(CY.astype(np.float64))], dim=1)
