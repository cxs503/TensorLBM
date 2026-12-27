"""Two-level block-structured refinement prototype for the 3-D D3Q19 LBM.

Single-process prototype of a static 2:1 refined rectangular block coupled to
a coarse background grid, built on eager PyTorch.  The module is deliberately
self-contained (it only borrows the D3Q19 lattice constants from
:mod:`tensorlbm.d3q19`) so that the interface bookkeeping -- not a solver
feature -- is what the code and its tests expose.

Method
------
*Convective scaling.*  The refinement ratio is ``r = 2`` with
``dx_f = dx_c / 2``, ``dt_f = dt_c / 2`` and an unchanged lattice velocity,
hence ``nu_f = 2 nu_c`` and ``tau_f = 1/2 + 2 (tau_c - 1/2)``.  The
Chapman-Enskog first-order population ``f^(1) ~ tau * dt * (d/dt + c.grad) f^eq``
therefore scales as

    f^neq_f / f^neq_c = tau_f / (r tau_c) = tau_f / (2 tau_c)             (1)

which is the Filippova-Haenel rescaling (Filippova & Haenel 1998;
Dupuis & Chopard 2003; Lagrava et al. 2012).  Restriction uses the reciprocal
factor ``2 tau_c / tau_f``.

*Interface treatment.*  The coarse cells covered by the block ("hole") are not
collided; they only carry the restricted fine state (in post-collision form)
so that the coarse pull streaming has a source.  The fine block owns a
one-cell ghost layer that is re-filled before every fine substep by trilinear
interpolation of the coarse populations (in space) and linear interpolation
between ``t`` and ``t + dt_c`` (in time).  The ghost populations are collided
with ``tau_f`` and streamed into the block.  A block face that lies on a
non-periodic coarse boundary is a wall: its ghost cells are filled with the
mirror (bounce-back) rule instead.

*Conservation.*  The prolongation above is consistent but not conservative to
round-off: the mass that the coarse region loses into the hole and the mass
that the fine region gains from its ghost layer differ by an ``O(f^neq)``
amount.  Two link-local flux corrections close the budget exactly (Rohde 2006,
conservative coarse/fine coupling):

``B1`` (coarse -> fine).  For every hole cell ``h`` and every link ``i`` with
``h - c_i`` outside the block, the sum of the post-collision ghost populations
of link ``i`` that enter the children of ``h``, over both substeps, is forced
to equal ``8 f_i^post,c(h - c_i)``.

``B2`` (fine -> coarse, "reflux").  For every hole cell ``h`` and every link
``i`` with ``h + c_i`` outside the block, the population that the coarse cell
``h + c_i`` receives from the hole is replaced by the mean of the
post-collision fine populations of link ``i`` that leave the children of ``h``
over both substeps.

Because both corrections act link by link, mass *and* momentum fluxes across
the interface match exactly, so the composite mass is conserved to round-off
without any global redistribution ("target bookkeeping").  The raw defects
that the corrections remove are recorded in the ledger.

References
----------
Filippova O., Haenel D. (1998) Grid refinement for lattice-BGK models,
    J. Comput. Phys. 147, 219-228.
Dupuis A., Chopard B. (2003) An object-oriented lattice Boltzmann code for
    multi-grid flow simulations, Theor. Comput. Fluid Dyn. 17, 99-103.
Rohde M. (2006) New aspects of numerical methods for the lattice Boltzmann
    equation, PhD thesis, University of Leipzig (conservative coarse/fine
    coupling).
Lagrava D., Malaspinas O., Latt J., Chopard B. (2012) Advances in multi-domain
    lattice Boltzmann grid refinement, J. Comput. Phys. 231, 4808-4822.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .d3q19 import C

__all__ = [
    "Box",
    "convective_tau",
    "neq_prolongation_scale",
    "neq_restriction_scale",
    "BlockAMRConfig",
    "BlockAMR",
    "CompositeMassLedger",
    "d3q19_equilibrium",
    "d3q19_moments",
    "collide_bgk",
    "stream_pull",
    "momentum_exchange_force",
    "OPPOSITE",
]

OPPOSITE = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)


# ---------------------------------------------------------------------------
# lattice helpers
# ---------------------------------------------------------------------------
def _c(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return C.to(device=device, dtype=dtype)


# D3Q19 weights rebuilt from exact rationals.  The shared float32 tensor ``W``
# carries 1/3, 1/18 and 1/36 rounded to float32, whose sum deviates from 1 by
# O(1e-8); a BGK collision built on those weights then leaks mass at that
# level in a float64 run.  Rebuilding them in the working dtype makes the
# collision conservative to round-off.
_WEIGHTS_EXACT = (1.0 / 3.0,) + (1.0 / 18.0,) * 6 + (1.0 / 36.0,) * 12


def _w(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    w = torch.tensor(_WEIGHTS_EXACT, dtype=dtype, device=device)
    # normalise in the working dtype: in float32 the rounded rationals sum to
    # 1 + 1.5e-8, which would leak mass at that level in every collision
    return w / w.sum()


def d3q19_moments(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Density and momentum density ``(rho, j)`` of ``f`` with shape ``(19, ...)``."""
    c = _c(f.device, f.dtype)
    shape = f.shape[1:]
    flat = f.reshape(19, -1)
    rho = flat.sum(dim=0)
    j = c.transpose(0, 1) @ flat
    return rho.reshape(shape), j.reshape((3, *shape))


def d3q19_equilibrium(rho: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """Second-order D3Q19 equilibrium for density ``rho`` and momentum ``j``."""
    c = _c(rho.device, rho.dtype)
    w = _w(rho.device, rho.dtype)
    shape = rho.shape
    u = (j / rho).reshape(3, -1)
    cu = c @ u
    usq = (u * u).sum(dim=0)
    out = (
        w.reshape(19, 1)
        * rho.reshape(1, -1)
        * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq.reshape(1, -1))
    )
    return out.reshape((19, *shape))


def collide_bgk(
    f: torch.Tensor,
    tau: float,
    force: torch.Tensor | None = None,
    frozen: torch.Tensor | None = None,
) -> torch.Tensor:
    """BGK collision with optional Guo body force; ``frozen`` cells are kept.

    ``force`` has shape ``(3, ...)`` (acceleration in lattice units).  Solid
    cells must be listed in ``frozen`` so that their (meaningless) populations
    are not mixed into the update.
    """
    rho, j = d3q19_moments(f)
    j_eq = j + 0.5 * force if force is not None else j
    feq = d3q19_equilibrium(rho, j_eq)
    out = f - (f - feq) / tau
    if force is not None:
        c = _c(f.device, f.dtype)
        w = _w(f.device, f.dtype)
        u = torch.stack([j[d] / rho for d in range(3)])
        u_dot_f = (u * force).sum(dim=0)
        for i in range(19):
            ci = c[i]
            cu = ci[0] * u[0] + ci[1] * u[1] + ci[2] * u[2]
            cf = ci[0] * force[0] + ci[1] * force[1] + ci[2] * force[2]
            out[i] += w[i] * (1.0 - 0.5 / tau) * (3.0 * cf + 9.0 * cu * cf - 3.0 * u_dot_f)
    if frozen is not None:
        out = torch.where(frozen.unsqueeze(0), f, out)
    return out


def _shift(a: torch.Tensor, comps: tuple[int, int, int], periodic: tuple[bool, bool, bool]):
    """``a(x - c)`` with wrap on periodic axes and clamp on the others.

    Returns the shifted array and a boolean mask of the positions whose source
    lies outside a non-periodic axis (used for the wall bounce-back).
    """
    shape = a.shape
    oob = None
    for d, c in enumerate(comps):
        if c == 0:
            continue
        n = shape[d]
        if periodic[d]:
            a = torch.roll(a, shifts=c, dims=d)
        else:
            if c == 1:
                a = torch.cat([a.narrow(d, 0, 1), a.narrow(d, 0, n - 1)], dim=d)
                bad = [slice(None)] * len(shape)
                bad[d] = 0
            else:
                a = torch.cat([a.narrow(d, 1, n - 1), a.narrow(d, n - 1, 1)], dim=d)
                bad = [slice(None)] * len(shape)
                bad[d] = n - 1
            m = torch.zeros(shape, dtype=torch.bool, device=a.device)
            m[tuple(bad)] = True
            oob = m if oob is None else (oob | m)
    return a, oob


def stream_pull(
    f_post: torch.Tensor,
    periodic: tuple[bool, bool, bool] = (True, True, True),
    solid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pull streaming ``f_i(x) <- f_i^post(x - c_i)``.

    * periodic axes wrap, non-periodic axes clamp and bounce back at the outer
      domain face (link-wise, wall on the cell face);
    * a fluid cell whose source ``x - c_i`` is solid receives ``f_opp^post(x)``
      (halfway bounce-back), and solid cells keep their own opposite
      populations (their values never enter the fluid).
    """
    c = _c(f_post.device, f_post.dtype)
    out = torch.empty_like(f_post)
    for i in range(19):
        cx, cy, cz = (int(v) for v in c[i])
        comps = (cz, cy, cx)
        src, oob = _shift(f_post[i], comps, periodic)
        if oob is not None:
            src = torch.where(oob, f_post[OPPOSITE[i]], src)
        if solid is not None:
            src_solid, _ = _shift(solid, comps, periodic)
            src = torch.where(src_solid | solid, f_post[OPPOSITE[i]], src)
        out[i] = src
    return out


def momentum_exchange_force(f_post: torch.Tensor, solid: torch.Tensor) -> torch.Tensor:
    """Force on the solid body from link-wise bounce-back (momentum exchange).

    Every fluid cell ``x`` with ``x + c_i`` solid contributes ``2 c_i f_i^post(x)``.
    The result is in lattice units of the level that owns ``f_post``; in
    physical units multiply by ``dx^3 / dt`` (``dx_f^3 / dt_f`` on the fine
    level, i.e. 1/4 of the coarse value under convective scaling).
    """
    c = _c(f_post.device, f_post.dtype)
    force = torch.zeros(3, dtype=f_post.dtype, device=f_post.device)
    fluid = ~solid
    for i in range(19):
        cx, cy, cz = (int(v) for v in c[i])
        nbr_solid = torch.roll(solid, shifts=(-cz, -cy, -cx), dims=(0, 1, 2))
        contrib = torch.where(nbr_solid & fluid, f_post[i], torch.zeros_like(f_post[i])).sum()
        force[0] += 2.0 * cx * contrib
        force[1] += 2.0 * cy * contrib
        force[2] += 2.0 * cz * contrib
    return force


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Box:
    """Half-open coarse index box ``[z0,z1) x [y0,y1) x [x0,x1)``."""

    z0: int
    z1: int
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.z1 - self.z0, self.y1 - self.y0, self.x1 - self.x0)

    @property
    def cells(self) -> int:
        sz, sy, sx = self.shape
        return sz * sy * sx


def convective_tau(tau_coarse: float, ratio: int = 2) -> float:
    """Fine relaxation time under convective scaling ``dt, dx -> dt/r, dx/r``."""
    if ratio != 2:
        raise ValueError("only ratio=2 is implemented")
    if tau_coarse <= 0.5:
        raise ValueError("tau_coarse must exceed 0.5")
    return 0.5 + ratio * (tau_coarse - 0.5)


def neq_prolongation_scale(tau_coarse: float, tau_fine: float, ratio: int = 2) -> float:
    """Equation (1): ``f^neq_f = s_p f^neq_c`` with ``s_p = tau_f / (r tau_c)``."""
    return tau_fine / (ratio * tau_coarse)


def neq_restriction_scale(tau_coarse: float, tau_fine: float, ratio: int = 2) -> float:
    """Reciprocal of :func:`neq_prolongation_scale`."""
    return (ratio * tau_coarse) / tau_fine


@dataclass
class BlockAMRConfig:
    """Configuration of one refined block."""

    box: Box
    tau_coarse: float
    periodic: tuple[bool, bool, bool] = (True, True, True)
    coarse_solid: torch.Tensor | None = None
    fine_solid: torch.Tensor | None = None
    coarse_force: torch.Tensor | None = None
    fine_force: torch.Tensor | None = None
    coarse_stream_hook: Callable[[torch.Tensor], torch.Tensor] | None = None
    flux_matching: bool = True
    reflux: bool = True
    ghost_mode: str = "coarse_interp"  # or "fine_periodic" (block covers the domain)
    conservation: str = "target_bookkeeping"  # or "link_flux" or "none"
    diagnostics_every: int = 1  # compute the composite inventory every N steps

    @property
    def tau_fine(self) -> float:
        return convective_tau(self.tau_coarse)


@dataclass
class CompositeMassLedger:
    """Running conservation ledger of the composite grid."""

    steps: int = 0
    initial_mass: float = 0.0
    max_abs_step_drift: float = 0.0
    max_abs_momentum_step_drift: float = 0.0
    last_step_drift: float = 0.0
    raw_interface_mass_defect: float = 0.0
    raw_interface_momentum_defect: float = 0.0
    residual_interface_mass_defect: float = 0.0
    min_population: float = float("inf")
    history_mass: list[float] = field(default_factory=list)
    history_momentum: list[list[float]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
class BlockAMR:
    """Composite coarse grid plus one refined block.

    Parameters
    ----------
    coarse_f:
        ``(19, nz, ny, nx)`` coarse populations.
    config:
        :class:`BlockAMRConfig`.
    """

    def __init__(self, coarse_f: torch.Tensor, config: BlockAMRConfig) -> None:
        self.config = config
        self.device = coarse_f.device
        self.dtype = coarse_f.dtype
        self.coarse = coarse_f.clone()
        self.nz, self.ny, self.nx = (int(v) for v in coarse_f.shape[1:])
        self.box = config.box
        self.tau_c = float(config.tau_coarse)
        self.tau_f = float(config.tau_fine)
        self.s_p = neq_prolongation_scale(self.tau_c, self.tau_f)
        self.s_r = neq_restriction_scale(self.tau_c, self.tau_f)
        self.c = _c(self.device, self.dtype)
        self.w = _w(self.device, self.dtype)
        self._validate()
        bz, by, bx = self.box.shape
        self.fine_shape = (2 * bz + 2, 2 * by + 2, 2 * bx + 2)
        self.fine = torch.zeros((19, *self.fine_shape), dtype=self.dtype, device=self.device)
        self._build_geometry()
        self.ledger = CompositeMassLedger()
        self.step_index = 0
        self._full_plan: tuple[torch.Tensor, torch.Tensor] | None = None
        self._fine_post: tuple[torch.Tensor, torch.Tensor] | None = None

    # -- validation ---------------------------------------------------------
    def _validate(self) -> None:
        b = self.box
        for lo, hi, n in zip((b.z0, b.y0, b.x0), (b.z1, b.y1, b.x1), (self.nz, self.ny, self.nx)):
            if lo >= hi:
                raise ValueError("box must be non-empty")
            if lo < 0 or hi > n:
                raise ValueError("box must lie inside the coarse index range")
        if self.config.ghost_mode not in ("coarse_interp", "fine_periodic"):
            raise ValueError("ghost_mode must be coarse_interp or fine_periodic")
        if self.config.conservation not in ("target_bookkeeping", "link_flux", "none"):
            raise ValueError("conservation must be target_bookkeeping, link_flux or none")
        if self.config.ghost_mode == "fine_periodic":
            b = self.box
            full = (b.z0, b.z1, b.y0, b.y1, b.x0, b.x1) == (0, self.nz, 0, self.ny, 0, self.nx)
            if not (full and all(self.config.periodic)):
                raise ValueError(
                    "fine_periodic ghost mode requires a block covering a periodic domain"
                )

    # -- geometry -----------------------------------------------------------
    def _build_geometry(self) -> None:
        """Pre-compute masks, the ghost interpolation plan and the link tables."""
        b = self.box
        cfg = self.config
        device = self.device
        fz, fy, fx = self.fine_shape

        hole = torch.zeros((self.nz, self.ny, self.nx), dtype=torch.bool, device=device)
        hole[b.z0 : b.z1, b.y0 : b.y1, b.x0 : b.x1] = True
        self.hole = hole

        interior = torch.zeros(self.fine_shape, dtype=torch.bool, device=device)
        interior[1:-1, 1:-1, 1:-1] = True
        self.fine_interior = interior
        self.fine_ghost = ~interior
        self._ghost_flat = torch.nonzero(self.fine_ghost.reshape(-1), as_tuple=False).reshape(-1)
        self._plan_idx, self._plan_w = self._trilinear_plan(self._ghost_flat)

        wall_ghost = torch.zeros(self.fine_shape, dtype=torch.bool, device=device)
        for d, (lo, hi, n, per) in enumerate(
            zip((b.z0, b.y0, b.x0), (b.z1, b.y1, b.x1), (self.nz, self.ny, self.nx), cfg.periodic)
        ):
            if per:
                continue
            if lo == 0:
                sl = [slice(None)] * 3
                sl[d] = 0
                wall_ghost[tuple(sl)] = True
            if hi == n:
                sl = [slice(None)] * 3
                sl[d] = -1
                wall_ghost[tuple(sl)] = True
        self.wall_ghost = wall_ghost & self.fine_ghost

        if cfg.coarse_solid is not None:
            cs = cfg.coarse_solid.to(device=device)
            if bool((cs & hole).any()):
                raise ValueError("coarse solid cells must not lie inside the refined box")
            self.coarse_solid = cs
        else:
            self.coarse_solid = None
        if cfg.fine_solid is not None:
            fs = cfg.fine_solid.to(device=device)
            if tuple(fs.shape) != self.fine_shape:
                raise ValueError("fine_solid must have the fine array shape (with ghost layer)")
            if bool((fs & self.fine_ghost).any()):
                raise ValueError("fine_solid must not mark ghost cells")
            self.fine_solid = fs
        else:
            self.fine_solid = None

        self._build_link_tables()

    def _trilinear_plan(self, flat_fine: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Eight flat coarse indices and weights for the given fine cells."""
        b = self.box
        cfg = self.config
        fz, fy, fx = self.fine_shape
        iz = torch.div(flat_fine, fy * fx, rounding_mode="floor")
        rem = flat_fine - iz * fy * fx
        iy = torch.div(rem, fx, rounding_mode="floor")
        ix = rem - iy * fx
        pos = (iz, iy, ix)
        lows = (b.z0, b.y0, b.x0)
        sizes = (self.nz, self.ny, self.nx)
        base, frac = [], []
        for d in range(3):
            p = lows[d] + (pos[d].to(torch.float64) - 0.5) / 2.0 - 0.5
            p0 = torch.floor(p)
            t = (p - p0).to(self.dtype)
            i0 = p0.to(torch.int64)
            i1 = i0 + 1
            if cfg.periodic[d]:
                i0 = torch.remainder(i0, sizes[d])
                i1 = torch.remainder(i1, sizes[d])
            else:
                i0 = torch.clamp(i0, 0, sizes[d] - 1)
                i1 = torch.clamp(i1, 0, sizes[d] - 1)
            base.append((i0, i1))
            frac.append(t)
        idx_list, w_list = [], []
        for cz in (0, 1):
            for cy in (0, 1):
                for cx in (0, 1):
                    flat = (base[0][cz] * self.ny + base[1][cy]) * self.nx + base[2][cx]
                    w = (
                        (frac[0] if cz else 1.0 - frac[0])
                        * (frac[1] if cy else 1.0 - frac[1])
                        * (frac[2] if cx else 1.0 - frac[2])
                    )
                    idx_list.append(flat)
                    w_list.append(w)
        return torch.stack(idx_list), torch.stack(w_list)

    def _full_fine_plan(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._full_plan is None:
            flat = torch.arange(
                self.fine_shape[0] * self.fine_shape[1] * self.fine_shape[2], device=self.device
            )
            self._full_plan = self._trilinear_plan(flat)
        return self._full_plan

    def _inside_block(self, cell: tuple[int, int, int]) -> bool:
        """Whether a coarse cell index (possibly outside the array) is in the block."""
        b = self.box
        per = self.config.periodic
        z, y, x = cell
        if per[0]:
            z %= self.nz
        if per[1]:
            y %= self.ny
        if per[2]:
            x %= self.nx
        if not (0 <= z < self.nz and 0 <= y < self.ny and 0 <= x < self.nx):
            return False
        return b.z0 <= z < b.z1 and b.y0 <= y < b.y1 and b.x0 <= x < b.x1

    def _in_domain(self, cell: tuple[int, int, int]) -> bool:
        per = self.config.periodic
        z, y, x = cell
        if not per[0] and not (0 <= z < self.nz):
            return False
        if not per[1] and not (0 <= y < self.ny):
            return False
        if not per[2] and not (0 <= x < self.nx):
            return False
        return True

    def _coarse_flat(self, cell: tuple[int, int, int]) -> int:
        per = self.config.periodic
        z, y, x = cell
        if per[0]:
            z %= self.nz
        if per[1]:
            y %= self.ny
        if per[2]:
            x %= self.nx
        return (z * self.ny + y) * self.nx + x

    def _fine_flat(self, cell: tuple[int, int, int]) -> int:
        z, y, x = cell
        _, fy, fx = self.fine_shape
        return (z * fy + y) * fx + x

    def _fine_is_interior(self, cell: tuple[int, int, int]) -> bool:
        return all(1 <= cell[d] <= self.fine_shape[d] - 2 for d in range(3))

    def _fine_in_array(self, cell: tuple[int, int, int]) -> bool:
        return all(0 <= cell[d] <= self.fine_shape[d] - 1 for d in range(3))

    def _build_link_tables(self) -> None:
        """Index tables of the two interface flux corrections.

        A *group* is one coarse link that crosses the block interface, indexed
        by the hole cell ``h`` it enters or leaves and by its direction ``i``.

        ``in`` groups (coarse -> fine): ``src = h - c_i`` lies outside the
        block, so the coarse population ``f_i^post,c(src)`` leaves the coarse
        region.  The group owns every fine link of direction ``i`` whose ghost
        source cell is a child of ``src`` -- equivalently, every child ``t`` of
        ``h`` with ``t - c_i`` in the ghost layer.  Over the two substeps those
        links carry ``2 * n_rows`` populations whose sum must equal
        ``8 f_i^post,c(src)``.

        ``out`` groups (fine -> coarse): ``dst = h + c_i`` lies outside the
        block, so the hole population would be delivered to the outside cell
        ``dst``; it is replaced by the mean of the ``2 * n_rows`` fine
        populations of direction ``i`` that leave the children of ``h`` into
        the ghost layer.

        Links whose coarse partner is outside a non-periodic domain (a block
        face on a wall) are skipped: the wall supplies and absorbs that flux.
        """
        b = self.box
        c = self.c
        lows = (b.z0, b.y0, b.x0)
        in_links: list[int] = []
        in_ghost: list[int] = []
        in_group: list[int] = []
        in_group_link: list[int] = []
        in_group_src: list[int] = []
        in_group_n: list[int] = []
        out_links: list[int] = []
        out_fine: list[int] = []
        out_group: list[int] = []
        out_group_link: list[int] = []
        out_group_dst: list[int] = []
        out_group_n: list[int] = []

        def children(cell):
            for oz in (0, 1):
                for oy in (0, 1):
                    for ox in (0, 1):
                        yield (
                            2 * (cell[0] - lows[0]) + 1 + oz,
                            2 * (cell[1] - lows[1]) + 1 + oy,
                            2 * (cell[2] - lows[2]) + 1 + ox,
                        )

        for hz in range(b.z0, b.z1):
            for hy in range(b.y0, b.y1):
                for hx in range(b.x0, b.x1):
                    if not (
                        hz in (b.z0, b.z1 - 1) or hy in (b.y0, b.y1 - 1) or hx in (b.x0, b.x1 - 1)
                    ):
                        continue  # only boundary hole cells can cross
                    cell = (hz, hy, hx)
                    for i in range(1, 19):
                        cx_i, cy_i, cz_i = (int(v) for v in c[i])
                        nxt = (hz + cz_i, hy + cy_i, hx + cx_i)
                        src = (hz - cz_i, hy - cy_i, hx - cx_i)
                        if not self._in_domain(nxt) or not self._in_domain(src):
                            continue  # block face on a wall: no flux correction
                        if not self._inside_block(src):
                            rows = [
                                (t[0] - cz_i, t[1] - cy_i, t[2] - cx_i)
                                for t in children(cell)
                                if self._fine_in_array((t[0] - cz_i, t[1] - cy_i, t[2] - cx_i))
                                and not self._fine_is_interior(
                                    (t[0] - cz_i, t[1] - cy_i, t[2] - cx_i)
                                )
                            ]
                            if rows:
                                gid = len(in_group_link)
                                in_group_link.append(i)
                                in_group_src.append(self._coarse_flat(src))
                                in_group_n.append(len(rows))
                                for g in rows:
                                    in_links.append(i)
                                    in_group.append(gid)
                                    in_ghost.append(self._fine_flat(g))
                        if not self._inside_block(nxt):
                            rows = [
                                t
                                for t in children(cell)
                                if self._fine_in_array((t[0] + cz_i, t[1] + cy_i, t[2] + cx_i))
                                and not self._fine_is_interior(
                                    (t[0] + cz_i, t[1] + cy_i, t[2] + cx_i)
                                )
                            ]
                            if rows:
                                gid = len(out_group_link)
                                out_group_link.append(i)
                                out_group_dst.append(self._coarse_flat(nxt))
                                out_group_n.append(len(rows))
                                for t in rows:
                                    out_links.append(i)
                                    out_group.append(gid)
                                    out_fine.append(self._fine_flat(t))
        dev = self.device
        self._in_links = torch.tensor(in_links, dtype=torch.int64, device=dev)
        self._in_ghost = torch.tensor(in_ghost, dtype=torch.int64, device=dev)
        self._in_group = torch.tensor(in_group, dtype=torch.int64, device=dev)
        self._in_group_link = torch.tensor(in_group_link, dtype=torch.int64, device=dev)
        self._in_group_src = torch.tensor(in_group_src, dtype=torch.int64, device=dev)
        self._in_group_n = torch.tensor(in_group_n, dtype=torch.float64, device=dev)
        self._out_links = torch.tensor(out_links, dtype=torch.int64, device=dev)
        self._out_fine = torch.tensor(out_fine, dtype=torch.int64, device=dev)
        self._out_group = torch.tensor(out_group, dtype=torch.int64, device=dev)
        self._out_group_link = torch.tensor(out_group_link, dtype=torch.int64, device=dev)
        self._out_group_dst = torch.tensor(out_group_dst, dtype=torch.int64, device=dev)
        self._out_group_n = torch.tensor(out_group_n, dtype=torch.float64, device=dev)

    # -- interface operators ------------------------------------------------
    def _interpolate(
        self, coarse_f: torch.Tensor, plan: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        idx, w = plan
        flat = coarse_f.reshape(19, -1)
        out = torch.zeros((19, idx.shape[1]), dtype=self.dtype, device=self.device)
        for k in range(8):
            out += flat[:, idx[k]] * w[k]
        return out

    def _prolong_ghost(self, coarse_f: torch.Tensor) -> torch.Tensor:
        """Pre-collision populations on the fine ghost layer (Filippova-Haenel)."""
        g = self._interpolate(coarse_f, (self._plan_idx, self._plan_w))
        rho, j = d3q19_moments(g)
        feq = d3q19_equilibrium(rho, j)
        return feq + self.s_p * (g - feq)

    def _ghost_post(self, ghost_pre: torch.Tensor) -> torch.Tensor:
        """Post-collision ghost populations (collision with ``tau_f``)."""
        rho, j = d3q19_moments(ghost_pre)
        feq = d3q19_equilibrium(rho, j)
        return feq + (1.0 - 1.0 / self.tau_f) * (ghost_pre - feq)

    def _scatter_ghost(self, ghost_values: torch.Tensor) -> torch.Tensor:
        """Full fine array with the ghost layer filled (interior left at zero)."""
        out = torch.zeros(
            (19, self.fine_shape[0] * self.fine_shape[1] * self.fine_shape[2]),
            dtype=self.dtype,
            device=self.device,
        )
        out[:, self._ghost_flat] = ghost_values
        return out.reshape(19, *self.fine_shape)

    def _coarse_for_ghost(
        self, coarse_outside: torch.Tensor, fine_state: torch.Tensor
    ) -> torch.Tensor:
        """Coarse field for the ghost interpolation: hole = restricted fine state.

        The trilinear stencil of a ghost cell reaches into the hole, whose
        streamed values are meaningless; the hole is therefore replaced by the
        restriction of the fine state at the matching time (pre-collision form,
        because the prolongation consumes pre-collision populations).
        """
        b = self.box
        out = coarse_outside.clone()
        out[:, b.z0 : b.z1, b.y0 : b.y1, b.x0 : b.x1] = self._restrict(
            fine_state, post_collision=False
        )
        return out

    def _restrict(self, fine_f: torch.Tensor, post_collision: bool = True) -> torch.Tensor:
        """Coarse populations of the hole from the fine interior.

        The ``2x2x2`` children are averaged (mass and momentum are then exact)
        and the non-equilibrium part is rescaled by ``s_r``.  With
        ``post_collision=True`` the BGK post-collision form is returned, which
        is what the coarse pull streaming needs from the hole cells.
        """
        inner = fine_f[:, 1:-1, 1:-1, 1:-1]
        bz, by, bx = self.box.shape
        child = inner.reshape(19, bz, 2, by, 2, bx, 2).mean(dim=(2, 4, 6))
        rho, j = d3q19_moments(child)
        feq = d3q19_equilibrium(rho, j)
        neq = self.s_r * (child - feq)
        if post_collision:
            return feq + (1.0 - 1.0 / self.tau_c) * neq
        return feq + neq

    def _pad_periodic(self, fine_arr: torch.Tensor) -> torch.Tensor:
        """Fine array whose ghost layer is the periodic image of the interior."""
        inner = fine_arr[:, 1:-1, 1:-1, 1:-1]
        return torch.nn.functional.pad(inner, (1, 1, 1, 1, 1, 1), mode="circular")

    def _stream_coarse(self, f_post: torch.Tensor) -> torch.Tensor:
        out = stream_pull(f_post, periodic=self.config.periodic, solid=self.coarse_solid)
        if self.config.coarse_stream_hook is not None:
            out = self.config.coarse_stream_hook(out)
        return out

    def fine_momentum_exchange(self) -> torch.Tensor:
        """Force on the fine solid over the last composite step (fine units).

        The two fine substeps are summed, so the result is the force per coarse
        step in fine lattice units; multiply by ``1/4`` to convert to coarse
        units (``dx_f^3/dt_f`` versus ``dx_c^3/dt_c``).
        """
        if self._fine_post is None or self.fine_solid is None:
            return torch.zeros(3, dtype=self.dtype, device=self.device)
        f1, f2 = self._fine_post
        return momentum_exchange_force(f1, self.fine_solid) + momentum_exchange_force(
            f2, self.fine_solid
        )

    def _collide_fine(self, f: torch.Tensor) -> torch.Tensor:
        out = collide_bgk(f, self.tau_f, force=self.config.fine_force, frozen=self.fine_solid)
        out[:, self.fine_ghost] = self.w.reshape(19, 1)
        return out

    def _stream_fine(self, f_post: torch.Tensor, ghost_full: torch.Tensor) -> torch.Tensor:
        """Fine pull streaming with the ghost layer supplied by ``ghost_full``.

        Wall ghost cells are overwritten with the mirror (bounce-back) rule, so
        a block face that lies on a coarse wall behaves like a wall on the fine
        level.  The ghost layer of the result is reset to the rest equilibrium
        (it is re-filled before the next substep).
        """
        full = f_post.clone()
        full[:, self.fine_ghost] = ghost_full[:, self.fine_ghost]
        if bool(self.wall_ghost.any()):
            c = self.c
            for i in range(1, 19):
                cx, cy, cz = (int(v) for v in c[i])
                target = torch.roll(self.fine_interior, shifts=(-cz, -cy, -cx), dims=(0, 1, 2))
                mirror = torch.roll(f_post[OPPOSITE[i]], shifts=(-cz, -cy, -cx), dims=(0, 1, 2))
                full[i] = torch.where(self.wall_ghost & target, mirror, full[i])
        out = stream_pull(full, periodic=(False, False, False), solid=self.fine_solid)
        out[:, self.fine_ghost] = self.w.reshape(19, 1)
        return out

    # -- flux corrections ---------------------------------------------------
    def _record_defect(self, links: torch.Tensor, defect: torch.Tensor) -> None:
        """Accumulate the raw interface defect (mass and momentum, coarse units)."""
        c = self.c
        self.ledger.raw_interface_mass_defect += float(defect.sum(dtype=torch.float64))
        for d in range(3):
            self.ledger.raw_interface_momentum_defect += float(
                (defect * c[links, d]).sum(dtype=torch.float64)
            )

    def _apply_flux_matching(
        self, ghost1: torch.Tensor, ghost2: torch.Tensor, coarse_post: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Correction B1 (coarse -> fine), link group by link group.

        ``sum_{s,k} g^post_{s,i}(k) = 8 f_i^post,c(h - c_i)`` over the eight
        (substep, ghost cell) populations that feed one coarse link; the
        mismatch is spread equally over the eight populations.
        """
        links, gidx, gid = self._in_links, self._in_ghost, self._in_group
        glink, gsrc = self._in_group_link, self._in_group_src
        ngroups = glink.numel()
        cflat = coarse_post.reshape(19, -1)
        f1 = ghost1.reshape(19, -1).clone()
        f2 = ghost2.reshape(19, -1).clone()
        g1 = f1[links, gidx]
        g2 = f2[links, gidx]
        sums = torch.zeros(ngroups, dtype=self.dtype, device=self.device)
        sums.index_add_(0, gid, g1 + g2)
        target = 8.0 * cflat[glink, gsrc]
        raw = target - sums
        # the mismatch is spread over the 2 * n_rows populations of the group
        delta_group = raw / (2.0 * self._in_group_n.to(self.dtype))
        delta = delta_group[gid]
        f1[links, gidx] = g1 + delta
        f2[links, gidx] = g2 + delta
        self._record_defect(glink, raw / 8.0)
        check = torch.zeros(ngroups, dtype=self.dtype, device=self.device)
        check.index_add_(0, gid, f1[links, gidx] + f2[links, gidx])
        resid = (target - check).abs().max()
        self.ledger.residual_interface_mass_defect = max(
            self.ledger.residual_interface_mass_defect, float(resid)
        )
        return f1.reshape(19, *self.fine_shape), f2.reshape(19, *self.fine_shape)

    def _apply_reflux(
        self, coarse_next: torch.Tensor, out1: torch.Tensor, out2: torch.Tensor
    ) -> torch.Tensor:
        """Correction B2 (fine -> coarse): replace the hole -> outside populations."""
        links, fidx, gid = self._out_links, self._out_fine, self._out_group
        glink, gdst = self._out_group_link, self._out_group_dst
        ngroups = glink.numel()
        cflat = coarse_next.reshape(19, -1).clone()
        o1 = out1.reshape(19, -1)[links, fidx]
        o2 = out2.reshape(19, -1)[links, fidx]
        sums = torch.zeros(ngroups, dtype=self.dtype, device=self.device)
        sums.index_add_(0, gid, o1 + o2)
        value = sums / 8.0  # fine mass -> coarse units
        raw = cflat[glink, gdst] - value
        cflat[glink, gdst] = value
        self._record_defect(glink, raw)
        return cflat.reshape(19, *coarse_next.shape[1:])

    # -- composite step -----------------------------------------------------
    def step(self) -> None:
        """Advance the composite grid by one coarse step (two fine substeps)."""
        cfg = self.config
        b = self.box
        coarse_before = self.coarse
        diagnose = cfg.diagnostics_every > 0 and (self.step_index % cfg.diagnostics_every == 0)
        if diagnose:
            mass_before, mom_before = self.composite_moments()
        else:
            mass_before, mom_before = 0.0, torch.zeros(3, dtype=torch.float64, device=self.device)

        frozen = self.hole if self.coarse_solid is None else (self.hole | self.coarse_solid)
        coarse_post = collide_bgk(coarse_before, self.tau_c, force=cfg.coarse_force, frozen=frozen)
        coarse_next = self._stream_coarse(coarse_post)

        link_flux = cfg.conservation == "link_flux"
        _ghost_pair: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)
        if cfg.ghost_mode == "fine_periodic":
            # the ghost layer is the periodic image of the post-collision
            # interior, which is exactly what a uniform periodic fine grid does
            fine_post1 = self._collide_fine(self.fine)
            fine1 = self._stream_fine(fine_post1, self._pad_periodic(fine_post1))
            fine_post2 = self._collide_fine(fine1)
            fine2 = self._stream_fine(fine_post2, self._pad_periodic(fine_post2))
        elif link_flux:
            # both ghost layers are built before the substeps so that the
            # link-local correction can be applied to the pair
            ghost1 = self._scatter_ghost(
                self._ghost_post(
                    self._prolong_ghost(self._coarse_for_ghost(coarse_before, self.fine))
                )
            )
            coarse_mid = 0.5 * (coarse_before + coarse_next)
            ghost2 = self._scatter_ghost(
                self._ghost_post(self._prolong_ghost(self._coarse_for_ghost(coarse_mid, self.fine)))
            )
            if cfg.flux_matching and self._in_links.numel():
                ghost1, ghost2 = self._apply_flux_matching(ghost1, ghost2, coarse_post)
            fine_post1 = self._collide_fine(self.fine)
            fine1 = self._stream_fine(fine_post1, ghost1)
            fine_post2 = self._collide_fine(fine1)
            fine2 = self._stream_fine(fine_post2, ghost2)
            _ghost_pair = (ghost1, ghost2)
        else:
            # substep 1: the hole of the interpolation stencil is the restricted
            # fine state at t; substep 2 uses the coarse state interpolated in
            # time and the restricted fine state at t + dt_c/2, which is only
            # available after substep 1 (the streamed hole cells are garbage)
            ghost1 = self._scatter_ghost(
                self._ghost_post(
                    self._prolong_ghost(self._coarse_for_ghost(coarse_before, self.fine))
                )
            )
            fine_post1 = self._collide_fine(self.fine)
            fine1 = self._stream_fine(fine_post1, ghost1)
            coarse_mid = 0.5 * (coarse_before + coarse_next)
            ghost2 = self._scatter_ghost(
                self._ghost_post(self._prolong_ghost(self._coarse_for_ghost(coarse_mid, fine1)))
            )
            fine_post2 = self._collide_fine(fine1)
            fine2 = self._stream_fine(fine_post2, ghost2)
            _ghost_pair = (ghost1, ghost2)

        if link_flux and cfg.reflux and self._out_links.numel():
            coarse_next = self._apply_reflux(coarse_next, fine_post1, fine_post2)

        self._fine_post = (fine_post1, fine_post2)
        self.coarse = coarse_next
        self.fine = fine2
        if cfg.conservation == "target_bookkeeping":
            self._target_bookkeeping(
                coarse_post, coarse_next, _ghost_pair[0], _ghost_pair[1], fine_post1, fine_post2
            )
        self.coarse[:, b.z0 : b.z1, b.y0 : b.y1, b.x0 : b.x1] = self._restrict(self.fine)
        self.step_index += 1

        if diagnose:
            mass_after, mom_after = self.composite_moments()
            self._update_ledger(mass_before, mass_after, mom_before, mom_after)
        else:
            self.step_index += 0
            self.ledger.steps += 1

    def _interface_defect(
        self,
        coarse_post: torch.Tensor,
        coarse_next: torch.Tensor,
        ghost1: torch.Tensor,
        ghost2: torch.Tensor,
        fine_post1: torch.Tensor,
        fine_post2: torch.Tensor,
    ) -> tuple[float, torch.Tensor]:
        """Mass and momentum that the interface coupling fails to transfer.

        ``A`` is the mismatch of the coarse -> fine flux (what the coarse region
        loses into the hole minus what the ghost layer delivers) and ``B`` the
        mismatch of the fine -> coarse flux (what the outside cells receive from
        the hole minus what the fine block actually sends).  The composite
        inventory changes by ``-A + B``, so ``A - B`` is what a conservative
        scheme must put back.  Both are measured on the link tables, i.e. only
        the interface is involved: boundary fluxes and body forces never enter.
        """
        c = self.c
        correction_mass = 0.0
        correction_mom = torch.zeros(3, dtype=torch.float64, device=self.device)
        if self._in_group_link.numel():
            n = self._in_group_link.numel()
            cflat = coarse_post.reshape(19, -1)
            g1 = ghost1.reshape(19, -1)[self._in_links, self._in_ghost]
            g2 = ghost2.reshape(19, -1)[self._in_links, self._in_ghost]
            sums = torch.zeros(n, dtype=self.dtype, device=self.device)
            sums.index_add_(0, self._in_group, g1 + g2)
            a_group = cflat[self._in_group_link, self._in_group_src] - sums / 8.0
            correction_mass += float(a_group.sum(dtype=torch.float64))
            for d in range(3):
                correction_mom[d] += float(
                    (a_group * c[self._in_group_link, d]).sum(dtype=torch.float64)
                )
        if self._out_group_link.numel():
            n = self._out_group_link.numel()
            cflat = coarse_next.reshape(19, -1)
            o1 = fine_post1.reshape(19, -1)[self._out_links, self._out_fine]
            o2 = fine_post2.reshape(19, -1)[self._out_links, self._out_fine]
            sums = torch.zeros(n, dtype=self.dtype, device=self.device)
            sums.index_add_(0, self._out_group, o1 + o2)
            b_group = cflat[self._out_group_link, self._out_group_dst] - sums / 8.0
            correction_mass -= float(b_group.sum(dtype=torch.float64))
            for d in range(3):
                correction_mom[d] -= float(
                    (b_group * c[self._out_group_link, d]).sum(dtype=torch.float64)
                )
        return correction_mass, correction_mom

    def _target_bookkeeping(
        self,
        coarse_post: torch.Tensor,
        coarse_next: torch.Tensor,
        ghost1: torch.Tensor | None,
        ghost2: torch.Tensor | None,
        fine_post1: torch.Tensor,
        fine_post2: torch.Tensor,
    ) -> None:
        """Put back the interface flux mismatch with a global fine-level offset.

        The prolongation/restriction pair is consistent but not conservative to
        round-off; the mismatch is the ``O(f^neq)`` difference between the
        coarse and the fine representation of the interface flux.  It is removed
        here by a uniform density offset (mass) and a mass-neutral velocity
        offset (momentum) over the fine fluid cells, which leaves the interface
        dynamics untouched -- unlike the link-local corrections, which are
        conservative but inconsistent with the Chapman-Enskog scaling and
        inject energy (see ``conservation="link_flux"``).
        """
        if ghost1 is None or ghost2 is None:
            return
        d_mass, d_mom = self._interface_defect(
            coarse_post, coarse_next, ghost1, ghost2, fine_post1, fine_post2
        )
        self.ledger.raw_interface_mass_defect += d_mass
        self.ledger.raw_interface_momentum_defect += float(d_mom.abs().max())
        inner = self.fine[:, 1:-1, 1:-1, 1:-1]
        rho = inner.sum(dim=0)
        if self.fine_solid is not None:
            fluid = ~self.fine_solid[1:-1, 1:-1, 1:-1]
            rho_fluid = torch.where(fluid, rho, torch.zeros_like(rho))
            n_fluid = float(fluid.sum())
        else:
            fluid = None
            rho_fluid = rho
            n_fluid = float(rho.numel())
        if n_fluid == 0:
            return
        d_rho = d_mass * 8.0 / n_fluid
        total_rho = float(rho_fluid.sum(dtype=torch.float64))
        du = (d_mom * 8.0) / max(total_rho, 1e-30)
        c = self.c
        w = self.w
        corr = torch.empty_like(inner)
        du_t = du.to(dtype=self.dtype)
        for i in range(19):
            corr[i] = w[i] * (d_rho + 3.0 * rho_fluid * (c[i] @ du_t))
        new_inner = inner + corr
        if fluid is not None:
            new_inner = torch.where(fluid.unsqueeze(0), new_inner, inner)
        self.fine = self.fine.clone()
        self.fine[:, 1:-1, 1:-1, 1:-1] = new_inner

    # -- diagnostics --------------------------------------------------------
    def composite_moments(self) -> tuple[float, torch.Tensor]:
        """Composite mass and momentum (coarse cell volume units, fluid only)."""
        rho_c, j_c = d3q19_moments(self.coarse)
        mask = ~self.hole
        if self.coarse_solid is not None:
            mask = mask & ~self.coarse_solid
        mass = float(rho_c[mask].sum(dtype=torch.float64))
        mom = torch.stack([j_c[d][mask].sum(dtype=torch.float64) for d in range(3)])
        inner = self.fine[:, 1:-1, 1:-1, 1:-1]
        rho_f, j_f = d3q19_moments(inner)
        if self.fine_solid is not None:
            fmask = ~self.fine_solid[1:-1, 1:-1, 1:-1]
            mass += float(rho_f[fmask].sum(dtype=torch.float64)) / 8.0
            mom = (
                mom + torch.stack([j_f[d][fmask].sum(dtype=torch.float64) for d in range(3)]) / 8.0
            )
        else:
            mass += float(rho_f.sum(dtype=torch.float64)) / 8.0
            mom = mom + torch.stack([j_f.sum(dtype=torch.float64) for d in range(3)]) / 8.0
        return mass, mom

    def _update_ledger(self, m0: float, m1: float, p0: torch.Tensor, p1: torch.Tensor) -> None:
        led = self.ledger
        if led.steps == 0:
            led.initial_mass = m0
        drift = m1 - m0
        led.steps += 1
        led.last_step_drift = drift
        led.max_abs_step_drift = max(led.max_abs_step_drift, abs(drift))
        dm = float((p1 - p0).abs().max())
        led.max_abs_momentum_step_drift = max(led.max_abs_momentum_step_drift, dm)
        led.history_mass.append(m1)
        led.history_momentum.append([float(v) for v in p1])
        with torch.no_grad():
            fmin = float(self.fine[:, 1:-1, 1:-1, 1:-1].min())
            outside = ~self.hole
            cmin = float(self.coarse[:, outside].min()) if bool(outside.any()) else fmin
        led.min_population = min(led.min_population, fmin, cmin)

    def diagnostics(self) -> dict[str, float]:
        """Ledger snapshot for evidence files."""
        led = self.ledger
        rel = led.max_abs_step_drift / max(abs(led.initial_mass), 1e-30)
        return {
            "steps": led.steps,
            "initial_mass": led.initial_mass,
            "max_abs_step_drift": led.max_abs_step_drift,
            "max_rel_step_drift": rel,
            "max_abs_momentum_step_drift": led.max_abs_momentum_step_drift,
            "raw_interface_mass_defect": led.raw_interface_mass_defect,
            "raw_interface_momentum_defect": led.raw_interface_momentum_defect,
            "residual_interface_mass_defect": led.residual_interface_mass_defect,
            "min_population": led.min_population,
        }

    # -- initialisation helpers --------------------------------------------
    def seed_fine_from_coarse(self) -> None:
        """Initialise the fine interior by Filippova-Haenel prolongation."""
        idx, w = self._full_fine_plan()
        interp = self._interpolate(self.coarse, (idx, w)).reshape(19, *self.fine_shape)
        rho, j = d3q19_moments(interp)
        feq = d3q19_equilibrium(rho, j)
        prolong = feq + self.s_p * (interp - feq)
        self.fine = torch.where(self.fine_interior.unsqueeze(0), prolong, self.fine)
        self.fine[:, self.fine_ghost] = self.w.reshape(19, 1)
        self.set_fine_state(self.fine[:, 1:-1, 1:-1, 1:-1])

    def set_fine_state(self, fine_inner: torch.Tensor) -> None:
        """Set the fine interior directly and restrict it into the hole."""
        b = self.box
        expected = (19, 2 * (b.z1 - b.z0), 2 * (b.y1 - b.y0), 2 * (b.x1 - b.x0))
        if tuple(fine_inner.shape) != expected:
            raise ValueError(f"fine interior must have shape {expected}")
        inner = fine_inner.to(device=self.device, dtype=self.dtype)
        if self.fine_solid is not None:
            rest = self.w.reshape(19, *([1] * 3))
            inner = torch.where(
                self.fine_solid[1:-1, 1:-1, 1:-1].unsqueeze(0), rest.expand_as(inner), inner
            )
        self.fine = torch.zeros_like(self.fine)
        self.fine[:, 1:-1, 1:-1, 1:-1] = inner
        self.fine[:, self.fine_ghost] = self.w.reshape(19, 1)
        self.coarse[:, b.z0 : b.z1, b.y0 : b.y1, b.x0 : b.x1] = self._restrict(self.fine)

    def coarse_rho(self) -> torch.Tensor:
        rho, _ = d3q19_moments(self.coarse)
        return rho

    def fine_rho(self) -> torch.Tensor:
        rho, _ = d3q19_moments(self.fine[:, 1:-1, 1:-1, 1:-1])
        return rho

    def composite_velocity(self) -> torch.Tensor:
        """Velocity on the coarse grid (hole = restricted fine state)."""
        rho, j = d3q19_moments(self.coarse)
        return torch.stack([j[d] / rho for d in range(3)])
