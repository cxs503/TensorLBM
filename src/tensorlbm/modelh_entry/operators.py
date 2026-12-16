"""Tensorised MAC-grid operators for the Model H entry solver.

Conventions
-----------
Fields are ``(ny, nx)`` tensors with ``+y`` pointing up.  ``ux`` lives on
x-faces ``(ny, nx+1)`` and ``uy`` on y-faces ``(ny+1, nx)``.  All differences are
unit-spacing.  Everything is pure ``torch`` elementwise indexing: no in-place
periodic ``roll`` is used for boundary-sensitive operations, because a periodic
shift would let the bottom wall read the air above the free surface.

Every routine here is used by :class:`tensorlbm.modelh_entry.solver.ModelH2D`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pad_edge(a: torch.Tensor) -> torch.Tensor:
    """One-cell edge (replicate) pad of a ``(ny, nx)`` field.

    ``torch.nn.functional.pad(..., mode='replicate')`` rejects unbatched 2-D
    input, so the pad is built with clamped index selects.
    """
    ny, nx = a.shape
    iy = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=a.device),
            torch.arange(ny, device=a.device),
            torch.full((1,), ny - 1, dtype=torch.long, device=a.device),
        ]
    )
    ix = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=a.device),
            torch.arange(nx, device=a.device),
            torch.full((1,), nx - 1, dtype=torch.long, device=a.device),
        ]
    )
    return a.index_select(0, iy).index_select(1, ix)


def pad_y(a: torch.Tensor) -> torch.Tensor:
    """Replicate pad in y only (``(ny, nx) -> (ny+2, nx)``)."""
    ny = a.shape[0]
    iy = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=a.device),
            torch.arange(ny, device=a.device),
            torch.full((1,), ny - 1, dtype=torch.long, device=a.device),
        ]
    )
    return a.index_select(0, iy)


def pad_x(a: torch.Tensor) -> torch.Tensor:
    """Replicate pad in x only (``(ny, nx) -> (ny, nx+2)``)."""
    nx = a.shape[1]
    ix = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=a.device),
            torch.arange(nx, device=a.device),
            torch.full((1,), nx - 1, dtype=torch.long, device=a.device),
        ]
    )
    return a.index_select(1, ix)


def pad_zero(a: torch.Tensor) -> torch.Tensor:
    return F.pad(a, (1, 1, 1, 1), mode="constant", value=0.0)


def lap_center(a: torch.Tensor) -> torch.Tensor:
    """Five-point Laplacian with homogeneous Neumann (edge) boundaries."""
    p = pad_edge(a)
    return p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0 * p[1:-1, 1:-1]


def grad_center(a: torch.Tensor):
    """Central-gradient ``(gx, gy)`` with edge boundaries."""
    p = pad_edge(a)
    gx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    gy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    return gx, gy


def face_avg(a: torch.Tensor, axis: int) -> torch.Tensor:
    """Centre -> face average.  ``axis=1`` gives ``(ny, nx+1)``, ``0`` gives ``(ny+1, nx)``."""
    if axis == 1:
        ny, nx = a.shape
        f = torch.zeros((ny, nx + 1), dtype=a.dtype, device=a.device)
        f[:, 1:-1] = 0.5 * (a[:, :-1] + a[:, 1:])
        f[:, 0] = a[:, 0]
        f[:, -1] = a[:, -1]
        return f
    ny, nx = a.shape
    f = torch.zeros((ny + 1, nx), dtype=a.dtype, device=a.device)
    f[1:-1, :] = 0.5 * (a[:-1, :] + a[1:, :])
    f[0, :] = a[0, :]
    f[-1, :] = a[-1, :]
    return f


def face_avg_harmonic(a: torch.Tensor, axis: int) -> torch.Tensor:
    """Harmonic face average ``2ab/(a+b)``.  Kept for audit runs only.

    It is measurably worse than the arithmetic average across a 10:1 density
    jump (the gas side is amplified by ``1/0.18``).
    """
    if axis == 1:
        ny, nx = a.shape
        f = torch.zeros((ny, nx + 1), dtype=a.dtype, device=a.device)
        lo, hi = a[:, :-1], a[:, 1:]
        f[:, 1:-1] = 2.0 * lo * hi / torch.clamp(lo + hi, min=1e-12)
        f[:, 0] = a[:, 0]
        f[:, -1] = a[:, -1]
        return f
    ny, nx = a.shape
    f = torch.zeros((ny + 1, nx), dtype=a.dtype, device=a.device)
    lo, hi = a[:-1, :], a[1:, :]
    f[1:-1, :] = 2.0 * lo * hi / torch.clamp(lo + hi, min=1e-12)
    f[0, :] = a[0, :]
    f[-1, :] = a[-1, :]
    return f


def face_diff(a: torch.Tensor, axis: int) -> torch.Tensor:
    """Face -> centre difference, i.e. ``d a / dx`` on a staggered pair."""
    if axis == 1:
        return a[:, 1:] - a[:, :-1]
    return a[1:, :] - a[:-1, :]


def upwind_x(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """``u * da/dx`` with first-order upwinding; boundary fluxes set to zero."""
    dm = a - torch.roll(a, 1, dims=1)
    dm = dm.clone()
    dm[:, 0] = 0.0
    dp = torch.roll(a, -1, dims=1) - a
    dp = dp.clone()
    dp[:, -1] = 0.0
    return u * torch.where(u > 0, dm, dp)


def upwind_y(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    dm = a - torch.roll(a, 1, dims=0)
    dm = dm.clone()
    dm[0, :] = 0.0
    dp = torch.roll(a, -1, dims=0) - a
    dp = dp.clone()
    dp[-1, :] = 0.0
    return u * torch.where(u > 0, dm, dp)


def mac_flux(ph: torch.Tensor, u: torch.Tensor, axis: int, reverse: bool = False) -> torch.Tensor:
    """Face flux ``phi u``.

    ``reverse=True`` takes the downwind value; that is the MacCormack corrector
    of :meth:`ModelH2D.advance_phi`, not an error.
    """
    if axis == 1:
        f = torch.zeros((ph.shape[0], ph.shape[1] + 1), dtype=ph.dtype, device=ph.device)
        ul = u[:, 1:-1]
        lo, hi = ph[:, :-1], ph[:, 1:]
        up = torch.where(ul > 0, hi, lo) if reverse else torch.where(ul > 0, lo, hi)
        f[:, 1:-1] = ul * up
        return f
    f = torch.zeros((ph.shape[0] + 1, ph.shape[1]), dtype=ph.dtype, device=ph.device)
    ul = u[1:-1, :]
    lo, hi = ph[:-1, :], ph[1:, :]
    up = torch.where(ul > 0, hi, lo) if reverse else torch.where(ul > 0, lo, hi)
    f[1:-1, :] = ul * up
    return f


def mac_divergence(
    ph: torch.Tensor, uxf: torch.Tensor, uyf: torch.Tensor, reverse: bool = False
) -> torch.Tensor:
    """Conservative ``div(phi u)`` on the MAC cell."""
    fx = mac_flux(ph, uxf, 1, reverse)
    fy = mac_flux(ph, uyf, 0, reverse)
    return (fx[:, 1:] - fx[:, :-1]) + (fy[1:, :] - fy[:-1, :])


def cell_divergence(ux: torch.Tensor, uy: torch.Tensor) -> torch.Tensor:
    """``div u`` of a MAC velocity (exactly zero after a converged projection)."""
    return (ux[:, 1:] - ux[:, :-1]) + (uy[1:, :] - uy[:-1, :])


def extrapolate_into_mask(field: torch.Tensor, mask: torch.Tensor, sweeps: int = 4) -> torch.Tensor:
    """Copy ``field`` from the fluid side into ``mask`` by repeated neighbour means.

    Used for ``phi`` inside solids and for the pressure used in the body-force
    integral.  The pressure in solid cells does not take part in the Poisson
    solve (its weight is dropped), so integrating it without this extrapolation
    integrates noise and produces a spurious buoyancy.
    """
    out = field.clone()
    w = (~mask).to(field.dtype)
    for _ in range(int(sweeps)):
        num = torch.zeros_like(out)
        den = torch.zeros_like(out)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = pad_edge(out * w)
            r = pad_edge(w)
            ny, nx = out.shape
            num = num + q[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
            den = den + r[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
        ok = mask & (den > 0)
        out = torch.where(ok, num / torch.clamp(den, min=1e-9), out)
        w = torch.where(ok, torch.zeros_like(w), w)
    return out


def connected_components(mask: torch.Tensor) -> torch.Tensor:
    """4-connected labels of a boolean mask, ``0`` background, ``1..n`` components.

    Implemented as max-label propagation so the package needs no SciPy.  The
    loop terminates when the labels stop changing (at most the geodesic
    diameter of the grid).
    """
    ny, nx = mask.shape
    idx = torch.arange(1, ny * nx + 1, dtype=torch.int64, device=mask.device).reshape(ny, nx)
    lab = torch.where(mask, idx, torch.zeros_like(idx))
    for _ in range(ny + nx):
        prev = lab
        cand = lab.clone()
        cand[1:, :] = torch.maximum(cand[1:, :], lab[:-1, :])
        cand[:-1, :] = torch.maximum(cand[:-1, :], lab[1:, :])
        cand[:, 1:] = torch.maximum(cand[:, 1:], lab[:, :-1])
        cand[:, :-1] = torch.maximum(cand[:, :-1], lab[:, 1:])
        lab = torch.where(mask, cand, torch.zeros_like(cand))
        if torch.equal(lab, prev):
            break
    uniq, inv = torch.unique(lab[mask], return_inverse=True)
    if uniq.numel() == 0:
        return torch.zeros_like(lab)
    relabelled = torch.zeros_like(lab)
    mapped = (inv.reshape(-1) + 1).to(lab.dtype)
    relabelled[mask] = mapped
    return relabelled
