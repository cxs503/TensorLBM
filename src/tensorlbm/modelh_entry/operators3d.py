"""Tensorised MAC-grid operators in three dimensions.

Field layout is ``(nz, ny, nx)`` with ``+z`` up against gravity.  ``ux`` lives on
x-faces ``(nz, ny, nx+1)``, ``uy`` on y-faces ``(nz, ny+1, nx)`` and ``uz`` on
z-faces ``(nz+1, ny, nx)``.  Unit spacing everywhere.

The 3-D routines mirror :mod:`tensorlbm.modelh_entry.operators` one for one, so a
reviewer can diff the two files line by line; the only additions are the third
axis and a 6-neighbour connectivity for the gas parcels.
"""

from __future__ import annotations

import torch


def _edge_index(n: int, device) -> torch.Tensor:
    return torch.cat([torch.zeros(1, dtype=torch.long, device=device),
                      torch.arange(n, device=device),
                      torch.full((1,), n - 1, dtype=torch.long, device=device)])


def pad_z(a: torch.Tensor) -> torch.Tensor:
    return a.index_select(0, _edge_index(a.shape[0], a.device))


def pad_y(a: torch.Tensor) -> torch.Tensor:
    return a.index_select(1, _edge_index(a.shape[1], a.device))


def pad_x(a: torch.Tensor) -> torch.Tensor:
    return a.index_select(2, _edge_index(a.shape[2], a.device))


def pad_edge(a: torch.Tensor) -> torch.Tensor:
    """One-cell replicate pad on all three axes."""
    return pad_z(pad_y(pad_x(a)))


def lap_center(a: torch.Tensor) -> torch.Tensor:
    """Seven-point Laplacian with homogeneous Neumann boundaries."""
    p = pad_edge(a)
    return (p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2]
            + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
            + p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
            - 6.0 * p[1:-1, 1:-1, 1:-1])


def grad_center(a: torch.Tensor):
    """Central gradient ``(gx, gy, gz)``."""
    p = pad_edge(a)
    gx = 0.5 * (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2])
    gy = 0.5 * (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1])
    gz = 0.5 * (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1])
    return gx, gy, gz


def face_avg(a: torch.Tensor, axis: int) -> torch.Tensor:
    """Centre -> face average along ``axis`` (0=z, 1=y, 2=x)."""
    n = a.shape[axis]
    shape = list(a.shape)
    shape[axis] = n + 1
    f = torch.zeros(shape, dtype=a.dtype, device=a.device)
    lo = a.narrow(axis, 0, n - 1)
    hi = a.narrow(axis, 1, n - 1)
    mid = 0.5 * (lo + hi)
    f.narrow(axis, 1, n - 1).copy_(mid)
    f.narrow(axis, 0, 1).copy_(a.narrow(axis, 0, 1))
    f.narrow(axis, n, 1).copy_(a.narrow(axis, n - 1, 1))
    return f


def face_diff(a: torch.Tensor, axis: int) -> torch.Tensor:
    """Face -> centre difference along ``axis``."""
    n = a.shape[axis]
    return a.narrow(axis, 1, n - 1) - a.narrow(axis, 0, n - 1)


def upwind(a: torch.Tensor, u: torch.Tensor, axis: int) -> torch.Tensor:
    """``u da/daxis`` with first-order upwinding; boundary fluxes zero."""
    dm = a - torch.roll(a, 1, dims=axis)
    dp = torch.roll(a, -1, dims=axis) - a
    keep = [slice(None)] * a.dim()
    keep[axis] = slice(0, 1)
    dm = dm.clone()
    dm[tuple(keep)] = 0.0
    keep[axis] = slice(-1, None)
    dp = dp.clone()
    dp[tuple(keep)] = 0.0
    return u * torch.where(u > 0, dm, dp)


def mac_flux(ph: torch.Tensor, u: torch.Tensor, axis: int, reverse: bool = False) -> torch.Tensor:
    """Face flux ``phi u`` along ``axis`` (MacCormack corrector when ``reverse``)."""
    n = u.shape[axis]
    shape = list(ph.shape)
    shape[axis] = n
    f = torch.zeros(shape, dtype=ph.dtype, device=ph.device)
    ul = u.narrow(axis, 1, n - 2)
    lo = ph.narrow(axis, 0, n - 2)
    hi = ph.narrow(axis, 1, n - 2)
    up = torch.where(ul > 0, hi, lo) if reverse else torch.where(ul > 0, lo, hi)
    f.narrow(axis, 1, n - 2).copy_(ul * up)
    return f


def mac_divergence(ph: torch.Tensor, uxf: torch.Tensor, uyf: torch.Tensor,
                   uzf: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Conservative ``div(phi u)`` on a MAC cell."""
    fx = mac_flux(ph, uxf, 2, reverse)
    fy = mac_flux(ph, uyf, 1, reverse)
    fz = mac_flux(ph, uzf, 0, reverse)
    return (face_diff(fx, 2) + face_diff(fy, 1) + face_diff(fz, 0))


def cell_divergence(ux: torch.Tensor, uy: torch.Tensor, uz: torch.Tensor) -> torch.Tensor:
    return face_diff(ux, 2) + face_diff(uy, 1) + face_diff(uz, 0)


def extrapolate_into_mask(field: torch.Tensor, mask: torch.Tensor,
                          sweeps: int = 4) -> torch.Tensor:
    """Copy ``field`` from the fluid side into ``mask`` by neighbour means."""
    out = field.clone()
    w = (~mask).to(field.dtype)
    for _ in range(int(sweeps)):
        num = torch.zeros_like(out)
        den = torch.zeros_like(out)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
            q = torch.roll(out * w, shift, dims=axis)
            r = torch.roll(w, shift, dims=axis)
            if shift > 0:
                idx = [slice(None)] * 3
                idx[axis] = slice(0, 1)
            else:
                idx = [slice(None)] * 3
                idx[axis] = slice(-1, None)
            q[tuple(idx)] = 0.0
            r[tuple(idx)] = 0.0
            num = num + q
            den = den + r
        ok = mask & (den > 0)
        out = torch.where(ok, num / torch.clamp(den, min=1e-9), out)
        w = torch.where(ok, torch.zeros_like(w), w)
    return out


def connected_components(mask: torch.Tensor) -> torch.Tensor:
    """6-connected labels of a boolean mask (``0`` background, ``1..n`` parcels).

    Max-label propagation with early exit, same as the 2-D version; needed for
    the per-parcel gas relaxation and by the pocket diagnostics.
    """
    nz, ny, nx = mask.shape
    idx = torch.arange(1, nz * ny * nx + 1, dtype=torch.int64,
                       device=mask.device).reshape(nz, ny, nx)
    lab = torch.where(mask, idx, torch.zeros_like(idx))
    for _ in range(nz + ny + nx):
        prev = lab
        cand = lab.clone()
        cand[1:, :, :] = torch.maximum(cand[1:, :, :], lab[:-1, :, :])
        cand[:-1, :, :] = torch.maximum(cand[:-1, :, :], lab[1:, :, :])
        cand[:, 1:, :] = torch.maximum(cand[:, 1:, :], lab[:, :-1, :])
        cand[:, :-1, :] = torch.maximum(cand[:, :-1, :], lab[:, 1:, :])
        cand[:, :, 1:] = torch.maximum(cand[:, :, 1:], lab[:, :, :-1])
        cand[:, :, :-1] = torch.maximum(cand[:, :, :-1], lab[:, :, 1:])
        lab = torch.where(mask, cand, torch.zeros_like(cand))
        if torch.equal(lab, prev):
            break
    uniq, inv = torch.unique(lab[mask], return_inverse=True)
    if uniq.numel() == 0:
        return torch.zeros_like(lab)
    out = torch.zeros_like(lab)
    out[mask] = (inv.reshape(-1) + 1).to(lab.dtype)
    return out
