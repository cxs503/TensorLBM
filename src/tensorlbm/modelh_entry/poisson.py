"""Pressure solvers for the MAC projection.

Three solvers, each with a measured reason to exist:

``poisson_neumann``
    Constant-coefficient ``alpha*lap(p) - beta*p = rhs`` with homogeneous Neumann
    boundaries, diagonalised by an orthonormal DCT-II.  ``beta > 0`` removes the
    singular zero mode and therefore *fixes the absolute pressure level* — that
    is exactly what a locally compressible gas does in a low-Mach projection.

``solve_pressure``
    Variable-coefficient ``div((1/rho) grad p) = rhs``.  A constant-coefficient
    DCT solve is used as the initial guess and defect-corrected; solving with a
    constant coefficient at a 10:1 density jump over-corrects the gas by 10x and
    diverges within ten steps.  When a large ``beta`` (gas compressibility) is
    present the operator loses the DCT structure and matrix-free CG is used.

``solve_pressure_dirichlet``
    Ghost-fluid variant: the Poisson equation is solved on the liquid side only,
    with ``p = p_g`` imposed as a Dirichlet value across the interface.  CG must
    act on a linear operator, so the Dirichlet contribution is moved to the
    right-hand side.

All solves use the same sign convention ``L(q) = sum_faces w (q_nb - q) = rhs``.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

import torch.fft

from . import operators as _ops
from .operators import face_diff

_CMAT_CACHE: dict = {}


def cosine_matrix(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Orthonormal DCT-II matrix ``M[k, j]`` (``scipy.fft.dct(..., norm='ortho')``)."""
    key = (n, dtype, str(device))
    mat = _CMAT_CACHE.get(key)
    if mat is None:
        k = torch.arange(n, dtype=dtype, device=device).reshape(n, 1)
        j = torch.arange(n, dtype=dtype, device=device).reshape(1, n)
        mat = torch.cos(math.pi * (2.0 * j + 1.0) * k / (2.0 * n))
        mat = mat * math.sqrt(2.0 / n)
        mat[0, :] = mat[0, :] / math.sqrt(2.0)
        _CMAT_CACHE[key] = mat
    return mat


def dctn2(a: torch.Tensor) -> torch.Tensor:
    my = cosine_matrix(a.shape[0], a.dtype, a.device)
    mx = cosine_matrix(a.shape[1], a.dtype, a.device)
    return my @ a @ mx.transpose(0, 1)


def idctn2(a: torch.Tensor) -> torch.Tensor:
    my = cosine_matrix(a.shape[0], a.dtype, a.device)
    mx = cosine_matrix(a.shape[1], a.dtype, a.device)
    return my.transpose(0, 1) @ a @ mx


def _eigenvalues(nx: int, ny: int, dtype, device) -> torch.Tensor:
    kx = torch.arange(nx, dtype=dtype, device=device)
    ky = torch.arange(ny, dtype=dtype, device=device)
    lx = -4.0 * torch.sin(math.pi * kx / (2.0 * nx)) ** 2
    ly = -4.0 * torch.sin(math.pi * ky / (2.0 * ny)) ** 2
    return ly.reshape(ny, 1) + lx.reshape(1, nx)


def _eigenvalues_px(nx: int, ny: int, dtype, device) -> torch.Tensor:
    """Eigenvalues for periodic-x / Neumann-y: FFT in x, DCT-II in y."""
    kx = torch.arange(nx, dtype=dtype, device=device)
    ky = torch.arange(ny, dtype=dtype, device=device)
    lx = -4.0 * torch.sin(math.pi * kx / nx) ** 2
    ly = -4.0 * torch.sin(math.pi * ky / (2.0 * ny)) ** 2
    return ly.reshape(ny, 1) + lx.reshape(1, nx)


def _cosmat_for(a: torch.Tensor) -> torch.Tensor:
    """Cosine matrix with the *real* precision matching ``a`` (FFT gives complex)."""
    real = torch.float64 if a.dtype in (torch.complex128, torch.float64) else torch.float32
    return cosine_matrix(a.shape[0], real, a.device).to(a.dtype)


def dct_y(a: torch.Tensor) -> torch.Tensor:
    return _cosmat_for(a) @ a


def idct_y(a: torch.Tensor) -> torch.Tensor:
    return _cosmat_for(a).transpose(0, 1) @ a


def poisson_periodic_x(rhs: torch.Tensor, alpha: float = 1.0, beta: float = 0.0) -> torch.Tensor:
    """``alpha*lap(p) - beta*p = rhs``, periodic in x, zero normal gradient in y.

    x is diagonalised by an FFT (the periodic second difference has eigenvalues
    ``-4 sin^2(pi k / nx)``) and y by the same DCT-II the Neumann solver uses.
    """
    ny, nx = rhs.shape
    lam = _eigenvalues_px(nx, ny, rhs.dtype, rhs.device) * alpha - beta
    fixed = abs(beta) < 1e-14 * max(1.0, abs(alpha))
    if fixed:
        lam = lam.clone()
        lam[0, 0] = 1.0
    spec = torch.fft.fft(rhs.to(torch.complex128 if rhs.dtype == torch.float64
                               else torch.complex64), dim=1)
    coef = dct_y(spec)
    out = idct_y(coef / lam.to(coef.dtype))
    out = torch.fft.ifft(out, dim=1).real.to(rhs.dtype)
    if fixed:
        out = out - out.mean()
    return out


def poisson_neumann(rhs: torch.Tensor, alpha: float = 1.0, beta: float = 0.0) -> torch.Tensor:
    """``alpha*lap(p) - beta*p = rhs`` with zero normal gradient on all sides."""
    ny, nx = rhs.shape
    lam = _eigenvalues(nx, ny, rhs.dtype, rhs.device) * alpha - beta
    if abs(beta) < 1e-14 * max(1.0, abs(alpha)):
        lam = lam.clone()
        lam[0, 0] = 1.0
        out = idctn2(dctn2(rhs) / lam)
        return out - out.mean()
    return idctn2(dctn2(rhs) / lam)


def _apply_variable(q: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor,
                    beta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``sum_faces w (q_nb - q) - beta*q`` with edge (Neumann) boundaries."""
    if _ops._PERIODIC_X:
        qe = torch.cat([q[:, 1:], q[:, :1]], dim=1)
        qw = torch.cat([q[:, -1:], q[:, :-1]], dim=1)
    else:
        qe = torch.cat([q[:, 1:], q[:, -1:]], dim=1)
        qw = torch.cat([q[:, :1], q[:, :-1]], dim=1)
    qn = torch.cat([q[1:, :], q[-1:, :]], dim=0)
    qs = torch.cat([q[:1, :], q[:-1, :]], dim=0)
    out = (ax[:, 1:] * (qe - q) + ax[:, :-1] * (qw - q)
           + ay[1:, :] * (qn - q) + ay[:-1, :] * (qs - q))
    if beta is not None:
        out = out - beta * q
    return out


def cg_helmholtz(rhs: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor,
                 beta: torch.Tensor, iters: int = 200, tol: float = 1e-9) -> torch.Tensor:
    """Jacobi-preconditioned CG on ``-div(1/rho grad p) + beta*p = -rhs``.

    The operator is symmetric positive definite for ``beta > 0``, so the zero
    mode is not singular and the absolute pressure level is set by the EOS.
    """
    diag = 4.0 * 0.25 * (ax[:, 1:] + ax[:, :-1] + ay[1:, :] + ay[:-1, :]) + beta
    b = -rhs
    x = torch.zeros_like(rhs)
    r = b.clone()
    z = r / diag
    d = z.clone()
    rz = float((r * z).sum())
    bn = float(torch.sqrt((b * b).sum())) + 1e-30
    for _ in range(int(iters)):
        ad = _apply_variable(d, ax, ay, beta)
        dad = float((d * ad).sum())
        if dad <= 0.0:
            break
        al = rz / dad
        x = x + al * d
        r = r - al * ad
        if float(torch.sqrt((r * r).sum())) < tol * bn:
            break
        z = r / diag
        rz2 = float((r * z).sum())
        d = z + (rz2 / rz) * d
        rz = rz2
    return x


def solve_pressure(rhs: torch.Tensor, rhx: torch.Tensor, rhy: torch.Tensor,
                   p0: Optional[torch.Tensor] = None, iters: int = 8,
                   tol: float = 1e-12, beta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``div((1/rho) grad p) = rhs``, Neumann boundaries, optional compressibility."""
    ax = 1.0 / rhx
    ay = 1.0 / rhy
    inv_avg = float(ax.mean())
    p = torch.zeros_like(rhs) if p0 is None else p0.clone()

    if beta is not None and float(beta.max()) > 1e3 * inv_avg:
        return cg_helmholtz(rhs, ax, ay, beta, iters=max(iters, 120))
    bm = 0.0 if beta is None else float(beta.mean())
    nx = rhs.shape[1]
    ny = rhs.shape[0]
    for _ in range(int(iters)):
        r = rhs - _apply_variable(p, ax, ay, beta)
        if float(r.abs().max()) < tol:
            break
        base = poisson_periodic_x if _ops._PERIODIC_X else poisson_neumann
        p = p + base(r, alpha=inv_avg, beta=bm)
    return p


def solve_pressure_dirichlet(rhs: torch.Tensor, rhx: torch.Tensor, rhy: torch.Tensor,
                             liq: torch.Tensor, pgas: torch.Tensor,
                             p0: Optional[torch.Tensor] = None,
                             iters: int = 600,
                             tol: float = 1e-10) -> Tuple[torch.Tensor, float]:
    """Ghost-fluid projection: Poisson only in the liquid, ``p = p_gas`` across the interface.

    Returns ``(p, relative_residual)``.  ``p`` equals ``pgas`` in gas cells.

    Why: writing gas compressibility as a ``beta*p`` term turns the interface
    band into a rigid shell — the liquid body then moves at exactly ``U/2`` and
    the gas at exactly zero.  Giving the liquid a Dirichlet free boundary lets
    ``div u = 0`` be satisfied by a uniform velocity.
    """
    ny, nx = rhs.shape
    ax = 1.0 / rhx
    ay = 1.0 / rhy
    liq = liq.to(torch.bool)
    gas = ~liq
    wx = torch.zeros((ny, nx + 1), dtype=rhs.dtype, device=rhs.device)
    wx[:, 1:-1] = torch.where(liq[:, :-1] | liq[:, 1:], ax[:, 1:-1],
                              torch.zeros_like(ax[:, 1:-1]))
    wy = torch.zeros((ny + 1, nx), dtype=rhs.dtype, device=rhs.device)
    wy[1:-1, :] = torch.where(liq[:-1, :] | liq[1:, :], ay[1:-1, :],
                              torch.zeros_like(ay[1:-1, :]))

    zc = torch.zeros_like(rhs)
    wxe = wx[:, 1:-1]
    wye = wy[1:-1, :]
    # x direction: face j couples W=j-1 and E=j
    w_we = wxe * torch.where(liq[:, :-1] & gas[:, 1:], pgas[:, 1:], zc[:, :-1])
    w_ew = wxe * torch.where(gas[:, :-1] & liq[:, 1:], pgas[:, :-1], zc[:, 1:])
    # y direction: face j couples S=j-1 and N=j
    w_sn = wye * torch.where(liq[:-1, :] & gas[1:, :], pgas[1:, :], zc[:-1, :])
    w_ns = wye * torch.where(gas[:-1, :] & liq[1:, :], pgas[:-1, :], zc[1:, :])
    bgas = (torch.nn.functional.pad(w_we, (0, 1)) + torch.nn.functional.pad(w_ew, (1, 0))
            + torch.nn.functional.pad(w_sn, (0, 0, 0, 1))
            + torch.nn.functional.pad(w_ns, (0, 0, 1, 0)))

    def apply(q: torch.Tensor) -> torch.Tensor:
        qf = torch.where(liq, q, torch.zeros_like(q))
        qe = torch.cat([qf[:, 1:], torch.zeros((ny, 1), dtype=q.dtype, device=q.device)], dim=1)
        qw = torch.cat([torch.zeros((ny, 1), dtype=q.dtype, device=q.device), qf[:, :-1]], dim=1)
        qn = torch.cat([qf[1:, :], torch.zeros((1, nx), dtype=q.dtype, device=q.device)], dim=0)
        qs = torch.cat([torch.zeros((1, nx), dtype=q.dtype, device=q.device), qf[:-1, :]], dim=0)
        r = (wx[:, 1:] * (qf - qe) + wx[:, :-1] * (qf - qw)
             + wy[1:, :] * (qf - qn) + wy[:-1, :] * (qf - qs))
        return r * liq

    b = ((-rhs + bgas) * liq).reshape(-1)
    diag = torch.where(liq, torch.clamp(wx[:, 1:] + wx[:, :-1] + wy[1:, :] + wy[:-1, :], min=1e-12),
                       torch.ones_like(rhs)).reshape(-1)
    if p0 is None:
        x = torch.zeros(ny * nx, dtype=rhs.dtype, device=rhs.device)
    else:
        x = torch.where(liq, p0, torch.zeros_like(p0)).reshape(-1)
    r = b - apply(x.reshape(ny, nx)).reshape(-1)
    z = r / diag
    d = z.clone()
    rz = float((r * z).sum())
    b0 = max(float(b.abs().max()), 1e-30)
    res = float(r.abs().max()) / b0
    for _ in range(int(iters)):
        if res < tol:
            break
        ad = apply(d.reshape(ny, nx)).reshape(-1)
        dad = float((d * ad).sum())
        if dad <= 0.0:
            break
        al = rz / dad
        x = x + al * d
        r = r - al * ad
        z = r / diag
        rz2 = float((r * z).sum())
        d = z + (rz2 / rz) * d
        rz = rz2
        res = float(r.abs().max()) / b0
    q = torch.where(liq, x.reshape(ny, nx), pgas)
    return q, res
