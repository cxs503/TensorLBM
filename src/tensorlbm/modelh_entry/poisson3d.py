"""Three-dimensional pressure solvers for the MAC projection.

Same three solvers as :mod:`tensorlbm.modelh_entry.poisson`, lifted to 3-D:

``poisson_neumann3``
    ``alpha*lap(p) - beta*p = rhs`` with Neumann boundaries, diagonalised by a
    separable orthonormal DCT-III/II along each axis (``beta > 0`` removes the
    singular zero mode, which is how the gas EOS fixes the pressure level).
``solve_pressure3``
    ``div((1/rho) grad p) = rhs``, constant-coefficient DCT step used as a
    defect-correction preconditioner; matrix-free CG when a large ``beta`` is
    present.
``solve_pressure_dirichlet3``
    Ghost fluid: Poisson on the liquid side only, ``p = p_g`` across the
    interface, solved for the pressure **increment**.

Field layout ``(nz, ny, nx)``.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .poisson import cosine_matrix

_CACHE: dict = {}


def _along(a: torch.Tensor, mat: torch.Tensor, axis: int, transpose: bool) -> torch.Tensor:
    """Apply a 1-D transform matrix along one axis of a 3-D tensor."""
    m = mat.transpose(0, 1) if transpose else mat
    return torch.tensordot(m, a.movedim(axis, 0), dims=([1], [0])).movedim(0, axis)


def dctn3(a: torch.Tensor) -> torch.Tensor:
    out = a
    for axis in (0, 1, 2):
        out = _along(out, cosine_matrix(a.shape[axis], a.dtype, a.device), axis, False)
    return out


def idctn3(a: torch.Tensor) -> torch.Tensor:
    out = a
    for axis in (0, 1, 2):
        out = _along(out, cosine_matrix(a.shape[axis], a.dtype, a.device), axis, True)
    return out


def _eigenvalues(shape, dtype, device) -> torch.Tensor:
    nz, ny, nx = shape
    def eig(n):
        k = torch.arange(n, dtype=dtype, device=device)
        return -4.0 * torch.sin(math.pi * k / (2.0 * n)) ** 2
    lz = eig(nz).reshape(nz, 1, 1)
    ly = eig(ny).reshape(1, ny, 1)
    lx = eig(nx).reshape(1, 1, nx)
    return lz + ly + lx


def poisson_neumann3(rhs: torch.Tensor, alpha: float = 1.0, beta: float = 0.0) -> torch.Tensor:
    """``alpha*lap(p) - beta*p = rhs`` with zero normal gradient on all sides."""
    lam = _eigenvalues(rhs.shape, rhs.dtype, rhs.device) * alpha - beta
    if abs(beta) < 1e-14 * max(1.0, abs(alpha)):
        lam = lam.clone()
        lam[0, 0, 0] = 1.0
        out = idctn3(dctn3(rhs) / lam)
        return out - out.mean()
    return idctn3(dctn3(rhs) / lam)


def apply_variable(q: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor, az: torch.Tensor,
                   beta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``sum_faces w (q_nb - q) - beta*q`` with edge (Neumann) boundaries."""
    qe = torch.cat([q[:, :, 1:], q[:, :, -1:]], dim=2)
    qw = torch.cat([q[:, :, :1], q[:, :, :-1]], dim=2)
    qn = torch.cat([q[:, 1:, :], q[:, -1:, :]], dim=1)
    qs = torch.cat([q[:, :1, :], q[:, :-1, :]], dim=1)
    qu = torch.cat([q[1:, :, :], q[-1:, :, :]], dim=0)
    qd = torch.cat([q[:1, :, :], q[:-1, :, :]], dim=0)
    out = (ax[:, :, 1:] * (qe - q) + ax[:, :, :-1] * (qw - q)
           + ay[:, 1:, :] * (qn - q) + ay[:, :-1, :] * (qs - q)
           + az[1:, :, :] * (qu - q) + az[:-1, :, :] * (qd - q))
    if beta is not None:
        out = out - beta * q
    return out


def cg_helmholtz3(rhs: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor, az: torch.Tensor,
                  beta: torch.Tensor, iters: int = 200, tol: float = 1e-9) -> torch.Tensor:
    """Jacobi-preconditioned CG on ``(-div(1/rho grad) + beta) p = -rhs``.

    ``apply_variable`` already carries a ``-beta q`` term, so the *positive*
    EOS shift has to be assembled explicitly here.  Getting this sign wrong makes
    the operator indefinite, ``d.A.d`` negative, and CG returns the zero vector;
    a closed gas pocket then never builds up pressure at all.
    """
    diag = (ax[:, :, 1:] + ax[:, :, :-1] + ay[:, 1:, :] + ay[:, :-1, :]
            + az[1:, :, :] + az[:-1, :, :]) + beta

    def aop(q: torch.Tensor) -> torch.Tensor:
        return -apply_variable(q, ax, ay, az, None) + beta * q

    b = -rhs
    x = torch.zeros_like(rhs)
    r = b.clone()
    z = r / diag
    d = z.clone()
    rz = float((r * z).sum())
    bn = float(torch.sqrt((b * b).sum())) + 1e-30
    for _ in range(int(iters)):
        ad = aop(d)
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


def solve_pressure3(rhs: torch.Tensor, rhx: torch.Tensor, rhy: torch.Tensor,
                    rhz: torch.Tensor, p0: Optional[torch.Tensor] = None,
                    iters: int = 8, tol: float = 1e-12,
                    beta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``div((1/rho) grad p) = rhs`` with Neumann boundaries."""
    ax, ay, az = 1.0 / rhx, 1.0 / rhy, 1.0 / rhz
    inv_avg = float(ax.mean())
    p = torch.zeros_like(rhs) if p0 is None else p0.clone()
    if beta is not None and float(beta.max()) > 1e3 * inv_avg:
        return cg_helmholtz3(rhs, ax, ay, az, beta, iters=max(iters, 120))
    bm = 0.0 if beta is None else float(beta.mean())
    for _ in range(int(iters)):
        r = rhs - apply_variable(p, ax, ay, az, beta)
        if float(r.abs().max()) < tol:
            break
        p = p + poisson_neumann3(r, alpha=inv_avg, beta=bm)
    return p


def solve_pressure_dirichlet3(rhs: torch.Tensor, rhx: torch.Tensor, rhy: torch.Tensor,
                              rhz: torch.Tensor, liq: torch.Tensor, pgas: torch.Tensor,
                              p0: Optional[torch.Tensor] = None, iters: int = 600,
                              tol: float = 1e-10) -> Tuple[torch.Tensor, float]:
    """Ghost-fluid projection in 3-D: solve in the liquid, ``p = pgas`` in the gas."""
    nz, ny, nx = rhs.shape
    ax, ay, az = 1.0 / rhx, 1.0 / rhy, 1.0 / rhz
    liq = liq.to(torch.bool)
    gas = ~liq
    zc = torch.zeros_like(rhs)

    wx = torch.zeros((nz, ny, nx + 1), dtype=rhs.dtype, device=rhs.device)
    wx[:, :, 1:-1] = torch.where(liq[:, :, :-1] | liq[:, :, 1:], ax[:, :, 1:-1],
                                torch.zeros_like(ax[:, :, 1:-1]))
    wy = torch.zeros((nz, ny + 1, nx), dtype=rhs.dtype, device=rhs.device)
    wy[:, 1:-1, :] = torch.where(liq[:, :-1, :] | liq[:, 1:, :], ay[:, 1:-1, :],
                                torch.zeros_like(ay[:, 1:-1, :]))
    wz = torch.zeros((nz + 1, ny, nx), dtype=rhs.dtype, device=rhs.device)
    wz[1:-1, :, :] = torch.where(liq[:-1, :, :] | liq[1:, :, :], az[1:-1, :, :],
                                torch.zeros_like(az[1:-1, :, :]))

    # A liquid cell whose every face is either a solid wall or the outer edge has
    # ``deg ~ 0``: it is decoupled from the projection.  Leaving it in makes the
    # CG iterate on a singular row and diverge (seen as ``p ~ 1e23`` in a closed
    # bubble), so those cells are frozen at their previous pressure.
    deg = (wx[:, :, 1:] + wx[:, :, :-1] + wy[:, 1:, :] + wy[:, :-1, :]
           + wz[1:, :, :] + wz[:-1, :, :])
    deg_max = float(deg.max()) if deg.numel() else 0.0
    liq_orig = liq
    liq = liq & (deg > 1e-6 * deg_max) if deg_max > 0 else liq
    gas = ~liq

    # Dirichlet contributions, moved to the right-hand side
    w_we = wx[:, :, 1:-1] * torch.where(liq[:, :, :-1] & gas[:, :, 1:], pgas[:, :, 1:], zc[:, :, :-1])
    w_ew = wx[:, :, 1:-1] * torch.where(gas[:, :, :-1] & liq[:, :, 1:], pgas[:, :, :-1], zc[:, :, 1:])
    w_sn = wy[:, 1:-1, :] * torch.where(liq[:, :-1, :] & gas[:, 1:, :], pgas[:, 1:, :], zc[:, :-1, :])
    w_ns = wy[:, 1:-1, :] * torch.where(gas[:, :-1, :] & liq[:, 1:, :], pgas[:, :-1, :], zc[:, 1:, :])
    w_du = wz[1:-1, :, :] * torch.where(liq[:-1, :, :] & gas[1:, :, :], pgas[1:, :, :], zc[:-1, :, :])
    w_ud = wz[1:-1, :, :] * torch.where(gas[:-1, :, :] & liq[1:, :, :], pgas[:-1, :, :], zc[1:, :, :])
    pad = torch.nn.functional.pad
    bgas = (pad(w_we, (0, 1)) + pad(w_ew, (1, 0))
            + pad(w_sn, (0, 0, 0, 1)) + pad(w_ns, (0, 0, 1, 0))
            + pad(w_du, (0, 0, 0, 0, 0, 1)) + pad(w_ud, (0, 0, 0, 0, 1, 0)))

    def apply(q: torch.Tensor) -> torch.Tensor:
        qf = torch.where(liq, q, zc)
        qe = torch.cat([qf[:, :, 1:], zc[:, :, :1]], dim=2)
        qw = torch.cat([zc[:, :, :1], qf[:, :, :-1]], dim=2)
        qn = torch.cat([qf[:, 1:, :], zc[:, :1, :]], dim=1)
        qs = torch.cat([zc[:, :1, :], qf[:, :-1, :]], dim=1)
        qu = torch.cat([qf[1:, :, :], zc[:1, :, :]], dim=0)
        qd = torch.cat([zc[:1, :, :], qf[:-1, :, :]], dim=0)
        r = (wx[:, :, 1:] * (qf - qe) + wx[:, :, :-1] * (qf - qw)
             + wy[:, 1:, :] * (qf - qn) + wy[:, :-1, :] * (qf - qs)
             + wz[1:, :, :] * (qf - qu) + wz[:-1, :, :] * (qf - qd))
        return r * liq

    b = ((-rhs + bgas) * liq).reshape(-1)
    safe_deg = torch.where(liq, deg, torch.ones_like(deg)).reshape(-1)
    diag = torch.where(liq, torch.clamp(deg, min=1e-30), torch.ones_like(deg)).reshape(-1)
    if p0 is None:
        x = torch.zeros(nz * ny * nx, dtype=rhs.dtype, device=rhs.device)
    else:
        x = torch.where(liq, p0, zc).reshape(-1)
    # A Neumann part requires a compatible right-hand side: drop the mean over the
    # active liquid cells, otherwise no solution exists and the CG runs away.
    if bool(liq.any()):
        b = (b - b[liq.reshape(-1)].mean() * liq.reshape(-1).to(rhs.dtype))
    r = b - apply(x.reshape(nz, ny, nx)).reshape(-1)
    b0 = max(float(b.abs().max()), 1e-30)
    res0 = float(r.abs().max()) / b0
    res = res0

    # Gauss-Seidel sweeps (over-relaxation is *not* safe here: the frozen cells
    # break consistent ordering and SOR with omega > 1 amplifies instead of
    # damping).  Plain omega = 1 is the M-matrix iteration and always contracts
    # from a zero start, which is what a ghost-fluid projection needs.
    q = x.reshape(nz, ny, nx).clone()
    liq_f = liq.reshape(-1).to(rhs.dtype)
    res = res0
    for _ in range(int(iters)):
        aq = apply(q).reshape(-1)
        qn = (b + safe_deg * q.reshape(-1) - aq) / safe_deg
        q = torch.where(liq, (q.reshape(-1) + (qn - q.reshape(-1))).reshape(nz, ny, nx), q)
        res = float(((b - apply(q).reshape(-1)) * liq_f).abs().max()) / b0
        if res < tol:
            break
        x = q.reshape(-1)
    out = torch.where(liq, x.reshape(nz, ny, nx), pgas)
    if p0 is not None:
        # frozen (decoupled) liquid cells keep their previous pressure
        out = torch.where(liq | gas, out, torch.where(liq_orig, p0, pgas))
    return out, res
