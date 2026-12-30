"""Differentiable Guo (2002) body force for the GEMM LBM step.

The differentiable GEMM step (:func:`tensorlbm.gemm_step.differentiable_step_gemm`) and the
production autograd chain had no volumetric force term: every differentiable drive came from the
inlet equilibrium plane or the momentum-exchange probe.  A constant pressure gradient (periodic
channel driven by a body force), an actuator / buoyancy / wind source or a differentiable control
input all need one.

This module adds the standard Guo second-order forcing to the BGK collision in GEMM form::

    u* = (J + F / 2) / rho
    f_col = (1 - 1/tau) f + (1/tau) feq(rho, u*) + S
    S_q = (1 - 1/(2 tau)) w_q [ 3 (c_q - u*) . F + 9 (c_q . u*) (c_q . F) ]

(the ``c_s^2 = 1/3`` D3Q19 form; identical algebra to
:func:`tensorlbm.rotating_frame.guo_forcing_delta`).  The moment vector ``[rho, J*, K*]`` with
``J* = J + F/2`` and ``K* = J* (x) J* / rho`` feeds the same precomputed collision matrix ``M``,
so a zero force reproduces the force-free GEMM collision bit for bit.

Exact discrete properties (used as the primary verification surface, no external reference):

* per cell and per step ``sum_q c_q (f_col - f) = F`` and ``sum_q (f_col - f) = 0``;
* in a periodic box with a uniform constant force and a uniform initial state ``rho`` stays
  constant and ``J_n = n F`` after ``n`` streamed steps, so the velocity ramp is exact.
"""

from __future__ import annotations

import functools
import math

import torch

from .d3q19 import C as _C
from .gemm_step import W as _W

__all__ = [
    "validate_force",
    "guo_force_term",
    "collide_gemm_forced",
]


@functools.lru_cache(maxsize=16)
def _tables(dtype: torch.dtype, device: str):
    """Constant lattice tables ``(cx, cy, cz, w)``, each ``(19, 1)``."""
    c = torch.tensor(_C.tolist(), dtype=dtype, device=device)
    w = torch.tensor(_W, dtype=dtype, device=device).view(19, 1)
    return c[:, 0].view(19, 1), c[:, 1].view(19, 1), c[:, 2].view(19, 1), w


def validate_force(
    force,
    spatial_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Validate and normalise a body-force field; fail-closed on anything else.

    Accepted: a floating-point tensor (no bool / integer / complex) of finite values, shaped
    ``(3,)``, ``(3, 1, 1, 1)`` or ``(3, nz, ny, nx)`` matching *spatial_shape*.  Returns the
    force reshaped to ``(3, 1)`` (broadcast) or ``(3, N)`` on *device* / *dtype*; a tensor that
    requires grad keeps its graph connection through the cast.  Finiteness is checked again
    after the cast because a finite wider-dtype value can overflow the state dtype.
    """
    if not isinstance(force, torch.Tensor):
        raise ValueError("force must be a torch.Tensor")
    if force.is_complex() or force.dtype == torch.bool or not force.is_floating_point():
        raise ValueError(f"force must be a real floating-point tensor, got {force.dtype}")
    if force.ndim == 1:
        if tuple(force.shape) != (3,):
            raise ValueError(f"1-D force must have shape (3,), got {tuple(force.shape)}")
    elif force.ndim == 4:
        tail = tuple(force.shape[1:])
        if force.shape[0] != 3 or (tail != tuple(spatial_shape) and tail != (1, 1, 1)):
            raise ValueError(
                f"4-D force must have shape (3, {', '.join(str(n) for n in spatial_shape)}) "
                f"or (3, 1, 1, 1), got {tuple(force.shape)}"
            )
    else:
        raise ValueError(
            f"force must be (3,) or (3, nz, ny, nx), got shape {tuple(force.shape)}"
        )
    if not bool(torch.isfinite(force.detach()).all()):
        raise ValueError("force must be finite (no NaN or Inf)")
    f = force.to(dtype=dtype, device=device)
    if not bool(torch.isfinite(f.detach()).all()):
        raise ValueError(f"force must remain finite after conversion to {dtype} on {device}")
    if f.ndim == 1 or f.shape[1:] == (1, 1, 1):
        return f.reshape(3, 1)
    return f.reshape(3, -1)


def guo_force_term(u: torch.Tensor, force3: torch.Tensor, scale, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Guo second-order force term ``S_q`` (19, N) for velocity *u* (3, N) and source *force3* (3, N|1).

    *scale* is ``1 - 1/(2 tau)`` (Python float or 0-dim tensor, keeps the graph of a tensor tau).
    """
    cx, cy, cz, w = _tables(dtype, str(device))
    cu = cx * u[0] + cy * u[1] + cz * u[2]
    cf = cx * force3[0] + cy * force3[1] + cz * force3[2]
    uf = u[0] * force3[0] + u[1] * force3[1] + u[2] * force3[2]
    return scale * w * (3.0 * (cf - uf) + 9.0 * cu * cf)


def collide_gemm_forced(
    f: torch.Tensor,
    P: torch.Tensor,
    M: torch.Tensor,
    force: torch.Tensor,
    tau,
    *,
    split: bool = False,
    backward_precision: str = "float64",
) -> torch.Tensor:
    """BGK collision with Guo forcing of ``(19, nz, ny, nx)`` populations, differentiable.

    *force* is already validated/normalised by :func:`validate_force` (``(3, 1)`` or ``(3, N)``
    at the state dtype).  ``P`` / ``M`` are the force-free collision matrices of
    :func:`tensorlbm.gemm_step.kernels` (``M`` carries ``1/tau`` and keeps a tensor tau connected).
    """
    from .gemm_step import _mm

    if isinstance(tau, torch.Tensor):
        scale = 1.0 - 0.5 / tau.to(dtype=f.dtype, device=f.device).reshape(())
    else:
        value = float(tau)
        if not math.isfinite(value) or value <= 0.5:
            raise ValueError("tau must be finite and greater than 0.5")
        scale = 1.0 - 0.5 / value
    q = f.shape[0]
    f2 = f.reshape(q, -1)
    rho_j = _mm(P, f2, backward_precision)  # (4, N)
    rho = rho_j[0]
    js = rho_j[1:4] + 0.5 * force  # momentum variable at u*
    jx, jy, jz = js[0], js[1], js[2]
    k_mom = torch.stack([jx * jx, jy * jy, jz * jz, jx * jy, jx * jz, jy * jz]) / rho
    rho_js = torch.cat([rho.unsqueeze(0), js], dim=0)  # (4, N)
    if split:
        f_col = (
            f2 * M[0, 0]
            + _mm(M[:, 19:23], rho_js, backward_precision)
            + _mm(M[:, 23:], k_mom, backward_precision)
        )
    else:
        f_col = _mm(M, torch.cat([f2, rho_js, k_mom], dim=0), backward_precision)
    u = js / rho
    f_col = f_col + guo_force_term(u, force, scale, f.dtype, f.device)
    return f_col.reshape(f.shape)
