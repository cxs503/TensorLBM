"""Paired D2Q9 local collision linearization on CPU or GPU.

Supports fixed collision matrices (BGK/MRT), not state-dependent rates,
forcing, or boundary operators. The density clamp must be inactive.
"""

from __future__ import annotations

import math

import torch
from torch.func import jacrev, vmap

from ..d2q9 import W_EXACT, C, equilibrium, macroscopic


def collision_map(f: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
    """Post-collision populations, f shape (...,9), constant 9x9 operator.

    Uses the production D2Q9 macroscopic and equilibrium primitives.
    Callers must supply valid states. This function is transform-compatible.
    """
    grid = f.reshape(-1, 9).T.unsqueeze(-1)
    rho, ux, uy = macroscopic(grid)
    feq = equilibrium(rho, ux, uy).squeeze(-1).T.reshape_as(f)
    return f - (f - feq) @ operator.T


def collision_jacobian_batch(
    f: torch.Tensor,
    operator: torch.Tensor,
    *,
    backend: str = "analytic",
    fd_step: float = 1e-5,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Return d f_post_i / d f_j, shape (...,9,9).

    Analytic and central-FD paths do not call AD. AD batches local 9x9
    Jacobians, never a global dense Jacobian. A fixed operator is assumed.
    Finite differences use a per-state population-scaled perturbation.
    """
    if f.ndim < 1 or f.shape[-1] != 9 or f.numel() == 0 or not f.is_floating_point():
        raise ValueError("f must be a nonempty floating tensor ending in 9 populations")
    if operator.shape != (9, 9) or operator.device != f.device or operator.dtype != f.dtype:
        raise ValueError("operator must be a matching 9x9 tensor")
    if backend not in {"analytic", "finite_difference", "ad"}:
        raise ValueError("unknown derivative backend")
    if chunk_size is not None and (chunk_size < 1 or backend != "ad"):
        raise ValueError("positive chunk_size is supported only by ad")
    if not bool(torch.isfinite(f).all() and torch.isfinite(operator).all()):
        raise ValueError("non-finite collision inputs")
    flat = f.reshape(-1, 9)
    rho = flat.sum(-1)
    if not bool((rho > 1e-12).all()):
        raise ValueError("density clamp must be inactive")
    eye = torch.eye(9, dtype=f.dtype, device=f.device)
    if backend == "analytic":
        c = C.to(device=f.device, dtype=f.dtype)
        w = f.new_tensor(W_EXACT)
        u = (flat @ c) / rho[:, None]
        cu = u @ c.T
        a = w * (1 + 3 * cu + 4.5 * cu.square() - 1.5 * u.square().sum(-1, keepdim=True))
        b = w[None, :, None] * ((3 + 9 * cu)[..., None] * c - 3 * u[:, None, :])
        jeq = a[..., None] + b @ (c - u[:, None, :]).transpose(-1, -2)
        jac = eye - operator @ (eye - jeq)
    elif backend == "finite_difference":
        if not math.isfinite(fd_step) or fd_step <= 0:
            raise ValueError("fd_step must be positive and finite")
        eps = fd_step * flat.abs().amax(-1).clamp_min(1.0)
        if not bool((rho - eps > 1e-12).all()):
            raise ValueError("finite difference crosses the density clamp")
        delta = eps[:, None, None] * eye
        plus = collision_map(flat[:, None, :] + delta, operator)
        minus = collision_map(flat[:, None, :] - delta, operator)
        jac = ((plus - minus) / (2 * eps[:, None, None])).transpose(-1, -2)
    else:

        def one(q):
            return collision_map(q, operator)

        jac = vmap(jacrev(one), chunk_size=chunk_size)(flat)
    return jac.reshape(*f.shape[:-1], 9, 9)
