"""Differentiable D3Q19 wall-force probe for wall-model coefficients.

This module composes the existing implicit wall-law solver with the production
D3Q19 Guo body-force kernel.  It is a closure-level application probe: the
input velocity is the tangential velocity at a near-wall cell, and the output
is the forced distribution plus wall-stress diagnostics.  It does not claim
ship-scale drag accuracy.
"""

from __future__ import annotations

import torch

from .boundary.wall_model import guo_body_force_d3q19
from .theme_adapp_1229_2117_11_wall_field_ad import differentiable_solve_u_tau_field

__all__ = ["differentiable_wall_force_d3q19"]


def differentiable_wall_force_d3q19(
    f: torch.Tensor,
    ut_x: torch.Tensor,
    ut_y: torch.Tensor,
    ut_z: torch.Tensor,
    near_mask: torch.Tensor,
    *,
    y: float | torch.Tensor,
    nu: float | torch.Tensor,
    nu_floor: float | torch.Tensor,
    law: str,
    kappa: float | torch.Tensor,
    b: float | torch.Tensor,
    iterations: int = 100,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply a wall-law traction through the D3Q19 Guo forcing kernel.

    ``ut_x``, ``ut_y`` and ``ut_z`` are tangential velocity components.  The
    wall-law parameters may be scalars or broadcastable tensors accepted by
    :func:`differentiable_solve_u_tau_field`.  The returned diagnostics contain
    ``u_tau``, ``tau_w`` and the three Eulerian force components.
    """
    if not isinstance(f, torch.Tensor):
        raise TypeError("f must be a torch.Tensor")
    if f.dtype not in (torch.float32, torch.float64):
        raise TypeError("f must be float32 or float64")
    if f.ndim != 4 or f.shape[0] != 19:
        raise ValueError("f must have shape (19, nz, ny, nx)")
    if not isinstance(near_mask, torch.Tensor) or near_mask.dtype != torch.bool:
        raise TypeError("near_mask must be a boolean torch.Tensor")
    if near_mask.shape != f.shape[1:]:
        raise ValueError("near_mask shape must match the spatial f shape")
    if near_mask.device != f.device:
        raise ValueError("near_mask must be on the same device as f")
    components = (ut_x, ut_y, ut_z)
    for name, value in zip(("ut_x", "ut_y", "ut_z"), components):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.dtype != f.dtype or value.device != f.device:
            raise TypeError(f"{name} must have the same dtype and device as f")
        if value.shape != f.shape[1:]:
            raise ValueError(f"{name} shape must match the spatial f shape")
    if not bool(torch.isfinite(f).all()):
        raise ValueError("f must be finite")

    speed_sq = ut_x.square() + ut_y.square() + ut_z.square()
    # ``sqrt(0)`` has an infinite derivative.  Evaluate the inactive branch
    # at one so a zero-velocity cell receives a finite zero velocity gradient.
    positive_speed = speed_sq > 0.0
    safe_speed_sq = torch.where(positive_speed, speed_sq, torch.ones_like(speed_sq))
    speed = torch.where(positive_speed, torch.sqrt(safe_speed_sq), torch.zeros_like(speed_sq))
    u_tau = differentiable_solve_u_tau_field(
        speed,
        y,
        nu,
        nu_floor=nu_floor,
        law=law,
        kappa=kappa,
        b=b,
        iterations=iterations,
    ).to(dtype=f.dtype)
    tau_w = u_tau.square()
    safe_speed = torch.where(speed > 0.0, speed, torch.ones_like(speed))
    inv_speed = torch.where(speed > 0.0, 1.0 / safe_speed, torch.zeros_like(speed))
    active = near_mask.to(dtype=f.dtype)
    coefficient = -tau_w * active
    fx = coefficient * ut_x * inv_speed
    fy = coefficient * ut_y * inv_speed
    fz = coefficient * ut_z * inv_speed
    forced = guo_body_force_d3q19(f, fx, fy, fz, ut_x, ut_y, ut_z)
    diagnostics = {"u_tau": u_tau, "tau_w": tau_w, "fx": fx, "fy": fy, "fz": fz}
    return forced, diagnostics
