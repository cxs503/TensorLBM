"""Periodic 2-D PLIC transport for prescribed spatially uniform Courant numbers.

This is not a variable-velocity or coupled multiphase solver. Array order is
(y, x); the outward normal defines liquid by n dot x <= d in a unit cell.
"""

import math

import torch

from .plic_geometry import plic_offset_2d


def _strip(alpha, nx, ny, c, axis):
    """Analytic rectangle/half-plane area; inputs are mixed cells."""
    w = abs(c)
    length = torch.hypot(nx, ny)
    nx, ny = nx / length, ny / length
    d = plic_offset_2d(alpha, nx, ny)
    normal = nx if axis == 1 else ny
    center = math.copysign((1 - w) / 2, c)
    ax = nx.abs() * (w if axis == 1 else 1)
    ay = ny.abs() * (w if axis == 0 else 1)
    a, b = torch.minimum(ax, ay), torch.maximum(ax, ay)
    total = a + b
    # Saturating the geometric integral outside the rectangle is not
    # clipping the evolved volume fraction.
    z = torch.minimum((d - normal * center + total / 2).clamp_min(0), total)
    q = torch.minimum(z, total - z)
    safe_a = torch.where(a > 0, a, torch.ones_like(a))
    lower = torch.where((a > 0) & (q < a), q.square() / (2 * safe_a * b), (q - a / 2) / b)
    return w * torch.where(z <= total / 2, lower, 1 - lower)


def _sweep(alpha, c, axis, eps, tol):
    if c == 0:
        return alpha, 0
    if abs(c) == 1:
        return torch.roll(alpha, int(c), dims=axis), 0
    # Negative Youngs gradient: outward normal of liquid.
    sx = (torch.roll(alpha, 1, 0) + 2 * alpha + torch.roll(alpha, -1, 0)) / 4
    sy = (torch.roll(alpha, 1, 1) + 2 * alpha + torch.roll(alpha, -1, 1)) / 4
    nx = (torch.roll(sx, 1, 1) - torch.roll(sx, -1, 1)) / 2
    ny = (torch.roll(sy, 1, 0) - torch.roll(sy, -1, 0)) / 2
    mixed = (alpha > eps) & (alpha < 1 - eps)
    resolved = torch.hypot(nx, ny) >= eps
    use = mixed & resolved
    flux = abs(c) * alpha
    flux[use] = _strip(alpha[use], nx[use], ny[use], c, axis)
    result = alpha - flux + torch.roll(flux, 1 if c > 0 else -1, dims=axis)
    if not bool(torch.isfinite(result).all()) or bool(((result < -tol) | (result > 1 + tol)).any()):
        raise ValueError("PLIC sweep violated bounds; no clipping performed")
    return result, int((mixed & ~resolved).sum().item())


def advect_plic_uniform_2d(alpha, cx, cy, *, step=0):
    """Return (new alpha, unresolved-normal count) for one periodic split step.

    cx and cy are scalar Courant numbers in [-1, 1]. Alternate sweep order
    using step. Small roundoff excursions are retained, not clipped. No
    claim of differentiability, arbitrary topology, or general velocity.
    """
    if alpha.ndim != 2 or min(alpha.shape) < 3 or alpha.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected a 2-D float32/float64 field with dimensions >= 3")
    if not all(isinstance(c, (float, int)) and math.isfinite(c) and abs(c) <= 1 for c in (cx, cy)):
        raise ValueError("Courant numbers must be finite scalars in [-1, 1]")
    if not isinstance(step, int) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    eps, tol = (1e-12, 1e-10) if alpha.dtype == torch.float64 else (1e-6, 5e-6)
    if not bool(torch.isfinite(alpha).all()) or bool(((alpha < -tol) | (alpha > 1 + tol)).any()):
        raise ValueError("invalid volume fractions")
    result, count = alpha.clone(), 0
    sweeps = [(cx, 1), (cy, 0)]
    for c, axis in sweeps if step % 2 == 0 else reversed(sweeps):
        result, fallback = _sweep(result, c, axis, eps, tol)
        count += fallback
    return result, count
