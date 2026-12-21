"""Periodic split PLIC for prescribed divergence-free face Courant fields."""

import torch

from .plic_geometry import plic_offset_2d


def _strip(alpha, nx, ny, c, axis):
    """Signed liquid area in a nonzero Courant-width donor strip."""
    w = c.abs()
    norm = torch.hypot(nx, ny)
    nx, ny = nx / norm, ny / norm
    offset = plic_offset_2d(alpha, nx, ny)
    normal = nx if axis == 1 else ny
    center = c.sign() * (1 - w) / 2
    ax = nx.abs() * (w if axis == 1 else 1)
    ay = ny.abs() * (w if axis == 0 else 1)
    a, b = torch.minimum(ax, ay), torch.maximum(ax, ay)
    total = a + b
    z = torch.minimum((offset - normal * center + total / 2).clamp_min(0), total)
    q = torch.minimum(z, total - z)
    safe_a = torch.where(a > 0, a, torch.ones_like(a))
    lower = torch.where((a > 0) & (q < a), q.square() / (2 * safe_a * b), (q - a / 2) / b)
    return c * torch.where(z <= total / 2, lower, 1 - lower)


def _sweep(alpha, c, axis, mask, eps, tol):
    sx = (torch.roll(alpha, 1, 0) + 2 * alpha + torch.roll(alpha, -1, 0)) / 4
    sy = (torch.roll(alpha, 1, 1) + 2 * alpha + torch.roll(alpha, -1, 1)) / 4
    nx = (torch.roll(sx, 1, 1) - torch.roll(sx, -1, 1)) / 2
    ny = (torch.roll(sy, 1, 0) - torch.roll(sy, -1, 0)) / 2

    def donor(v):
        return torch.where(c >= 0, v, torch.roll(v, -1, axis))

    f, nx, ny = donor(alpha), donor(nx), donor(ny)
    mixed = (c != 0) & (f > eps) & (f < 1 - eps)
    resolved = torch.hypot(nx, ny) >= eps
    use = mixed & resolved
    flux = c * f
    flux[use] = _strip(f[use], nx[use], ny[use], c[use], axis)
    stretch = mask * (c - torch.roll(c, 1, axis))
    result = alpha - flux + torch.roll(flux, 1, axis) + stretch
    if not bool(torch.isfinite(result).all()) or bool(((result < -tol) | (result > 1 + tol)).any()):
        raise ValueError("PLIC sweep violated bounds; no clipping performed")
    return result, int((mixed & ~resolved).sum()), int(use.sum())


def advect_plic_variable_2d(alpha, cx, cy, *, step=0):
    """Return (alpha, fallback_face_count, geometric_face_count).

    Arrays are (y,x); cx[j,i] and cy[j,i] are signed high-side face
    Courant numbers. Periodic, unit square cells; discrete divergence must
    vanish and the sum of absolute adjacent face Courants per axis <= 1.
    The Weymouth-Yue-style indicator is frozen for both sweeps. No clipping
    of evolved alpha, no wall/3D/compressible/coupled or AD claim.
    """
    if alpha.ndim != 2 or min(alpha.shape) < 3 or alpha.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected 2-D float32/float64 alpha, dimensions >= 3")
    if any(
        v.shape != alpha.shape or v.dtype != alpha.dtype or v.device != alpha.device
        for v in (cx, cy)
    ):
        raise ValueError("face shape, dtype and device must match alpha")
    if not isinstance(step, int) or step < 0:
        raise ValueError("step must be nonnegative integer")
    eps, tol, divtol = (
        (1e-12, 1e-10, 1e-12) if alpha.dtype == torch.float64 else (1e-6, 5e-6, 5e-7)
    )
    if not all(bool(torch.isfinite(v).all()) for v in (alpha, cx, cy)):
        raise ValueError("nonfinite inputs")
    if bool(((alpha < -tol) | (alpha > 1 + tol)).any()):
        raise ValueError("invalid volume fractions")
    dx, dy = cx - torch.roll(cx, 1, 1), cy - torch.roll(cy, 1, 0)
    if bool(((dx + dy).abs() > divtol).any()):
        raise ValueError("discrete divergence is not zero")
    if any(
        bool((c.abs() + torch.roll(c, 1, axis).abs() > 1).any())
        for c, axis in ((cx, 1), (cy, 0))
    ):
        raise ValueError("directional CFL exceeded")
    mask = (alpha >= 0.5).to(alpha.dtype)
    result, fallback, geometric = alpha.clone(), 0, 0
    sweeps = [(cx, 1), (cy, 0)]
    for c, axis in sweeps if step % 2 == 0 else reversed(sweeps):
        result, nf, ng = _sweep(result, c, axis, mask, eps, tol)
        fallback += nf
        geometric += ng
    return result, fallback, geometric
