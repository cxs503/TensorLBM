"""Local single-interface height curvature on a periodic 2D Cartesian grid."""

import math

import torch


def local_height_curvature_2d(alpha, h=1.0):
    """Return (curvature, valid, mixed), in physical inverse-length units.

    Convex liquid has positive curvature. Bulk and unresolved mixed cells
    return NaN, never a fabricated zero. Axis and window selection are discrete.
    Only periodic grids with at least 12 cells in each direction are supported.
    """
    if (
        alpha.ndim != 2
        or min(alpha.shape) < 12
        or alpha.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("expected 2D floating grid with dimensions >= 12")
    if not math.isfinite(h) or h <= 0:
        raise ValueError("invalid grid spacing")
    if not bool((torch.isfinite(alpha) & (alpha >= 0) & (alpha <= 1)).all()):
        raise ValueError("invalid volume fraction")
    eps = max(1e-8, 8 * torch.finfo(alpha.dtype).eps)
    mixed = (alpha > eps) & (alpha < 1 - eps)
    gx = torch.roll(alpha, -1, 1) - torch.roll(alpha, 1, 1)
    gy = torch.roll(alpha, -1, 0) - torch.roll(alpha, 1, 0)
    prefer_x = gx.abs() > gy.abs()

    def axis_candidate(axis):
        out = torch.full_like(alpha, float("nan"))
        found = torch.zeros_like(mixed)
        for shift in (0, -1, 1, -2, 2):
            heights, signs, monotone = [], [], []
            for t in (-1, 0, 1):
                col = torch.stack(
                    [
                        torch.roll(
                            alpha, (-(s + shift), -t) if axis == 0 else (-t, -(s + shift)), (0, 1)
                        )
                        for s in range(-3, 4)
                    ]
                )
                down = (col[0] >= 1 - eps) & (col[-1] <= eps)
                up = (col[0] <= eps) & (col[-1] >= 1 - eps)
                sign = up.to(alpha.dtype) - down.to(alpha.dtype)
                signs.append(sign)
                monotone.append(((col[1:] - col[:-1]) * sign >= -eps).all(0))
                heights.append(col.sum(0))
            ok = (
                mixed
                & ~found
                & (signs[0] != 0)
                & (signs[0] == signs[1])
                & (signs[1] == signs[2])
                & monotone[0]
                & monotone[1]
                & monotone[2]
            )
            left, center, right = heights
            slope = (right - left) / 2
            k = -(right - 2 * center + left) / (h * (1 + slope.square()).pow(1.5))
            out = torch.where(ok, k, out)
            found = found | ok
        return out, found

    ky, vy = axis_candidate(0)
    kx, vx = axis_candidate(1)
    use_x = vx & (prefer_x | ~vy)
    return torch.where(use_x, kx, ky), vx | vy, mixed
