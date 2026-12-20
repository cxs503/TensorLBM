"""Conservative two-dimensional PLIC cell geometry (unit square)."""

import torch


def plic_offset_2d(alpha: torch.Tensor, nx: torch.Tensor, ny: torch.Tensor) -> torch.Tensor:
    """Invert liquid area in [-1/2, 1/2]^2 for n_hat dot x <= d.

    All tensors have identical shape, device and float32/float64 dtype.
    Every normal, including pure cells, must be finite and nonzero. The
    returned offset is normalized by cell width; no transport is performed.
    """
    if alpha.dtype not in (torch.float32, torch.float64):
        raise ValueError("alpha must be float32 or float64")
    if any(
        v.shape != alpha.shape or v.device != alpha.device or v.dtype != alpha.dtype
        for v in (nx, ny)
    ):
        raise ValueError("normal shape, device and dtype must match alpha")
    if not all(bool(torch.isfinite(v).all()) for v in (alpha, nx, ny)):
        raise ValueError("inputs must be finite")
    if bool(((alpha < 0) | (alpha > 1)).any()):
        raise ValueError("alpha must lie in [0, 1]")
    scale = torch.maximum(nx.abs(), ny.abs())
    if bool((scale == 0).any()):
        raise ValueError("normal must be nonzero")
    x, y = nx.abs() / scale, ny.abs() / scale
    norm = torch.sqrt(x.square() + y.square())
    a = torch.minimum(x, y) / norm
    b = torch.maximum(x, y) / norm
    f = torch.minimum(alpha, 1 - alpha)
    t = torch.where(f <= a / (2 * b), torch.sqrt(2 * a * b * f), b * f + a / 2)
    half = (a + b) / 2
    return torch.where(alpha <= 0.5, t - half, half - t)
