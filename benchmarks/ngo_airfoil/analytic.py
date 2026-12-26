"""Equal-area reference for the one-coordinate (z only) comparison."""

import torch


def analytic(base, z):
    x, h, _, _ = base
    a = 2 * x - 1
    shape = x.sqrt() * 0.2969 + x * (-0.126 + x * (-0.3516 + x * (0.2843 - 0.1036 * x)))
    y = shape * torch.exp(z * a)
    y[0] = y[-1] = 0
    y = y * (torch.trapezoid(h, x) / torch.trapezoid(y, x))
    dz = y * (a - torch.trapezoid(y * a, x) / torch.trapezoid(y, x))
    return torch.stack((x, y, dz, torch.zeros_like(y)))
