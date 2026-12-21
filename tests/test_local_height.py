import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from tensorlbm.local_height import local_height_curvature_2d


def disk(n, cx, cy, r=0.25):
    # Independent reference: integrate the clipped vertical chord per cell.
    a = np.zeros((n, n))
    for j in range(n):
        y = (j + 0.5) / n - cy
        y -= round(y)
        b, t = y - 0.5 / n, y + 0.5 / n
        for i in range(n):
            x = (i + 0.5) / n - cx
            x -= round(x)
            lo, hi = max(-r, x - 0.5 / n), min(r, x + 0.5 / n)
            if lo >= hi or b >= r or t <= -r:
                continue

            def chord(s):
                z = math.sqrt(max(0.0, r * r - s * s))
                return max(0.0, min(t, z) - max(b, -z))

            points = [
                v
                for y0 in (b, t)
                if abs(y0) < r
                for v in (-math.sqrt(r * r - y0 * y0), math.sqrt(r * r - y0 * y0))
                if lo < v < hi
            ]
            a[j, i] = quad(chord, lo, hi, points=points, epsabs=1e-15)[0] * n * n
    return torch.from_numpy(np.clip(a, 0, 1))


@pytest.mark.parametrize("pos", ["center", "shift", "seam"])
def test_disk(pos):
    errors = []
    for n in (32, 64, 128, 256):
        cx, cy = {
            "center": (0.5, 0.5),
            "shift": (0.5 + 0.31 / n, 0.5 + 0.23 / n),
            "seam": (0.97 + 0.31 / n, 0.94 + 0.23 / n),
        }[pos]
        a = disk(n, cx, cy)
        k, valid, mixed = local_height_curvature_2d(a, 1 / n)
        assert torch.equal(valid, mixed)
        assert torch.isnan(k[~valid]).all()
        assert abs(a.mean().item() - math.pi / 16) < 1e-12
        err = ((k[valid] / 4 - 1).square().mean().sqrt()).item()
        errors.append(err)
        # Old global-column formula (fixed production 2D branch arithmetic).
        H = a.sum(0)
        slope = (H.roll(-1) - H.roll(1)) / 2
        old = -(H.roll(-1) - 2 * H + H.roll(1)) * n / (1 + slope.square()).pow(1.5)
        olderr = ((old.expand_as(a)[mixed] / 4 - 1).square().mean().sqrt()).item()
        print(pos, n, int(mixed.sum()), err, olderr)
        assert olderr > 0.5
        kc, vc, mc = local_height_curvature_2d(1 - a, 1 / n)
        assert torch.equal(vc, valid) and torch.equal(mc, mixed)
        assert torch.max((kc[vc] + k[valid]).abs()) < 1e-9
    assert errors[-1] < 0.001
    assert min(math.log2(a / b) for a, b in zip(errors, errors[1:])) >= 1.8


def test_planar_and_thin():
    a = torch.zeros((32, 32), dtype=torch.float64)
    a[5:15] = 1
    a[4] = 0.4
    a[15] = 0.6
    for f in (a, a.T):
        k, valid, mixed = local_height_curvature_2d(f)
        assert torch.equal(valid, mixed) and (k[valid] == 0).all()
    a.zero_()
    a[15:17] = 0.7
    k, valid, mixed = local_height_curvature_2d(a)
    assert int(mixed.sum()) == 64 and not valid.any() and torch.isnan(k).all()


def test_fp32():
    a = disk(64, 0.5, 0.5).float()
    k, valid, mixed = local_height_curvature_2d(a, 1 / 64)
    assert torch.equal(valid, mixed)
    assert ((k[valid] / 4 - 1).square().mean().sqrt()) < 0.005


@pytest.mark.parametrize(
    "a,h",
    [(torch.zeros(8, 8), 1), (torch.full((12, 12), float("nan")), 1), (torch.zeros(12, 12), 0)],
)
def test_reject(a, h):
    with pytest.raises(ValueError):
        local_height_curvature_2d(a, h)
