"""Independent analytic geometry and transport controls for uniform PLIC."""

import math

import pytest
import torch

from tensorlbm.plic_transport import _strip, advect_plic_uniform_2d


def disk(n, cx, cy, r=0.22):
    def primitive(x):
        return (x * math.sqrt(max(0, r * r - x * x)) + r * r * math.asin(x / r)) / 2

    def q(x, y):
        sign = (1 if x >= 0 else -1) * (1 if y >= 0 else -1)
        x, y = min(r, abs(x)), min(r, abs(y))
        t = min(x, math.sqrt(max(0, r * r - y * y)))
        return sign * (t * y + primitive(x) - primitive(t))

    h = 1 / n
    rows = []
    for j in range(n):
        row = []
        for i in range(n):
            area = 0.0
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    x, y = i * h - cx - ox, j * h - cy - oy
                    if x >= r or x + h <= -r or y >= r or y + h <= -r:
                        continue
                    area += q(x + h, y + h) - q(x, y + h) - q(x + h, y) + q(x, y)
            row.append(max(0, min(1, area / h**2)))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float64)


def slab(n, start):
    row = [
        n
        * sum(
            max(0, min((i + 1) / n, start + 0.31 + k) - max(i / n, start + k)) for k in range(-2, 3)
        )
        for i in range(n)
    ]
    return torch.tensor(row, dtype=torch.float64).repeat(n, 1)


@pytest.mark.parametrize("c", [0.125, 0.25, 0.5, 0.75, 1.0])
def test_strip(c):
    a = torch.tensor([0.5], dtype=torch.float64)
    n = torch.ones_like(a)
    for axis in (0, 1):
        assert _strip(a, n, n, c, axis).item() == pytest.approx(c * c / 2, abs=1e-13)
        assert _strip(a, n, n, -c, axis).item() == pytest.approx(c - c * c / 2, abs=1e-13)


@pytest.mark.parametrize("cx,cy", [(0.5, 0), (-0.5, 0.25)])
def test_disk(cx, cy):
    errors = []
    for n in (32, 64, 128):
        f = disk(n, 0.67, 0.51)
        mass = f.mean().item()
        assert abs(mass - math.pi * 0.22**2) < 1e-12
        drift, fallback = 0.0, 0
        for step in range(n // 2):
            f, count = advect_plic_uniform_2d(f, cx, cy, step=step)
            fallback += count
            drift = max(drift, abs(f.mean().item() - mass))
            assert f.min() >= -1e-10 and f.max() <= 1 + 1e-10
        ref = disk(n, (0.67 + cx / 2) % 1, (0.51 + cy / 2) % 1)
        errors.append((f - ref).abs().mean().item())
        print(f"disk {n} {cx} {cy}: L1={errors[-1]:.12e} drift={drift:.3e} fallback={fallback}")
        assert drift < 1e-12 and fallback == 0
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < (6e-5 if cy == 0 else 3e-4)


@pytest.mark.parametrize("c", [-0.5, 0.5])
def test_slab(c):
    n = 64
    f = slab(n, 0.81)
    for step in range(n // 2):
        f, count = advect_plic_uniform_2d(f, c, 0, step=step)
        assert count == 0
    err = (f - slab(n, (0.81 + c / 2) % 1)).abs().mean().item()
    print(f"slab {c}: L1={err:.3e}")
    assert err < 1e-10


def test_fallback_and_rejection():
    f = torch.full((3, 5), 0.5, dtype=torch.float32)
    g, count = advect_plic_uniform_2d(f, 0.5, 0)
    assert count == 15 and torch.equal(f, g)
    assert torch.equal(advect_plic_uniform_2d(f, 0, 0)[0], f)
    for c in (1.01, float("nan")):
        with pytest.raises(ValueError):
            advect_plic_uniform_2d(f, c, 0)
    with pytest.raises(ValueError):
        advect_plic_uniform_2d(f + 1, 0.5, 0)
