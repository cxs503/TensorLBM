"""Independent exact rectangle and discrete streamfunction references."""

import math

import pytest
import torch

from tensorlbm.plic_variable import _strip, advect_plic_variable_2d


def faces(n, dtype=torch.float64):
    a = torch.arange(n, dtype=dtype) * (2 * math.pi / n)
    p = a.sin()[:, None] * a.sin()[None, :]
    corner = torch.roll(p, (-1, -1), (0, 1))
    k = 0.2 / (2 * math.pi / n)
    return k * (corner - torch.roll(p, -1, 1)), -k * (corner - torch.roll(p, -1, 0))


def rectangle(n):
    a = torch.arange(n, dtype=torch.float64) / n
    x = (torch.minimum(a + 1 / n, torch.tensor(0.63, dtype=a.dtype)) - a.clamp_min(0.27)).clamp_min(
        0
    ) * n
    y = (torch.minimum(a + 1 / n, torch.tensor(0.71, dtype=a.dtype)) - a.clamp_min(0.38)).clamp_min(
        0
    ) * n
    return y[:, None] * x[None, :]


def test_reversal():
    errors = []
    for n in (32, 64, 128):
        cx, cy = faces(n)
        initial = rectangle(n)
        f = initial.clone()
        drift, fallback, geometric = 0.0, 0, 0
        for k in range(n // 2):
            s = 1 if k < n // 4 else -1
            f, nf, ng = advect_plic_variable_2d(f, s * cx, s * cy, step=k)
            drift = max(drift, float((f.mean() - initial.mean()).abs()))
            fallback += nf
            geometric += ng
        error = float((f - initial).abs().mean())
        errors.append(error)
        print(n, error, drift, fallback, geometric)
        assert drift < 1e-12 and error < 0.03 and fallback == 0 and geometric > 0
        assert f.min() >= -1e-10 and f.max() <= 1 + 1e-10
    assert errors[0] > errors[1] > errors[2]


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 5e-6)])
@pytest.mark.parametrize("phase", [0.0, 1.0])
def test_pure(dtype, tol, phase):
    cx, cy = faces(32, dtype)
    f = torch.full_like(cx, phase)
    out, nf, ng = advect_plic_variable_2d(f, cx, cy)
    assert (out - f).abs().max() < tol and nf == ng == 0


def test_omission_counterexample():
    n = 32
    cx, cy = faces(n)
    bad = 1 - cx + torch.roll(cx, 1, 1)
    q = math.pi / n
    expected = 0.2 / (2 * q) * 4 * math.sin(q) ** 2 * math.cos(q) ** 2
    assert abs(float(bad.max() - 1) - expected) < 1e-12
    assert bad.clamp(0, 1).mean() < 1 - 0.001


def test_reject():
    cx, cy = faces(16)
    f = torch.zeros_like(cx)
    cx[0, 0] += 0.01
    with pytest.raises(ValueError, match="divergence"):
        advect_plic_variable_2d(f, cx, cy)
    with pytest.raises(ValueError, match="CFL"):
        advect_plic_variable_2d(f, torch.full_like(f, 0.6), torch.zeros_like(f))


def polygon_area(rect, nx, ny, d):
    """Independent half-plane polygon clipping, no PLIC inverse."""
    x0, x1, y0, y1 = rect
    vertices = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    out = []
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        fa, fb = nx * a[0] + ny * a[1] - d, nx * b[0] + ny * b[1] - d
        if fa <= 0:
            out.append(a)
        if fa * fb < 0:
            t = fa / (fa - fb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(out, out[1:] + out[:1]))) / 2


def test_independent_strip():
    rows = []
    for nx, ny in [(1.0, 0.0), (0.0, 1.0), (3.0, 4.0), (-4.0, 3.0), (1.0, -1.0)]:
        norm = math.hypot(nx, ny)
        nx, ny = nx / norm, ny / norm
        for d in (-0.2, 0.17):
            alpha = polygon_area((-0.5, 0.5, -0.5, 0.5), nx, ny, d)
            for c in (-0.4, -0.07, 0.1, 0.35):
                for axis in (0, 1):
                    lo, hi = (-0.5, -0.5 - c) if c < 0 else (0.5 - c, 0.5)
                    rect = (lo, hi, -0.5, 0.5) if axis == 1 else (-0.5, 0.5, lo, hi)
                    expected = math.copysign(polygon_area(rect, nx, ny, d), c)
                    args = [torch.tensor([v], dtype=torch.float64) for v in (alpha, nx, ny, c)]
                    rows.append(abs(float(_strip(*args, axis)) - expected))
    print("strip checks", len(rows), max(rows))
    assert len(rows) == 80 and max(rows) < 1e-13


def test_float32_reversal():
    n = 64
    cx, cy = faces(n, torch.float32)
    initial = rectangle(n).float()
    f = initial.clone()
    drift = 0.0
    for k in range(n // 2):
        s = 1 if k < n // 4 else -1
        f, _, _ = advect_plic_variable_2d(f, s * cx, s * cy, step=k)
        drift = max(drift, abs(float(f.double().mean() - initial.double().mean())))
    error = float((f - initial).abs().mean())
    print("fp32", error, drift)
    assert drift < 5e-6 and error < 0.03
    assert torch.equal(initial, rectangle(n).float())
