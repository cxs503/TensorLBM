"""Independent square clipping and root reference for the PLIC kernel."""

import math

import pytest
import torch

from tensorlbm.plic_geometry import plic_offset_2d


def area(nx, ny, d):
    norm = math.hypot(nx, ny)
    nx, ny = nx / norm, ny / norm
    corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    poly = []
    for p, q in zip(corners, corners[1:] + corners[:1]):
        u = nx * p[0] + ny * p[1] - d
        v = nx * q[0] + ny * q[1] - d
        if u <= 0:
            poly.append(p)
        if u * v < 0:
            t = u / (u - v)
            poly.append(tuple(p[i] + t * (q[i] - p[i]) for i in range(2)))
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))) / 2


def reference(nx, ny, fraction):
    half = (abs(nx) + abs(ny)) / (2 * math.hypot(nx, ny))
    if fraction == 0:
        return -half
    if fraction == 1:
        return half
    lo, hi = -half, half
    for _ in range(64):
        mid = (lo + hi) / 2
        if area(nx, ny, mid) < fraction:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@pytest.mark.parametrize(
    "dtype,area_tol,offset_tol", [(torch.float64, 1e-13, 1e-9), (torch.float32, 3e-7, 3e-6)]
)
def test_geometry(dtype, area_tol, offset_tol):
    normals = [(math.cos(i * math.pi / 12), math.sin(i * math.pi / 12)) for i in range(24)]
    normals += [(1, 0), (0, -1), (1, 1e-12), (-1, 1e-9), (1e-12, -1), (2, 3), (-4, 1), (1, -1)]
    fractions = [0, 1e-8, 1e-5, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1 - 1e-5, 1 - 1e-8, 1]
    rows = torch.tensor([(f, x, y) for x, y in normals for f in fractions], dtype=dtype)
    a, x, y = rows.T
    d = plic_offset_2d(a, x, y)
    ae = max(abs(area(float(i), float(j), float(k)) - float(f)) for f, i, j, k in zip(a, x, y, d))
    de = max(
        abs(reference(float(i), float(j), float(f)) - float(k)) for f, i, j, k in zip(a, x, y, d)
    )
    scale = (plic_offset_2d(a, x * 17, y * 17) - d).abs().max().item()
    complement = (plic_offset_2d(1 - a, -x, -y) + d).abs().max().item()
    print(dtype, len(rows), ae, de, scale, complement)
    assert ae <= area_tol and de <= offset_tol
    assert scale <= area_tol
    # The rounded complement need not preserve the input near pure phases.
    # Compare it against its own independent area and offset reference.
    ac = 1 - a
    dc = plic_offset_2d(ac, -x, -y)
    ce = max(
        abs(area(float(i), float(j), float(k)) - float(f)) for f, i, j, k in zip(ac, -x, -y, dc)
    )
    co = max(
        abs(reference(float(i), float(j), float(f)) - float(k))
        for f, i, j, k in zip(ac, -x, -y, dc)
    )
    print("rounded complement", ce, co)
    assert ce <= area_tol and co <= offset_tol
    if dtype == torch.float64:
        assert complement <= 1e-12
    else:
        assert complement > offset_tol  # FP32 1-1e-8 rounds to 1
    assert abs(area(1, 1, 0.1 - 0.5) - 0.1) > 0.005


@pytest.mark.parametrize(
    "a,x,y", [(-0.1, 1, 0), (1.1, 1, 0), (0.5, 0, 0), (float("nan"), 1, 0), (0.5, float("inf"), 1)]
)
def test_invalid(a, x, y):
    with pytest.raises(ValueError):
        plic_offset_2d(*(torch.tensor(v, dtype=torch.float64) for v in (a, x, y)))


def test_contract():
    with pytest.raises(ValueError):
        plic_offset_2d(torch.ones(2), torch.ones(3), torch.ones(2))
    with pytest.raises(ValueError):
        plic_offset_2d(torch.ones(2), torch.ones(2).double(), torch.ones(2))
