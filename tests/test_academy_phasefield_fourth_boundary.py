"""Independent edge-assembly and discrete CH energy regression (CPU)."""

import numpy as np
import pytest
import torch

from tensorlbm.phasefield.operators import laplacian_2d_4th


def graph(mask, boundary):
    shape = mask.shape
    n = mask.size
    result = np.zeros((n, n))
    for dim in (0, 1):
        d = np.zeros_like(result)
        for i in np.ndindex(shape):
            j = list(i)
            j[dim] += 1
            if j[dim] == shape[dim]:
                if boundary == "no_flux":
                    continue
                j[dim] = 0
            j = tuple(j)
            if mask[i] or mask[j] or i == j:
                continue
            a, b = np.ravel_multi_index(i, shape), np.ravel_multi_index(j, shape)
            d[a, a] -= 1
            d[b, b] -= 1
            d[a, b] += 1
            d[b, a] += 1
        result += d - d @ d / 12
    return result


@pytest.mark.parametrize("shape", [(1, 2), (2, 3), (5, 7), (7, 9)])
@pytest.mark.parametrize("boundary", ["periodic", "no_flux"])
@pytest.mark.parametrize("obstacle", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix(shape, boundary, obstacle, dtype):
    mask = np.zeros(shape, dtype=bool)
    if obstacle:
        mask[:, shape[1] // 2] = True
    m = torch.from_numpy(mask)
    ref = graph(mask, boundary)
    eye = torch.eye(mask.size, dtype=dtype)
    matrix = np.column_stack(
        [
            laplacian_2d_4th(v.reshape(shape), boundary=boundary, solid_mask=m).numpy().ravel()
            for v in eye
        ]
    )
    tol = 2e-6 if dtype == torch.float32 else 1e-12
    assert np.max(np.abs(matrix - ref)) < tol
    assert np.max(np.abs(matrix.sum(axis=0))) < tol
    assert np.max(np.abs(matrix - matrix.T)) < tol
    assert np.linalg.eigvalsh(matrix.astype(float)).max() < tol
    x = torch.randn(
        shape, generator=torch.Generator().manual_seed(52), dtype=dtype, requires_grad=True
    )
    y = torch.randn(shape, generator=torch.Generator().manual_seed(53), dtype=dtype)
    out = laplacian_2d_4th(x, boundary=boundary, solid_mask=m)
    (grad,) = torch.autograd.grad((out * y).sum(), x)
    np.testing.assert_allclose(grad.numpy().ravel(), ref.T @ y.numpy().ravel(), rtol=tol, atol=tol)


@pytest.mark.parametrize("boundary", ["periodic", "no_flux"])
def test_cosine(boundary):
    errors = []
    for n in (16, 32, 64, 128):
        x = (torch.arange(n, dtype=torch.float64) + 0.5) / n
        k = np.pi * (2 if boundary == "periodic" else 1)
        u = torch.cos(k * x).repeat(n, 1)
        r = n * n * laplacian_2d_4th(u, boundary=boundary) + k * k * u
        errors.append(float(r.square().mean().sqrt()))
    assert min(np.log2(np.array(errors[:-1]) / errors[1:])) > 3.9


@pytest.mark.parametrize("boundary", ["periodic", "no_flux"])
@pytest.mark.parametrize("obstacle", [False, True])
def test_ch(boundary, obstacle):
    # Independent semi-discrete CH model, NOT production LBM time integrator.
    shape = (8, 12)
    mask = np.zeros(shape, dtype=bool)
    if obstacle:
        mask[:, 4] = mask[:, 9] = True
    m = torch.from_numpy(mask)
    l = graph(mask, boundary)
    active = ~mask.ravel()
    x = torch.from_numpy(np.random.default_rng(42).uniform(-0.3, 0.3, shape))
    x[m] = 0
    ref = x.numpy().ravel().copy()
    dt, kappa = 0.005, 0.1

    def energy(u):
        return float(np.sum((u[active] ** 2 - 1) ** 2 / 4) - kappa / 2 * u @ l @ u)

    def lap(u):
        return laplacian_2d_4th(u, boundary=boundary, solid_mask=m)

    e0 = energy(ref)
    prev = e0
    mass = float(x.sum())
    drift = rise = error = 0.0
    for _ in range(200):
        mu = x**3 - x - kappa * lap(x)
        x = x + dt * lap(mu)
        ref += dt * (l @ (ref**3 - ref - kappa * l @ ref))
        now = x.numpy().ravel()
        e = energy(now)
        rise = max(rise, e - prev)
        prev = e
        drift = max(drift, abs(float(x.sum()) - mass))
        error = max(error, float(np.max(np.abs(now - ref))))
    print(
        f"{boundary} wall={obstacle}: mass={drift:.3e} rise={rise:.3e} trajectory={error:.3e} E={e0:.9f}->{prev:.9f}"
    )
    assert drift < 1e-12 and rise < 1e-12 and error < 1e-12
    assert prev < e0
    assert torch.count_nonzero(x[m]) == 0
