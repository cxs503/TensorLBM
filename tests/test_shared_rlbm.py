import pytest
import torch

from tensorlbm import d2q9, d3q19, d3q27, solver, solver3d


def _rational_weights(lat, dtype):
    """Independent rational weights in the lattice's direction ordering."""
    by_norm = {
        9: (4 / 9, 1 / 9, 1 / 36),
        19: (1 / 3, 1 / 18, 1 / 36),
        27: (8 / 27, 2 / 27, 1 / 54, 1 / 216),
    }[len(lat.C)]
    norm2 = lat.C.square().sum(dim=1).tolist()
    return torch.tensor([by_norm[n] for n in norm2], dtype=dtype)


@pytest.mark.parametrize(
    "lat,macro,eq,collide,shape",
    [
        (d2q9, d2q9.macroscopic, d2q9.equilibrium, solver.collide_rlbm, (3, 5)),
        (d3q19, d3q19.macroscopic3d, d3q19.equilibrium3d, solver3d.collide_rlbm3d, (2, 3, 5)),
        (d3q27, d3q27.macroscopic27, d3q27.equilibrium27, d3q27.collide_rlbm27, (2, 3, 5)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projection(lat, macro, eq, collide, shape, dtype):
    f = (
        torch.rand((len(lat.C), *shape), generator=torch.Generator().manual_seed(43), dtype=dtype)
        + 0.1
    ).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    c = lat.C.to(dtype)
    w = _rational_weights(lat, dtype)
    feq = eq(*macro(f))
    pi = torch.einsum("qa,qb,q...->ab...", c, c, f - feq)
    h = torch.einsum("qa,qb->qab", c, c) - torch.eye(c.shape[1], dtype=dtype) / 3
    expected = feq + (1 - 1 / tau) * 4.5 * w.view((-1,) + (1,) * len(shape)) * torch.einsum(
        "qab,ab...->q...", h, pi
    )
    actual = collide(f, tau)
    tol = 5e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    a = torch.autograd.grad(actual.square().sum(), (f, tau))
    b = torch.autograd.grad(expected.square().sum(), (f, tau))
    for got, want in zip(a, b):
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "lat,collide,shape",
    [
        (d2q9, solver.collide_rlbm, (1, 1)),
        (d3q19, solver3d.collide_rlbm3d, (1, 1, 1)),
        (d3q27, d3q27.collide_rlbm27, (1, 1, 1)),
    ],
)
def test_fp64_shear_mode_relaxation(lat, collide, shape):
    """A pure Hermite shear mode relaxes by 1-1/tau, including its AD."""
    dtype = torch.float64
    c = lat.C.to(dtype)
    w = _rational_weights(lat, dtype)
    mode = c[:, 0] * c[:, 1]
    amplitude = torch.tensor(0.02, dtype=dtype, requires_grad=True)
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    f = (w * (1.0 + 9.0 * amplitude * mode)).reshape(-1, *shape)
    out = collide(f, tau)
    shear = (out.reshape(-1) * mode).sum()
    expected = (1.0 - 1.0 / tau) * amplitude
    # The analytic equilibrium and shear-mode moments do not use the
    # implementation's weight table. FP32->FP64 contamination fails this.
    tol = 64 * torch.finfo(dtype).eps
    torch.testing.assert_close(out.sum(), torch.ones((), dtype=dtype), rtol=0, atol=tol)
    torch.testing.assert_close(shear, expected, rtol=0, atol=tol)
    da, dt = torch.autograd.grad(shear, (amplitude, tau))
    torch.testing.assert_close(da, 1.0 - 1.0 / tau, rtol=0, atol=tol)
    torch.testing.assert_close(dt, amplitude / tau.square(), rtol=0, atol=tol)
