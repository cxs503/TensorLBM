"""Regression tests for fail-closed relaxation-time validation in the GEMM AD step."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm, kernels, moment_matrices

COLLISIONS = ("bgk", "mrt", "cumulant")
INVALID_TAUS = (
    0.5,
    -0.1,
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    None,
    "0.8",
    0.8 + 0.0j,
    torch.tensor([0.8], dtype=torch.float64),
    torch.tensor([0.8, 0.9], dtype=torch.float64),
    torch.tensor(True),
    torch.tensor(0.8 + 0.0j),
    torch.tensor(float("nan"), dtype=torch.float64),
    torch.tensor(float("inf"), dtype=torch.float64),
)


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(182576)
    rho = torch.ones(3, 3, 3, dtype=dtype)
    u = 0.01 * torch.randn(3, 3, 3, 3, generator=gen, dtype=dtype)
    f = equilibrium3d(rho, u[0], u[1], u[2])
    return f + 1.0e-5 * torch.randn(19, 3, 3, 3, generator=gen, dtype=dtype)


@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize("tau", INVALID_TAUS)
def test_step_rejects_invalid_tau(collision: str, tau) -> None:
    with pytest.raises(ValueError, match="tau"):
        differentiable_step_gemm(_state(), tau=tau, collision=collision)


@pytest.mark.parametrize("constructor", [kernels, moment_matrices])
@pytest.mark.parametrize(
    "tau",
    [
        0.5,
        -0.1,
        float("nan"),
        float("inf"),
        True,
        torch.tensor([0.8], dtype=torch.float64),
        torch.tensor(True),
        torch.tensor(0.8 + 0.0j),
    ],
)
def test_matrix_constructors_reject_invalid_tau(constructor, tau) -> None:
    with pytest.raises(ValueError, match="tau"):
        constructor(tau)


@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize("tau", [0.500001, 1, np.float64(0.8)])
def test_step_accepts_valid_real_scalars(collision: str, tau) -> None:
    out = differentiable_step_gemm(_state(), tau=tau, collision=collision)
    assert out.shape == (19, 3, 3, 3)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_valid_scalar_tensor_keeps_autograd_connection(collision: str, dtype: torch.dtype) -> None:
    f = _state(dtype)
    probe = torch.randn(f.shape, generator=torch.Generator().manual_seed(182577), dtype=dtype)
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    out = differentiable_step_gemm(f, tau=tau, collision=collision)
    (grad,) = torch.autograd.grad((out * probe).sum(), tau)
    assert grad.ndim == 0
    assert torch.isfinite(grad)
    assert float(grad.detach()) != 0.0


@pytest.mark.parametrize("collision", COLLISIONS)
def test_fp64_tensor_tau_gradient_matches_centered_difference(collision: str) -> None:
    f = _state(torch.float64)
    probe = torch.randn(
        f.shape, generator=torch.Generator().manual_seed(182578), dtype=torch.float64
    )
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(f, tau=tau, collision=collision)
    (grad,) = torch.autograd.grad((out * probe).sum(), tau)
    eps = 1.0e-5
    plus = differentiable_step_gemm(f, tau=0.8 + eps, collision=collision)
    minus = differentiable_step_gemm(f, tau=0.8 - eps, collision=collision)
    fd = ((plus * probe).sum() - (minus * probe).sum()) / (2.0 * eps)
    rel = abs(float(grad.detach()) - float(fd.detach())) / max(abs(float(fd.detach())), 1.0e-30)
    assert rel <= 1.0e-6


@pytest.mark.parametrize("form", ["split", "packed"])
def test_bgk_forms_keep_forward_and_gradient_parity(form: str) -> None:
    f = _state(torch.float64)
    probe = torch.randn(
        f.shape, generator=torch.Generator().manual_seed(182579), dtype=torch.float64
    )
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    tensor_out = differentiable_step_gemm(f, tau=tau, form=form)
    float_out = differentiable_step_gemm(f, tau=0.8, form=form)
    assert torch.equal(tensor_out, float_out)
    (grad,) = torch.autograd.grad((tensor_out * probe).sum(), tau)
    assert torch.isfinite(grad)


def test_kernel_tensor_tau_remains_graph_connected() -> None:
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    k = kernels(tau, dtype=torch.float64)
    assert k.M.requires_grad
    (grad,) = torch.autograd.grad(k.M.sum(), tau)
    assert torch.isfinite(grad)
    assert float(grad.detach()) != 0.0


def test_validation_does_not_mutate_tau_or_its_grad() -> None:
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    differentiable_step_gemm(_state(), tau=tau)
    assert float(tau.detach()) == 0.8
    assert tau.grad is None
