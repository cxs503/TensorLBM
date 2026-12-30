"""Finite physical-rate contract for the GEMM MRT and TRT collision paths."""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm._collision_primitives import trt_relax
from tensorlbm.gemm_collision import (
    _opposite_matrix,
    collide_mrt_gemm,
    trt_relax_gemm,
)
from tensorlbm.solver3d import collide_mrt3d


def _rate(value: float, container: str, dtype: torch.dtype):
    return value if container == "python" else torch.tensor(value, dtype=dtype)


def _invalid_cases():
    cases = []
    for value in (-math.inf, -1.0, 0.0, 0.5, math.nan, math.inf):
        for container in ("python", "tensor"):
            cases.append(("mrt", "tau", value, container))
    for value in (0.5, math.nan, math.inf):
        for container in ("python", "tensor"):
            cases.append(("trt", "tau_plus", value, container))
    for value in (0.0, math.nan, math.inf):
        for container in ("python", "tensor"):
            cases.append(("trt", "lambda_trt", value, container))
    return cases


@pytest.mark.parametrize("family,rate_name,value,container", _invalid_cases())
def test_invalid_rates_fail_closed(family, rate_name, value, container) -> None:
    torch.manual_seed(190384)
    f = torch.randn(19, 2, 2, 2, dtype=torch.float64)
    feq = torch.randn_like(f)
    rate = _rate(value, container, f.dtype)
    with pytest.raises(ValueError):
        if family == "mrt":
            collide_mrt_gemm(f, rate)
        elif rate_name == "tau_plus":
            trt_relax_gemm(f, feq, rate, 3 / 16, lattice="D3Q19")
        else:
            trt_relax_gemm(f, feq, 0.8, rate, lattice="D3Q19")


@pytest.mark.parametrize(
    "family,rate_name,value",
    [
        ("mrt", "tau", torch.tensor([0.8])),
        ("mrt", "tau", torch.tensor(True)),
        ("mrt", "tau", torch.tensor(0.8 + 0.0j)),
        ("trt", "tau_plus", torch.tensor([0.8])),
        ("trt", "tau_plus", torch.tensor(True)),
        ("trt", "tau_plus", torch.tensor(0.8 + 0.0j)),
        ("trt", "lambda_trt", torch.tensor([0.1])),
        ("trt", "lambda_trt", torch.tensor(True)),
        ("trt", "lambda_trt", torch.tensor(0.1 + 0.0j)),
    ],
)
def test_non_scalar_or_non_real_rates_fail_closed(family, rate_name, value) -> None:
    f = torch.randn(19, 2, 2, 2, dtype=torch.float64)
    feq = torch.randn_like(f)
    with pytest.raises(ValueError):
        if family == "mrt":
            collide_mrt_gemm(f, value)
        elif rate_name == "tau_plus":
            trt_relax_gemm(f, feq, value, 3 / 16, lattice="D3Q19")
        else:
            trt_relax_gemm(f, feq, 0.8, value, lattice="D3Q19")


def _assert_gradients(got, ref, got_inputs, ref_inputs, probe, tolerance) -> None:
    got_grads = torch.autograd.grad((got * probe).sum(), got_inputs)
    ref_grads = torch.autograd.grad((ref * probe).sum(), ref_inputs)
    for got_grad, ref_grad in zip(got_grads, ref_grads):
        torch.testing.assert_close(got_grad, ref_grad, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("tau", [0.5001, 0.6, 0.8, 1.0, 2.0, 10.0])
def test_valid_mrt_rates_match_eager_and_gradients(dtype, tau) -> None:
    torch.manual_seed(190384)
    f = torch.randn(19, 2, 2, 2, dtype=dtype, requires_grad=True)
    rate = torch.tensor(tau, dtype=dtype, requires_grad=True)
    probe = torch.randn_like(f)
    got = collide_mrt_gemm(f, rate)
    ref = collide_mrt3d(f, rate)
    tolerance = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(got, ref, rtol=tolerance, atol=tolerance)
    _assert_gradients(got, ref, (f, rate), (f, rate), probe, tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "tau,lam",
    [(0.5001, 3 / 16), (0.6, 0.1), (0.8, 3 / 16), (1.0, 0.25), (2.0, 0.5), (10.0, 1.0)],
)
def test_valid_trt_rates_match_eager_and_gradients(dtype, tau, lam) -> None:
    torch.manual_seed(190384)
    f = torch.randn(19, 2, 2, 2, dtype=dtype, requires_grad=True)
    feq = torch.randn_like(f, requires_grad=True)
    tau_t = torch.tensor(tau, dtype=dtype, requires_grad=True)
    lam_t = torch.tensor(lam, dtype=dtype, requires_grad=True)
    probe = torch.randn_like(f)
    got = trt_relax_gemm(f, feq, tau_t, lam_t, lattice="D3Q19")
    opposite = _opposite_matrix("D3Q19", "cpu", dtype).argmax(1)
    ref = trt_relax(f, feq, opposite, tau_t, lam_t)
    tolerance = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(got, ref, rtol=tolerance, atol=tolerance)
    _assert_gradients(
        got,
        ref,
        (f, feq, tau_t, lam_t),
        (f, feq, tau_t, lam_t),
        probe,
        tolerance,
    )
