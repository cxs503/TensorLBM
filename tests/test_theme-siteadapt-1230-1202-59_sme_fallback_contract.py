"""Regression tests for the disabled/unavailable SME FP64 fallback contract."""

from __future__ import annotations

import sys

import pytest
import torch

from tensorlbm.gemm_collision import _matmul, collide_bgk_gemm
from tensorlbm.kernels import small_k_gemm, sme_f64_gemm

SHAPES = ((19, 19, 257), (19, 29, 1000), (3, 5, 7))
SEEDS = (1, 2, 3, 4, 5, 31)


def _inputs(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    left = torch.randn(shape[0], shape[1], generator=generator, dtype=torch.float64)
    right = torch.randn(shape[1], shape[2], generator=generator, dtype=torch.float64)
    return left, right


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_disabled_sme_non_autograd_fallback_is_bitwise_torch(monkeypatch, shape, seed):
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme_f64_gemm.reset()
    left, right = _inputs(shape, seed)
    expected = torch.matmul(left, right)
    actual = sme_f64_gemm.sme_f64_mm(left, right)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_disabled_sme_requires_grad_does_not_change_forward(monkeypatch, shape, seed):
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme_f64_gemm.reset()
    left, right = _inputs(shape, seed)
    plain = sme_f64_gemm.sme_f64_mm(left, right)
    differentiated = sme_f64_gemm.sme_f64_mm(
        left.clone().requires_grad_(True), right.clone().requires_grad_(True)
    )
    assert torch.equal(plain, differentiated.detach())


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_disabled_sme_fallback_never_dispatches_smallk(monkeypatch, shape, seed):
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme_f64_gemm.reset()
    left, right = _inputs(shape, seed)
    target = small_k_gemm.small_k_mm.__code__
    calls = []

    def profiler(frame, event, arg):
        if event == "call" and frame.f_code is target:
            calls.append(frame.f_code.co_name)

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        sme_f64_gemm.sme_f64_mm(left, right)
    finally:
        sys.setprofile(previous)
    assert calls == []


def test_unavailable_sme_common_dispatch_is_bitwise_torch(monkeypatch):
    if not bool(small_k_gemm.build_info().get("available")):
        pytest.skip("the differential regression requires the real optional small-K kernel")
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme_f64_gemm.reset()
    left, right = _inputs((19, 19, 257), 1)
    expected = _matmul(left, right)
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "1")
    sme_f64_gemm.reset()
    if sme_f64_gemm.available():
        pytest.skip("this check targets the unavailable-SME fallback, not the native SME path")
    assert torch.equal(_matmul(left, right), expected)


def test_unavailable_sme_collision_is_bitwise_torch(monkeypatch):
    if not bool(small_k_gemm.build_info().get("available")):
        pytest.skip("the differential regression requires the real optional small-K kernel")
    generator = torch.Generator().manual_seed(2)
    populations = torch.rand(19, 3, 4, 5, generator=generator, dtype=torch.float64) + 1.0
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme_f64_gemm.reset()
    expected = collide_bgk_gemm(populations, 0.8, lattice="D3Q19")
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "1")
    sme_f64_gemm.reset()
    if sme_f64_gemm.available():
        pytest.skip("this check targets the unavailable-SME fallback, not the native SME path")
    assert torch.equal(collide_bgk_gemm(populations, 0.8, lattice="D3Q19"), expected)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", (1, 2))
def test_disabled_sme_autograd_forward_and_backward_bitwise_torch(monkeypatch, shape, seed):
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme_f64_gemm.reset()
    left, right = _inputs(shape, seed)
    left = left.requires_grad_(True)
    right = right.requires_grad_(True)
    probe = torch.randn(
        shape[0], shape[2], generator=torch.Generator().manual_seed(seed + 100), dtype=torch.float64
    )
    expected = torch.matmul(left, right)
    expected_grads = torch.autograd.grad((expected * probe).sum(), (left, right))
    actual = sme_f64_gemm.sme_f64_mm(left, right)
    actual_grads = torch.autograd.grad((actual * probe).sum(), (left, right))
    assert torch.equal(actual, expected)
    for got, ref in zip(actual_grads, expected_grads):
        assert torch.equal(got, ref)
