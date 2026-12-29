"""Equivalence and fallback tests for the SME FP64 GEMM micro-kernel."""

from __future__ import annotations

import os

import pytest
import torch

from tensorlbm.gemm_collision import _matmul, collide_bgk_gemm
from tensorlbm.kernels import sme_f64_gemm as sme

_REQUIRES_SME = pytest.mark.skipif(
    not sme.available(), reason="SME FP64 kernel unavailable: " + (sme.last_error() or "unknown")
)


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def test_runtime_feature_report_is_machine_readable() -> None:
    status = sme.feature_status()
    assert isinstance(status["available"], bool)
    assert isinstance(status["reasons"], list)
    assert {"machine", "cpuinfo_sve", "cpuinfo_sme", "auxv_sve", "auxv_sme"} <= status.keys()


def test_disabled_dispatch_uses_portable_product(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme.reset()
    torch.manual_seed(1)
    A = torch.randn(19, 19, dtype=torch.float64)
    X = torch.randn(19, 257, dtype=torch.float64)
    got = sme.sme_f64_mm(A, X)
    ref = torch.matmul(A, X)
    assert _relative_max_error(got, ref) <= 1e-12
    assert sme.try_sme_f64_mm(A, X) is None


def test_default_collision_dispatch_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")

    def _unexpected(*args, **kwargs):
        raise AssertionError("disabled SME dispatch must not call the native kernel")

    monkeypatch.setattr(sme, "sme_f64_mm", _unexpected)
    torch.manual_seed(2)
    f = torch.rand(19, 3, 4, 5, dtype=torch.float64) + 1.0
    got = collide_bgk_gemm(f, 0.8, lattice="D3Q19")
    assert torch.isfinite(got).all()


def test_try_sme_rejects_unsupported_dtype() -> None:
    A = torch.randn(8, 19, dtype=torch.float32)
    X = torch.randn(19, 64, dtype=torch.float32)
    assert sme.try_sme_f64_mm(A, X) is None


@_REQUIRES_SME
@pytest.mark.parametrize(
    "M,K,N",
    [
        (19, 19, 4096),
        (27, 19, 4096),
        (19, 19, 65536),
        (27, 19, 65536),
        (1024, 1024, 1024),
    ],
)
def test_sme_matches_torch_matmul(M: int, K: int, N: int) -> None:
    torch.manual_seed(1000 * M + 31 * K + N)
    A = torch.randn(M, K, dtype=torch.float64)
    X = torch.randn(K, N, dtype=torch.float64)
    got = sme.try_sme_f64_mm(A, X, threads=8)
    assert got is not None, "SME was reported available but refused a supported shape"
    ref = torch.matmul(A, X)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert _relative_max_error(got, ref) <= 1e-12


@_REQUIRES_SME
def test_sme_handles_noncontiguous_inputs_and_tails() -> None:
    torch.manual_seed(7)
    A = torch.randn(19, 29, dtype=torch.float64)[:, :19]
    X = torch.randn(19, 73, dtype=torch.float64)[:, ::2]
    assert not A.is_contiguous() and not X.is_contiguous()
    got = sme.try_sme_f64_mm(A, X, threads=2)
    assert got is not None
    assert _relative_max_error(got, torch.matmul(A, X)) <= 1e-12


@_REQUIRES_SME
def test_sme_autograd_matches_torch() -> None:
    torch.manual_seed(11)
    A = torch.randn(19, 19, dtype=torch.float64, requires_grad=True)
    X = torch.randn(19, 64, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(19, 64, dtype=torch.float64)
    got = sme.sme_f64_mm(A, X)
    ref = torch.matmul(A, X)
    assert _relative_max_error(got, ref) <= 1e-12
    ggot = torch.autograd.grad((got * probe).sum(), (A, X))
    gref = torch.autograd.grad((ref * probe).sum(), (A, X))
    for actual, expected in zip(ggot, gref):
        assert _relative_max_error(actual, expected) <= 1e-12


@_REQUIRES_SME
def test_enabled_collision_dispatch_matches_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(13)
    f = torch.rand(19, 4, 5, 6, dtype=torch.float64) + 1.0
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    ref = collide_bgk_gemm(f, 0.8, lattice="D3Q19")
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "1")
    got = collide_bgk_gemm(f, 0.8, lattice="D3Q19")
    assert _relative_max_error(got, ref) <= 1e-12


def test_common_matmul_helper_is_torch_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    A = torch.randn(3, 5, dtype=torch.float64)
    X = torch.randn(5, 7, dtype=torch.float64)
    torch.testing.assert_close(_matmul(A, X), torch.matmul(A, X), rtol=0, atol=0)


def test_no_environment_leak_in_test_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_F64_GEMM", "0")
    sme.reset()
    assert os.environ["TENSORLBM_SME_F64_GEMM"] == "0"
