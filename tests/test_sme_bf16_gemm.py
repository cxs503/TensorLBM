"""Equivalence, autograd, dispatch, and fallback tests for the SME BF16 kernel."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.kernels import sme_bf16_gemm as sme

_REQUIRES_SME = pytest.mark.skipif(
    not sme.available(), reason="SME BF16 kernel unavailable: " + (sme.last_error() or "unknown")
)


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float(
        (got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-300)
    )


def _shape_id(shape: tuple[int, int, int]) -> str:
    return "x".join(str(v) for v in shape)


_FORWARD_BACKWARD_SHAPES = []
for _B in (2048, 8192):
    _FORWARD_BACKWARD_SHAPES.extend(
        [
            (_B, 518, 4096),
            (_B, 4096, 1024),
            (_B, 1024, 1),
            (518, _B, 4096),
            (_B, 4096, 518),
            (4096, _B, 1024),
            (_B, 1024, 4096),
            (1024, _B, 1),
            (_B, 1, 1024),
        ]
    )


def test_runtime_feature_report_is_machine_readable() -> None:
    status = sme.feature_status()
    assert isinstance(status["available"], bool)
    assert isinstance(status["reasons"], list)
    assert {
        "machine",
        "cpuinfo_sve",
        "cpuinfo_sme",
        "cpuinfo_bf16",
        "auxv_sve",
        "auxv_sme",
        "auxv_bf16",
    } <= status.keys()


def test_disabled_dispatch_uses_portable_product(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "0")
    sme.reset()

    def _unexpected(*args, **kwargs):
        raise AssertionError("disabled SME dispatch must not load the native kernel")

    monkeypatch.setattr(sme, "_load", _unexpected)
    torch.manual_seed(1)
    A = torch.randn(19, 29, dtype=torch.bfloat16)
    X = torch.randn(29, 73, dtype=torch.bfloat16)
    got = sme.sme_bf16_mm(A, X)
    torch.testing.assert_close(got, torch.matmul(A, X).float(), rtol=0, atol=0)
    assert sme.try_sme_bf16_mm(A, X) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_try_sme_rejects_unsupported_dtype(dtype: torch.dtype) -> None:
    A = torch.randn(8, 19, dtype=dtype)
    X = torch.randn(19, 64, dtype=dtype)
    assert sme.try_sme_bf16_mm(A, X) is None
    with pytest.raises(TypeError):
        sme.sme_bf16_mm(A, X)


def test_missing_features_fall_back_to_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "1")
    sme.reset()
    monkeypatch.setattr(
        sme,
        "feature_status",
        lambda: {"available": False, "reasons": ["synthetic missing feature"]},
    )
    A = torch.randn(7, 13, dtype=torch.bfloat16)
    X = torch.randn(13, 17, dtype=torch.bfloat16)
    torch.testing.assert_close(sme.sme_bf16_mm(A, X), torch.matmul(A, X).float(), rtol=0, atol=0)
    assert sme.try_sme_bf16_mm(A, X) is None


@_REQUIRES_SME
@pytest.mark.parametrize("shape", _FORWARD_BACKWARD_SHAPES, ids=_shape_id)
def test_sme_matches_torch_bf16_real_shapes(shape: tuple[int, int, int]) -> None:
    M, K, N = shape
    torch.manual_seed(1000 * M + 31 * K + N)
    A = torch.randn(M, K, dtype=torch.bfloat16)
    X = torch.randn(K, N, dtype=torch.bfloat16)
    got = sme.try_sme_bf16_mm(A, X, threads=8)
    assert got is not None, "SME was reported available but refused a supported shape"
    ref = torch.matmul(A, X)
    assert got.shape == ref.shape and got.dtype == torch.float32
    assert _relative_max_error(got, ref) <= 1e-2


@_REQUIRES_SME
def test_sme_handles_noncontiguous_inputs_and_tails() -> None:
    torch.manual_seed(7)
    A = torch.randn(19, 29, dtype=torch.bfloat16)[:, :19]
    X = torch.randn(19, 73, dtype=torch.bfloat16)[:, ::2]
    assert not A.is_contiguous() and not X.is_contiguous()
    got = sme.try_sme_bf16_mm(A, X, threads=2)
    assert got is not None
    assert _relative_max_error(got, torch.matmul(A, X)) <= 1e-2


@_REQUIRES_SME
def test_sme_autograd_matches_torch_bf16() -> None:
    torch.manual_seed(11)
    A = torch.randn(37, 518, dtype=torch.bfloat16, requires_grad=True)
    X = torch.randn(518, 4096, dtype=torch.bfloat16, requires_grad=True)
    probe = torch.randn(37, 4096, dtype=torch.bfloat16)
    got = sme.sme_bf16_mm(A, X)
    ref = torch.matmul(A, X).float()
    assert _relative_max_error(got, ref) <= 1e-2
    ggot = torch.autograd.grad((got * probe.float()).sum(), (A, X))
    gref = torch.autograd.grad((ref * probe.float()).sum(), (A, X))
    for actual, expected in zip(ggot, gref):
        assert actual.dtype == torch.bfloat16
        assert _relative_max_error(actual, expected) <= 1e-2


@_REQUIRES_SME
def test_out_variant_and_shape_validation() -> None:
    A = torch.randn(19, 29, dtype=torch.bfloat16)
    X = torch.randn(29, 73, dtype=torch.bfloat16)
    out = torch.empty(19, 73, dtype=torch.float32)
    assert sme.try_sme_bf16_mm_out(A, X, out, threads=2)
    assert _relative_max_error(out, torch.matmul(A, X)) <= 1e-2
    assert not sme.try_sme_bf16_mm_out(A, X, torch.empty(19, 73, dtype=torch.bfloat16))
    assert not sme.try_sme_bf16_mm_out(A, X, torch.empty(18, 73, dtype=torch.float32))


def test_environment_toggle_resets_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "0")
    sme.reset()
    assert not sme.available()
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "1")
    sme.reset()
    sme.available()
    assert sme.build_info()["enabled"] is True
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "0")
    assert os.environ["TENSORLBM_SME_BF16_GEMM"] == "0"


def test_training_arm_preserves_bf16_linear_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "0")
    sme.reset()
    path = (
        Path(__file__).resolve().parents[1] / "examples" / "hybrid_compute_demo" / "nn_surrogate.py"
    )
    spec = importlib.util.spec_from_file_location("_sme_bf16_nn_test", path)
    assert spec is not None and spec.loader is not None
    nn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nn)
    torch.manual_seed(7)
    ref = nn.make_mlp(518).to(torch.bfloat16)
    torch.manual_seed(7)
    got = nn.make_mlp(518, sme=True).to(torch.bfloat16)
    for key, value in ref.state_dict().items():
        torch.testing.assert_close(got.state_dict()[key], value, rtol=0, atol=0)
    inputs = torch.randn(4, 518, dtype=torch.bfloat16)
    torch.testing.assert_close(got(inputs), ref(inputs), rtol=1e-2, atol=1e-2)


def test_nn_both_dtype_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = (
        Path(__file__).resolve().parents[1] / "examples" / "hybrid_compute_demo" / "nn_surrogate.py"
    )
    spec = importlib.util.spec_from_file_location("_sme_bf16_nn_dispatch_test", path)
    assert spec is not None and spec.loader is not None
    nn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nn)
    monkeypatch.setattr(
        nn,
        "load_dataset",
        lambda *args, **kwargs: (
            np.zeros((2, 518), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.asarray(["a", "b"]),
            {"a": {}, "b": {}},
        ),
    )
    calls: list[torch.dtype] = []

    def fake_train_one(dtype, *args, **kwargs):
        calls.append(dtype)
        return {"train_s": 1.0, "val_rmse": 1.0, "blind_rmse": 1.0, "weights": {}}

    monkeypatch.setattr(nn, "train_one", fake_train_one)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nn_surrogate.py",
            "--data-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--epochs",
            "1",
            "--threads",
            "1",
            "--dtype",
            "both",
        ],
    )
    assert nn.main() == 0
    assert calls == [torch.float32, torch.bfloat16]
