"""Regression tests for the differentiable GEMM population-tensor contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tools.theme_adapp_1229_2127_15_population_contract import (
    FD_LIMIT,
    FORMS,
    ROOT,
    TAU,
    invalid_cases,
)


@pytest.mark.parametrize("name,value,error_type,message_fragment", invalid_cases())
def test_invalid_population_fails_closed(name, value, error_type, message_fragment) -> None:
    del name
    with pytest.raises(error_type, match=message_fragment):
        differentiable_step_gemm(value, tau=TAU)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("form", FORMS)
def test_real_floating_populations_remain_accepted(dtype: torch.dtype, form: str) -> None:
    generator = torch.Generator().manual_seed(212715)
    f = torch.rand((19, 2, 3, 4), generator=generator, dtype=dtype)
    f = f / f.sum(dim=0, keepdim=True)
    out = differentiable_step_gemm(f, tau=TAU, form=form)
    assert out.shape == f.shape
    assert out.dtype == dtype
    assert torch.isfinite(out).all()


def test_noncontiguous_valid_population_remains_accepted() -> None:
    generator = torch.Generator().manual_seed(212717)
    f = torch.rand((19, 2, 3, 4), generator=generator, dtype=torch.float64)
    f = (f / f.sum(dim=0, keepdim=True)).transpose(2, 3)
    assert not f.is_contiguous()
    out = differentiable_step_gemm(f, tau=TAU)
    assert out.shape == f.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("form", FORMS)
def test_valid_forward_and_tau_gradient_are_bitwise_unchanged(dtype: torch.dtype, form: str) -> None:
    from tools.theme_adapp_1229_2127_15_population_contract import _probe, _state, _tensor_hash

    baseline_path = ROOT / "docs" / "theme_adapp_1229_2127_15" / "baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    key = f"{str(dtype).split('.')[-1]}/{form}"
    f = _state(dtype)
    probe = _probe(dtype)
    tau = torch.tensor(TAU, dtype=dtype, requires_grad=True)
    out = differentiable_step_gemm(f, tau=tau, form=form)
    (grad,) = torch.autograd.grad((out * probe).sum(), tau)
    assert _tensor_hash(out) == baseline["valid"][key]["output"]
    assert _tensor_hash(grad) == baseline["valid"][key]["tau_grad"]


@pytest.mark.parametrize("form", FORMS)
def test_fp64_tau_gradient_matches_centered_difference(form: str) -> None:
    from tools.theme_adapp_1229_2127_15_population_contract import FD_EPS, _probe, _state

    f = _state(torch.float64)
    probe = _probe(torch.float64)
    tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(f, tau=tau, form=form)
    (grad,) = torch.autograd.grad((out * probe).sum(), tau)
    plus = differentiable_step_gemm(f, tau=TAU + FD_EPS, form=form)
    minus = differentiable_step_gemm(f, tau=TAU - FD_EPS, form=form)
    fd = ((plus - minus) * probe).sum() / (2.0 * FD_EPS)
    rel = abs(float(grad.detach()) - float(fd.detach())) / max(abs(float(fd.detach())), 1.0e-30)
    assert rel <= FD_LIMIT
