"""Regression tests for the hard-mask fail-closed contract in the GEMM AD step."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1229-2020-70"
SLUG = TASK_KEY.replace("-", "_")
SHAPE = (4, 4, 4)
COLLISIONS = ("bgk", "mrt", "cumulant")
CONFIGS = (("bgk", "split"), ("bgk", "packed"), ("mrt", "split"), ("cumulant", "split"))
AD_FD_LIMIT = 1.0e-6


def _state() -> torch.Tensor:
    gen = torch.Generator().manual_seed(202070)
    rho = torch.ones(SHAPE, dtype=torch.float64)
    ux = 0.02 * torch.rand(SHAPE, generator=gen, dtype=torch.float64)
    uy = 0.01 * torch.rand(SHAPE, generator=gen, dtype=torch.float64)
    uz = 0.005 * torch.rand(SHAPE, generator=gen, dtype=torch.float64)
    f = equilibrium3d(rho, ux, uy, uz)
    noise = torch.rand((19, *SHAPE), generator=gen, dtype=torch.float64) - 0.5
    return f + 1.0e-2 * noise


def _mask() -> torch.Tensor:
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    mask[1:3, 1:3, 1:3] = True
    return mask


def _invalid_masks(mask: torch.Tensor) -> list[tuple[str, object]]:
    return [
        ("float_binary", mask.to(torch.float64)),
        ("float_soft", torch.full(SHAPE, 0.5, dtype=torch.float64)),
        ("float_nan", torch.full(SHAPE, float("nan"), dtype=torch.float64)),
        ("float_pos_inf", torch.full(SHAPE, float("inf"), dtype=torch.float64)),
        ("float_neg_inf", torch.full(SHAPE, float("-inf"), dtype=torch.float64)),
        ("float_negative", -torch.ones(SHAPE, dtype=torch.float64)),
        ("float_above_one", 2.0 * torch.ones(SHAPE, dtype=torch.float64)),
        ("integer_binary", mask.to(torch.int64)),
        ("complex_binary", mask.to(torch.complex128)),
        ("wrong_rank_2d", mask[0]),
        ("wrong_rank_4d", mask.unsqueeze(0)),
        ("scalar", torch.tensor(True)),
        ("wrong_shape_larger", torch.zeros((4, 4, 5), dtype=torch.bool)),
        ("broadcast_z", mask[:1]),
        ("broadcast_y", mask[:, :1]),
        ("broadcast_x", mask[:, :, :1]),
        ("cross_device_meta", torch.empty(SHAPE, dtype=torch.bool, device="meta")),
        ("non_tensor_list", mask.tolist()),
    ]


def _relative_error(ad: torch.Tensor, fd: torch.Tensor) -> float:
    if ad.numel() == 1:
        denominator = max(abs(float(fd.detach())), 1.0e-30)
        return abs(float(ad.detach()) - float(fd.detach())) / denominator
    denominator = max(float(torch.linalg.vector_norm(fd.detach())), 1.0e-30)
    return float(torch.linalg.vector_norm(ad.detach() - fd.detach())) / denominator


@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize(
    "name,factory", _invalid_masks(_mask()), ids=[x[0] for x in _invalid_masks(_mask())]
)
def test_invalid_hard_masks_fail_closed(collision: str, name: str, factory) -> None:
    del name
    with pytest.raises(ValueError, match="mask"):
        differentiable_step_gemm(_state(), 0.8, factory, collision=collision)


@pytest.mark.parametrize("collision,form", CONFIGS)
def test_valid_bool_mask_matches_equivalent_fluid_weight_bitwise(collision: str, form: str) -> None:
    f0 = _state()
    mask = _mask()
    weight = (~mask).to(torch.float64)
    f_mask, f_weight = f0.clone(), f0.clone()
    for _ in range(2):
        f_mask = differentiable_step_gemm(f_mask, 0.8, mask, collision=collision, form=form)
        f_weight = differentiable_step_gemm(
            f_weight, 0.8, weight=weight, collision=collision, form=form
        )
    assert torch.equal(f_mask, f_weight)


@pytest.mark.parametrize("collision,form", CONFIGS)
def test_mask_tau_gradient_matches_centered_difference_and_weight_path(
    collision: str, form: str
) -> None:
    f = _state()
    mask = _mask()
    weight = (~mask).to(torch.float64)
    probe = torch.randn(
        f.shape, generator=torch.Generator().manual_seed(202071), dtype=torch.float64
    )
    tau_mask = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out_mask = differentiable_step_gemm(f, tau_mask, mask, collision=collision, form=form)
    (ad_mask,) = torch.autograd.grad((out_mask * probe).sum(), tau_mask)

    tau_weight = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out_weight = differentiable_step_gemm(
        f, tau_weight, weight=weight, collision=collision, form=form
    )
    (ad_weight,) = torch.autograd.grad((out_weight * probe).sum(), tau_weight)
    assert torch.equal(ad_mask, ad_weight)

    eps = 1.0e-5
    plus = differentiable_step_gemm(f, 0.8 + eps, mask, collision=collision, form=form)
    minus = differentiable_step_gemm(f, 0.8 - eps, mask, collision=collision, form=form)
    fd = ((plus * probe).sum() - (minus * probe).sum()) / (2.0 * eps)
    assert _relative_error(ad_mask, fd) <= AD_FD_LIMIT


@pytest.mark.parametrize("collision,form", CONFIGS)
def test_weight_directional_gradient_matches_centered_difference(collision: str, form: str) -> None:
    f = _state()
    probe = torch.randn(
        f.shape, generator=torch.Generator().manual_seed(202071), dtype=torch.float64
    )
    coords = torch.linspace(-1.0, 1.0, SHAPE[0], dtype=torch.float64)
    smooth = 0.5 + 0.2 * torch.sin(
        coords[:, None, None] + coords[None, :, None] + coords[None, None, :]
    )
    weight = smooth.clone().requires_grad_()
    out = differentiable_step_gemm(f, 0.8, weight=weight, collision=collision, form=form)
    (ad_weight,) = torch.autograd.grad((out * probe).sum(), weight)
    direction = torch.randn(
        weight.shape, generator=torch.Generator().manual_seed(202072), dtype=torch.float64
    )
    direction = direction / torch.linalg.vector_norm(direction)
    ad_direction = (ad_weight * direction).sum()
    eps = 1.0e-5
    plus = differentiable_step_gemm(
        f, 0.8, weight=weight.detach() + eps * direction, collision=collision, form=form
    )
    minus = differentiable_step_gemm(
        f, 0.8, weight=weight.detach() - eps * direction, collision=collision, form=form
    )
    fd_direction = ((plus * probe).sum() - (minus * probe).sum()) / (2.0 * eps)
    assert _relative_error(ad_direction, fd_direction) <= AD_FD_LIMIT


@pytest.mark.parametrize("collision", COLLISIONS)
def test_none_mask_remains_the_plain_periodic_path(collision: str) -> None:
    f = _state()
    out = differentiable_step_gemm(f, 0.8, None, collision=collision)
    assert out.shape == f.shape
    assert torch.isfinite(out).all()


def test_mask_validation_does_not_mutate_state_or_mask() -> None:
    f = _state()
    mask = _mask()
    f_before, mask_before = f.clone(), mask.clone()
    differentiable_step_gemm(f, 0.8, mask)
    assert torch.equal(f, f_before)
    assert torch.equal(mask, mask_before)


def test_one_click_fixed_evidence_passes(tmp_path: Path) -> None:
    tool = ROOT / "tools" / f"{SLUG}_hard_mask_contract.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(tool), "--mode", "fixed", "--output-dir", str(tmp_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads((tmp_path / f"{TASK_KEY}_fixed.json").read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["summary"]["invalid_rejected"] == 54
    assert payload["summary"]["invalid_contract_errors"] == 54
    assert payload["summary"]["parity_passed"] == 4
    assert payload["summary"]["max_ad_fd_rel"] <= AD_FD_LIMIT
    assert (tmp_path / f"{TASK_KEY}_fixed.md").is_file()


def test_committed_baseline_records_the_pre_fix_defect() -> None:
    path = ROOT / "docs" / SLUG / f"{TASK_KEY}_baseline.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["defect_reproduced"] is True
    assert payload["summary"]["invalid_accepted"] >= 10
    assert payload["summary"]["invalid_contract_errors"] == 0
    nan_rows = [row for row in payload["invalid_masks"] if row["name"] == "float_nan"]
    assert len(nan_rows) == 3
    assert all(row["rejected"] is False for row in nan_rows)
    assert all(row["matches_empty_geometry"] is True for row in nan_rows)


def test_fixed_evidence_is_fail_closed_under_semantic_mutation() -> None:
    path = ROOT / "docs" / SLUG / f"{TASK_KEY}_fixed.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(payload)
    mutated["invalid_masks"][0]["rejected"] = False
    mutated["summary"]["invalid_rejected"] -= 1
    mutated["summary"]["invalid_accepted"] += 1
    # The stored pass bit is not trusted: the verifier recomputes from raw rows.
    tool_path = ROOT / "tools" / f"{SLUG}_hard_mask_contract.py"
    spec = importlib.util.spec_from_file_location("hard_mask_evidence", tool_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.verify_payload(mutated, "fixed") is False
