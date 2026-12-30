#!/usr/bin/env python3
"""Reproduce and guard the non-strided hard-mask contract of the GEMM AD step."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest import mock

import torch

from tensorlbm.gemm_step import differentiable_step_gemm


def _state() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1729)
    return torch.randn(19, 4, 4, 4, generator=generator, dtype=torch.float64)


def _invalid_masks() -> dict[str, torch.Tensor]:
    shape = (4, 4, 4)
    sparse_coo = torch.sparse_coo_tensor(
        torch.tensor([[2], [2], [2]]), torch.tensor([True]), shape, dtype=torch.bool
    )
    sparse_csr = torch.sparse_csr_tensor(
        torch.tensor([0, 0, 0, 0, 1]),
        torch.tensor([2]),
        torch.tensor([True]),
        shape,
    )
    nested = torch.nested.nested_tensor(
        [torch.zeros((4, 4), dtype=torch.bool) for _ in range(4)]
    )
    return {"sparse_coo": sparse_coo, "sparse_csr": sparse_csr, "nested": nested}


def _observe(mask: torch.Tensor, *, guard_collision: bool) -> dict[str, Any]:
    def forbidden_collision(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("collision reached before mask rejection")

    f = _state()
    try:
        if guard_collision:
            with mock.patch(
                "tensorlbm.gemm_step._collide_step", side_effect=forbidden_collision
            ):
                differentiable_step_gemm(f, 0.8, mask=mask)
        else:
            differentiable_step_gemm(f, 0.8, mask=mask)
    except Exception as exc:  # noqa: BLE001 - exception identity is the contract evidence
        return {"accepted": False, "exception_type": type(exc).__name__, "message": str(exc)}
    return {"accepted": True}


def _valid_mask() -> torch.Tensor:
    mask = torch.zeros((4, 4, 4), dtype=torch.bool)
    mask[2, 2, 2] = True
    mask[0, 1, 1] = True
    return mask


def _tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _forward_backward_vjp_hvp(*, use_mask: bool) -> dict[str, str]:
    f0 = _state()
    f = f0.clone().requires_grad_(True)
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    mask = _valid_mask()
    kwargs = {"mask": mask} if use_mask else {"weight": (~mask).to(torch.float64)}
    out, probe = differentiable_step_gemm(f, tau, return_probe=True, **kwargs)
    loss = (out.square().mean() + 0.25 * probe.square().mean()) / 19.0
    grads = torch.autograd.grad(loss, (f, tau), create_graph=True)
    generator = torch.Generator().manual_seed(1730)
    direction = torch.randn(f.shape, generator=generator, dtype=f.dtype)
    hvp = torch.autograd.grad((grads[0] * direction).sum(), f)[0]
    return {
        "forward": _tensor_hash(out),
        "probe": _tensor_hash(probe),
        "vjp_f": _tensor_hash(grads[0]),
        "vjp_tau": _tensor_hash(grads[1]),
        "hvp_f": _tensor_hash(hvp),
    }


def run_audit(baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    invalid = {
        name: {
            "natural": _observe(mask, guard_collision=False),
            "collision_guard": _observe(mask, guard_collision=True),
            "layout": str(mask.layout),
            "is_nested": bool(mask.is_nested),
        }
        for name, mask in _invalid_masks().items()
    }
    valid_mask = _forward_backward_vjp_hvp(use_mask=True)
    valid_weight = _forward_backward_vjp_hvp(use_mask=False)
    baseline_match = None
    if baseline is not None:
        baseline_match = valid_mask == baseline["valid_mask_hashes"]
    natural_value_errors = sum(
        row["natural"]["exception_type"] == "ValueError" for row in invalid.values()
    )
    guarded_value_errors = sum(
        row["collision_guard"]["exception_type"] == "ValueError" for row in invalid.values()
    )
    natural_runtime_errors = sum(
        row["natural"]["exception_type"] == "RuntimeError" for row in invalid.values()
    )
    weight_parity = valid_mask == valid_weight
    fixed_ok = (
        natural_value_errors == len(invalid)
        and guarded_value_errors == len(invalid)
        and weight_parity
        and (baseline_match is not False)
    )
    return {
        "schema": 1,
        "invalid": invalid,
        "valid_mask_hashes": valid_mask,
        "valid_weight_hashes": valid_weight,
        "summary": {
            "invalid_cases": len(invalid),
            "natural_value_error_rejections": natural_value_errors,
            "natural_runtime_error_leaks": natural_runtime_errors,
            "pre_collision_value_error_rejections": guarded_value_errors,
            "valid_mask_equals_weight_bitwise": weight_parity,
            "valid_hashes_match_baseline": baseline_match,
            "fixed_contract_ok": fixed_ok,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--require-fixed", action="store_true")
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    result = run_audit(baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    return 0 if not args.require_fixed or result["summary"]["fixed_contract_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
