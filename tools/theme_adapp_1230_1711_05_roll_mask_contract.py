#!/usr/bin/env python3
"""Audit the roll-stream hard-mask contract against the reference GEMM step."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1230_0850_71_roll_step import differentiable_step_gemm_roll


def _state() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1711)
    return torch.randn(19, 4, 4, 4, generator=generator, dtype=torch.float64)


def _invalid_masks() -> dict[str, Any]:
    shape = (4, 4, 4)
    return {
        "float_zero": torch.zeros(shape, dtype=torch.float64),
        "float_nan": torch.full(shape, float("nan"), dtype=torch.float64),
        "integer": torch.zeros(shape, dtype=torch.int64),
        "broadcast_wrong_shape": torch.zeros((1, 4, 4), dtype=torch.bool),
        "wrong_ndim": torch.zeros((1, 4, 4, 4), dtype=torch.bool),
        "python_list": [[[False for _ in range(4)] for _ in range(4)] for _ in range(4)],
        "numpy_array": np.zeros(shape, dtype=np.bool_),
        "wrong_device_meta": torch.zeros(shape, dtype=torch.bool, device="meta"),
    }


def _observe(fn: Any, f: torch.Tensor, mask: Any) -> dict[str, Any]:
    try:
        out = fn(f, 0.8, mask=mask)
    except Exception as exc:  # noqa: BLE001 - the exception class is part of the evidence
        return {
            "accepted": False,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    return {
        "accepted": True,
        "shape": list(out.shape),
        "all_finite": bool(torch.isfinite(out).all()),
    }


def _valid_masks() -> dict[str, torch.Tensor]:
    empty = torch.zeros((4, 4, 4), dtype=torch.bool)
    interior = empty.clone()
    interior[2, 2, 2] = True
    boundary = empty.clone()
    boundary[0, 2, 2] = True
    return {"empty": empty, "interior": interior, "boundary": boundary}


def _loss(out: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (out.square().mean() + 0.25 * probe.square().mean()) / 19.0


def _forward_backward(fn: Any, f0: torch.Tensor, mask: torch.Tensor):
    f = f0.clone().requires_grad_(True)
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out, probe = fn(f, tau, mask=mask, return_probe=True)
    grads = torch.autograd.grad(_loss(out, probe), (f, tau))
    return out.detach(), probe.detach(), tuple(g.detach() for g in grads)


def _hvp(fn: Any, f0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    f = f0.clone().requires_grad_(True)
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out, probe = fn(f, tau, mask=mask, return_probe=True)
    grad = torch.autograd.grad(_loss(out, probe), f, create_graph=True)[0]
    generator = torch.Generator().manual_seed(1712)
    direction = torch.randn(f.shape, generator=generator, dtype=f.dtype)
    return torch.autograd.grad((grad * direction).sum(), f)[0].detach()


def _same_tree(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, tuple):
        return (
            isinstance(right, tuple)
            and len(left) == len(right)
            and all(_same_tree(a, b) for a, b in zip(left, right, strict=True))
        )
    return left == right


def run_audit() -> dict[str, Any]:
    f = _state()
    invalid = {
        name: {
            "reference": _observe(differentiable_step_gemm, f, mask),
            "roll": _observe(differentiable_step_gemm_roll, f, mask),
        }
        for name, mask in _invalid_masks().items()
    }
    valid: dict[str, Any] = {}
    for name, mask in _valid_masks().items():
        ref_fb = _forward_backward(differentiable_step_gemm, f, mask)
        roll_fb = _forward_backward(differentiable_step_gemm_roll, f, mask)
        ref_hvp = _hvp(differentiable_step_gemm, f, mask)
        roll_hvp = _hvp(differentiable_step_gemm_roll, f, mask)
        valid[name] = {
            "forward_backward_bitwise": _same_tree(ref_fb, roll_fb),
            "hvp_bitwise": torch.equal(ref_hvp, roll_hvp),
        }
    reference_rejects = sum(
        not row["reference"]["accepted"] and row["reference"]["exception_type"] == "ValueError"
        for row in invalid.values()
    )
    roll_rejects = sum(
        not row["roll"]["accepted"] and row["roll"]["exception_type"] == "ValueError"
        for row in invalid.values()
    )
    roll_false_accepts = sum(row["roll"]["accepted"] for row in invalid.values())
    valid_ok = all(
        row["forward_backward_bitwise"] and row["hvp_bitwise"] for row in valid.values()
    )
    return {
        "schema": 1,
        "invalid": invalid,
        "valid": valid,
        "summary": {
            "invalid_cases": len(invalid),
            "reference_value_error_rejections": reference_rejects,
            "roll_value_error_rejections": roll_rejects,
            "roll_false_accepts": roll_false_accepts,
            "valid_cases": len(valid),
            "valid_forward_backward_hvp_bitwise": valid_ok,
            "fixed_contract_ok": reference_rejects == len(invalid)
            and roll_rejects == len(invalid)
            and valid_ok,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-fixed", action="store_true")
    args = parser.parse_args()
    result = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    return 0 if not args.require_fixed or result["summary"]["fixed_contract_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
