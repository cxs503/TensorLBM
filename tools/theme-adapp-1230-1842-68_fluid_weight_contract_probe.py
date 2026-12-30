"""Reproduce and gate the differentiable GEMM fluid-weight tensor contract.

The probe captures the pre-fix behaviour in ``pre_fix_results.json`` and re-runs
it after the fix.  Valid controls are bound to the archived SHA-256 of their
output tensors; the FP64 weight gradient is also checked against an elementwise
central finite difference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

TASK_KEY = "theme-adapp-1230-1842-68"
SCHEMA = "tensorlbm-fluid-weight-tensor-contract-v1"
SHAPE = (2, 3, 4)
TAU = 0.9
FD_EPS = 1.0e-6
FD_LIMIT = 1.0e-6
EXPECTED_PRE_FIX_SILENT_ACCEPTS = 8


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(184268)
    rho = torch.ones(SHAPE, dtype=dtype)
    ux = 0.02 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    uy = 0.01 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    uz = 0.005 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    f = equilibrium3d(rho, ux, uy, uz)
    noise = torch.rand((19, *SHAPE), generator=generator, dtype=dtype) - 0.5
    return f + 1.0e-3 * noise


def _full(value: float, dtype: torch.dtype) -> torch.Tensor:
    return torch.full(SHAPE, value, dtype=dtype)


def _noncontiguous(dtype: torch.dtype) -> torch.Tensor:
    values = torch.linspace(0.1, 0.9, 24, dtype=torch.float32).reshape(2, 4, 3)
    return values.to(dtype=dtype).transpose(1, 2)


def _sparse() -> torch.Tensor:
    indices = torch.cartesian_prod(
        torch.arange(SHAPE[0]),
        torch.arange(SHAPE[1]),
        torch.arange(SHAPE[2]),
    ).T
    return torch.sparse_coo_tensor(
        indices, torch.ones(indices.shape[1], dtype=torch.float64), SHAPE
    ).coalesce()


class _Soft:
    def __init__(self, weight) -> None:
        self.weight = weight

    def fluid_weight(self, nz, ny, nx, dtype, device):
        del nz, ny, nx, dtype, device
        return self.weight


def _invalid_cases() -> list[dict]:
    return [
        {"name": "direct_complex64", "kind": "direct", "value": _full(0.5 + 0.5j, torch.complex64)},
        {"name": "direct_complex128", "kind": "direct", "value": _full(0.5 + 0.5j, torch.complex128)},
        {"name": "direct_bool", "kind": "direct", "value": torch.ones(SHAPE, dtype=torch.bool)},
        {"name": "direct_int64", "kind": "direct", "value": torch.ones(SHAPE, dtype=torch.int64)},
        {"name": "direct_sparse_coo", "kind": "direct", "value": _sparse()},
        {"name": "direct_wrong_z", "kind": "direct", "value": torch.ones((1, 3, 4), dtype=torch.float64)},
        {"name": "direct_wrong_y", "kind": "direct", "value": torch.ones((2, 1, 4), dtype=torch.float64)},
        {"name": "direct_wrong_x", "kind": "direct", "value": torch.ones((2, 3, 1), dtype=torch.float64)},
        {"name": "direct_list", "kind": "direct", "value": [[[1.0] * 4 for _ in range(3)] for _ in range(2)]},
        {"name": "direct_python_float", "kind": "direct", "value": 1.0},
        {"name": "soft_complex128", "kind": "soft", "value": _full(0.5 + 0.5j, torch.complex128)},
        {"name": "soft_bool", "kind": "soft", "value": torch.ones(SHAPE, dtype=torch.bool)},
        {"name": "soft_sparse_coo", "kind": "soft", "value": _sparse()},
        {"name": "soft_wrong_z", "kind": "soft", "value": torch.ones((1, 3, 4), dtype=torch.float64)},
    ]


def _valid_cases() -> list[dict]:
    return [
        {"name": "valid_f64", "kind": "direct", "state_dtype": torch.float64, "value": _full(0.5, torch.float64)},
        {"name": "valid_f32", "kind": "direct", "state_dtype": torch.float32, "value": _full(0.5, torch.float32)},
        {"name": "valid_f16_weight", "kind": "direct", "state_dtype": torch.float64, "value": _full(0.5, torch.float16)},
        {"name": "valid_bf16_weight", "kind": "direct", "state_dtype": torch.float64, "value": _full(0.5, torch.bfloat16)},
        {"name": "valid_cross_f64_to_f32", "kind": "direct", "state_dtype": torch.float32, "value": _full(0.5, torch.float64)},
        {"name": "valid_cross_f32_to_f64", "kind": "direct", "state_dtype": torch.float64, "value": _full(0.5, torch.float32)},
        {"name": "valid_noncontig_f64", "kind": "direct", "state_dtype": torch.float64, "value": _noncontiguous(torch.float64)},
        {"name": "valid_noncontig_f32", "kind": "direct", "state_dtype": torch.float64, "value": _noncontiguous(torch.float32)},
        {"name": "valid_soft_f64", "kind": "soft", "state_dtype": torch.float64, "value": _full(0.5, torch.float64)},
        {"name": "valid_soft_f32", "kind": "soft", "state_dtype": torch.float32, "value": _full(0.5, torch.float32)},
    ]


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        value = value.view(torch.int16)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _kwargs(case: dict) -> dict:
    if case["kind"] == "direct":
        return {"weight": case["value"]}
    return {"soft": _Soft(case["value"])}


def _run_invalid(case: dict) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = differentiable_step_gemm(_state(), tau=TAU, **_kwargs(case))
        except Exception as exc:  # evidence capture intentionally records the raw failure
            raised = type(exc).__name__
            message = str(exc)
            output_sha256 = None
        else:
            raised = None
            message = None
            output_sha256 = _tensor_sha256(out)
    controlled = raised in ("TypeError", "ValueError")
    return {
        "name": case["name"],
        "accepted": raised is None,
        "raised": raised,
        "message": message,
        "controlled_rejection": raised is not None and controlled,
        "warning_count": len(caught),
        "output_sha256": output_sha256,
    }


def _run_valid(case: dict) -> dict:
    out = differentiable_step_gemm(
        _state(case["state_dtype"]), tau=TAU, **_kwargs(case)
    )
    return {
        "name": case["name"],
        "state_dtype": str(case["state_dtype"]).split(".")[-1],
        "output_dtype": str(out.dtype).split(".")[-1],
        "output_shape": list(out.shape),
        "finite": bool(torch.isfinite(out).all()),
        "output_sha256": _tensor_sha256(out),
    }


def _gradient_case() -> dict:
    weight = _full(0.5, torch.float64).requires_grad_(True)
    probe = torch.linspace(-1.0, 1.0, 19 * math.prod(SHAPE), dtype=torch.float64).reshape(
        19, *SHAPE
    )

    def objective(value: torch.Tensor) -> torch.Tensor:
        out = differentiable_step_gemm(_state(), tau=TAU, weight=value)
        return (out * probe).sum()

    gradient = torch.autograd.grad(objective(weight), weight)[0].detach()
    fd = torch.empty_like(weight)
    flat = weight.detach().reshape(-1)
    fd_flat = fd.reshape(-1)
    with torch.no_grad():
        for index in range(flat.numel()):
            plus = flat.clone()
            minus = flat.clone()
            plus[index] += FD_EPS
            minus[index] -= FD_EPS
            fd_flat[index] = (objective(plus.reshape(SHAPE)) - objective(minus.reshape(SHAPE))) / (
                2.0 * FD_EPS
            )
    numerator = torch.linalg.vector_norm(gradient - fd)
    denominator = torch.linalg.vector_norm(fd).clamp_min(1.0e-30)
    relative_error = float(numerator / denominator)
    return {
        "fd_eps": FD_EPS,
        "limit": FD_LIMIT,
        "gradient_sha256": _tensor_sha256(gradient),
        "fd_sha256": _tensor_sha256(fd),
        "gradient_finite": bool(torch.isfinite(gradient).all()),
        "fd_finite": bool(torch.isfinite(fd).all()),
        "max_abs_difference": float((gradient - fd).abs().max()),
        "relative_l2_error": relative_error,
        "within_limit": relative_error <= FD_LIMIT,
    }


def run_probe(baseline_path: Path | None = None) -> dict:
    baseline = None
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    invalid = [_run_invalid(case) for case in _invalid_cases()]
    valid = [_run_valid(case) for case in _valid_cases()]
    if baseline is not None:
        baseline_valid = {row["name"]: row for row in baseline["valid"]}
        for row in valid:
            row["baseline_output_sha256"] = baseline_valid[row["name"]]["output_sha256"]
            row["bitwise_equal_to_baseline"] = row["output_sha256"] == row["baseline_output_sha256"]
    else:
        for row in valid:
            row["baseline_output_sha256"] = None
            row["bitwise_equal_to_baseline"] = None
    gradient = _gradient_case()
    if baseline is not None:
        gradient["baseline_gradient_sha256"] = baseline["gradient"]["gradient_sha256"]
        gradient["bitwise_equal_to_baseline"] = (
            gradient["gradient_sha256"] == gradient["baseline_gradient_sha256"]
        )
    else:
        gradient["baseline_gradient_sha256"] = None
        gradient["bitwise_equal_to_baseline"] = None
    silent = [row["name"] for row in invalid if row["accepted"]]
    controlled = sum(row["controlled_rejection"] for row in invalid)
    valid_equal = sum(row["bitwise_equal_to_baseline"] is True for row in valid)
    pre_fix_silent = None if baseline is None else baseline["summary"]["silent_accept_count"]
    passed = (
        controlled == len(invalid)
        and all(row["warning_count"] == 0 for row in invalid)
        and valid_equal == len(valid)
        and all(row["finite"] for row in valid)
        and gradient["within_limit"]
        and gradient["gradient_finite"]
        and gradient["fd_finite"]
        and gradient["bitwise_equal_to_baseline"] is True
        and pre_fix_silent == EXPECTED_PRE_FIX_SILENT_ACCEPTS
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "shape": list(SHAPE),
            "tau": TAU,
            "invalid_cases": len(invalid),
            "valid_cases": len(valid),
            "fd_eps": FD_EPS,
            "fd_limit": FD_LIMIT,
            "expected_pre_fix_silent_accepts": EXPECTED_PRE_FIX_SILENT_ACCEPTS,
        },
        "invalid": invalid,
        "valid": valid,
        "gradient": gradient,
        "summary": {
            "silent_accept_count": len(silent),
            "silent_accept_names": silent,
            "controlled_rejection_count": controlled,
            "valid_bitwise_equal_count": valid_equal,
            "pre_fix_silent_accept_count": pre_fix_silent,
            "pass": passed,
        },
    }


def render_markdown(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        "# Fluid-weight tensor contract probe",
        "",
        f"- Silent accepts in this run: {summary['silent_accept_count']}",
        f"- Controlled rejections: {summary['controlled_rejection_count']}/{len(payload['invalid'])}",
        f"- Valid outputs bitwise equal to baseline: {summary['valid_bitwise_equal_count']}/{len(payload['valid'])}",
        f"- FP64 AD/FD relative L2 error: {payload['gradient']['relative_l2_error']:.12e}",
        f"- Gate: {summary['pass']}",
        "",
        "No physical reference is applicable; this is a solver input-contract and gradient check.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    payload = run_probe(args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "silent_accept_count": payload["summary"]["silent_accept_count"],
                "controlled_rejection_count": payload["summary"]["controlled_rejection_count"],
                "valid_bitwise_equal_count": payload["summary"]["valid_bitwise_equal_count"],
                "gradient_relative_l2_error": payload["gradient"]["relative_l2_error"],
                "pass": payload["summary"]["pass"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if payload["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
