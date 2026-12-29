#!/usr/bin/env python3
"""Audit the population-tensor contract of the differentiable GEMM step.

The baseline mode records which malformed inputs are silently accepted and hashes
valid FP32/FP64 outputs and scalar relaxation-time gradients.  Check mode requires
every malformed input to fail before collision and requires the valid numerical
path to remain bitwise identical to the recorded baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402

DTYPES = (torch.float32, torch.float64)
FORMS = ("split", "packed")
TAU = 0.8
FD_EPS = 1.0e-6
FD_LIMIT = 1.0e-6


def invalid_cases() -> list[tuple[str, Any, type[Exception], str]]:
    """Return ``(name, value, expected_error, message_fragment)`` cases."""

    return [
        ("none", None, TypeError, "torch.Tensor"),
        ("python_list", [1.0], TypeError, "torch.Tensor"),
        ("rank0", torch.tensor(1.0, dtype=torch.float64), ValueError, "shape"),
        ("rank1", torch.ones(19, dtype=torch.float64), ValueError, "shape"),
        ("rank2", torch.ones(19, 2, dtype=torch.float64), ValueError, "shape"),
        ("rank3", torch.ones(19, 2, 2, dtype=torch.float64), ValueError, "shape"),
        ("rank5", torch.ones(19, 1, 2, 2, 2, dtype=torch.float64), ValueError, "shape"),
        ("q18", torch.ones(18, 2, 2, 2, dtype=torch.float64), ValueError, "19"),
        ("q20", torch.ones(20, 2, 2, 2, dtype=torch.float64), ValueError, "19"),
        ("zero_z", torch.ones(19, 0, 2, 2, dtype=torch.float64), ValueError, "positive"),
        ("zero_y", torch.ones(19, 2, 0, 2, dtype=torch.float64), ValueError, "positive"),
        ("zero_x", torch.ones(19, 2, 2, 0, dtype=torch.float64), ValueError, "positive"),
        ("int64", torch.ones(19, 2, 2, 2, dtype=torch.int64), ValueError, "real floating"),
        ("bool", torch.ones(19, 2, 2, 2, dtype=torch.bool), ValueError, "real floating"),
        ("complex64", torch.ones(19, 2, 2, 2, dtype=torch.complex64), ValueError, "real floating"),
        (
            "complex128",
            torch.ones(19, 2, 2, 2, dtype=torch.complex128),
            ValueError,
            "real floating",
        ),
    ]


def _state(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(212715)
    f = torch.rand((19, 4, 5, 6), generator=generator, dtype=dtype)
    return f / f.sum(dim=0, keepdim=True)


def _probe(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(212716)
    return torch.randn((19, 4, 5, 6), generator=generator, dtype=dtype)


def _tensor_hash(tensor: torch.Tensor) -> dict[str, Any]:
    array = tensor.detach().cpu().contiguous().numpy()
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def _valid_case(dtype: torch.dtype, form: str) -> dict[str, Any]:
    f = _state(dtype)
    probe = _probe(dtype)
    tau = torch.tensor(TAU, dtype=dtype, requires_grad=True)
    out = differentiable_step_gemm(f, tau=tau, form=form)
    (grad,) = torch.autograd.grad((out * probe).sum(), tau)
    result = {
        "output": _tensor_hash(out),
        "tau_grad": _tensor_hash(grad),
        "finite": bool(torch.isfinite(out).all() and torch.isfinite(grad).all()),
    }
    if dtype == torch.float64:
        plus = differentiable_step_gemm(f, tau=TAU + FD_EPS, form=form)
        minus = differentiable_step_gemm(f, tau=TAU - FD_EPS, form=form)
        fd = float((((plus - minus) * probe).sum() / (2.0 * FD_EPS)).detach())
        ad = float(grad.detach())
        result["tau_ad"] = ad
        result["tau_fd"] = fd
        result["tau_ad_fd_rel_error"] = abs(ad - fd) / max(abs(fd), 1.0e-30)
    return result


def _run_invalid() -> list[dict[str, Any]]:
    rows = []
    for name, value, expected_error, message_fragment in invalid_cases():
        try:
            differentiable_step_gemm(value, tau=TAU)
        except Exception as exc:  # noqa: BLE001 - the audit records the public failure mode
            rows.append(
                {
                    "name": name,
                    "accepted": False,
                    "error_type": type(exc).__name__,
                    "message": str(exc).splitlines()[0],
                    "expected_error": expected_error.__name__,
                    "message_fragment": message_fragment,
                    "contract_pass": type(exc) is expected_error
                    and message_fragment in str(exc),
                }
            )
        else:
            rows.append(
                {
                    "name": name,
                    "accepted": True,
                    "error_type": None,
                    "message": None,
                    "expected_error": expected_error.__name__,
                    "message_fragment": message_fragment,
                    "contract_pass": False,
                }
            )
    return rows


def collect() -> dict[str, Any]:
    return {
        "invalid": _run_invalid(),
        "valid": {
            f"{str(dtype).split('.')[-1]}/{form}": _valid_case(dtype, form)
            for dtype in DTYPES
            for form in FORMS
        },
    }


def _summary(payload: dict[str, Any]) -> dict[str, Any]:
    invalid = payload["invalid"]
    valid = payload["valid"]
    fd_errors = [
        case["tau_ad_fd_rel_error"]
        for case in valid.values()
        if "tau_ad_fd_rel_error" in case
    ]
    return {
        "invalid_total": len(invalid),
        "invalid_accepted": sum(row["accepted"] for row in invalid),
        "invalid_contract_pass": sum(row["contract_pass"] for row in invalid),
        "valid_cases": len(valid),
        "valid_all_finite": all(case["finite"] for case in valid.values()),
        "max_tau_ad_fd_rel_error": max(fd_errors),
        "tau_ad_fd_limit": FD_LIMIT,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "docs" / "theme_adapp_1229_2127_15" / "baseline.json",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--record-baseline", action="store_true")
    args = parser.parse_args()

    payload = collect()
    summary = _summary(payload)
    if args.record_baseline:
        payload["phase"] = "baseline"
        payload["summary"] = summary
        destination = args.output or args.baseline
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"mode": "baseline", "output": str(destination), **summary}, sort_keys=True))
        return 0

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    bitwise = all(
        payload["valid"][name][field] == baseline["valid"][name][field]
        for name in payload["valid"]
        for field in ("output", "tau_grad")
    )
    invalid_ok = summary["invalid_contract_pass"] == summary["invalid_total"]
    finite_ok = summary["valid_all_finite"]
    fd_ok = summary["max_tau_ad_fd_rel_error"] <= FD_LIMIT
    passed = invalid_ok and finite_ok and fd_ok and bitwise
    payload["phase"] = "fixed"
    payload["summary"] = {
        **summary,
        "valid_bitwise_unchanged": bitwise,
        "pass": passed,
    }
    destination = args.output or (
        ROOT / "docs" / "theme_adapp_1229_2127_15" / "fixed.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "mode": "check",
                "output": str(destination),
                "valid_bitwise_unchanged": bitwise,
                "pass": passed,
                **summary,
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
