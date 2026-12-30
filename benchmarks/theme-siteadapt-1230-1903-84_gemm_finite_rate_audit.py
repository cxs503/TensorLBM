#!/usr/bin/env python3
"""Reproduce and guard the finite-rate contract of the GEMM collision backends.

The audit is deliberately solver-local: it exercises the public GEMM collision
functions on a tiny deterministic D3Q19 field, records every invalid-rate
outcome, and fingerprints every valid-rate result so a contract-only change can
be checked for bitwise preservation against a pre-change run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm._collision_primitives import trt_relax
from tensorlbm.gemm_collision import (
    _opposite_matrix,
    collide_mrt_gemm,
    trt_relax_gemm,
)
from tensorlbm.solver3d import collide_mrt3d

SCHEMA = "theme-siteadapt-gemm-finite-rate-audit/1"
TOLERANCE = {torch.float32: 2e-6, torch.float64: 2e-13}


def _token(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return repr(value)


def _tensor_token(value: torch.Tensor) -> str:
    return _token(float(value.detach().cpu()))


def _rate(value: float, container: str, dtype: torch.dtype) -> float | torch.Tensor:
    if container == "python":
        return value
    return torch.tensor(value, dtype=dtype)


def _sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _max_abs_token(tensor: torch.Tensor) -> str:
    return _token(float(tensor.detach().abs().max().cpu()))


def _relative_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    # Use a unit floor so an exactly zero analytical gradient is not turned
    # into a 100% error by eager-path roundoff at machine precision.
    scale = torch.maximum(ref.abs().max(), got.abs().max()).clamp_min(1.0)
    return float(((got - ref).abs().max() / scale).cpu())


def _gradient_relative_error(
    got: torch.Tensor,
    ref: torch.Tensor,
    got_inputs: tuple[torch.Tensor, ...],
    ref_inputs: tuple[torch.Tensor, ...],
    probe: torch.Tensor,
) -> float:
    got_grads = torch.autograd.grad((got * probe).sum(), got_inputs)
    ref_grads = torch.autograd.grad((ref * probe).sum(), ref_inputs)
    worst = 0.0
    for got_grad, ref_grad in zip(got_grads, ref_grads):
        worst = max(worst, _relative_error(got_grad, ref_grad))
    return worst


def _invalid_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for value in (-math.inf, -1.0, 0.0, 0.5, math.nan, math.inf):
        for container in ("python", "tensor"):
            cases.append(
                {
                    "id": f"mrt-tau-{_token(value)}-{container}",
                    "family": "mrt",
                    "rate": "tau",
                    "value": value,
                    "container": container,
                }
            )
    for value in (0.5, math.nan, math.inf):
        for container in ("python", "tensor"):
            cases.append(
                {
                    "id": f"trt-tau-{_token(value)}-{container}",
                    "family": "trt",
                    "rate": "tau_plus",
                    "value": value,
                    "container": container,
                }
            )
    for value in (0.0, math.nan, math.inf):
        for container in ("python", "tensor"):
            cases.append(
                {
                    "id": f"trt-lambda-{_token(value)}-{container}",
                    "family": "trt",
                    "rate": "lambda_trt",
                    "value": value,
                    "container": container,
                }
            )
    return cases


def _run_invalid(case: dict[str, Any], f: torch.Tensor, feq: torch.Tensor) -> dict[str, Any]:
    rate = _rate(float(case["value"]), case["container"], f.dtype)
    record = dict(case)
    record["value"] = _token(float(case["value"]))
    try:
        if case["family"] == "mrt":
            out = collide_mrt_gemm(f, rate)
        elif case["rate"] == "tau_plus":
            out = trt_relax_gemm(f, feq, rate, 3 / 16, lattice="D3Q19")
        else:
            out = trt_relax_gemm(f, feq, 0.8, rate, lattice="D3Q19")
    except Exception as exc:  # noqa: BLE001 - the audit records the exact public failure type
        record.update(
            {
                "outcome": "rejected",
                "error_type": type(exc).__name__,
                "finite_output": None,
                "max_abs": None,
                "output_sha256": None,
            }
        )
        return record
    record.update(
        {
            "outcome": "accepted",
            "error_type": None,
            "finite_output": bool(torch.isfinite(out).all().cpu()),
            "max_abs": _max_abs_token(out),
            "output_sha256": _sha256(out),
        }
    )
    return record


def _valid_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    mrt_taus = (0.5001, 0.6, 0.8, 1.0, 2.0, 10.0)
    for index, tau in enumerate(mrt_taus):
        for dtype in (torch.float32, torch.float64):
            cases.append(
                {
                    "id": f"mrt-valid-{_token(tau)}-{str(dtype).split('.')[-1]}",
                    "family": "mrt",
                    "dtype": dtype,
                    "container": "tensor" if index % 2 else "python",
                    "tau": tau,
                }
            )
    trt_pairs = ((0.5001, 3 / 16), (0.6, 0.1), (0.8, 3 / 16), (1.0, 0.25), (2.0, 0.5), (10.0, 1.0))
    for index, (tau, lam) in enumerate(trt_pairs):
        for dtype in (torch.float32, torch.float64):
            cases.append(
                {
                    "id": f"trt-valid-{_token(tau)}-{_token(lam)}-{str(dtype).split('.')[-1]}",
                    "family": "trt",
                    "dtype": dtype,
                    "container": "tensor" if index % 2 else "python",
                    "tau": tau,
                    "lambda": lam,
                }
            )
    return cases


def _run_valid(case: dict[str, Any]) -> dict[str, Any]:
    dtype = case["dtype"]
    torch.manual_seed(190384)
    f = torch.randn(19, 2, 2, 2, dtype=dtype, requires_grad=True)
    feq = torch.randn(19, 2, 2, 2, dtype=dtype, requires_grad=True)
    probe = torch.randn_like(f)
    container = case["container"]
    if case["family"] == "mrt":
        tau = _rate(case["tau"], container, dtype)
        if isinstance(tau, torch.Tensor):
            tau.requires_grad_(True)
        got = collide_mrt_gemm(f, tau)
        ref = collide_mrt3d(f, tau)
        got_inputs = (f, tau) if isinstance(tau, torch.Tensor) else (f,)
        ref_inputs = got_inputs
    else:
        tau = _rate(case["tau"], container, dtype)
        lam = _rate(case["lambda"], container, dtype)
        if isinstance(tau, torch.Tensor):
            tau.requires_grad_(True)
        if isinstance(lam, torch.Tensor):
            lam.requires_grad_(True)
        got = trt_relax_gemm(f, feq, tau, lam, lattice="D3Q19")
        opposite = _opposite_matrix("D3Q19", "cpu", dtype).argmax(1)
        ref = trt_relax(f, feq, opposite, tau, lam)
        got_inputs = (f, feq)
        ref_inputs = (f, feq)
        if isinstance(tau, torch.Tensor):
            got_inputs += (tau,)
            ref_inputs += (tau,)
        if isinstance(lam, torch.Tensor):
            got_inputs += (lam,)
            ref_inputs += (lam,)
    eager_error = _relative_error(got, ref)
    gradient_error = _gradient_relative_error(got, ref, got_inputs, ref_inputs, probe)
    return {
        "id": case["id"],
        "family": case["family"],
        "dtype": str(dtype),
        "container": container,
        "tau": _token(float(case["tau"])),
        "lambda": _token(float(case["lambda"])) if case["family"] == "trt" else None,
        "output_sha256": _sha256(got),
        "eager_max_rel_error": eager_error,
        "gradient_max_rel_error": gradient_error,
        "finite_output": bool(torch.isfinite(got).all().cpu()),
    }


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = (
        Path("src/tensorlbm/gemm_collision.py"),
        Path("benchmarks/theme-siteadapt-1230-1903-84_gemm_finite_rate_audit.py"),
    )
    return {str(path): hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}


def run(baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    f = torch.randn(19, 2, 2, 2, dtype=torch.float64)
    feq = torch.randn_like(f)
    invalid = [_run_invalid(case, f, feq) for case in _invalid_cases()]
    valid = [_run_valid(case) for case in _valid_cases()]
    baseline_by_id = {}
    if baseline is not None:
        baseline_by_id = {item["id"]: item for item in baseline["valid_cases"]}
    for item in valid:
        reference = baseline_by_id.get(item["id"])
        item["bitwise_match_baseline"] = (
            None if reference is None else item["output_sha256"] == reference["output_sha256"]
        )
    accepted = [item for item in invalid if item["outcome"] == "accepted"]
    value_errors = [item for item in invalid if item["error_type"] == "ValueError"]
    other_errors = [
        item
        for item in invalid
        if item["outcome"] == "rejected" and item["error_type"] != "ValueError"
    ]
    max_eager = {
        dtype: max(
            item["eager_max_rel_error"] for item in valid if item["dtype"] == dtype
        )
        for dtype in ("torch.float32", "torch.float64")
    }
    max_gradient = {
        dtype: max(
            item["gradient_max_rel_error"] for item in valid if item["dtype"] == dtype
        )
        for dtype in ("torch.float32", "torch.float64")
    }
    return {
        "schema": SCHEMA,
        "source_sha256": _source_hashes(),
        "summary": {
            "invalid_total": len(invalid),
            "invalid_accepted": len(accepted),
            "invalid_value_error": len(value_errors),
            "invalid_other_error": len(other_errors),
            "valid_total": len(valid),
            "valid_bitwise_match_baseline": (
                None
                if baseline is None
                else sum(item["bitwise_match_baseline"] is True for item in valid)
            ),
            "max_eager_max_rel_error": max_eager,
            "max_gradient_max_rel_error": max_gradient,
        },
        "invalid_cases": invalid,
        "valid_cases": valid,
    }


def check(record: dict[str, Any], baseline: dict[str, Any] | None) -> list[str]:
    failures: list[str] = []
    summary = record["summary"]
    if summary["invalid_accepted"] != 0:
        failures.append(f"invalid inputs accepted: {summary['invalid_accepted']}")
    if summary["invalid_value_error"] != summary["invalid_total"]:
        failures.append(
            "not every invalid input raised ValueError: "
            f"{summary['invalid_value_error']}/{summary['invalid_total']}"
        )
    if summary["invalid_other_error"] != 0:
        failures.append(f"non-contract error types: {summary['invalid_other_error']}")
    if baseline is not None and summary["valid_bitwise_match_baseline"] != summary["valid_total"]:
        failures.append(
            "valid outputs changed: "
            f"{summary['valid_bitwise_match_baseline']}/{summary['valid_total']} bitwise matches"
        )
    for dtype, tolerance in TOLERANCE.items():
        name = str(dtype)
        if summary["max_eager_max_rel_error"][name] > tolerance:
            failures.append(f"eager error exceeds {tolerance} for {name}")
        if summary["max_gradient_max_rel_error"][name] > tolerance:
            failures.append(f"gradient error exceeds {tolerance} for {name}")
    if not all(item["finite_output"] for item in record["valid_cases"]):
        failures.append("a valid control produced non-finite output")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    baseline = None
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    record = run(baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(record["summary"], sort_keys=True))
    if args.check:
        failures = check(record, baseline)
        if failures:
            for failure in failures:
                print("FAIL:", failure)
            return 1
        print("PASS: finite-rate contract and valid-control preservation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
