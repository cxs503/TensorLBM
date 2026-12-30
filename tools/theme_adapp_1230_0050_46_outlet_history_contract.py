#!/usr/bin/env python3
"""Reproducible contract audit for differentiable convective-outlet history.

The baseline mode emulates the pre-fix shape-only check.  The fixed mode calls
all three public entry points.  References are assembled independently from
the collision, streaming, and outlet-recursion primitives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.autograd_path import (
    OutletSpec,
    _apply_outlet,
    apply_boundaries,
    differentiable_step,
)
from tensorlbm.d3q19 import C as C3D
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import (
    collide_gemm,
    differentiable_step_gemm,
    kernels,
    stream_,
)
from tensorlbm.solver3d import collide_bgk3d, stream3d

SLUG = "theme_adapp_1230_0050_46"
SCHEMA = "tensorlbm.outlet-history-contract/v1"
PATHS = ("apply", "eager", "gemm")
INVALID_CASES = (
    "complex",
    "bool",
    "integer",
    "nan",
    "positive_infinity",
    "negative_infinity",
    "meta",
    "list",
    "wrong_shape",
    "sparse",
)
DTYPES = (torch.float64, torch.float32)
HISTORY_VARIANTS = ("clone", "scaled", "shifted")
GRADIENT_DIRECTIONS = ("uniform", "wave")
FD_STEP = 1.0e-5
FD_LIMIT = 1.0e-6


def _state(dtype: torch.dtype) -> torch.Tensor:
    shape = (3, 4, 5)
    rho = torch.ones(shape, dtype=dtype)
    ux = 0.05 * rho
    zero = torch.zeros_like(rho)
    f = equilibrium3d(rho, ux, zero, zero)
    generator = torch.Generator().manual_seed(46019)
    noise = torch.randn(f.shape, generator=generator, dtype=torch.float64).to(dtype)
    return f + 0.005 * noise


def _outlet() -> OutletSpec:
    return OutletSpec(method="convective", u_conv=0.05)


def _history_variant(base: torch.Tensor, variant: str) -> torch.Tensor:
    if variant == "clone":
        return base.clone()
    if variant == "scaled":
        return 0.9 * base
    if variant == "shifted":
        return base + 0.01
    raise ValueError(variant)


def _invalid_histories(f: torch.Tensor) -> dict[str, object]:
    face = f[..., -1:]
    sparse_face = face.to_sparse()
    return {
        "complex": face.to(torch.complex128),
        "bool": face.to(torch.bool),
        "integer": face.to(torch.int64),
        "nan": torch.full_like(face, float("nan")),
        "positive_infinity": torch.full_like(face, float("inf")),
        "negative_infinity": torch.full_like(face, float("-inf")),
        "meta": torch.empty_like(face, device="meta"),
        "list": face.tolist(),
        "wrong_shape": face[..., :0],
        "sparse": sparse_face,
    }


def _selector(device: torch.device) -> torch.Tensor:
    outgoing = [q for q in range(19) if int(C3D[q, 0]) == -1]
    sel = torch.zeros((19, 1, 1, 1), dtype=torch.bool, device=device)
    sel[outgoing, 0, 0, 0] = True
    return sel


def _reference_outlet(f_str: torch.Tensor, outlet: OutletSpec, history: torch.Tensor) -> torch.Tensor:
    neighbour = f_str[..., -2:-1]
    candidate = history + 0.05 * (neighbour - history)
    plane = torch.where(_selector(f_str.device), candidate, f_str[..., -1:])
    return torch.cat([f_str[..., :-1], plane], dim=-1)


def _reference_apply(f: torch.Tensor, outlet: OutletSpec, history: torch.Tensor) -> torch.Tensor:
    return _reference_outlet(f, outlet, history)


def _reference_eager(f: torch.Tensor, outlet: OutletSpec, history: torch.Tensor) -> torch.Tensor:
    f_str = stream3d(collide_bgk3d(f, 0.8))
    return _reference_outlet(f_str, outlet, history)


def _reference_gemm(f: torch.Tensor, outlet: OutletSpec, history: torch.Tensor) -> torch.Tensor:
    k = kernels(0.8, dtype=f.dtype, device=f.device)
    f_str = stream_(collide_gemm(f, k.P, k.M, split=True, backward_precision="float64"))
    return _reference_outlet(f_str, outlet, history)


def _legacy_shape_check(f_str: torch.Tensor, history: object) -> None:
    if history.shape != f_str[..., -1:].shape:
        raise ValueError("outlet_prev must be the previous outlet face")


def _legacy_apply(f: torch.Tensor, outlet: OutletSpec, history: object) -> torch.Tensor:
    _legacy_shape_check(f, history)
    return _apply_outlet(f, outlet, None, history)


def _legacy_eager(f: torch.Tensor, outlet: OutletSpec, history: object) -> torch.Tensor:
    f_str = stream3d(collide_bgk3d(f, 0.8))
    _legacy_shape_check(f_str, history)
    return _apply_outlet(f_str, outlet, None, history)


def _legacy_gemm(f: torch.Tensor, outlet: OutletSpec, history: object) -> torch.Tensor:
    k = kernels(0.8, dtype=f.dtype, device=f.device)
    f_str = stream_(collide_gemm(f, k.P, k.M, split=True, backward_precision="float64"))
    _legacy_shape_check(f_str, history)
    return _apply_outlet(f_str, outlet, None, history)


def _public_path(path: str, f: torch.Tensor, outlet: OutletSpec, history: object) -> torch.Tensor:
    if path == "apply":
        return apply_boundaries(f, outlet=outlet, outlet_prev=history)
    if path == "eager":
        return differentiable_step(f, 0.8, outlet=outlet, outlet_prev=history)
    if path == "gemm":
        return differentiable_step_gemm(f, 0.8, outlet=outlet, outlet_prev=history)
    raise ValueError(path)


def _functions(mode: str) -> tuple[dict[str, Callable], dict[str, Callable]]:
    if mode == "fixed":
        public = {path: (lambda f, o, h, p=path: _public_path(p, f, o, h)) for path in PATHS}
        return public, {}
    if mode == "baseline":
        legacy = {"apply": _legacy_apply, "eager": _legacy_eager, "gemm": _legacy_gemm}
        return legacy, {}
    raise ValueError(mode)


def _references() -> dict[str, Callable]:
    return {"apply": _reference_apply, "eager": _reference_eager, "gemm": _reference_gemm}


def _sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _error_class(exc: BaseException) -> str:
    return "contract" if isinstance(exc, (TypeError, ValueError)) else "noncontract"


def _capture_call(fn: Callable, f: torch.Tensor, outlet: OutletSpec, history: object) -> dict:
    try:
        result = fn(f, outlet, history)
    except (TypeError, ValueError) as exc:
        return {"accepted": False, "error_type": type(exc).__name__, "error_class": "contract"}
    except Exception as exc:  # The baseline must record low-level contract leaks.
        return {"accepted": False, "error_type": type(exc).__name__, "error_class": "noncontract"}
    return {
        "accepted": True,
        "error_type": None,
        "error_class": None,
        "output_dtype": str(result.dtype),
        "finite": bool(torch.isfinite(result).all()),
        "output_sha256": _sha256(result),
    }


def _direction(kind: str, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
    if kind == "uniform":
        direction = torch.ones(shape, dtype=dtype)
    else:
        coords = torch.arange(math.prod(shape), dtype=dtype).reshape(shape)
        direction = torch.sin(0.37 * coords + 0.11)
    return direction / torch.linalg.vector_norm(direction)


def _gradient_row(path: str, fn: Callable, kind: str) -> dict:
    f = _state(torch.float64)
    base = f[..., -1:].clone()
    outlet = _outlet()
    generator = torch.Generator().manual_seed(46020)
    weights = 0.01 * torch.randn(f.shape, generator=generator, dtype=torch.float64)
    history = base.clone().requires_grad_(True)
    result = fn(f, outlet, history)
    (gradient,) = torch.autograd.grad((result * weights).sum(), history)
    direction = _direction(kind, history.shape, history.dtype)
    ad = float((gradient * direction).sum())
    plus = fn(f, outlet, base + FD_STEP * direction)
    minus = fn(f, outlet, base - FD_STEP * direction)
    fd = float((((plus - minus) * weights).sum()) / (2.0 * FD_STEP))
    relative = abs(ad - fd) / max(abs(fd), 1.0e-30)
    return {
        "path": path,
        "direction": kind,
        "ad_directional": ad,
        "fd_directional": fd,
        "relative_error": relative,
        "finite": bool(math.isfinite(ad) and math.isfinite(fd) and math.isfinite(relative)),
        "nonzero": bool(abs(ad) > 1.0e-14 and abs(fd) > 1.0e-14),
        "pass": bool(relative <= FD_LIMIT and abs(ad) > 1.0e-14 and abs(fd) > 1.0e-14),
    }


def run_audit(mode: str = "fixed") -> dict:
    public, _ = _functions(mode)
    references = _references()
    invalid: list[dict] = []
    valid: list[dict] = []
    gradients: list[dict] = []

    for dtype in DTYPES:
        f = _state(dtype)
        outlet = _outlet()
        for case in INVALID_CASES:
            history = _invalid_histories(f)[case]
            for path in PATHS:
                row = {"case": case, "path": path, "dtype": str(dtype)}
                row.update(_capture_call(public[path], f, outlet, history))
                invalid.append(row)

    for dtype in DTYPES:
        f = _state(dtype)
        outlet = _outlet()
        base = f[..., -1:].clone()
        for variant in HISTORY_VARIANTS:
            history = _history_variant(base, variant)
            for path in PATHS:
                actual = public[path](f, outlet, history)
                expected = references[path](f, outlet, history)
                valid.append(
                    {
                        "case": variant,
                        "path": path,
                        "dtype": str(dtype),
                        "bitwise_equal": bool(torch.equal(actual, expected)),
                        "max_abs": float((actual - expected).abs().max()),
                        "output_sha256": _sha256(actual),
                        "reference_sha256": _sha256(expected),
                    }
                )

    for path in PATHS:
        for kind in GRADIENT_DIRECTIONS:
            gradients.append(_gradient_row(path, public[path], kind))

    rejected = sum(not row["accepted"] for row in invalid)
    contract_rejected = sum(
        not row["accepted"] and row["error_class"] == "contract" for row in invalid
    )
    accepted = len(invalid) - rejected
    noncontract = sum(row["error_class"] == "noncontract" for row in invalid)
    valid_pass = sum(row["bitwise_equal"] for row in valid)
    gradient_pass = sum(row["pass"] for row in gradients)
    max_gradient_error = max(row["relative_error"] for row in gradients)
    passed = bool(
        rejected == len(invalid)
        and contract_rejected == len(invalid)
        and valid_pass == len(valid)
        and gradient_pass == len(gradients)
    )
    return {
        "schema": SCHEMA,
        "mode": mode,
        "config": {
            "shape": [19, 3, 4, 5],
            "tau": 0.8,
            "u_conv": 0.05,
            "fd_step": FD_STEP,
            "fd_limit": FD_LIMIT,
            "invalid_cases": list(INVALID_CASES),
            "paths": list(PATHS),
            "dtypes": [str(dtype) for dtype in DTYPES],
            "history_variants": list(HISTORY_VARIANTS),
        },
        "invalid": invalid,
        "valid": valid,
        "gradients": gradients,
        "summary": {
            "invalid_total": len(invalid),
            "invalid_rejected": rejected,
            "invalid_contract_rejected": contract_rejected,
            "invalid_accepted": accepted,
            "invalid_noncontract_errors": noncontract,
            "valid_total": len(valid),
            "valid_bitwise_equal": valid_pass,
            "gradient_total": len(gradients),
            "gradient_pass": gradient_pass,
            "max_gradient_relative_error": max_gradient_error,
            "pass": passed,
        },
    }


def verify_payload(payload: dict, expected_mode: str = "fixed") -> list[str]:
    problems: list[str] = []
    if payload.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    if payload.get("mode") != expected_mode:
        problems.append("mode mismatch")
    invalid = payload.get("invalid", [])
    valid = payload.get("valid", [])
    gradients = payload.get("gradients", [])
    summary = payload.get("summary", {})
    expected_invalid = len(INVALID_CASES) * len(PATHS) * len(DTYPES)
    expected_valid = len(HISTORY_VARIANTS) * len(PATHS) * len(DTYPES)
    expected_gradients = len(GRADIENT_DIRECTIONS) * len(PATHS)
    if len(invalid) != expected_invalid:
        problems.append("invalid row count mismatch")
    if len(valid) != expected_valid:
        problems.append("valid row count mismatch")
    if len(gradients) != expected_gradients:
        problems.append("gradient row count mismatch")

    rejected = sum(not row.get("accepted", False) for row in invalid)
    contract_rejected = sum(
        not row.get("accepted", False) and row.get("error_class") == "contract"
        for row in invalid
    )
    accepted = len(invalid) - rejected
    noncontract = sum(row.get("error_class") == "noncontract" for row in invalid)
    valid_pass = sum(bool(row.get("bitwise_equal", False)) for row in valid)
    gradient_pass = sum(bool(row.get("pass", False)) for row in gradients)
    max_gradient_error = max((row.get("relative_error", float("inf")) for row in gradients), default=float("inf"))

    if expected_mode == "fixed":
        if rejected != expected_invalid or contract_rejected != expected_invalid:
            problems.append("fixed mode did not reject every invalid history with a contract error")
        if any(row.get("accepted", False) for row in invalid):
            problems.append("fixed mode accepted an invalid history")
    else:
        if accepted < 15:
            problems.append("baseline did not reproduce the accepted-invalid defect")
        if noncontract < 12:
            problems.append("baseline did not reproduce low-level contract leaks")
        complex_rows = [row for row in invalid if row.get("case") == "complex"]
        if len(complex_rows) != 6 or not all(row.get("accepted") for row in complex_rows):
            problems.append("baseline did not reproduce complex-history acceptance on every path/dtype")

    for row in valid:
        if not row.get("bitwise_equal", False):
            problems.append("valid history is not bitwise equal to its reference")
        if row.get("output_sha256") != row.get("reference_sha256"):
            problems.append("valid history hash mismatch")
        if row.get("max_abs") != 0.0:
            problems.append("valid history has nonzero reference error")
    for row in gradients:
        if not row.get("finite", False) or not row.get("nonzero", False):
            problems.append("gradient witness is non-finite or zero")
        if row.get("relative_error", float("inf")) > FD_LIMIT:
            problems.append("finite-difference gate failed")
        if row.get("pass") is not True:
            problems.append("gradient row is marked failed")

    expected_summary = {
        "invalid_total": expected_invalid,
        "invalid_rejected": rejected,
        "invalid_contract_rejected": contract_rejected,
        "invalid_accepted": accepted,
        "invalid_noncontract_errors": noncontract,
        "valid_total": expected_valid,
        "valid_bitwise_equal": valid_pass,
        "gradient_total": expected_gradients,
        "gradient_pass": gradient_pass,
        "max_gradient_relative_error": max_gradient_error,
    }
    for key, value in expected_summary.items():
        if summary.get(key) != value:
            problems.append(f"summary {key} mismatch")
    recomputed_pass = bool(
        rejected == expected_invalid
        and contract_rejected == expected_invalid
        and valid_pass == expected_valid
        and gradient_pass == expected_gradients
    )
    if expected_mode == "fixed" and summary.get("pass") != recomputed_pass:
        problems.append("summary pass bit mismatch")
    if expected_mode == "baseline" and summary.get("pass") is not False:
        problems.append("baseline must be failure-closed evidence")
    return problems


def render_markdown(payload: dict) -> str:
    summary = payload["summary"]
    invalid = payload["invalid"]
    valid = payload["valid"]
    gradients = payload["gradients"]
    lines = [
        f"# Convective outlet history contract ({payload['mode']})",
        "",
        "## 1. Case and contract",
        "",
        "The case is a real-valued D3Q19 population state of shape `(19, 3, 4, 5)` "
        "with `tau=0.8` and a convective outlet speed of `0.05`. The previous "
        "outlet face must be a finite, dense, real floating-point tensor on the "
        "state device with shape `(19, 3, 4, 1)`. The standalone boundary phase, "
        "the eager differentiable step, and the GEMM differentiable step are "
        "checked independently.",
        "",
        "## 2. Method",
        "",
        "Baseline mode emulates the former shape-only check. Fixed mode calls the "
        "three public entry points. Valid outputs are compared bitwise with "
        "references assembled independently from collision, streaming, and the "
        "explicit outlet recursion. Six FP64 directional derivatives use autograd "
        "and a centered finite difference with `h=1e-5`; the predeclared limit is "
        "`1e-6` relative error.",
        "",
        "## 3. Results",
        "",
        f"- invalid rejected: {summary['invalid_rejected']}/{summary['invalid_total']}",
        f"- contract errors: {summary['invalid_contract_rejected']}/{summary['invalid_total']}",
        f"- invalid accepted: {summary['invalid_accepted']}",
        f"- low-level errors: {summary['invalid_noncontract_errors']}",
        f"- valid bitwise equal: {summary['valid_bitwise_equal']}/{summary['valid_total']}",
        f"- AD/FD pass: {summary['gradient_pass']}/{summary['gradient_total']}",
        f"- maximum gradient relative error: {summary['max_gradient_relative_error']:.6e}",
        "",
        "| Invalid case | Accepted | Contract error | Low-level error |",
        "|---|---:|---:|---:|",
    ]
    for case in INVALID_CASES:
        rows = [row for row in invalid if row["case"] == case]
        accepted = sum(row["accepted"] for row in rows)
        contract = sum(row["error_class"] == "contract" for row in rows)
        noncontract = sum(row["error_class"] == "noncontract" for row in rows)
        lines.append(f"| {case} | {accepted} | {contract} | {noncontract} |")
    lines.extend(
        [
            "",
            "| Path | Dtype | Bitwise equal | Maximum absolute difference |",
            "|---|---|---:|---:|",
        ]
    )
    for path in PATHS:
        for dtype in DTYPES:
            rows = [row for row in valid if row["path"] == path and row["dtype"] == str(dtype)]
            equal = sum(row["bitwise_equal"] for row in rows)
            max_abs = max(row["max_abs"] for row in rows)
            lines.append(f"| {path} | {dtype} | {equal}/{len(rows)} | {max_abs:.6e} |")
    lines.extend(
        [
            "",
            "| Path | Direction | AD | FD | Relative error |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in gradients:
        lines.append(
            f"| {row['path']} | {row['direction']} | {row['ad_directional']:.12e} | "
            f"{row['fd_directional']:.12e} | {row['relative_error']:.6e} |"
        )
    lines.extend(
        [
            "",
            "## 4. Figures",
            "",
            "No field map is applicable: this is a tensor-contract and discrete-adjoint "
            "audit, not a physical-field validation case. The quantitative evidence is "
            "the tabulated raw JSON rows and hashes.",
            "",
            "## 5. Notes and limits",
            "",
            "The former check accepted complex, integer, and non-finite histories, "
            "while boolean, meta-device, list, and sparse inputs leaked low-level "
            "exceptions. Validation reads a detached value only and therefore preserves "
            "a legal history tensor's autograd connection. Real floating-point dtypes "
            "may be promoted by the existing arithmetic; the device must match. This "
            "audit does not claim physical validation of a new flow regime.",
            "",
            "## 6. Error judgment",
            "",
            f"All {summary['valid_total']} valid forward comparisons have zero absolute "
            f"difference, and the maximum AD/FD relative error is "
            f"{summary['max_gradient_relative_error']:.6e}, below both the `1e-6` "
            "contract limit and 3%. There is no experimental or literature baseline "
            "for this input-contract audit, so no physical-error percentage is claimed.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_outputs(payload: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / ("baseline.json" if payload["mode"] == "baseline" else "results.json")
    md_path = output_dir / ("baseline.md" if payload["mode"] == "baseline" else "report.md")
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "fixed"), default="fixed")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "evidence" / SLUG)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        path = args.output_dir / "results.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        problems = verify_payload(payload, "fixed")
        print(json.dumps({"path": str(path), "problems": problems, "summary": payload.get("summary", {})}, indent=2))
        return 1 if problems else 0
    payload = run_audit(args.mode)
    problems = verify_payload(payload, args.mode)
    payload["verification_problems"] = problems
    json_path, md_path = _write_outputs(payload, args.output_dir)
    print(json.dumps({"mode": args.mode, "json": str(json_path), "markdown": str(md_path), "problems": problems, "summary": payload["summary"]}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
