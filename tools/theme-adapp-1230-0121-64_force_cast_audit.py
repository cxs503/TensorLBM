"""Audit the differentiable Guo-force dtype-conversion contract.

Record the pre-fix behaviour once, then check the fixed tree against that baseline::

    PYTHONPATH=src python tools/theme-adapp-1230-0121-64_force_cast_audit.py record \
        --output docs/evidence/theme-adapp-1230-0121-64/force_cast_baseline.json
    PYTHONPATH=src python tools/theme-adapp-1230-0121-64_force_cast_audit.py check \
        --baseline docs/evidence/theme-adapp-1230-0121-64/force_cast_baseline.json \
        --output docs/evidence/theme-adapp-1230-0121-64/force_cast_audit.json

The audit is deliberately small: a 3x4x5 periodic D3Q19 box and two steps.  It checks that
finite FP64 forces which overflow an FP32 state are rejected before collision, while legal
force casts preserve the pre-fix forward field and force gradient bit for bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1229_2056_93_forced_step import validate_force

SHAPE = (3, 4, 5)
STEPS = 2
TAU = 0.9
FORMS = ("split", "packed")
SHAPE_KINDS = ("vector", "singleton", "field")
OVERFLOW_VALUES = (1.0e300, -1.0e300, 1.0e39, -1.0e39)
LEGAL_FORCE = (1.0e-4, -2.0e-5, 3.0e-5)


def _state(dtype: torch.dtype) -> torch.Tensor:
    z, y, x = torch.meshgrid(
        torch.arange(SHAPE[0], dtype=dtype),
        torch.arange(SHAPE[1], dtype=dtype),
        torch.arange(SHAPE[2], dtype=dtype),
        indexing="ij",
    )
    ux = 0.01 * torch.sin(0.3 * x + 0.2 * y)
    uy = 0.008 * torch.cos(0.25 * y + 0.1 * z)
    uz = torch.zeros_like(ux)
    rho = torch.ones(SHAPE, dtype=dtype)
    return equilibrium3d(rho, ux, uy, uz, "cpu")


def _force(value: float | tuple[float, float, float], dtype: torch.dtype, kind: str) -> torch.Tensor:
    if isinstance(value, tuple):
        out = torch.tensor(value, dtype=dtype)
    else:
        out = torch.tensor([value, 0.0, 0.0], dtype=dtype)
    if kind == "singleton":
        return out.view(3, 1, 1, 1)
    if kind == "field":
        return out.view(3, 1, 1, 1).expand((3,) + SHAPE).clone()
    return out


def _tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(value.dtype).encode("ascii"))
    h.update(json.dumps(tuple(value.shape)).encode("ascii"))
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def _rollout(f0: torch.Tensor, force: torch.Tensor, form: str) -> torch.Tensor:
    f = f0
    for _ in range(STEPS):
        f = differentiable_step_gemm(f, TAU, force=force, form=form)
    return f


def _objective(f0: torch.Tensor, force: torch.Tensor, form: str, probe: torch.Tensor) -> torch.Tensor:
    return (_rollout(f0, force, form) * probe).sum() / probe.numel()


def _invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value in OVERFLOW_VALUES:
        for kind in SHAPE_KINDS:
            for form in FORMS:
                rows.append(
                    {
                        "name": f"fp64_{value:+.0e}_{kind}_{form}",
                        "value": value,
                        "shape_kind": kind,
                        "form": form,
                    }
                )
    return rows


def _run_invalid(case: dict[str, Any]) -> dict[str, Any]:
    f0 = _state(torch.float32)
    force = _force(float(case["value"]), torch.float64, str(case["shape_kind"]))
    row = dict(case)
    row.update(
        source_dtype="float64",
        target_dtype="float32",
        input_finite=bool(torch.isfinite(force).all()),
    )
    try:
        out = _rollout(f0, force, str(case["form"]))
    except Exception as exc:  # the audit records the public exception type/message
        row.update(accepted=False, error_type=type(exc).__name__, error=str(exc))
    else:
        row.update(
            accepted=True,
            output_finite=bool(torch.isfinite(out).all()),
            nonfinite_count=int((~torch.isfinite(out)).sum()),
        )
    return row


def _legal_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source_dtype in (torch.float32, torch.float64):
        for target_dtype in (torch.float32, torch.float64):
            for kind in SHAPE_KINDS:
                for form in FORMS:
                    rows.append(
                        {
                            "name": f"{source_dtype}_to_{target_dtype}_{kind}_{form}",
                            "source_dtype": str(source_dtype).split(".")[-1],
                            "target_dtype": str(target_dtype).split(".")[-1],
                            "shape_kind": kind,
                            "form": form,
                        }
                    )
    return rows


def _run_legal(case: dict[str, Any]) -> dict[str, Any]:
    source_dtype = getattr(torch, str(case["source_dtype"]))
    target_dtype = getattr(torch, str(case["target_dtype"]))
    f0 = _state(target_dtype)
    generator = torch.Generator().manual_seed(1729)
    probe = torch.randn(f0.shape, generator=generator, dtype=target_dtype)
    force = _force(LEGAL_FORCE, source_dtype, str(case["shape_kind"])).requires_grad_(True)
    value = _objective(f0, force, str(case["form"]), probe)
    (grad,) = torch.autograd.grad(value, force)
    out = _rollout(f0, force.detach(), str(case["form"]))
    row = dict(case)
    row.update(
        loss=float(value.detach()),
        output_sha256=_tensor_hash(out),
        gradient_sha256=_tensor_hash(grad),
        output_finite=bool(torch.isfinite(out).all()),
        gradient_finite=bool(torch.isfinite(grad).all()),
    )
    if target_dtype == torch.float64:
        direction = torch.randn(
            force.shape, generator=torch.Generator().manual_seed(43), dtype=source_dtype
        )
        direction = direction / direction.norm()
        ad = float((grad * direction).sum())
        eps = 1.0e-6
        with torch.no_grad():
            plus = _objective(f0, force + eps * direction, str(case["form"]), probe)
            minus = _objective(f0, force - eps * direction, str(case["form"]), probe)
            fd = float((plus - minus) / (2.0 * eps))
        row["ad_fd_directional_relative_error"] = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30)
    return row


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = (
        root / "src" / "tensorlbm" / "theme_adapp_1229_2056_93_forced_step.py",
        root / "src" / "tensorlbm" / "gemm_step.py",
    )
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record(output: Path) -> dict[str, Any]:
    invalid = [_run_invalid(case) for case in _invalid_cases()]
    legal = [_run_legal(case) for case in _legal_cases()]
    payload = {
        "schema": "tensorlbm.guo_force_cast_audit/v1",
        "mode": "pre_fix_record",
        "shape": list(SHAPE),
        "steps": STEPS,
        "tau": TAU,
        "source_sha256": _source_hashes(),
        "invalid_cases": invalid,
        "legal_cases": legal,
        "summary": {
            "invalid_total": len(invalid),
            "invalid_accepted": sum(bool(row["accepted"]) for row in invalid),
            "invalid_nonfinite_outputs": sum(
                bool(row.get("accepted")) and not bool(row.get("output_finite")) for row in invalid
            ),
            "legal_total": len(legal),
            "legal_finite": sum(bool(row["output_finite"] and row["gradient_finite"]) for row in legal),
        },
    }
    _write(output, payload)
    return payload


def check(baseline_path: Path, output: Path) -> dict[str, Any]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("schema") != "tensorlbm.guo_force_cast_audit/v1":
        raise ValueError("unsupported baseline schema")
    if baseline.get("mode") != "pre_fix_record":
        raise ValueError("baseline was not recorded before the fix")
    invalid = [_run_invalid(case) for case in _invalid_cases()]
    legal = [_run_legal(case) for case in _legal_cases()]
    baseline_legal = {row["name"]: row for row in baseline["legal_cases"]}
    for row in legal:
        ref = baseline_legal[row["name"]]
        row["forward_bitwise_match"] = row["output_sha256"] == ref["output_sha256"]
        row["gradient_bitwise_match"] = row["gradient_sha256"] == ref["gradient_sha256"]
    invalid_rejected = sum(not bool(row["accepted"]) for row in invalid)
    invalid_fail_closed = sum(
        (not bool(row["accepted"])) and row.get("error_type") == "ValueError" for row in invalid
    )
    legal_forward = sum(bool(row["forward_bitwise_match"]) for row in legal)
    legal_gradient = sum(bool(row["gradient_bitwise_match"]) for row in legal)
    ad_fd_errors = [
        float(row["ad_fd_directional_relative_error"])
        for row in legal
        if "ad_fd_directional_relative_error" in row
    ]
    max_ad_fd_error = max(ad_fd_errors, default=None)
    all_passed = (
        invalid_fail_closed == len(invalid)
        and legal_forward == len(legal)
        and legal_gradient == len(legal)
        and all(bool(row["output_finite"] and row["gradient_finite"]) for row in legal)
        and max_ad_fd_error is not None
        and max_ad_fd_error <= 1.0e-4
    )
    payload = {
        "schema": "tensorlbm.guo_force_cast_audit/v1",
        "mode": "post_fix_check",
        "shape": list(SHAPE),
        "steps": STEPS,
        "tau": TAU,
        "source_sha256": _source_hashes(),
        "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "invalid_cases": invalid,
        "legal_cases": legal,
        "summary": {
            "all_passed": all_passed,
            "invalid_total": len(invalid),
            "invalid_rejected": invalid_rejected,
            "invalid_fail_closed": invalid_fail_closed,
            "legal_total": len(legal),
            "legal_forward_bitwise_match": legal_forward,
            "legal_gradient_bitwise_match": legal_gradient,
            "max_ad_fd_directional_relative_error": max_ad_fd_error,
        },
    }
    _write(output, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--output", type=Path, required=True)
    chk = sub.add_parser("check")
    chk.add_argument("--baseline", type=Path, required=True)
    chk.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "record":
        payload = record(args.output)
        rc = 0
    else:
        payload = check(args.baseline, args.output)
        rc = 0 if payload["summary"]["all_passed"] else 1
    print(json.dumps(payload["summary"], sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
