#!/usr/bin/env python3
"""Reproduce and guard the public ``band_plan`` solid-weight input contract."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch

from tensorlbm.gemm_step import band_plan, differentiable_step_gemm

TASK_KEY = "theme-adapp-1230-1837-63"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs" / TASK_KEY / "results.json"
DEFAULT_MARKDOWN = ROOT / "docs" / TASK_KEY / "results.table.md"
BASELINE_OUTPUT = ROOT / "docs" / TASK_KEY / "pre_fix_results.json"
SOURCE = ROOT / "src" / "tensorlbm" / "gemm_step.py"
TAU = 0.8
FD_EPS = 1.0e-6
FD_LIMIT = 1.0e-6
SHAPE = (4, 4, 4)
INVALID_TOTAL = 16


def _state() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(183763)
    f = torch.rand((19, *SHAPE), generator=generator, dtype=torch.float64)
    f = f / f.sum(dim=0, keepdim=True)
    probe = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    return f, probe


def _solid(kind: str, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    if kind not in ("empty", "mix", "full"):
        raise ValueError("kind must be 'empty', 'mix', or 'full'")
    solid = torch.zeros(SHAPE, dtype=dtype)
    if kind == "mix":
        solid[1:3, 1:3, 1:3] = 0.4
    elif kind == "full":
        solid[0, 0, 0] = 1.0
    return solid


def _quantized() -> torch.Tensor:
    return torch.quantize_per_tensor(
        torch.zeros(SHAPE, dtype=torch.float32),
        scale=1.0,
        zero_point=0,
        dtype=torch.qint8,
    )


def invalid_cases() -> list[tuple[str, Callable[[], Any], type[Exception], str]]:
    """Return the predeclared invalid inputs and their required public failure."""
    return [
        ("non_tensor", lambda: [0.0, 0.0, 0.0], TypeError, "torch.Tensor"),
        ("ndim_2", lambda: torch.zeros((4, 4), dtype=torch.float64), ValueError, "shape"),
        ("ndim_4", lambda: torch.zeros((2, 4, 4, 4), dtype=torch.float64), ValueError, "shape"),
        ("zero_z", lambda: torch.zeros((0, 4, 4), dtype=torch.float64), ValueError, "positive"),
        ("zero_y", lambda: torch.zeros((4, 0, 4), dtype=torch.float64), ValueError, "positive"),
        ("zero_x", lambda: torch.zeros((4, 4, 0), dtype=torch.float64), ValueError, "positive"),
        ("bool_dtype", lambda: torch.zeros(SHAPE, dtype=torch.bool), ValueError, "floating"),
        ("int_dtype", lambda: torch.zeros(SHAPE, dtype=torch.int64), ValueError, "floating"),
        ("complex_dtype", lambda: torch.zeros(SHAPE, dtype=torch.complex128), ValueError, "floating"),
        ("nan", lambda: torch.full(SHAPE, math.nan, dtype=torch.float64), ValueError, "finite"),
        ("posinf", lambda: torch.full(SHAPE, math.inf, dtype=torch.float64), ValueError, "finite"),
        ("neginf", lambda: torch.full(SHAPE, -math.inf, dtype=torch.float64), ValueError, "finite"),
        ("below_range", lambda: torch.full(SHAPE, -0.1, dtype=torch.float64), ValueError, "[0, 1]"),
        ("above_range", lambda: torch.full(SHAPE, 1.1, dtype=torch.float64), ValueError, "[0, 1]"),
        ("sparse_coo", lambda: _solid("mix").to_sparse(), ValueError, "dense strided"),
        ("quantized", _quantized, ValueError, "floating"),
    ]


def _tensor_hash(tensor: torch.Tensor) -> dict[str, Any]:
    array = tensor.detach().cpu().contiguous().numpy()
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def _plan_hash(plan: Any) -> dict[str, Any]:
    return {
        "empty": bool(plan.empty),
        "full": bool(plan.full),
        "shape": list(plan.shape) if plan.shape is not None else None,
        "bb": None if plan.bb is None else [[s.start, s.stop] for s in plan.bb],
        "w_bb": None if plan.w_bb is None else _tensor_hash(plan.w_bb),
        "s_bb": None if plan.s_bb is None else _tensor_hash(plan.s_bb),
        "s_shift": [
            None if value is None else _tensor_hash(value)["sha256"] for value in plan.s_shift
        ],
    }


def _valid_specs() -> list[tuple[str, str, torch.dtype, bool, bool]]:
    return [
        ("empty_fp32", "empty", torch.float32, False, False),
        ("empty_fp64", "empty", torch.float64, False, False),
        ("mix_fp32", "mix", torch.float32, False, False),
        ("mix_fp64", "mix", torch.float64, False, False),
        ("full_fp32", "full", torch.float32, False, False),
        ("full_fp64", "full", torch.float64, False, False),
        ("mix_fp64_noncontiguous", "mix", torch.float64, True, False),
        ("mix_fp64_requires_grad", "mix", torch.float64, False, True),
        ("full_fp64_requires_grad", "full", torch.float64, False, True),
    ]


def _valid_case(
    name: str,
    kind: str,
    dtype: torch.dtype,
    noncontiguous: bool,
    requires_grad: bool,
) -> dict[str, Any]:
    solid = _solid(kind, dtype=dtype)
    if noncontiguous:
        solid = solid.transpose(1, 2)
    if requires_grad:
        solid.requires_grad_(True)
    plan = band_plan(solid)
    f, probe = _state()
    f = f.to(dtype=dtype)
    probe = probe.to(dtype=dtype)
    weight = 1.0 - solid
    out, sampled = differentiable_step_gemm(
        f,
        TAU,
        weight=weight,
        band=plan,
        return_probe=True,
    )
    objective = (out * probe + 0.3 * sampled * (1.0 - probe)).sum()
    gradient_hash = None
    ad = None
    fd = None
    ad_fd_relative_error = None
    if requires_grad:
        (gradient,) = torch.autograd.grad(objective, solid)
        gradient_hash = _tensor_hash(gradient)["sha256"]

        base = _solid(kind, dtype=torch.float64)

        def scale_loss(scale: torch.Tensor | float) -> torch.Tensor:
            scaled = base * scale
            scaled_plan = band_plan(scaled)
            scaled_out, scaled_sampled = differentiable_step_gemm(
                _state()[0],
                TAU,
                weight=1.0 - scaled,
                band=scaled_plan,
                return_probe=True,
            )
            return (scaled_out * _state()[1] + 0.3 * scaled_sampled * (1.0 - _state()[1])).sum()

        scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        scale_objective = scale_loss(scale)
        (scale_gradient,) = torch.autograd.grad(scale_objective, scale)
        plus = scale_loss(1.0 + FD_EPS)
        minus = scale_loss(1.0 - FD_EPS)
        finite_difference = (plus - minus) / (2.0 * FD_EPS)
        ad = float(scale_gradient.detach())
        fd = float(finite_difference.detach())
        ad_fd_relative_error = abs(ad - fd) / max(abs(fd), 1.0e-300)

    return {
        "name": name,
        "kind": kind,
        "dtype": str(dtype),
        "noncontiguous": noncontiguous,
        "requires_grad": requires_grad,
        "plan_sha256": hashlib.sha256(
            json.dumps(_plan_hash(plan), sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "plan": _plan_hash(plan),
        "forward_sha256": _tensor_hash(out)["sha256"],
        "sampled_sha256": _tensor_hash(sampled)["sha256"],
        "objective_sha256": _tensor_hash(objective)["sha256"],
        "gradient_sha256": gradient_hash,
        "ad": ad,
        "fd": fd,
        "ad_fd_relative_error": ad_fd_relative_error,
        "finite": bool(
            torch.isfinite(out).all()
            and torch.isfinite(sampled).all()
            and torch.isfinite(objective)
            and (gradient_hash is None or torch.isfinite(gradient).all())
        ),
    }


def _run_invalid() -> list[dict[str, Any]]:
    rows = []
    for name, factory, expected_type, fragment in invalid_cases():
        try:
            band_plan(factory())
        except Exception as exc:  # noqa: BLE001 - record the public failure mode
            message = str(exc).splitlines()[0]
            rows.append(
                {
                    "name": name,
                    "accepted": False,
                    "error_type": type(exc).__name__,
                    "message": message,
                    "expected_type": expected_type.__name__,
                    "expected_fragment": fragment,
                    "contract_pass": type(exc) is expected_type and fragment in str(exc),
                }
            )
        else:
            rows.append(
                {
                    "name": name,
                    "accepted": True,
                    "error_type": None,
                    "message": None,
                    "expected_type": expected_type.__name__,
                    "expected_fragment": fragment,
                    "contract_pass": False,
                }
            )
    return rows


def _source_hash() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def collect(phase: str) -> dict[str, Any]:
    if phase not in ("pre-fix", "fixed"):
        raise ValueError("phase must be 'pre-fix' or 'fixed'")
    invalid = _run_invalid()
    valid = {spec[0]: _valid_case(*spec) for spec in _valid_specs()}
    baseline = None
    baseline_match = None
    if phase == "fixed" and BASELINE_OUTPUT.exists():
        baseline_payload = json.loads(BASELINE_OUTPUT.read_text(encoding="utf-8"))
        baseline = baseline_payload.get("valid", {})
        baseline_match = all(
            valid[name]["plan_sha256"] == baseline[name]["plan_sha256"]
            and valid[name]["forward_sha256"] == baseline[name]["forward_sha256"]
            and valid[name]["sampled_sha256"] == baseline[name]["sampled_sha256"]
            and valid[name]["objective_sha256"] == baseline[name]["objective_sha256"]
            and valid[name]["gradient_sha256"] == baseline[name]["gradient_sha256"]
            for name in valid
        )
    accepted_or_backend = sum(
        row["accepted"] or row["error_type"] not in ("TypeError", "ValueError")
        for row in invalid
    )
    contract_pass = sum(row["contract_pass"] for row in invalid)
    max_fd = max(
        row["ad_fd_relative_error"] for row in valid.values() if row["ad_fd_relative_error"] is not None
    )
    summary = {
        "invalid_total": len(invalid),
        "invalid_accepted": sum(row["accepted"] for row in invalid),
        "invalid_accepted_or_backend": accepted_or_backend,
        "invalid_contract_pass": contract_pass,
        "valid_total": len(valid),
        "valid_finite": sum(row["finite"] for row in valid.values()),
        "max_ad_fd_relative_error": max_fd,
        "baseline_match": baseline_match,
        "pass": (
            len(invalid) == INVALID_TOTAL
            and contract_pass == INVALID_TOTAL
            and all(row["finite"] for row in valid.values())
            and max_fd <= FD_LIMIT
            and baseline_match is True
        ),
    }
    return {
        "schema": "tensorlbm.band_plan_input_contract.v1",
        "task_key": TASK_KEY,
        "phase": phase,
        "source": {"path": "src/tensorlbm/gemm_step.py", "sha256": _source_hash()},
        "thresholds": {"invalid_total": INVALID_TOTAL, "ad_fd_rtol": FD_LIMIT},
        "invalid": invalid,
        "valid": valid,
        "baseline": baseline,
        "summary": summary,
    }


def verify_payload(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if payload.get("schema") != "tensorlbm.band_plan_input_contract.v1":
        problems.append("wrong schema")
    if payload.get("phase") != "fixed":
        problems.append("fixed evidence must use phase=fixed")
    if payload.get("source", {}).get("sha256") != _source_hash():
        problems.append("source hash does not match the current implementation")
    invalid = payload.get("invalid", [])
    valid = payload.get("valid", {})
    summary = payload.get("summary", {})
    if len(invalid) != INVALID_TOTAL:
        problems.append(f"expected {INVALID_TOTAL} invalid cases")
    if any(row.get("accepted") for row in invalid):
        problems.append("one or more invalid inputs were accepted")
    if any(not row.get("contract_pass") for row in invalid):
        problems.append("one or more invalid inputs did not fail the declared contract")
    if any(
        row.get("error_type") != row.get("expected_type")
        or row.get("expected_fragment") not in (row.get("message") or "")
        for row in invalid
    ):
        problems.append("one or more invalid inputs leaked a different failure contract")
    if len(valid) != len(_valid_specs()):
        problems.append("valid control set is incomplete")
    if any(not row.get("finite") for row in valid.values()):
        problems.append("one or more valid controls produced non-finite values")
    fd_errors = [
        row["ad_fd_relative_error"] for row in valid.values() if row.get("ad_fd_relative_error") is not None
    ]
    if not fd_errors or max(fd_errors) > FD_LIMIT:
        problems.append("finite-difference gate failed")
    if summary.get("baseline_match") is not True:
        problems.append("valid controls do not match the pre-fix baseline")
    expected_summary = {
        "invalid_total": len(invalid),
        "invalid_accepted": sum(row.get("accepted", False) for row in invalid),
        "invalid_accepted_or_backend": sum(
            row.get("accepted", False) or row.get("error_type") not in ("TypeError", "ValueError")
            for row in invalid
        ),
        "invalid_contract_pass": sum(row.get("contract_pass", False) for row in invalid),
        "valid_total": len(valid),
        "valid_finite": sum(row.get("finite", False) for row in valid.values()),
        "max_ad_fd_relative_error": max(fd_errors) if fd_errors else None,
        "baseline_match": summary.get("baseline_match"),
        "pass": summary.get("pass"),
    }
    if summary != expected_summary:
        problems.append("summary does not match the raw rows")
    if summary.get("pass") is not True:
        problems.append("fixed evidence is not passing")
    return problems


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Public `band_plan` input contract",
        "",
        f"- Phase: `{payload['phase']}`",
        f"- Source SHA256: `{payload['source']['sha256']}`",
        f"- Invalid inputs: {summary['invalid_total']}",
        f"- Declared contract passes: {summary['invalid_contract_pass']}/{summary['invalid_total']}",
        f"- Accepted or backend-leaking before the fix: {summary['invalid_accepted_or_backend']}",
        f"- Valid controls: {summary['valid_finite']}/{summary['valid_total']} finite",
        f"- Maximum AD/FD relative error: {summary['max_ad_fd_relative_error']:.3e}",
        f"- Pre-fix bitwise baseline match: {summary['baseline_match']}",
        "",
        "## Invalid inputs",
        "",
        "| Case | Accepted | Error | Contract |",
        "|---|---:|---|---:|",
    ]
    for row in payload["invalid"]:
        lines.append(
            f"| {row['name']} | {row['accepted']} | {row['error_type'] or '-'} | {row['contract_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Valid controls",
            "",
            "| Case | Plan SHA256 | Forward SHA256 | AD/FD relative error |",
            "|---|---|---|---:|",
        ]
    )
    for row in payload["valid"].values():
        fd = "-" if row["ad_fd_relative_error"] is None else f"{row['ad_fd_relative_error']:.3e}"
        lines.append(f"| {row['name']} | {row['plan_sha256']} | {row['forward_sha256']} | {fd} |")
    lines.extend(["", "Independent review is pending.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pre-fix", "fixed"), required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        problems = verify_payload(payload)
        if problems:
            for problem in problems:
                print(problem)
            return 1
        print("PASS")
        return 0
    payload = collect(args.phase)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["summary"]["pass"] or args.phase == "pre-fix" else 1


if __name__ == "__main__":
    raise SystemExit(main())
