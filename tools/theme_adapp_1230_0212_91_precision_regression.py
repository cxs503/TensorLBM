"""Regression evidence for the differentiable GEMM precision selector.

The public step must reject unsupported ``backward_precision`` requests before
collision or force execution.  The same record checks the four legal precision
paths against a centered finite difference of the discrete objective.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import torch

from tensorlbm import gemm_step
from tensorlbm import theme_adapp_1229_2056_93_forced_step as forced_step
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d

SCHEMA = "tensorlbm.adapp.precision-regression/v1"
SHAPE = (6, 6, 6)
STEPS = 2
TAU = 0.85
TARGET_UX = 0.04
FD_EPSILON = 1.0e-6
GRADIENT_RTOL = 1.0e-6
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "gemm_step.py"

INVALID_CASES = [
    ("mrt-float32", "mrt", "float32", torch.float64, False),
    ("mrt-bfloat16", "mrt", "bfloat16", torch.float64, False),
    ("mrt-magic", "mrt", "magic", torch.float64, False),
    ("cumulant-float32", "cumulant", "float32", torch.float64, False),
    ("cumulant-bfloat16", "cumulant", "bfloat16", torch.float64, False),
    ("cumulant-magic", "cumulant", "magic", torch.float64, False),
    ("bgk-magic", "bgk", "magic", torch.float64, False),
    ("bgk-none", "bgk", None, torch.float64, False),
    ("bgk-integer", "bgk", 7, torch.float64, False),
    ("bgk-float32-on-fp32-state", "bgk", "float32", torch.float32, False),
    ("bgk-bfloat16-on-fp32-state", "bgk", "bfloat16", torch.float32, False),
    ("mrt-float32-before-force", "mrt", "float32", torch.float64, True),
    ("cumulant-float32-before-force", "cumulant", "float32", torch.float64, True),
    ("bgk-magic-before-force", "bgk", "magic", torch.float64, True),
]

LEGAL_CASES = [
    ("bgk-float64", "bgk", "float64"),
    ("bgk-float32", "bgk", "float32"),
    ("mrt-float64", "mrt", "float64"),
    ("cumulant-float64", "cumulant", "float64"),
]


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    nz, ny, nx = SHAPE
    z, y, x = torch.meshgrid(
        torch.arange(nz, dtype=dtype),
        torch.arange(ny, dtype=dtype),
        torch.arange(nx, dtype=dtype),
        indexing="ij",
    )
    two_pi = 2.0 * math.pi
    rho = 1.0 + 0.01 * torch.sin(two_pi * x / nx) * torch.cos(two_pi * y / ny)
    ux = 0.05 + 0.005 * torch.sin(two_pi * z / nz) * torch.cos(two_pi * x / nx)
    uy = 0.002 * torch.cos(two_pi * y / ny) * torch.sin(two_pi * x / nx)
    uz = 0.001 * torch.sin(two_pi * z / nz) * torch.cos(two_pi * y / ny)
    return equilibrium3d(rho, ux, uy, uz)


def _direction() -> torch.Tensor:
    values = torch.sin(
        torch.arange(math.prod(SHAPE) * 19, dtype=torch.float64).reshape(19, *SHAPE) + 0.3
    )
    return values / values.norm()


def _rollout(f: torch.Tensor, collision: str, mode: str) -> torch.Tensor:
    for _ in range(STEPS):
        f = gemm_step.differentiable_step_gemm(
            f, TAU, collision=collision, backward_precision=mode
        )
    return f


def _objective(f: torch.Tensor, collision: str, mode: str) -> torch.Tensor:
    ux = macroscopic3d(_rollout(f, collision, mode))[1]
    return ((ux - TARGET_UX) ** 2).mean()


def _relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def _source_sha256() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def _forbidden(*args: Any, **kwargs: Any) -> None:
    del args, kwargs
    raise AssertionError("collision or force execution ran before precision validation")


def probe_invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    original_collision = gemm_step._collide_step
    original_validate_force = forced_step.validate_force
    original_forced_collision = forced_step.collide_gemm_forced
    try:
        for name, collision, mode, dtype, with_force in INVALID_CASES:
            calls = {"collision": 0, "force": 0}

            def collision_sentinel(*args: Any, **kwargs: Any) -> None:
                calls["collision"] += 1
                return _forbidden(*args, **kwargs)

            def force_sentinel(*args: Any, **kwargs: Any) -> None:
                calls["force"] += 1
                return _forbidden(*args, **kwargs)

            gemm_step._collide_step = collision_sentinel
            forced_step.validate_force = force_sentinel
            forced_step.collide_gemm_forced = force_sentinel
            accepted = True
            exception_type = None
            message = None
            try:
                gemm_step.differentiable_step_gemm(
                    _state(dtype),
                    TAU,
                    collision=collision,
                    backward_precision=mode,
                    force=torch.zeros(3, dtype=dtype) if with_force else None,
                )
            except Exception as exc:  # evidence records the exact public failure type
                accepted = False
                exception_type = type(exc).__name__
                message = str(exc)
            rejected = (
                not accepted
                and exception_type == "ValueError"
                and "backward_precision" in (message or "")
                and calls == {"collision": 0, "force": 0}
            )
            rows.append(
                {
                    "name": name,
                    "collision": collision,
                    "backward_precision": mode,
                    "state_dtype": str(dtype).split(".")[-1],
                    "with_force": with_force,
                    "accepted": accepted,
                    "exception_type": exception_type,
                    "message": message,
                    "collision_calls": calls["collision"],
                    "force_calls": calls["force"],
                    "rejected_as_contract_error": rejected,
                }
            )
    finally:
        gemm_step._collide_step = original_collision
        forced_step.validate_force = original_validate_force
        forced_step.collide_gemm_forced = original_forced_collision
    return rows


def probe_legal_cases() -> list[dict[str, Any]]:
    f0 = _state()
    direction = _direction()
    rows: list[dict[str, Any]] = []
    for name, collision, mode in LEGAL_CASES:
        f = f0.clone().requires_grad_(True)
        loss = _objective(f, collision, mode)
        gradient = torch.autograd.grad(loss, f)[0]
        gradient_ad = float((gradient * direction).sum().item())
        with torch.no_grad():
            loss_plus = float(_objective(f0 + FD_EPSILON * direction, collision, mode).item())
            loss_minus = float(_objective(f0 - FD_EPSILON * direction, collision, mode).item())
            final_field = _rollout(f0, collision, mode)
        gradient_fd = (loss_plus - loss_minus) / (2.0 * FD_EPSILON)
        error = _relative_error(gradient_ad, gradient_fd)
        rows.append(
            {
                "name": name,
                "collision": collision,
                "backward_precision": mode,
                "directional_gradient_ad": gradient_ad,
                "directional_gradient_fd": gradient_fd,
                "gradient_relative_error": error,
                "finite_forward": bool(torch.isfinite(final_field).all()),
                "finite_gradient": bool(torch.isfinite(gradient).all()),
                "pass": error <= GRADIENT_RTOL,
            }
        )
    return rows


def run_audit() -> dict[str, Any]:
    invalid = probe_invalid_cases()
    legal = probe_legal_cases()
    invalid_pass = all(row["rejected_as_contract_error"] for row in invalid)
    legal_pass = all(
        row["pass"] and row["finite_forward"] and row["finite_gradient"] for row in legal
    )
    return {
        "schema": SCHEMA,
        "provenance": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "source_sha256": _source_sha256(),
        },
        "config": {
            "shape_nzyx": list(SHAPE),
            "steps": STEPS,
            "dtype": "float64",
            "tau": TAU,
            "target_ux": TARGET_UX,
            "fd_epsilon": FD_EPSILON,
            "gradient_rtol": GRADIENT_RTOL,
            "invalid_cases": [
                [name, collision, mode, str(dtype).split(".")[-1], with_force]
                for name, collision, mode, dtype, with_force in INVALID_CASES
            ],
            "legal_cases": [list(row) for row in LEGAL_CASES],
        },
        "invalid_cases": invalid,
        "legal_cases": legal,
        "summary": {
            "invalid_total": len(invalid),
            "invalid_rejected": sum(row["rejected_as_contract_error"] for row in invalid),
            "legal_total": len(legal),
            "legal_passed": sum(
                row["pass"] and row["finite_forward"] and row["finite_gradient"] for row in legal
            ),
            "max_gradient_relative_error": max(row["gradient_relative_error"] for row in legal),
            "all_passed": invalid_pass and legal_pass,
            "exit_code": 0 if invalid_pass and legal_pass else 1,
        },
    }


def verify_payload(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if payload.get("schema") != SCHEMA:
        problems.append("unexpected schema")
    summary = payload.get("summary", {})
    invalid = payload.get("invalid_cases", [])
    legal = payload.get("legal_cases", [])
    if len(invalid) != len(INVALID_CASES) or summary.get("invalid_total") != len(invalid):
        problems.append("invalid case count does not match summary")
    if len(legal) != len(LEGAL_CASES) or summary.get("legal_total") != len(legal):
        problems.append("legal case count does not match summary")
    for index, (row, expected) in enumerate(zip(invalid, INVALID_CASES)):
        name, collision, mode, dtype, with_force = expected
        observed = (
            row.get("name"),
            row.get("collision"),
            row.get("backward_precision"),
            row.get("state_dtype"),
            row.get("with_force"),
        )
        wanted = (name, collision, mode, str(dtype).split(".")[-1], with_force)
        if observed != wanted:
            problems.append(f"invalid case {index} does not match the predeclared case")
        if (
            row.get("accepted") is not False
            or row.get("exception_type") != "ValueError"
            or "backward_precision" not in (row.get("message") or "")
            or row.get("collision_calls") != 0
            or row.get("force_calls") != 0
        ):
            problems.append(f"invalid case {index} lacks raw contract-rejection evidence")
    for index, (row, expected) in enumerate(zip(legal, LEGAL_CASES)):
        name, collision, mode = expected
        if (row.get("name"), row.get("collision"), row.get("backward_precision")) != expected:
            problems.append(f"legal case {index} does not match the predeclared case")
        error = float(row.get("gradient_relative_error", float("inf")))
        expected_pass = (
            error <= GRADIENT_RTOL
            and row.get("finite_forward") is True
            and row.get("finite_gradient") is True
        )
        if row.get("pass") is not expected_pass:
            problems.append(f"legal case {index} pass flag is inconsistent with raw fields")
    rejected = sum(bool(row.get("rejected_as_contract_error")) for row in invalid)
    if summary.get("invalid_rejected") != rejected:
        problems.append("invalid rejection count does not match rows")
    if rejected != len(invalid):
        problems.append("not every invalid case was rejected before execution")
    passed = sum(
        bool(row.get("pass") and row.get("finite_forward") and row.get("finite_gradient"))
        for row in legal
    )
    if summary.get("legal_passed") != passed:
        problems.append("legal pass count does not match rows")
    if passed != len(legal):
        problems.append("not every legal case passed")
    if legal:
        maximum = max(float(row["gradient_relative_error"]) for row in legal)
        if summary.get("max_gradient_relative_error") != maximum:
            problems.append("maximum gradient error does not match rows")
        if maximum > GRADIENT_RTOL:
            problems.append("gradient error exceeds the predeclared tolerance")
    if payload.get("provenance", {}).get("source_sha256") != _source_sha256():
        problems.append("source hash does not match the current implementation")
    expected_pass = not problems
    if summary.get("all_passed") is not expected_pass:
        problems.append("aggregate pass flag is inconsistent")
    if summary.get("exit_code") != (0 if expected_pass else 1):
        problems.append("exit code is inconsistent")
    return problems


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Differentiable GEMM precision regression evidence",
        "",
        "All values are injected from the JSON record.",
        "",
        "## Invalid requests",
        "",
        "| case | accepted | exception | collision calls | force calls | contract rejection |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in payload["invalid_cases"]:
        lines.append(
            f"| {row['name']} | {row['accepted']} | {row['exception_type']} | "
            f"{row['collision_calls']} | {row['force_calls']} | "
            f"{row['rejected_as_contract_error']} |"
        )
    lines.extend(
        [
            "",
            "## Legal paths",
            "",
            "| case | AD | FD | relative error | pass |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in payload["legal_cases"]:
        lines.append(
            f"| {row['name']} | {row['directional_gradient_ad']:.12e} | "
            f"{row['directional_gradient_fd']:.12e} | "
            f"{row['gradient_relative_error']:.3e} | {row['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Invalid requests rejected before execution: {summary['invalid_rejected']}/{summary['invalid_total']}",
            f"- Legal paths passed: {summary['legal_passed']}/{summary['legal_total']}",
            f"- Maximum AD/FD relative error: {summary['max_gradient_relative_error']:.3e}",
            f"- Aggregate pass: {summary['all_passed']}",
            "",
            "The finite-difference reference is a directional derivative of the same discrete "
            "objective. It is not a continuum or experimental validation.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        problems = verify_payload(payload)
        print(json.dumps({"problems": problems, "pass": not problems}, indent=2))
        return 0 if not problems else 1
    payload = run_audit()
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(text, end="")
    return int(payload["summary"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
