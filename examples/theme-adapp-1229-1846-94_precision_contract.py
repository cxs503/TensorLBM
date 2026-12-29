"""Audit the precision contract of the differentiable GEMM fast path.

Run from the repository root:

    PYTHONPATH=src python examples/theme-adapp-1229-1846-94_precision_contract.py \
        --output docs/theme-adapp-1229-1846-94/results.json \
        --markdown docs/theme-adapp-1229-1846-94/RESULTS.md

The script records the pre-fix behaviour when run before the contract is
implemented (nonzero exit), and the fixed behaviour afterwards (zero exit).
It uses only a small deterministic periodic D3Q19 field on the CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.gemm_step import differentiable_step_gemm

SCHEMA = "tensorlbm.adapp.precision-contract/v1"
SHAPE = (6, 6, 6)
STEPS = 2
TAU = 0.85
TARGET_UX = 0.04
FD_EPSILON = 1.0e-6
GRADIENT_RTOL = 1.0e-6
INVALID_CASES = tuple(
    (collision, mode)
    for collision in ("mrt", "cumulant")
    for mode in ("float32", "bfloat16", "magic")
)
LEGAL_CASES = (
    ("bgk", "float64"),
    ("bgk", "float32"),
    ("mrt", "float64"),
    ("cumulant", "float64"),
)


def initial_field() -> torch.Tensor:
    """Deterministic non-uniform equilibrium field in float64."""
    nz, ny, nx = SHAPE
    z, y, x = torch.meshgrid(
        torch.arange(nz, dtype=torch.float64),
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64),
        indexing="ij",
    )
    two_pi = 2.0 * math.pi
    rho = 1.0 + 0.01 * torch.sin(two_pi * x / nx) * torch.cos(two_pi * y / ny)
    ux = 0.05 + 0.005 * torch.sin(two_pi * z / nz) * torch.cos(two_pi * x / nx)
    uy = 0.002 * torch.cos(two_pi * y / ny) * torch.sin(two_pi * x / nx)
    uz = 0.001 * torch.sin(two_pi * z / nz) * torch.cos(two_pi * y / ny)
    return equilibrium3d(rho, ux, uy, uz)


def direction() -> torch.Tensor:
    """Fixed unit direction for a state-space directional derivative."""
    d = torch.sin(
        torch.arange(math.prod(SHAPE) * 19, dtype=torch.float64).reshape(19, *SHAPE) + 0.3
    )
    return d / d.norm()


def rollout(f0: torch.Tensor, collision: str, mode: str) -> torch.Tensor:
    f = f0
    for _ in range(STEPS):
        f = differentiable_step_gemm(
            f, TAU, collision=collision, backward_precision=mode
        )
    return f


def objective(f0: torch.Tensor, collision: str, mode: str) -> torch.Tensor:
    ux = macroscopic3d(rollout(f0, collision, mode))[1]
    return ((ux - TARGET_UX) ** 2).mean()


def _relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1.0e-30)


def probe_invalid_cases() -> list[dict[str, Any]]:
    f0 = initial_field()
    rows: list[dict[str, Any]] = []
    for collision, mode in INVALID_CASES:
        row: dict[str, Any] = {
            "collision": collision,
            "backward_precision": mode,
            "accepted": False,
            "exception_type": None,
            "message": None,
        }
        try:
            with torch.no_grad():
                differentiable_step_gemm(
                    f0, TAU, collision=collision, backward_precision=mode
                )
            row["accepted"] = True
        except Exception as exc:  # evidence records the exact public failure class
            row["exception_type"] = type(exc).__name__
            row["message"] = str(exc)
        row["rejected_as_contract_error"] = (
            not row["accepted"]
            and row["exception_type"] == "ValueError"
            and "backward_precision" in (row["message"] or "")
        )
        rows.append(row)
    return rows


def probe_legal_cases() -> list[dict[str, Any]]:
    f0 = initial_field()
    d = direction()
    rows: list[dict[str, Any]] = []
    for collision, mode in LEGAL_CASES:
        f = f0.clone().requires_grad_(True)
        loss = objective(f, collision, mode)
        grad = torch.autograd.grad(loss, f)[0]
        gradient_ad = float((grad * d).sum().item())
        with torch.no_grad():
            loss_plus = float(objective(f0 + FD_EPSILON * d, collision, mode).item())
            loss_minus = float(objective(f0 - FD_EPSILON * d, collision, mode).item())
            final_field = rollout(f0, collision, mode)
        gradient_fd = (loss_plus - loss_minus) / (2.0 * FD_EPSILON)
        error = _relative_error(gradient_ad, gradient_fd)
        rows.append(
            {
                "collision": collision,
                "backward_precision": mode,
                "loss": float(loss.detach().item()),
                "directional_gradient_ad": gradient_ad,
                "directional_gradient_fd": gradient_fd,
                "gradient_relative_error": error,
                "gradient_pass": error <= GRADIENT_RTOL,
                "finite_forward": bool(torch.isfinite(final_field).all()),
                "finite_gradient": bool(torch.isfinite(grad).all()),
            }
        )
    return rows


def run_audit() -> dict[str, Any]:
    invalid = probe_invalid_cases()
    legal = probe_legal_cases()
    invalid_pass = all(row["rejected_as_contract_error"] for row in invalid)
    legal_pass = all(
        row["gradient_pass"] and row["finite_forward"] and row["finite_gradient"]
        for row in legal
    )
    return {
        "schema": SCHEMA,
        "provenance": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": "cpu",
        },
        "config": {
            "shape_nzyx": list(SHAPE),
            "steps": STEPS,
            "dtype": "float64",
            "tau": TAU,
            "target_ux": TARGET_UX,
            "fd_epsilon": FD_EPSILON,
            "gradient_rtol": GRADIENT_RTOL,
            "invalid_cases": [list(case) for case in INVALID_CASES],
            "legal_cases": [list(case) for case in LEGAL_CASES],
        },
        "invalid_cases": invalid,
        "legal_cases": legal,
        "summary": {
            "invalid_rejected": sum(row["rejected_as_contract_error"] for row in invalid),
            "invalid_total": len(invalid),
            "legal_passed": sum(
                row["gradient_pass"] and row["finite_forward"] and row["finite_gradient"]
                for row in legal
            ),
            "legal_total": len(legal),
            "max_gradient_relative_error": max(
                row["gradient_relative_error"] for row in legal
            ),
            "all_passed": invalid_pass and legal_pass,
            "exit_code": 0 if invalid_pass and legal_pass else 1,
        },
    }


def render_markdown(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines = [
        "# Differentiable GEMM precision-contract audit",
        "",
        "Generated by `examples/theme-adapp-1229-1846-94_precision_contract.py`; "
        "all numbers below are injected from the JSON record.",
        "",
        "## Invalid precision requests",
        "",
        "| collision | backward_precision | accepted | exception | contract rejection |",
        "|---|---:|---:|---|---:|",
    ]
    for row in result["invalid_cases"]:
        lines.append(
            f"| {row['collision']} | {row['backward_precision']} | "
            f"{row['accepted']} | {row['exception_type']} | "
            f"{row['rejected_as_contract_error']} |"
        )
    lines.extend(
        [
            "",
            "## Legal precision paths: AD versus central difference",
            "",
            "| collision | backward_precision | AD | FD | relative error | pass |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in result["legal_cases"]:
        lines.append(
            f"| {row['collision']} | {row['backward_precision']} | "
            f"{row['directional_gradient_ad']:.12e} | "
            f"{row['directional_gradient_fd']:.12e} | "
            f"{row['gradient_relative_error']:.3e} | {row['gradient_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Invalid requests rejected: {s['invalid_rejected']}/{s['invalid_total']}",
            f"- Legal paths passed: {s['legal_passed']}/{s['legal_total']}",
            f"- Maximum AD/FD relative error: {s['max_gradient_relative_error']:.3e}",
            f"- Aggregate pass: {s['all_passed']}",
            "",
            "The finite-difference reference is a directional derivative of the same "
            "discrete periodic objective. It is not a continuum or experimental validation.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="write the JSON evidence record")
    parser.add_argument("--markdown", type=Path, help="write a report rendered from the JSON")
    args = parser.parse_args(argv)
    result = run_audit()
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(text, end="")
    return int(result["summary"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
