#!/usr/bin/env python3
"""Reproduce and audit the differentiable-GEMM collision-rate domain contract.

The audit covers every MRT and D3Q19 cumulant rate exposed by
``differentiable_step_gemm``.  Invalid rates must be rejected before the
collision is evaluated.  Valid rates must retain their autograd derivative.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from tensorlbm.gemm_step import differentiable_step_gemm

TASK_KEY = "theme-adapp-1229-1902-12"
SCHEMA_VERSION = 1
GRID = (4, 4, 4)
TAU = 0.9
GRADIENT_RTOL = 1.0e-6
FD_STEP = 1.0e-6
COLLISION_KEYS = {
    "mrt": ("s_e", "s_eps", "s_q", "s_pi"),
    "cumulant": ("omega_b", "omega_odd", "omega_even"),
}
INVALID_VALUES = (
    ("negative", -0.1),
    ("zero", 0.0),
    ("upper_boundary", 2.0),
    ("above_upper_boundary", 2.1),
    ("nan", float("nan")),
    ("positive_infinity", float("inf")),
)
VALID_VALUES = (0.2, 1.0, 1.8)


def _state() -> torch.Tensor:
    """Deterministic non-equilibrium, positive FP64 populations."""
    generator = torch.Generator().manual_seed(1902)
    return torch.randn(19, *GRID, generator=generator, dtype=torch.float64).abs() + 0.05


def _loss(f: torch.Tensor, collision: str, key: str, value: Any) -> torch.Tensor:
    out = differentiable_step_gemm(
        f,
        tau=TAU,
        collision=collision,
        collision_rates={key: value},
    )
    return (out * out).sum()


def _gradient(f: torch.Tensor, collision: str, key: str, value: float) -> float:
    parameter = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    objective = _loss(f, collision, key, parameter)
    if not objective.requires_grad:
        return 0.0
    objective.backward()
    assert parameter.grad is not None
    return float(parameter.grad)


def _finite_difference(f: torch.Tensor, collision: str, key: str, value: float) -> float:
    plus = float(_loss(f, collision, key, value + FD_STEP))
    minus = float(_loss(f, collision, key, value - FD_STEP))
    return (plus - minus) / (2.0 * FD_STEP)


def run_audit() -> dict[str, Any]:
    """Run the 42 invalid-rate probes and 21 valid-rate AD/FD checks."""
    f = _state()
    invalid_rows: list[dict[str, Any]] = []
    for collision, keys in COLLISION_KEYS.items():
        for key in keys:
            for label, value in INVALID_VALUES:
                row: dict[str, Any] = {
                    "collision": collision,
                    "key": key,
                    "case": label,
                    "value_repr": repr(value),
                    "accepted": False,
                    "finite_output": False,
                    "max_abs_output": None,
                    "error_type": None,
                    "error_message": None,
                }
                try:
                    out = differentiable_step_gemm(
                        f,
                        tau=TAU,
                        collision=collision,
                        collision_rates={key: value},
                    )
                except Exception as exc:  # evidence records the exact public failure mode
                    row["error_type"] = type(exc).__name__
                    row["error_message"] = str(exc)
                else:
                    row["accepted"] = True
                    row["finite_output"] = bool(torch.isfinite(out).all())
                    row["max_abs_output"] = float(out.abs().max())
                invalid_rows.append(row)

    valid_rows: list[dict[str, Any]] = []
    for collision, keys in COLLISION_KEYS.items():
        for key in keys:
            for value in VALID_VALUES:
                ad = _gradient(f, collision, key, value)
                fd = _finite_difference(f, collision, key, value)
                scale = max(abs(fd), 1.0e-12)
                relative_error = abs(ad - fd) / scale
                valid_rows.append(
                    {
                        "collision": collision,
                        "key": key,
                        "value": value,
                        "ad": ad,
                        "fd": fd,
                        "relative_error": relative_error,
                        "pass": relative_error <= GRADIENT_RTOL,
                    }
                )

    invalid_fail_closed = sum(
        row["error_type"] == "ValueError" and not row["accepted"] for row in invalid_rows
    )
    invalid_silent_accept = sum(row["accepted"] for row in invalid_rows)
    valid_gradient_pass = sum(row["pass"] for row in valid_rows)
    max_gradient_error = max(row["relative_error"] for row in valid_rows)
    contract_pass = (
        invalid_fail_closed == len(invalid_rows) and valid_gradient_pass == len(valid_rows)
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "config": {
            "grid": list(GRID),
            "tau": TAU,
            "dtype": "float64",
            "gradient_rtol": GRADIENT_RTOL,
            "fd_step": FD_STEP,
            "invalid_values": [label for label, _ in INVALID_VALUES],
            "valid_values": list(VALID_VALUES),
        },
        "summary": {
            "invalid_cases": len(invalid_rows),
            "invalid_fail_closed": invalid_fail_closed,
            "invalid_silent_accept": invalid_silent_accept,
            "valid_gradient_cases": len(valid_rows),
            "valid_gradient_pass": valid_gradient_pass,
            "max_gradient_relative_error": max_gradient_error,
            "contract_pass": contract_pass,
        },
        "invalid_cases": invalid_rows,
        "valid_gradient_cases": valid_rows,
    }


def _markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        f"# {TASK_KEY}: collision-rate domain audit",
        "",
        "## Scope",
        "",
        "The audit probes every MRT and D3Q19 cumulant rate accepted by "
        "`differentiable_step_gemm` on a deterministic non-equilibrium FP64 state.",
        "",
        "## Invalid-rate contract",
        "",
        "| collision | key | accepted | fail-closed | finite output | max abs output |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in result["invalid_cases"]:
        lines.append(
            (
                "| {collision} | {key} | {accepted} | {fail_closed} | "
                "{finite_output} | {max_abs} |"
            ).format(
                collision=row["collision"],
                key=row["key"],
                accepted=row["accepted"],
                fail_closed=row["error_type"] == "ValueError",
                finite_output=row["finite_output"],
                max_abs=row["max_abs_output"],
            )
        )
    lines.extend(
        [
            "",
            "## Valid-rate AD/FD contract",
            "",
            "| collision | key | rate | AD | central difference | relative error | pass |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["valid_gradient_cases"]:
        lines.append(
            "| {collision} | {key} | {value:.17g} | {ad:.17g} | {fd:.17g} | "
            "{relative_error:.3e} | {passed} |".format(
                collision=row["collision"],
                key=row["key"],
                value=row["value"],
                ad=row["ad"],
                fd=row["fd"],
                relative_error=row["relative_error"],
                passed=row["pass"],
            )
        )
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- invalid fail-closed: {summary['invalid_fail_closed']}/{summary['invalid_cases']}",
            f"- invalid silently accepted: {summary['invalid_silent_accept']}",
            "- valid AD/FD pass: "
            f"{summary['valid_gradient_pass']}/{summary['valid_gradient_cases']}",
            f"- maximum AD/FD relative error: {summary['max_gradient_relative_error']:.3e}",
            f"- contract pass: {summary['contract_pass']}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON evidence path")
    parser.add_argument("--markdown", type=Path, help="optional Markdown report path")
    parser.add_argument(
        "--require-fixed",
        action="store_true",
        help="exit nonzero unless all invalid rates are rejected and all AD/FD checks pass",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(result), encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    return 1 if args.require_fixed and not result["summary"]["contract_pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
