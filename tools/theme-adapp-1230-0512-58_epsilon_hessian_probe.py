"""Second-order qualification of the SUBOFF softness-epsilon drag chain.

The probe evaluates the real two-step bare-hull drag objective in float64 for
``L={4,8}``, ``solver={gemm,eager}`` and ``epsilon={0.35,0.50,0.65}``.  For each
case it computes the scalar Hessian-vector product (HVP) by reverse-mode AD and
compares it with a central difference of the first-order AD gradient at
``h=1e-4``.  The threshold is fixed at ``1e-6`` relative error.

Run from the repository root::

    PYTHONPATH=src python3 tools/theme-adapp-1230-0512-58_epsilon_hessian_probe.py \
        --json docs/theme-adapp-1230-0512-58/results.json \
        --markdown docs/theme-adapp-1230-0512-58/report.md --check

These are discrete micro-rollout derivative checks, not converged drag
predictions or engineering acceptance.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

TASK_KEY = "theme-adapp-1230-0512-58"
SCHEMA_VERSION = 1
L_VALUES = (4.0, 8.0)
SOLVERS = ("gemm", "eager")
EPSILONS = (0.35, 0.50, 0.65)
STEPS = 2
FD_H = 1.0e-4
REL_TOL = 1.0e-6
SOLVER_REL_TOL = 1.0e-12
MIN_ABS_HVP = 1.0e-6


def _relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(actual), abs(reference), 1.0e-300)


def _loss_at(*, L: float, solver: str, epsilon: float | torch.Tensor) -> torch.Tensor:
    """Evaluate the same discrete drag objective used by the first-order probe."""
    cfg = SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        re=100.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=epsilon,
        device="cpu",
        dtype="float64",
        solver=solver,
        checkpoint=False,
    )
    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=epsilon, device="cpu", dtype=torch.float64)
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=STEPS)
    return suboff_drag_loss(run, cfg)


def _derivatives(*, L: float, solver: str, epsilon: float) -> dict[str, float]:
    """Return loss, first derivative and scalar HVP from one reverse-mode graph."""
    leaf = torch.tensor(epsilon, dtype=torch.float64, requires_grad=True)
    loss = _loss_at(L=L, solver=solver, epsilon=leaf)
    gradient = torch.autograd.grad(loss, leaf, create_graph=True)[0]
    hvp = torch.autograd.grad(gradient, leaf, grad_outputs=torch.ones_like(gradient))[0]
    return {
        "loss": float(loss.detach()),
        "gradient": float(gradient.detach()),
        "hvp": float(hvp.detach()),
    }


def _gradient_at(*, L: float, solver: str, epsilon: float) -> float:
    """First-order AD gradient at a fresh scalar leaf, used by the HVP reference."""
    leaf = torch.tensor(epsilon, dtype=torch.float64, requires_grad=True)
    loss = _loss_at(L=L, solver=solver, epsilon=leaf)
    return float(torch.autograd.grad(loss, leaf)[0].detach())


def _matrix_row(L: float, solver: str, epsilon: float) -> dict[str, Any]:
    started = time.perf_counter()
    values = _derivatives(L=L, solver=solver, epsilon=epsilon)
    gradient_plus = _gradient_at(L=L, solver=solver, epsilon=epsilon + FD_H)
    gradient_minus = _gradient_at(L=L, solver=solver, epsilon=epsilon - FD_H)
    fd_hvp = (gradient_plus - gradient_minus) / (2.0 * FD_H)
    relative_error = _relative_error(values["hvp"], fd_hvp)
    finite = all(math.isfinite(value) for value in (*values.values(), fd_hvp))
    passed = finite and abs(values["hvp"]) > MIN_ABS_HVP and relative_error <= REL_TOL
    return {
        "kind": "matrix",
        "L": L,
        "solver": solver,
        "epsilon": epsilon,
        "dtype": "float64",
        "steps": STEPS,
        **values,
        "fd_reference": "central_difference_of_first_order_ad_gradient",
        "fd_h": FD_H,
        "gradient_plus": gradient_plus,
        "gradient_minus": gradient_minus,
        "fd_hvp": fd_hvp,
        "relative_error": relative_error,
        "relative_tolerance": REL_TOL,
        "minimum_abs_hvp": MIN_ABS_HVP,
        "finite": finite,
        "nonzero": abs(values["hvp"]) > MIN_ABS_HVP,
        "passed": passed,
        "elapsed_s": time.perf_counter() - started,
    }


def _solver_parity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["L"], row["solver"], row["epsilon"]): row for row in rows}
    parity: list[dict[str, Any]] = []
    for L, epsilon in itertools.product(L_VALUES, EPSILONS):
        gemm = by_key[(L, "gemm", epsilon)]
        eager = by_key[(L, "eager", epsilon)]
        errors = {
            name: _relative_error(gemm[name], eager[name])
            for name in ("loss", "gradient", "hvp")
        }
        parity.append(
            {
                "L": L,
                "epsilon": epsilon,
                "relative_errors": errors,
                "max_relative_error": max(errors.values()),
                "relative_tolerance": SOLVER_REL_TOL,
                "passed": max(errors.values()) <= SOLVER_REL_TOL,
            }
        )
    return parity


def run_probe() -> dict[str, Any]:
    """Run all twelve real second-order micro-cases and six solver-parity pairs."""
    rows = [
        _matrix_row(L, solver, epsilon)
        for L, solver, epsilon in itertools.product(L_VALUES, SOLVERS, EPSILONS)
    ]
    parity = _solver_parity(rows)
    hvp_values = [row["hvp"] for row in rows]
    summary = {
        "matrix_total": len(rows),
        "matrix_passed": sum(row["passed"] for row in rows),
        "max_relative_error": max(row["relative_error"] for row in rows),
        "min_abs_hvp": min(abs(value) for value in hvp_values),
        "max_abs_hvp": max(abs(value) for value in hvp_values),
        "positive_hvp_count": sum(value > 0.0 for value in hvp_values),
        "negative_hvp_count": sum(value < 0.0 for value in hvp_values),
        "zero_hvp_count": sum(value == 0.0 for value in hvp_values),
        "solver_parity_total": len(parity),
        "solver_parity_passed": sum(row["passed"] for row in parity),
        "solver_parity_max_relative_error": max(row["max_relative_error"] for row in parity),
    }
    summary["all_passed"] = (
        summary["matrix_passed"] == summary["matrix_total"]
        and summary["solver_parity_passed"] == summary["solver_parity_total"]
    )
    summary["evidence_complete"] = len(rows) == 12 and len(parity) == 6
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "probe": "suboff_softness_epsilon_full_drag_chain_hvp",
        "predeclared": {
            "L": list(L_VALUES),
            "dtype": "float64",
            "solvers": list(SOLVERS),
            "epsilons": list(EPSILONS),
            "steps": STEPS,
            "fd_reference": "central_difference_of_first_order_ad_gradient",
            "fd_h": FD_H,
            "relative_tolerance": REL_TOL,
            "minimum_abs_hvp": MIN_ABS_HVP,
            "solver_parity_relative_tolerance": SOLVER_REL_TOL,
        },
        "matrix": rows,
        "solver_parity": parity,
        "summary": summary,
        "scope": {
            "converged_drag_prediction": False,
            "experimental_ct_error_claim": False,
            "engineering_acceptance": False,
            "independent_review": "pending",
        },
    }


def render_markdown(data: dict[str, Any]) -> str:
    summary = data["summary"]
    lines = [
        "# SUBOFF softness-epsilon full-chain Hessian probe",
        "",
        "## Scope and method",
        "",
        "The real two-step bare-hull drag objective is evaluated in float64 for "
        "`L={4,8}`, `solver={gemm,eager}` and `epsilon={0.35,0.50,0.65}`. "
        "The scalar HVP is computed by reverse-mode AD. Its reference is the central "
        f"difference of the first-order AD gradient with `h={FD_H:g}`; the predeclared "
        f"relative tolerance is `{REL_TOL:g}`.",
        "",
        "## Numerical results",
        "",
        "| L | solver | epsilon | loss | dLoss/depsilon | HVP | FD HVP | relative error | nonzero | gate |",
        "|---:|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in data["matrix"]:
        lines.append(
            f"| {row['L']:g} | {row['solver']} | {row['epsilon']:.2f} | "
            f"{row['loss']:.12g} | {row['gradient']:.12g} | {row['hvp']:.12g} | "
            f"{row['fd_hvp']:.12g} | {row['relative_error']:.3e} | "
            f"{'yes' if row['nonzero'] else 'no'} | {'met' if row['passed'] else 'missed'} |"
        )
    lines.extend(
        [
            "",
            f"Matrix: **{summary['matrix_passed']}/{summary['matrix_total']}** numerical gates met; "
            f"maximum relative error **{summary['max_relative_error']:.3e}**. "
            f"Absolute HVP range **{summary['min_abs_hvp']:.6g}** to "
            f"**{summary['max_abs_hvp']:.6g}**; positive/negative/zero counts "
            f"**{summary['positive_hvp_count']}/{summary['negative_hvp_count']}/"
            f"{summary['zero_hvp_count']}**.",
            "",
            "## GEMM/eager parity",
            "",
            "| L | epsilon | loss rel. diff | gradient rel. diff | HVP rel. diff | gate |",
            "|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in data["solver_parity"]:
        errors = row["relative_errors"]
        lines.append(
            f"| {row['L']:g} | {row['epsilon']:.2f} | {errors['loss']:.3e} | "
            f"{errors['gradient']:.3e} | {errors['hvp']:.3e} | "
            f"{'met' if row['passed'] else 'missed'} |"
        )
    lines.extend(
        [
            "",
            f"Solver parity: **{summary['solver_parity_passed']}/"
            f"{summary['solver_parity_total']}** gates met; maximum relative difference "
            f"**{summary['solver_parity_max_relative_error']:.3e}**.",
            "",
            "## Interpretation and limits",
            "",
            "- The reference is a finite difference of the discrete first-order AD gradient, "
            "so the check isolates second-order reverse-mode correctness rather than comparing "
            "against a continuous-physics curvature.",
            "- The nonzero-HVP gate prevents a vacuous pass in a saturated or disconnected map.",
            "- These two-step micro-rollouts qualify derivatives only. They are not converged "
            "drag predictions, make no experimental C_T error claim, and do not grant "
            "engineering acceptance.",
            "- Independent review is pending; the predeclared tolerance was not relaxed.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(data: dict[str, Any], json_path: Path, markdown_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(data), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="exit 1 unless every predeclared gate is met")
    args = parser.parse_args()
    data = run_probe()
    write_outputs(data, args.json, args.markdown)
    print(json.dumps(data["summary"], ensure_ascii=False, sort_keys=True))
    return 1 if args.check and not data["summary"]["all_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
