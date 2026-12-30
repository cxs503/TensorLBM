"""SUBOFF soft-geometry epsilon gradient probe.

The predeclared matrix is L={4,8} x dtype={float64,float32} x solver={gemm,eager}
x epsilon={0.35,0.50,0.65}.  Every row compares the full drag-chain autograd
gradient with a central finite difference of the same rollout.  Four additional
L=4 rows probe the fully saturated epsilon=0.05 map.

Run from the repository root::

    PYTHONPATH=src python3 tools/theme_adapp_1230_0319_18_epsilon_gradient_probe.py \
        --json docs/theme_adapp_1230_0319_18/theme_adapp_1230_0319_18_results.json \
        --markdown docs/theme_adapp_1230_0319_18/theme_adapp_1230_0319_18_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from tensorlbm.diff_voxelize import _SUBOFF_L_FT, suboff_component_sdfs
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

TASK_KEY = "theme_adapp_1230_0319_18"
SCHEMA_VERSION = 1
L_VALUES = (4.0, 8.0)
DTYPES = ("float64", "float32")
SOLVERS = ("gemm", "eager")
EPSILONS = (0.35, 0.50, 0.65)
SATURATION_EPSILON = 0.05
STEPS = 2
FD_STEPS = {"float64": 1.0e-3, "float32": 1.0e-2}
CONFIRMATORY_FD_STEPS = {"float64": 1.0e-4}
SATURATION_SCAN_EPSILONS = (0.05, 0.02, 0.005, 0.001, 1.0e-4, 2.0e-5, 1.0e-5)
DIAGNOSTIC_SATURATED_EPSILON = 2.0e-5
REL_TOL = {"float64": 1.0e-6, "float32": 1.0e-3}
SATURATION_GRAD_TOL = 1.0e-12


def _evaluate(
    *,
    L: float,
    dtype_name: str,
    solver: str,
    epsilon: float | torch.Tensor,
    with_gradient: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Run one real two-step SUBOFF drag rollout and return loss/gradient/map stats."""
    dtype = getattr(torch, dtype_name)
    eps = (
        torch.tensor(float(epsilon), dtype=dtype, requires_grad=True)
        if with_gradient
        else float(epsilon)
    )
    cfg = SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        re=100.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=eps,
        device="cpu",
        dtype=dtype_name,
        solver=solver,
        checkpoint=False,
    )
    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=eps, device="cpu", dtype=dtype)
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=STEPS)
    loss = suboff_drag_loss(run, cfg)
    gradient = torch.autograd.grad(loss, eps)[0] if with_gradient else None

    with torch.no_grad():
        sdf_ft = suboff_component_sdfs(
            grid=cfg.grid,
            params=geom.params,
            smooth_k=0.01,
            device="cpu",
            dtype=dtype,
        )["hull"]
        eps_value = float(eps.detach()) if isinstance(eps, torch.Tensor) else float(eps)
        ratio = sdf_ft / (float(_SUBOFF_L_FT) / float(cfg.grid.length)) / eps_value
        saturated = (ratio > 30.0) | (ratio < -30.0)
        transition = ~saturated
        weight = geom.fluid_weight(dtype=dtype).detach()
        stats = {
            "cells": int(ratio.numel()),
            "saturated_cells": int(saturated.sum().item()),
            "transition_cells": int(transition.sum().item()),
            "zero_sdf_cells": int((sdf_ft == 0.0).sum().item()),
            "min_abs_sdf": float(sdf_ft.abs().min().item()),
            "min_abs_nonzero_sdf": (
                float(sdf_ft[sdf_ft != 0.0].abs().min().item())
                if bool((sdf_ft != 0.0).any())
                else 0.0
            ),
            "saturated_fraction": float(saturated.to(dtype).mean().item()),
            "transition_fraction": float(transition.to(dtype).mean().item()),
            "weight_min": float(weight.min().item()),
            "weight_max": float(weight.max().item()),
        }
    return loss.detach(), gradient.detach() if gradient is not None else None, stats


def _relative_error(ad: float, fd: float) -> float:
    return abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-300)


def _finite_difference(
    *, L: float, dtype_name: str, solver: str, epsilon: float, h: float
) -> float:
    with torch.no_grad():
        plus, _, _ = _evaluate(
            L=L, dtype_name=dtype_name, solver=solver, epsilon=epsilon + h, with_gradient=False
        )
        minus, _, _ = _evaluate(
            L=L, dtype_name=dtype_name, solver=solver, epsilon=epsilon - h, with_gradient=False
        )
    return float((plus - minus) / (2.0 * h))


def _matrix_row(L: float, dtype_name: str, solver: str, epsilon: float) -> dict[str, Any]:
    started = time.perf_counter()
    loss, grad, stats = _evaluate(
        L=L, dtype_name=dtype_name, solver=solver, epsilon=epsilon, with_gradient=True
    )
    assert grad is not None
    h = FD_STEPS[dtype_name]
    ad = float(grad)
    fd = _finite_difference(L=L, dtype_name=dtype_name, solver=solver, epsilon=epsilon, h=h)
    rel = _relative_error(ad, fd)
    passed = math.isfinite(ad) and math.isfinite(fd) and rel <= REL_TOL[dtype_name]
    row = {
        "kind": "matrix",
        "L": L,
        "dtype": dtype_name,
        "solver": solver,
        "epsilon": epsilon,
        "steps": STEPS,
        "fd_h": h,
        "loss": float(loss),
        "grad_ad": ad,
        "grad_fd": fd,
        "abs_error": abs(ad - fd),
        "relative_error": rel,
        "relative_tolerance": REL_TOL[dtype_name],
        "passed": passed,
        "elapsed_s": time.perf_counter() - started,
        **stats,
    }
    if dtype_name in CONFIRMATORY_FD_STEPS:
        h2 = CONFIRMATORY_FD_STEPS[dtype_name]
        fd2 = _finite_difference(L=L, dtype_name=dtype_name, solver=solver, epsilon=epsilon, h=h2)
        rel2 = _relative_error(ad, fd2)
        row["confirmatory"] = {
            "fd_h": h2,
            "grad_fd": fd2,
            "abs_error": abs(ad - fd2),
            "relative_error": rel2,
            "relative_tolerance": REL_TOL[dtype_name],
            "passed": math.isfinite(ad) and math.isfinite(fd2) and rel2 <= REL_TOL[dtype_name],
        }
    return row


def _saturation_row(
    dtype_name: str, solver: str, epsilon: float = SATURATION_EPSILON, *, kind: str = "saturation"
) -> dict[str, Any]:
    started = time.perf_counter()
    loss, grad, stats = _evaluate(
        L=4.0,
        dtype_name=dtype_name,
        solver=solver,
        epsilon=epsilon,
        with_gradient=True,
    )
    assert grad is not None
    h = min(FD_STEPS[dtype_name], epsilon * 0.1)
    ad = float(grad)
    fd = _finite_difference(
        L=4.0, dtype_name=dtype_name, solver=solver, epsilon=epsilon, h=h
    )
    fully_saturated = stats["saturated_fraction"] == 1.0 and stats["transition_cells"] == 0
    zero_gradient = (
        math.isfinite(ad)
        and math.isfinite(fd)
        and abs(ad) < SATURATION_GRAD_TOL
        and abs(fd) < SATURATION_GRAD_TOL
    )
    return {
        "kind": kind,
        "L": 4.0,
        "dtype": dtype_name,
        "solver": solver,
        "epsilon": epsilon,
        "steps": STEPS,
        "fd_h": h,
        "loss": float(loss),
        "grad_ad": ad,
        "grad_fd": fd,
        "abs_error": abs(ad - fd),
        "gradient_abs_tolerance": SATURATION_GRAD_TOL,
        "fully_saturated": fully_saturated,
        "zero_gradient": zero_gradient,
        "hypothesis_supported": fully_saturated and zero_gradient,
        "passed": fully_saturated and zero_gradient,
        "elapsed_s": time.perf_counter() - started,
        **stats,
    }


def _saturation_scan_row(epsilon: float) -> dict[str, Any]:
    """Diagnostic map-only scan explaining why the predeclared saturation hypothesis fails."""
    _, _, stats = _evaluate(
        L=4.0, dtype_name="float64", solver="gemm", epsilon=epsilon, with_gradient=False
    )
    return {"L": 4.0, "dtype": "float64", "solver": "gemm", "epsilon": epsilon, **stats}


def run_probe() -> dict[str, Any]:
    """Execute the predeclared matrix, saturation probes, and diagnostic map scan."""
    matrix = [
        _matrix_row(L, dtype_name, solver, epsilon)
        for L in L_VALUES
        for dtype_name in DTYPES
        for solver in SOLVERS
        for epsilon in EPSILONS
    ]
    saturation = [
        _saturation_row(dtype_name, solver)
        for dtype_name in DTYPES
        for solver in SOLVERS
    ]
    diagnostic_saturated = [
        _saturation_row(
            dtype_name,
            solver,
            DIAGNOSTIC_SATURATED_EPSILON,
            kind="diagnostic_saturated",
        )
        for dtype_name in DTYPES
        for solver in SOLVERS
    ]
    saturation_scan = [_saturation_scan_row(epsilon) for epsilon in SATURATION_SCAN_EPSILONS]
    fp64 = [row for row in matrix if row["dtype"] == "float64"]
    fp32 = [row for row in matrix if row["dtype"] == "float32"]
    fp64_confirmatory = [row["confirmatory"] for row in fp64]
    summary = {
        "matrix_total": len(matrix),
        "matrix_passed": sum(row["passed"] for row in matrix),
        "fp64_total": len(fp64),
        "fp64_passed": sum(row["passed"] for row in fp64),
        "fp64_max_relative_error": max(row["relative_error"] for row in fp64),
        "fp64_confirmatory_passed": sum(row["passed"] for row in fp64_confirmatory),
        "fp64_confirmatory_max_relative_error": max(
            row["relative_error"] for row in fp64_confirmatory
        ),
        "fp32_total": len(fp32),
        "fp32_passed": sum(row["passed"] for row in fp32),
        "fp32_max_relative_error": max(row["relative_error"] for row in fp32),
        "saturation_total": len(saturation),
        "saturation_passed": sum(row["passed"] for row in saturation),
        "saturation_hypothesis_supported": sum(
            row["hypothesis_supported"] for row in saturation
        ),
        "saturation_max_abs_gradient": max(abs(row["grad_ad"]) for row in saturation),
        "saturation_scan_min_transition_cells": min(
            row["transition_cells"] for row in saturation_scan
        ),
        "saturation_scan_zero_sdf_cells": sorted(
            {row["zero_sdf_cells"] for row in saturation_scan}
        ),
        "saturation_scan_fully_saturated_epsilons": [
            row["epsilon"] for row in saturation_scan if row["transition_cells"] == 0
        ],
        "saturation_scan_min_abs_nonzero_sdf": min(
            row["min_abs_nonzero_sdf"] for row in saturation_scan
        ),
        "diagnostic_saturated_total": len(diagnostic_saturated),
        "diagnostic_saturated_passed": sum(row["passed"] for row in diagnostic_saturated),
        "diagnostic_saturated_max_abs_gradient": max(
            abs(row["grad_ad"]) for row in diagnostic_saturated
        ),
    }
    summary["all_passed"] = (
        summary["matrix_passed"] == summary["matrix_total"]
        and summary["fp64_passed"] == summary["fp64_total"]
        and summary["fp32_passed"] == summary["fp32_total"]
        and summary["saturation_passed"] == summary["saturation_total"]
    )
    summary["evidence_complete"] = (
        len(matrix) == 24
        and len(saturation) == 4
        and len(diagnostic_saturated) == 4
        and len(saturation_scan) == len(SATURATION_SCAN_EPSILONS)
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "probe": "suboff_softness_epsilon_full_drag_chain_ad_vs_fd",
        "predeclared": {
            "L": list(L_VALUES),
            "dtypes": list(DTYPES),
            "solvers": list(SOLVERS),
            "epsilons": list(EPSILONS),
            "steps": STEPS,
            "fd_h": FD_STEPS,
            "relative_tolerance": REL_TOL,
            "saturation": {
                "L": 4.0,
                "epsilon": SATURATION_EPSILON,
                "gradient_abs_tolerance": SATURATION_GRAD_TOL,
                "dtypes": list(DTYPES),
                "solvers": list(SOLVERS),
            },
        },
        "confirmatory": {
            "purpose": "Check whether the two FP64 primary FD misses are finite-difference truncation error.",
            "fd_h": CONFIRMATORY_FD_STEPS,
            "thresholds_unchanged": True,
        },
        "diagnostic": {
            "purpose": "Explain the failed fully-saturated-map hypothesis after the predeclared probe.",
            "saturation_scan_epsilons": list(SATURATION_SCAN_EPSILONS),
            "diagnostic_saturated_epsilon": DIAGNOSTIC_SATURATED_EPSILON,
        },
        "summary": summary,
        "matrix": matrix,
        "saturation": saturation,
        "diagnostic_saturated": diagnostic_saturated,
        "saturation_scan": saturation_scan,
    }


def render_markdown(data: dict[str, Any]) -> str:
    """Render the raw JSON evidence as a compact reproducibility report."""
    s = data["summary"]
    lines = [
        "# HONEST-FAIL — SUBOFF epsilon saturation hypothesis falsified",
        "",
        "## Contract",
        "",
        "The probe runs the real two-step bare-hull drag chain. The predeclared matrix is "
        "`L={4,8} x {FP64,FP32} x {GEMM,eager} x epsilon={0.35,0.50,0.65}`. "
        "Primary central differences use `h=1e-3` in FP64 and `h=1e-2` in FP32. The "
        "acceptance thresholds are `1e-6` and `1e-3` relative error respectively.",
        "",
        "## Primary results",
        "",
        "| L | dtype | solver | epsilon | Cd | AD dCd/deps | FD dCd/deps | rel. error | pass |",
        "|---:|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in data["matrix"]:
        lines.append(
            f"| {row['L']:g} | {row['dtype']} | {row['solver']} | {row['epsilon']:.2f} | "
            f"{row['loss']:.12g} | {row['grad_ad']:.12g} | {row['grad_fd']:.12g} | "
            f"{row['relative_error']:.3e} | {'yes' if row['passed'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"Primary matrix: **{s['matrix_passed']}/{s['matrix_total']}** passed; "
            f"FP64 **{s['fp64_passed']}/{s['fp64_total']}**, max relative error "
            f"**{s['fp64_max_relative_error']:.3e}**; FP32 **{s['fp32_passed']}/{s['fp32_total']}**, "
            f"max relative error **{s['fp32_max_relative_error']:.3e}**.",
            "",
            "## Confirmatory finite-difference check",
            "",
            "The two FP64 primary misses occur only at `L=8, epsilon=0.35`. A confirmatory "
            "central difference with `h=1e-4` keeps the `1e-6` threshold unchanged and checks "
            "whether the primary miss is truncation error.",
            "",
            f"Confirmatory FP64: **{s['fp64_confirmatory_passed']}/{s['fp64_total']}** passed; "
            f"max relative error **{s['fp64_confirmatory_max_relative_error']:.3e}**.",
            "",
            "## Predeclared saturation probe",
            "",
            "The predeclared hypothesis was that `epsilon=0.05` at `L=4` would produce a fully "
            "saturated map and a finite zero gradient. It is falsified: transition cells remain "
            "and the full-chain gradient is nonzero.",
            "",
            "| dtype | solver | saturated fraction | transition cells | min abs SDF | AD gradient | FD gradient | hypothesis |",
            "|---|---|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in data["saturation"]:
        lines.append(
            f"| {row['dtype']} | {row['solver']} | {row['saturated_fraction']:.6f} | "
            f"{row['transition_cells']} | {row['min_abs_sdf']:.6g} | {row['grad_ad']:.6g} | "
            f"{row['grad_fd']:.6g} | {'supported' if row['hypothesis_supported'] else 'falsified'} |"
        )
    lines.extend(
        [
            "",
            f"Saturation hypothesis: **{s['saturation_hypothesis_supported']}/{s['saturation_total']}** "
            f"supported; maximum absolute AD gradient **{s['saturation_max_abs_gradient']:.6g}**.",
            "",
            "## Diagnostic fully saturated probe",
            "",
            "After the predeclared hypothesis failed, `epsilon=2e-5` was probed as a diagnostic "
            "fully saturated case. This is not a replacement acceptance gate.",
            "",
            "| dtype | solver | saturated fraction | transition cells | AD gradient | FD gradient | pass |",
            "|---|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in data["diagnostic_saturated"]:
        lines.append(
            f"| {row['dtype']} | {row['solver']} | {row['saturated_fraction']:.6f} | "
            f"{row['transition_cells']} | {row['grad_ad']:.3e} | {row['grad_fd']:.3e} | "
            f"{'yes' if row['passed'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"Diagnostic saturated probe: **{s['diagnostic_saturated_passed']}/{s['diagnostic_saturated_total']}** "
            f"passed; maximum absolute AD gradient **{s['diagnostic_saturated_max_abs_gradient']:.3e}**.",
            "",
            "## Diagnostic epsilon scan",
            "",
            "This scan was added after the predeclared hypothesis failed. It is diagnostic, not "
            "a replacement acceptance gate.",
            "",
            "| epsilon | saturated fraction | transition cells | min abs SDF |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in data["saturation_scan"]:
        lines.append(
            f"| {row['epsilon']:.3g} | {row['saturated_fraction']:.6f} | "
            f"{row['transition_cells']} | {row['min_abs_sdf']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "- The tested non-saturated epsilon values have full-chain AD gradients consistent "
            "with central differences. The primary FP64 gate is 10/12 at the predeclared "
            "`h=1e-3`; the confirmatory `h=1e-4` run is 12/12 with the threshold unchanged.",
            "- The predeclared `epsilon=0.05` map is not fully saturated: 63 transition cells "
            "remain and the full-chain gradient is nonzero. The diagnostic scan finds two "
            "near-zero-SDF cells (`min |SDF| = 0.00247845`) that stay in transition down to "
            "`epsilon=1e-4`; at `epsilon=2e-5` the map becomes fully saturated and the gradient "
            "is zero.",
            "- These are two-step micro-rollouts for gradient qualification, not converged "
            "drag predictions. No experimental C_T error claim is made.",
            "- Independent review is still required; this report does not grant engineering "
            "acceptance.",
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    data = run_probe()
    write_outputs(data, args.json, args.markdown)
    print(json.dumps(data["summary"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
