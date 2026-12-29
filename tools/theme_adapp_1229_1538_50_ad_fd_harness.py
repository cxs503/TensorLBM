#!/usr/bin/env python3
"""Cross-check reverse-mode AD against central finite differences.

The harness evaluates one periodic D3Q19 streaming step for five collision
families.  For each family it compares two directional derivatives: the
relaxation-time derivative and a fixed population-state derivative.  The
same interface is evaluated in FP64 and FP32.

FP64 is the accuracy gate.  FP32 finite differences are reported separately
because their subtraction error is dtype-dependent; a second cross-precision
AD comparison distinguishes FD roundoff from an AD implementation problem.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.solver3d import (
    collide_bgk3d,
    collide_mrt3d,
    collide_rlbm3d,
    collide_trt3d,
)

SCHEMA = "theme-adapp-ad-fd-v1"
SEED = 20261229
SHAPE = (19, 3, 4, 5)
TAU0 = 0.8
FP64_RTOL = 1e-6
FP32_RTOL = 1e-2
AD_CROSS_DTYPE_RTOL = 1e-3


@dataclass(frozen=True)
class Case:
    name: str
    collision: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    tau_argument: str


CASES = (
    Case("BGK", collide_bgk3d, "tau"),
    Case("MRT", collide_mrt3d, "tau"),
    Case("TRT", collide_trt3d, "tau_plus"),
    Case("RLBM", collide_rlbm3d, "tau"),
    Case("CUMULANT", collide_cumulant_d3q19, "tau"),
)


def _generator(offset: int = 0) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(SEED + offset)


def make_inputs(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic positive populations, tau, probe, and direction.

    Random draws are always made in FP64 and then cast.  Drawing directly in
    FP32 would produce a different base point, making the cross-dtype AD
    comparison meaningless even though each AD/FD pair remained self-consistent.
    """
    rho = 1.0 + 0.01 * torch.randn(SHAPE[1:], generator=_generator(1), dtype=torch.float64)
    velocity = 0.02 * torch.randn((3, *SHAPE[1:]), generator=_generator(2), dtype=torch.float64)
    f = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    f = f + 0.005 * torch.randn(SHAPE, generator=_generator(3), dtype=torch.float64)
    f = f.to(dtype=dtype)
    if not bool((f > 0).all()):
        raise RuntimeError("generated populations must be positive")
    tau = torch.tensor(TAU0, dtype=dtype)
    probe = torch.randn(SHAPE, generator=_generator(4), dtype=torch.float64).to(dtype=dtype)
    direction = torch.randn(SHAPE, generator=_generator(5), dtype=torch.float64).to(dtype=dtype)
    direction = direction / direction.abs().max().clamp_min(1e-30)
    return f, tau, probe, direction


def _step(case: Case, f: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    return differentiable_step(f, tau, collide=case.collision)


def _loss(case: Case, f: torch.Tensor, tau: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (_step(case, f, tau) * probe).sum()


def _adjoint_directional(
    case: Case,
    f: torch.Tensor,
    tau: torch.Tensor,
    probe: torch.Tensor,
    direction: torch.Tensor,
    target: str,
) -> float:
    f_leaf = f.detach().clone().requires_grad_(True)
    tau_leaf = tau.detach().clone().requires_grad_(True)
    loss = _loss(case, f_leaf, tau_leaf, probe)
    grad_f, grad_tau = torch.autograd.grad(loss, (f_leaf, tau_leaf))
    value = grad_tau if target == "tau" else (grad_f * direction).sum()
    return float(value.detach())


def _fd_directional(
    case: Case,
    f: torch.Tensor,
    tau: torch.Tensor,
    probe: torch.Tensor,
    direction: torch.Tensor,
    target: str,
    h: float,
) -> float:
    with torch.no_grad():
        if target == "tau":
            plus = _loss(case, f, tau + h, probe)
            minus = _loss(case, f, tau - h, probe)
        else:
            plus = _loss(case, f + h * direction, tau, probe)
            minus = _loss(case, f - h * direction, tau, probe)
        return float((plus - minus) / (2.0 * h))


def _relative_error(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-30)


def _fd_step(dtype: torch.dtype) -> float:
    # Central-difference balance point: O(h^2) truncation versus O(eps/h)
    # roundoff.  The state direction has max-abs norm one, so the same h is
    # meaningful for both scalar tau and population perturbations.
    eps = torch.finfo(dtype).eps
    return float(eps ** (1.0 / 3.0))


def run_harness() -> dict:
    rows: list[dict] = []
    for case in CASES:
        case_row: dict = {"case": case.name, "tau_argument": case.tau_argument, "targets": {}}
        for target in ("tau", "state"):
            measurements: dict[str, dict[str, float | bool]] = {}
            adjoint: dict[str, float] = {}
            for label, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
                f, tau, probe, direction = make_inputs(dtype)
                h = _fd_step(dtype)
                ad = _adjoint_directional(case, f, tau, probe, direction, target)
                fd = _fd_directional(case, f, tau, probe, direction, target, h)
                adjoint[label] = ad
                measurements[label] = {
                    "adjoint": ad,
                    "fd": fd,
                    "h": h,
                    "relative_error": _relative_error(ad, fd),
                }
            measurements["fp64"]["pass"] = bool(measurements["fp64"]["relative_error"] <= FP64_RTOL)
            measurements["fp32"]["pass"] = bool(measurements["fp32"]["relative_error"] <= FP32_RTOL)
            cross = _relative_error(adjoint["fp32"], adjoint["fp64"])
            measurements["cross_dtype"] = {
                "adjoint_relative_error": cross,
                "pass": bool(cross <= AD_CROSS_DTYPE_RTOL),
            }
            case_row["targets"][target] = measurements
        rows.append(case_row)

    fp64_pass = sum(row["targets"][target]["fp64"]["pass"] for row in rows for target in ("tau", "state"))
    fp32_pass = sum(row["targets"][target]["fp32"]["pass"] for row in rows for target in ("tau", "state"))
    cross_pass = sum(
        row["targets"][target]["cross_dtype"]["pass"] for row in rows for target in ("tau", "state")
    )
    total = len(rows) * 2
    fp64_errors = [row["targets"][target]["fp64"]["relative_error"] for row in rows for target in ("tau", "state")]
    fp32_errors = [row["targets"][target]["fp32"]["relative_error"] for row in rows for target in ("tau", "state")]
    cross_errors = [
        row["targets"][target]["cross_dtype"]["adjoint_relative_error"]
        for row in rows
        for target in ("tau", "state")
    ]
    return {
        "schema": SCHEMA,
        "config": {
            "shape": list(SHAPE),
            "seed": SEED,
            "tau0": TAU0,
            "steps": 1,
            "boundary": "periodic",
            "device_type": "cpu",
            "torch_version": torch.__version__,
        },
        "thresholds": {
            "fp64_relative_error": FP64_RTOL,
            "fp32_relative_error": FP32_RTOL,
            "ad_cross_dtype_relative_error": AD_CROSS_DTYPE_RTOL,
            "fd_step_rule": "eps**(1/3)",
        },
        "cases": rows,
        "summary": {
            "comparisons": total,
            "fp64_pass": fp64_pass,
            "fp32_pass": fp32_pass,
            "cross_dtype_ad_pass": cross_pass,
            "all_fp64_pass": fp64_pass == total,
            "all_fp32_pass": fp32_pass == total,
            "all_cross_dtype_ad_pass": cross_pass == total,
            "fp64_max_relative_error": max(fp64_errors),
            "fp32_max_relative_error": max(fp32_errors),
            "cross_dtype_ad_max_relative_error": max(cross_errors),
            "fp32_nonzero_relative_errors": sum(error > 0.0 for error in fp32_errors),
        },
    }


def _markdown_table(result: dict) -> str:
    lines = [
        "| case | target | AD64 | FD64 | rel64 | AD32 | FD32 | rel32 | AD32/64 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["cases"]:
        for target in ("tau", "state"):
            item = row["targets"][target]
            a64, f64 = item["fp64"]["adjoint"], item["fp64"]["fd"]
            a32, f32 = item["fp32"]["adjoint"], item["fp32"]["fd"]
            lines.append(
                f"| {row['case']} | {target} | {a64:.9e} | {f64:.9e} | "
                f"{item['fp64']['relative_error']:.3e} | {a32:.9e} | {f32:.9e} | "
                f"{item['fp32']['relative_error']:.3e} | "
                f"{item['cross_dtype']['adjoint_relative_error']:.3e} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/theme_adapp_1229_1538_50/results.json"),
        help="JSON output path",
    )
    parser.add_argument("--markdown", type=Path, help="optional Markdown table output path")
    args = parser.parse_args()
    result = run_harness()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown_table(result) + "\n", encoding="utf-8")
    summary = result["summary"]
    print(
        "AD/FD comparisons: "
        f"{summary['comparisons']}; FP64 pass {summary['fp64_pass']}; "
        f"FP32 pass {summary['fp32_pass']}; cross-dtype AD pass "
        f"{summary['cross_dtype_ad_pass']}"
    )
    print(_markdown_table(result))
    if not summary["all_fp64_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
