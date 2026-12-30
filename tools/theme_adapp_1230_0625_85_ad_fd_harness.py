#!/usr/bin/env python3
"""Unified reverse-mode AD / finite-difference cross-validation harness.

The harness evaluates the same scalar objective through four explicitly named
routes: ``fd64`` (Richardson central difference in float64), ``fd32``
(Richardson central difference in float32), ``adjoint`` (reverse-mode AD in
float64), and ``adjoint32`` (reverse-mode AD in float32).  A step sweep is
retained so a raw AD32/FD32 mismatch can be separated from finite-difference
roundoff instead of being treated automatically as an AD defect.

Run from the repository root::

    PYTHONPATH=src python tools/theme_adapp_1230_0625_85_ad_fd_harness.py \
        --out docs/theme-adapp-1230-0625-85/theme-adapp-1230-0625-85_results.json
    PYTHONPATH=src python tools/theme_adapp_1230_0625_85_ad_fd_harness.py \
        --check docs/theme-adapp-1230-0625-85/theme-adapp-1230-0625-85_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

Objective = Callable[[torch.Tensor], torch.Tensor]

# Predeclared numerical contract.  These values are part of the evidence and
# must not be tuned after inspecting the results.
FD64_H_REL = 1.0e-4
FD32_H_REL = 1.0e-2
SWEEP_H_REL = (
    1.0e-1,
    3.0e-2,
    1.0e-2,
    3.0e-3,
    1.0e-3,
    3.0e-4,
    1.0e-4,
    3.0e-5,
    1.0e-5,
    3.0e-6,
    1.0e-6,
)
AD64_VS_FD64_MAX = 1.0e-6
AD32_VS_FD64_MAX = 1.0e-3
FD32_VS_FD64_MAX = 1.0e-2
RAW_AD32_FD32_MAX = 1.0e-3
ROUNDOFF_SAFETY = 8.0


@dataclass(frozen=True)
class Case:
    key: str
    title: str
    parameter: str
    x0: float
    build: Callable[[torch.dtype], Objective]
    metadata: dict


def _tensor(value: float, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(value, dtype=dtype, device="cpu")


def _validate_scalar(value: torch.Tensor, context: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{context}: objective must return a tensor")
    if value.ndim != 0:
        raise ValueError(f"{context}: objective must return a scalar, got {tuple(value.shape)}")
    if not bool(torch.isfinite(value)):
        raise ValueError(f"{context}: objective returned a non-finite value")


def objective_value(fn: Objective, x: torch.Tensor, context: str) -> float:
    with torch.no_grad():
        value = fn(x)
    _validate_scalar(value, context)
    return float(value)


def adjoint_gradient(fn: Objective, x0: float, dtype: torch.dtype) -> tuple[float, float]:
    leaf = _tensor(x0, dtype).requires_grad_(True)
    value = fn(leaf)
    _validate_scalar(value, "adjoint")
    if not value.requires_grad:
        raise ValueError("adjoint: objective is disconnected from its parameter")
    (gradient,) = torch.autograd.grad(value, leaf)
    _validate_scalar(gradient, "adjoint gradient")
    if gradient.dtype != dtype:
        raise ValueError(f"adjoint: gradient dtype {gradient.dtype} != {dtype}")
    return float(gradient.detach()), float(value.detach())


def central_difference(fn: Objective, x0: float, dtype: torch.dtype, h_rel: float) -> float:
    if h_rel <= 0.0:
        raise ValueError("h_rel must be positive")
    x = _tensor(x0, dtype)
    h = h_rel * abs(x0)
    plus = objective_value(fn, x + h, "finite difference +")
    minus = objective_value(fn, x - h, "finite difference -")
    gradient = (plus - minus) / (2.0 * h)
    if not math.isfinite(gradient):
        raise ValueError("finite difference returned a non-finite gradient")
    return gradient


def richardson_difference(
    fn: Objective, x0: float, dtype: torch.dtype, h_rel: float
) -> float:
    coarse = central_difference(fn, x0, dtype, h_rel)
    fine = central_difference(fn, x0, dtype, h_rel / 2.0)
    return (4.0 * fine - coarse) / 3.0


def relative_error(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0.0 else abs(a - b) / scale


def roundoff_relative_bound(
    fn: Objective,
    x0: float,
    dtype: torch.dtype,
    h_rel: float,
    reference_gradient: float,
) -> float:
    """First-order FP evaluation-noise bound for a central difference.

    The bound is ``safety * eps * |f(x)| / (h * |f'(x)|)``.  It is deliberately
    conservative and is used only to classify an FD32 mismatch; it never
    relaxes the AD64/FD64 or AD32/FD64 acceptance limits.
    """

    value = objective_value(fn, _tensor(x0, dtype), "roundoff bound")
    h = h_rel * abs(x0)
    if reference_gradient == 0.0:
        return math.inf
    return ROUNDOFF_SAFETY * torch.finfo(dtype).eps * abs(value) / (
        h * abs(reference_gradient)
    )


def _analytic_well_conditioned(dtype: torch.dtype) -> Objective:
    target = _tensor(-0.2, dtype)

    def objective(x: torch.Tensor) -> torch.Tensor:
        return (x - target).square()

    return objective


def _analytic_ill_conditioned(dtype: torch.dtype) -> Objective:
    def objective(x: torch.Tensor) -> torch.Tensor:
        # The O(1) offset makes FP32 differencing of the O(1e-4) slope noisy.
        return 1.0 + 1.0e-4 * x + 1.0e-8 * x.square()

    return objective


def _d2q9_shear_wave(dtype: torch.dtype) -> Objective:
    from tensorlbm.d2q9 import equilibrium, macroscopic
    from tensorlbm.solver import collide_bgk, stream

    n = 12
    steps = 12
    y, x = torch.meshgrid(
        torch.arange(n, dtype=dtype),
        torch.arange(n, dtype=dtype),
        indexing="ij",
    )
    ux = 0.05 * torch.sin(2.0 * math.pi * y / n)
    f0 = equilibrium(torch.ones_like(ux), ux, torch.zeros_like(ux))

    def rollout(f: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        for _ in range(steps):
            f = collide_bgk(stream(f), tau)
        return f

    with torch.no_grad():
        target = macroscopic(rollout(f0, _tensor(0.9, dtype)))[1]

    def objective(tau: torch.Tensor) -> torch.Tensor:
        ux_now = macroscopic(rollout(f0, tau))[1]
        return (ux_now - target).square().mean()

    return objective


def _d2q9_cavity_lid(dtype: torch.dtype) -> Objective:
    from tensorlbm.diff_lid_cavity import (
        CavityGeometry,
        centreline_probes,
        initial_field,
        rollout,
        tau_from_reynolds,
    )

    n = 16
    steps = 20
    geometry = CavityGeometry(n, n, dtype=dtype)
    f0 = initial_field(geometry)
    wall_mask = geometry.wall_mask
    tau = tau_from_reynolds(50.0, 0.1, n - 1)

    def objective(u_lid: torch.Tensor) -> torch.Tensor:
        field = rollout(f0, tau, u_lid, steps, wall_mask=wall_mask)
        return centreline_probes(field, u_lid).square().sum()

    return objective


def _d3q19_gemm(dtype: torch.dtype) -> Objective:
    from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
    from tensorlbm.gemm_step import differentiable_step_gemm

    nz, ny, nx = 3, 4, 5
    z, y, x = torch.meshgrid(
        torch.arange(nz, dtype=dtype),
        torch.arange(ny, dtype=dtype),
        torch.arange(nx, dtype=dtype),
        indexing="ij",
    )
    rho = torch.ones_like(x)
    ux = 0.04 * torch.sin(2.0 * math.pi * x / nx)
    uy = 0.03 * torch.sin(2.0 * math.pi * y / ny)
    uz = 0.02 * torch.sin(2.0 * math.pi * z / nz)
    f0 = equilibrium3d(rho, ux, uy, uz)

    def rollout(f: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        for _ in range(2):
            f = differentiable_step_gemm(f, tau, form="split")
        return f

    with torch.no_grad():
        target = macroscopic3d(rollout(f0, _tensor(0.9, dtype)))[1]

    def objective(tau: torch.Tensor) -> torch.Tensor:
        ux_now = macroscopic3d(rollout(f0, tau))[1]
        return (ux_now - target).square().mean()

    return objective


def _suboff_length(dtype: torch.dtype) -> Objective:
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    dtype_name = str(dtype).split(".")[-1]
    config = SuboffAdConfig(
        L=8.0,
        n_steps=2,
        re=1000.0,
        device="cpu",
        dtype=dtype_name,
        solver="gemm",
        checkpoint=False,
    )

    def objective(length_multiplier: torch.Tensor) -> torch.Tensor:
        geometry = SuboffAdGeometry(
            config.grid,
            {"l_over_d_mult": length_multiplier},
            device="cpu",
            dtype=dtype,
            weight_dtype="float64",
        )
        run = suboff_bare_hull_rollout(geometry, config)
        return suboff_drag_loss(run, config)

    return objective


def _soft_occupancy(dtype: torch.dtype) -> Objective:
    from tensorlbm.diff_voxelize import soft_mask

    sdf = torch.linspace(-0.1, 0.1, 101, dtype=dtype)
    with torch.no_grad():
        target = soft_mask(sdf, 0.01)

    def objective(tau: torch.Tensor) -> torch.Tensor:
        return (soft_mask(sdf, tau) - target).square().mean()

    return objective


def build_cases() -> list[Case]:
    return [
        Case(
            key="analytic_well_conditioned",
            title="analytic quadratic positive control",
            parameter="x",
            x0=0.7,
            build=_analytic_well_conditioned,
            metadata={"kind": "analytic", "target": -0.2},
        ),
        Case(
            key="analytic_ill_conditioned",
            title="analytic small-slope roundoff stress control",
            parameter="x",
            x0=1.0,
            build=_analytic_ill_conditioned,
            metadata={"kind": "analytic", "offset": 1.0, "linear": 1.0e-4},
        ),
        Case(
            key="d2q9_shear_wave_tau",
            title="D2Q9 decaying shear-wave relaxation time",
            parameter="tau",
            x0=0.65,
            build=_d2q9_shear_wave,
            metadata={"kind": "lbm", "grid": [12, 12], "steps": 12, "tau_target": 0.9},
        ),
        Case(
            key="d2q9_cavity_lid",
            title="D2Q9 moving-lid cavity velocity",
            parameter="u_lid",
            x0=0.1,
            build=_d2q9_cavity_lid,
            metadata={"kind": "lbm", "grid": [16, 16], "steps": 20, "re": 50.0},
        ),
        Case(
            key="d3q19_gemm_tau",
            title="D3Q19 differentiable GEMM relaxation time",
            parameter="tau",
            x0=0.7,
            build=_d3q19_gemm,
            metadata={"kind": "lbm", "grid": [3, 4, 5], "steps": 2, "tau_target": 0.9},
        ),
        Case(
            key="suboff_length",
            title="SUBOFF soft-geometry length multiplier",
            parameter="l_over_d_mult",
            x0=1.0,
            build=_suboff_length,
            metadata={"kind": "suboff", "L": 8.0, "steps": 2, "re": 1000.0},
        ),
        Case(
            key="soft_occupancy_tau",
            title="soft-occupancy temperature",
            parameter="tau",
            x0=0.02,
            build=_soft_occupancy,
            metadata={"kind": "geometry", "samples": 101, "tau_target": 0.01},
        ),
    ]


def _sweep(fn: Objective, case: Case, dtype: torch.dtype, reference: float) -> list[dict]:
    rows = []
    for h_rel in SWEEP_H_REL:
        gradient = central_difference(fn, case.x0, dtype, h_rel)
        rows.append(
            {
                "h_rel": h_rel,
                "gradient": gradient,
                "rel_to_fd64": relative_error(gradient, reference),
                "roundoff_relative_bound": roundoff_relative_bound(
                    fn, case.x0, dtype, h_rel, reference
                ),
            }
        )
    return rows


def evaluate_case(case: Case) -> dict:
    fn64 = case.build(torch.float64)
    fn32 = case.build(torch.float32)

    fd64 = richardson_difference(fn64, case.x0, torch.float64, FD64_H_REL)
    fd32 = richardson_difference(fn32, case.x0, torch.float32, FD32_H_REL)
    adjoint64, value64 = adjoint_gradient(fn64, case.x0, torch.float64)
    adjoint32, value32 = adjoint_gradient(fn32, case.x0, torch.float32)

    sweep64 = _sweep(fn64, case, torch.float64, fd64)
    sweep32 = _sweep(fn32, case, torch.float32, fd64)
    best32 = min(sweep32, key=lambda row: row["rel_to_fd64"])
    fd32_bound = roundoff_relative_bound(
        fn32, case.x0, torch.float32, FD32_H_REL, fd64
    )

    ad64_rel = relative_error(adjoint64, fd64)
    ad32_rel = relative_error(adjoint32, fd64)
    fd32_rel = relative_error(fd32, fd64)
    raw_ad32_fd32_rel = relative_error(adjoint32, fd32)

    if raw_ad32_fd32_rel <= RAW_AD32_FD32_MAX:
        classification = "agreement"
    elif ad32_rel <= AD32_VS_FD64_MAX and fd32_rel <= max(FD32_VS_FD64_MAX, fd32_bound):
        classification = "rounding_limited"
    else:
        classification = "disagreement"

    return {
        "key": case.key,
        "title": case.title,
        "parameter": case.parameter,
        "x0": case.x0,
        "metadata": case.metadata,
        "methods": {
            "fd64": {
                "dtype": "float64",
                "h_rel": FD64_H_REL,
                "gradient": fd64,
                "objective": objective_value(fn64, _tensor(case.x0, torch.float64), "fd64"),
            },
            "fd32": {
                "dtype": "float32",
                "h_rel": FD32_H_REL,
                "gradient": fd32,
                "objective": objective_value(fn32, _tensor(case.x0, torch.float32), "fd32"),
            },
            "adjoint": {
                "dtype": "float64",
                "gradient": adjoint64,
                "objective": value64,
            },
            "adjoint32": {
                "dtype": "float32",
                "gradient": adjoint32,
                "objective": value32,
            },
        },
        "comparisons": {
            "adjoint64_vs_fd64_rel": ad64_rel,
            "adjoint32_vs_fd64_rel": ad32_rel,
            "fd32_vs_fd64_rel": fd32_rel,
            "raw_adjoint32_vs_fd32_rel": raw_ad32_fd32_rel,
            "fd32_roundoff_relative_bound": fd32_bound,
            "fd32_sweep_best_h_rel": best32["h_rel"],
            "fd32_sweep_best_rel_to_fd64": best32["rel_to_fd64"],
            "classification": classification,
        },
        "sweep": {"float64": sweep64, "float32": sweep32},
    }


def run_all() -> dict:
    rows = [evaluate_case(case) for case in build_cases()]
    classifications: dict[str, int] = {}
    for row in rows:
        label = row["comparisons"]["classification"]
        classifications[label] = classifications.get(label, 0) + 1
    return {
        "schema": "tensorlbm.ad-fd-crosscheck.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
        "preregistration": {
            "fd64_h_rel": FD64_H_REL,
            "fd32_h_rel": FD32_H_REL,
            "sweep_h_rel": list(SWEEP_H_REL),
            "adjoint64_vs_fd64_max": AD64_VS_FD64_MAX,
            "adjoint32_vs_fd64_max": AD32_VS_FD64_MAX,
            "fd32_vs_fd64_max": FD32_VS_FD64_MAX,
            "raw_adjoint32_vs_fd32_max": RAW_AD32_FD32_MAX,
            "roundoff_safety": ROUNDOFF_SAFETY,
            "classification_rule": (
                "agreement if raw AD32/FD32 <= 1e-3; else rounding_limited if "
                "AD32/FD64 <= 1e-3 and FD32/FD64 <= max(1e-2, roundoff bound); "
                "otherwise disagreement"
            ),
        },
        "cases": rows,
        "summary": {
            "case_count": len(rows),
            "max_adjoint64_vs_fd64_rel": max(
                row["comparisons"]["adjoint64_vs_fd64_rel"] for row in rows
            ),
            "max_adjoint32_vs_fd64_rel": max(
                row["comparisons"]["adjoint32_vs_fd64_rel"] for row in rows
            ),
            "max_fd32_vs_fd64_rel": max(
                row["comparisons"]["fd32_vs_fd64_rel"] for row in rows
            ),
            "raw_ad32_fd32_mismatch_count": sum(
                row["comparisons"]["raw_adjoint32_vs_fd32_rel"] > RAW_AD32_FD32_MAX
                for row in rows
            ),
            "classifications": classifications,
        },
    }


def acceptance_failures(data: dict) -> list[str]:
    failures = []
    rows = data.get("cases", [])
    if len(rows) != 7:
        failures.append(f"expected 7 cases, found {len(rows)}")
    for row in rows:
        cmp = row["comparisons"]
        key = row["key"]
        if cmp["adjoint64_vs_fd64_rel"] > AD64_VS_FD64_MAX:
            failures.append(f"{key}: adjoint64/fd64 exceeds {AD64_VS_FD64_MAX}")
        if cmp["adjoint32_vs_fd64_rel"] > AD32_VS_FD64_MAX:
            failures.append(f"{key}: adjoint32/fd64 exceeds {AD32_VS_FD64_MAX}")
        if cmp["fd32_vs_fd64_rel"] > FD32_VS_FD64_MAX and cmp["classification"] != "rounding_limited":
            failures.append(f"{key}: fd32/fd64 exceeds {FD32_VS_FD64_MAX} without roundoff cover")
        if cmp["classification"] == "disagreement":
            failures.append(f"{key}: unclassified AD32/FD32 disagreement")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the full evidence JSON")
    parser.add_argument("--check", type=Path, help="check an existing evidence JSON")
    args = parser.parse_args()
    if args.check is not None:
        data = json.loads(args.check.read_text(encoding="utf-8"))
        failures = acceptance_failures(data)
        print(json.dumps({"checked": str(args.check), "failures": failures}, indent=2))
        return 1 if failures else 0
    data = run_all()
    text = json.dumps(data, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"summary": data["summary"], "output": str(args.out) if args.out else None}, indent=2))
    return 1 if acceptance_failures(data) else 0


if __name__ == "__main__":
    raise SystemExit(main())
