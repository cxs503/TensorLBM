#!/usr/bin/env python3
"""Unified AD/FD cross-validation for six small, real TensorLBM objectives.

The harness keeps the objective contract identical across four methods:
``fd64``, ``fd32``, ``adjoint64`` and ``adjoint32``.  The adjoint method is
reverse-mode autograd; the finite-difference methods evaluate the same discrete
objective without an autograd graph.  FP32 finite differences are judged against
a predeclared roundoff envelope rather than the FP64 tolerance.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
from typing import Callable

import torch

from tensorlbm.autograd_path import InletSpec, OutletSpec, differentiable_step
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (
    differentiable_solve_u_tau_field,
)

SCHEMA = "tensorlbm.ad_fd_xval/v1"
SEED = 20261229
GRID = (2, 3, 4)
STEPS = 2
TAU = 0.8
H64 = 1.0e-5
H32 = 2.0e-3
FP64_REL_TOL = 1.0e-5
FP32_AD_REL_TOL = 1.0e-3
FP32_FD_FLOOR_REL_TOL = 1.0e-3
FP32_ROUNDOFF_FACTOR = 16.0
NAIVE_FP32_REL_TOL = 1.0e-6
MIN_GRAD_ABS = 1.0e-12
METHODS = ("fd64", "fd32", "adjoint64", "adjoint32")
DTYPES = {
    "fd64": torch.float64,
    "fd32": torch.float32,
    "adjoint64": torch.float64,
    "adjoint32": torch.float32,
}

Objective = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Case:
    name: str
    parameter: str
    initial: float
    factory: Callable[[torch.dtype], Objective]
    lower: float | None = None
    upper: float | None = None


def _state(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic off-equilibrium D3Q19 state and fixed objective probe."""
    gen = torch.Generator().manual_seed(SEED)
    nz, ny, nx = GRID
    rho = torch.ones((nz, ny, nx), dtype=dtype)
    u = 0.02 * torch.randn((3, nz, ny, nx), generator=gen, dtype=dtype)
    f = equilibrium3d(rho, u[0], u[1], u[2])
    f = f + 1.0e-4 * torch.randn(
        (19, nz, ny, nx), generator=gen, dtype=dtype
    )
    probe = torch.randn((19, nz, ny, nx), generator=gen, dtype=dtype)
    return f, probe


def _gemm_case(collision: str, parameter: str) -> Case:
    initial = TAU if parameter == "tau" else {"s_e": 1.19, "omega_even": 1.1}[parameter]

    def factory(dtype: torch.dtype) -> Objective:
        f0, probe = _state(dtype)

        def objective(value: torch.Tensor) -> torch.Tensor:
            if parameter == "tau":
                tau = value
                rates = None
            else:
                tau = torch.tensor(TAU, dtype=dtype)
                rates = {parameter: value}
            f = f0
            for _ in range(STEPS):
                f = differentiable_step_gemm(
                    f,
                    tau=tau,
                    collision=collision,
                    collision_rates=rates,
                    backward_precision="float64",
                )
            return (probe * f).sum()

        return objective

    return Case(
        name=f"gemm_{collision}_{parameter}",
        parameter=parameter,
        initial=initial,
        factory=factory,
        lower=0.5 if parameter == "tau" else 0.0,
    )


def _eager_bgk_case() -> Case:
    def factory(dtype: torch.dtype) -> Objective:
        f0, probe = _state(dtype)

        def objective(value: torch.Tensor) -> torch.Tensor:
            f = f0
            for _ in range(STEPS):
                f = differentiable_step(f, value)
            return (probe * f).sum()

        return objective

    return Case("eager_bgk_tau", "tau", TAU, factory, lower=0.5)


def _eager_inlet_case() -> Case:
    def factory(dtype: torch.dtype) -> Objective:
        f0, probe = _state(dtype)

        def objective(value: torch.Tensor) -> torch.Tensor:
            f = f0
            tau = torch.tensor(TAU, dtype=dtype)
            for _ in range(STEPS):
                f = differentiable_step(
                    f,
                    tau,
                    inlet=InletSpec(ux=value, method="zouhe"),
                    outlet=OutletSpec(method="copy"),
                )
            return (probe * f).sum()

        return objective

    return Case("eager_zouhe_inlet_ux", "ux", 0.05, factory, lower=-0.9, upper=0.9)


def _wall_field_case() -> Case:
    def factory(dtype: torch.dtype) -> Objective:
        u = torch.tensor(
            [[0.03, 0.05, 0.08], [0.10, 0.15, 0.20]], dtype=dtype
        )
        weights = torch.tensor(
            [[0.7, 1.1, 0.9], [1.3, 0.8, 1.2]], dtype=dtype
        )

        def objective(value: torch.Tensor) -> torch.Tensor:
            root = differentiable_solve_u_tau_field(
                u,
                1.5,
                1.0e-3,
                nu_floor=1.0e-4,
                law="log",
                kappa=value,
                b=5.2,
                iterations=100,
            )
            return (weights * root.square()).sum()

        return objective

    return Case("wall_field_log_kappa", "kappa", 0.41, factory, lower=0.0)


def default_cases() -> tuple[Case, ...]:
    return (
        _gemm_case("bgk", "tau"),
        _gemm_case("mrt", "s_e"),
        _gemm_case("cumulant", "omega_even"),
        _eager_bgk_case(),
        _eager_inlet_case(),
        _wall_field_case(),
    )


def relative_error(value: float, reference: float) -> float:
    """Absolute error divided by the reference magnitude, with exact-zero handling."""
    if not math.isfinite(value) or not math.isfinite(reference):
        return math.inf
    if reference == 0.0:
        return 0.0 if value == 0.0 else math.inf
    return abs(value - reference) / abs(reference)


def _scalar_loss(loss: torch.Tensor, dtype: torch.dtype, method: str) -> torch.Tensor:
    if not isinstance(loss, torch.Tensor):
        raise ValueError(f"{method}: objective must return a torch.Tensor")
    if loss.numel() != 1:
        raise ValueError(f"{method}: objective must return a scalar")
    if loss.dtype != dtype:
        raise ValueError(
            f"{method}: objective returned {loss.dtype}, expected {dtype}; "
            "silent precision promotion is not accepted"
        )
    if not bool(torch.isfinite(loss)):
        raise ValueError(f"{method}: objective returned a non-finite loss")
    return loss


def evaluate(
    objective: Objective,
    value: float,
    method: str,
    step: float,
) -> dict[str, object]:
    """Evaluate one method under the common scalar-objective contract."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    dtype = DTYPES[method]
    if not math.isfinite(value) or not math.isfinite(step) or step <= 0.0:
        raise ValueError("value and step must be finite, with step > 0")

    if method.startswith("adjoint"):
        leaf = torch.tensor(value, dtype=dtype, requires_grad=True)
        loss = _scalar_loss(objective(leaf), dtype, method)
        if not loss.requires_grad:
            raise ValueError(f"{method}: objective is detached from its parameter")
        (gradient,) = torch.autograd.grad(loss, leaf)
        gradient = gradient.detach()
        if not bool(torch.isfinite(gradient)):
            raise ValueError(f"{method}: autograd returned a non-finite gradient")
        return {
            "method": method,
            "dtype": str(dtype).removeprefix("torch."),
            "step": None,
            "loss": float(loss.detach()),
            "loss_plus": None,
            "loss_minus": None,
            "gradient": float(gradient),
        }

    with torch.no_grad():
        plus = torch.tensor(value + step, dtype=dtype)
        minus = torch.tensor(value - step, dtype=dtype)
        loss_plus = _scalar_loss(objective(plus), dtype, method)
        loss_minus = _scalar_loss(objective(minus), dtype, method)
        gradient = (loss_plus - loss_minus) / torch.tensor(2.0 * step, dtype=dtype)
    if not bool(torch.isfinite(gradient)):
        raise ValueError(f"{method}: finite difference returned a non-finite gradient")
    return {
        "method": method,
        "dtype": str(dtype).removeprefix("torch."),
        "step": step,
        "loss": None,
        "loss_plus": float(loss_plus),
        "loss_minus": float(loss_minus),
        "gradient": float(gradient),
    }


def _check_bounds(case: Case, step: float) -> None:
    if case.lower is not None and case.initial - step <= case.lower:
        raise ValueError(f"{case.name}: FD step crosses the lower parameter bound")
    if case.upper is not None and case.initial + step >= case.upper:
        raise ValueError(f"{case.name}: FD step crosses the upper parameter bound")


def run_case(case: Case) -> dict[str, object]:
    """Run all four methods and apply the predeclared FP64/FP32 gates."""
    _check_bounds(case, H64)
    _check_bounds(case, H32)
    methods = {
        "fd64": evaluate(case.factory(torch.float64), case.initial, "fd64", H64),
        "fd32": evaluate(case.factory(torch.float32), case.initial, "fd32", H32),
        "adjoint64": evaluate(
            case.factory(torch.float64), case.initial, "adjoint64", H64
        ),
        "adjoint32": evaluate(
            case.factory(torch.float32), case.initial, "adjoint32", H32
        ),
    }
    g64 = float(methods["adjoint64"]["gradient"])
    fd64 = float(methods["fd64"]["gradient"])
    g32 = float(methods["adjoint32"]["gradient"])
    fd32 = float(methods["fd32"]["gradient"])
    if abs(g64) <= MIN_GRAD_ABS:
        raise ValueError(f"{case.name}: reference gradient is vacuously zero")
    if abs(g32) <= MIN_GRAD_ABS or abs(fd32) <= MIN_GRAD_ABS:
        raise ValueError(f"{case.name}: FP32 gradient is vacuously zero")

    err64 = relative_error(g64, fd64)
    err_ad32 = relative_error(g32, g64)
    err_fd32 = relative_error(fd32, g64)
    err_pair32 = relative_error(g32, fd32)
    loss_plus = float(methods["fd32"]["loss_plus"])
    loss_minus = float(methods["fd32"]["loss_minus"])
    eps32 = torch.finfo(torch.float32).eps
    roundoff_abs = (
        FP32_ROUNDOFF_FACTOR
        * eps32
        * (abs(loss_plus) + abs(loss_minus))
        / (2.0 * H32)
    )
    # FD32 cancellation must be scaled by the FP32 derivative, not by AD64:
    # the latter is a derivative of a different (FP64-rounded) discrete objective.
    scale32 = max(abs(g32), abs(fd32), MIN_GRAD_ABS)
    roundoff_rel = roundoff_abs / scale32
    fp32_fd_tol = max(FP32_FD_FLOOR_REL_TOL, roundoff_rel)
    fp32_pair_tol = fp32_fd_tol + FP32_AD_REL_TOL
    err_fd32_ad32 = relative_error(fd32, g32)

    fp64_pass = err64 <= FP64_REL_TOL
    predeclared_fp32_adjoint_pass = err_ad32 <= FP32_AD_REL_TOL
    fp32_fd_pass = err_fd32_ad32 <= fp32_fd_tol
    fp32_pair_pass = err_pair32 <= fp32_pair_tol
    naive_fail = err_pair32 > NAIVE_FP32_REL_TOL
    if not fp32_pair_pass:
        classification = "ad32_fd32_pair_outside_envelope"
    elif naive_fail:
        classification = "naive_fail_roundoff_expected"
    else:
        classification = "naive_pass"
    correctness_pass = fp64_pass and fp32_pair_pass

    return {
        "case": case.name,
        "parameter": case.parameter,
        "initial": case.initial,
        "methods": methods,
        "errors": {
            "adjoint64_vs_fd64_rel": err64,
            "adjoint32_vs_adjoint64_rel": err_ad32,
            "fd32_vs_adjoint64_rel": err_fd32,
            "fd32_vs_adjoint32_rel": err_fd32_ad32,
            "adjoint32_vs_fd32_rel": err_pair32,
        },
        "fp32_roundoff": {
            "eps": eps32,
            "factor": FP32_ROUNDOFF_FACTOR,
            "absolute": roundoff_abs,
            "relative": roundoff_rel,
            "fd_tolerance": fp32_fd_tol,
            "pair_tolerance": fp32_pair_tol,
        },
        "gates": {
            "fp64": fp64_pass,
            "predeclared_fp32_adjoint_vs_fp64": predeclared_fp32_adjoint_pass,
            "fp32_fd": fp32_fd_pass,
            "fp32_pair": fp32_pair_pass,
            "naive_fp32_fail": naive_fail,
        },
        "classification": classification,
        "pass": correctness_pass,
        "predeclared_acceptance_pass": correctness_pass and predeclared_fp32_adjoint_pass,
    }


def _summary(rows: list[dict[str, object]]) -> dict[str, object]:
    fp64_pass = sum(bool(row["gates"]["fp64"]) for row in rows)
    predeclared_fp32_ad_pass = sum(
        bool(row["gates"]["predeclared_fp32_adjoint_vs_fp64"]) for row in rows
    )
    fp32_fd_pass = sum(bool(row["gates"]["fp32_fd"]) for row in rows)
    fp32_pair_pass = sum(bool(row["gates"]["fp32_pair"]) for row in rows)
    naive_fail = sum(bool(row["gates"]["naive_fp32_fail"]) for row in rows)
    roundoff_expected = sum(
        row["classification"] == "naive_fail_roundoff_expected" for row in rows
    )
    all_pass = all(bool(row["pass"]) for row in rows)
    predeclared_acceptance_pass = all(
        bool(row["predeclared_acceptance_pass"]) for row in rows
    )
    return {
        "cases": len(rows),
        "fp64_pass": fp64_pass,
        "predeclared_fp32_adjoint_vs_fp64_pass": predeclared_fp32_ad_pass,
        "fp32_fd_pass": fp32_fd_pass,
        "fp32_pair_pass": fp32_pair_pass,
        "naive_fp32_fail": naive_fail,
        "roundoff_expected": roundoff_expected,
        "max_adjoint64_vs_fd64_rel": max(
            float(row["errors"]["adjoint64_vs_fd64_rel"]) for row in rows
        ),
        "max_adjoint32_vs_adjoint64_rel": max(
            float(row["errors"]["adjoint32_vs_adjoint64_rel"]) for row in rows
        ),
        "max_fd32_vs_adjoint64_rel": max(
            float(row["errors"]["fd32_vs_adjoint64_rel"]) for row in rows
        ),
        "max_adjoint32_vs_fd32_rel": max(
            float(row["errors"]["adjoint32_vs_fd32_rel"]) for row in rows
        ),
        "pass": all_pass,
        "predeclared_acceptance_pass": predeclared_acceptance_pass,
        "exit_code": 0 if all_pass else 1,
    }


def run_suite() -> dict[str, object]:
    rows = [run_case(case) for case in default_cases()]
    return {
        "schema": SCHEMA,
        "provenance": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "threads": torch.get_num_threads(),
        },
        "config": {
            "seed": SEED,
            "grid_nzyx": list(GRID),
            "steps": STEPS,
            "tau": TAU,
            "fd64_step": H64,
            "fd32_step": H32,
            "methods": list(METHODS),
        },
        "thresholds": {
            "fp64_rel": FP64_REL_TOL,
            "fp32_adjoint_rel": FP32_AD_REL_TOL,
            "fp32_fd_floor_rel": FP32_FD_FLOOR_REL_TOL,
            "fp32_roundoff_factor": FP32_ROUNDOFF_FACTOR,
            "naive_fp32_rel": NAIVE_FP32_REL_TOL,
            "min_reference_gradient_abs": MIN_GRAD_ABS,
        },
        "rows": rows,
        "summary": _summary(rows),
    }


def serialize(result: dict[str, object]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(result: dict[str, object]) -> str:
    summary = result["summary"]
    lines = [
        "# Unified AD/FD cross-validation",
        "",
        "Six real objectives; four methods; fixed central-difference steps; FP32 roundoff-aware gates.",
        "",
        "| case | param | AD64 | FD64 | rel64 | AD32 | FD32 | AD32/AD64 | FD32/AD64 | AD32/FD32 | FP32 FD tol | naive 1e-6 | verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in result["rows"]:
        methods = row["methods"]
        errors = row["errors"]
        gates = row["gates"]
        lines.append(
            f"| {row['case']} | {row['parameter']} | "
            f"{methods['adjoint64']['gradient']:.9e} | {methods['fd64']['gradient']:.9e} | "
            f"{errors['adjoint64_vs_fd64_rel']:.3e} | {methods['adjoint32']['gradient']:.9e} | "
            f"{methods['fd32']['gradient']:.9e} | {errors['adjoint32_vs_adjoint64_rel']:.3e} | "
            f"{errors['fd32_vs_adjoint64_rel']:.3e} | {errors['adjoint32_vs_fd32_rel']:.3e} | "
            f"{row['fp32_roundoff']['fd_tolerance']:.3e} | "
            f"{'FAIL' if gates['naive_fp32_fail'] else 'PASS'} | {row['classification']} |"
        )
    lines.extend(
        [
            "",
            f"- FP64 gate: {summary['fp64_pass']}/{summary['cases']}",
            f"- Predeclared AD32/AD64 1e-3 gate (diagnostic): {summary['predeclared_fp32_adjoint_vs_fp64_pass']}/{summary['cases']}",
            f"- FP32 FD envelope: {summary['fp32_fd_pass']}/{summary['cases']}",
            f"- FP32 AD/FD pair envelope: {summary['fp32_pair_pass']}/{summary['cases']}",
            f"- Naive FP32 1e-6 failures: {summary['naive_fp32_fail']}/{summary['cases']}",
            f"- Naive failures explained by the roundoff envelope: {summary['roundoff_expected']}/{summary['naive_fp32_fail']}",
            f"- Maximum FP64 AD/FD relative error: {summary['max_adjoint64_vs_fd64_rel']:.3e}",
            f"- Maximum FP32 AD/AD64 relative error: {summary['max_adjoint32_vs_adjoint64_rel']:.3e}",
            f"- Maximum FP32 FD/AD64 relative error: {summary['max_fd32_vs_adjoint64_rel']:.3e}",
            f"- Maximum FP32 AD/FD relative error: {summary['max_adjoint32_vs_fd32_rel']:.3e}",
            f"- Correctness gates: {'PASS' if summary['pass'] else 'FAIL'}",
            f"- Predeclared acceptance (includes AD32/AD64 hypothesis): {'PASS' if summary['predeclared_acceptance_pass'] else 'FALSIFIED'}",
        ]
    )
    return "\n".join(lines) + "\n"


def validate_evidence(result: dict[str, object]) -> list[str]:
    """Recompute derived fields and return validation errors (empty means valid)."""
    errors: list[str] = []
    if not isinstance(result, dict):
        return ["evidence root must be a JSON object"]
    if result.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    expected_thresholds = {
        "fp64_rel": FP64_REL_TOL,
        "fp32_adjoint_rel": FP32_AD_REL_TOL,
        "fp32_fd_floor_rel": FP32_FD_FLOOR_REL_TOL,
        "fp32_roundoff_factor": FP32_ROUNDOFF_FACTOR,
        "naive_fp32_rel": NAIVE_FP32_REL_TOL,
        "min_reference_gradient_abs": MIN_GRAD_ABS,
    }
    if result.get("thresholds") != expected_thresholds:
        errors.append("thresholds mismatch")
    expected_config = {
        "seed": SEED,
        "grid_nzyx": list(GRID),
        "steps": STEPS,
        "tau": TAU,
        "fd64_step": H64,
        "fd32_step": H32,
        "methods": list(METHODS),
    }
    if result.get("config") != expected_config:
        errors.append("config mismatch")
    provenance = result.get("provenance", {})
    if not isinstance(provenance, dict) or provenance.get("device") != "cpu":
        errors.append("provenance mismatch")
    rows = result.get("rows")
    if not isinstance(rows, list) or len(rows) != 6:
        return errors + ["expected six case rows"]
    expected_cases = tuple(case.name for case in default_cases())
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"row {index}: must be a JSON object")
            continue
        name = row.get("case", "<unknown>")
        if index >= len(expected_cases) or name != expected_cases[index]:
            errors.append(f"row {index}: case order/name mismatch")
        methods = row.get("methods", {})
        try:
            if not isinstance(methods, dict) or set(methods) != set(METHODS):
                raise ValueError("method set mismatch")
            for method_name, method in methods.items():
                if method.get("method") != method_name:
                    raise ValueError("method label mismatch")
                if method.get("dtype") != str(DTYPES[method_name]).removeprefix("torch."):
                    raise ValueError("method dtype mismatch")
                expected_step = H64 if method_name.endswith("64") else H32
                if method_name.startswith("fd"):
                    if method.get("step") != expected_step:
                        raise ValueError("FD step mismatch")
                elif method.get("step") is not None:
                    raise ValueError("adjoint step must be null")
            g64 = float(methods["adjoint64"]["gradient"])
            fd64 = float(methods["fd64"]["gradient"])
            g32 = float(methods["adjoint32"]["gradient"])
            fd32 = float(methods["fd32"]["gradient"])
            loss_plus = float(methods["fd32"]["loss_plus"])
            loss_minus = float(methods["fd32"]["loss_minus"])
            if not all(math.isfinite(x) for x in (g64, fd64, g32, fd32, loss_plus, loss_minus)):
                raise ValueError("non-finite raw value")
            if abs(g64) <= MIN_GRAD_ABS or abs(g32) <= MIN_GRAD_ABS or abs(fd32) <= MIN_GRAD_ABS:
                raise ValueError("vacuous zero gradient")
            err64 = relative_error(g64, fd64)
            err_ad32 = relative_error(g32, g64)
            err_fd32 = relative_error(fd32, g64)
            err_pair32 = relative_error(g32, fd32)
            roundoff_abs = (
                FP32_ROUNDOFF_FACTOR
                * torch.finfo(torch.float32).eps
                * (abs(loss_plus) + abs(loss_minus))
                / (2.0 * H32)
            )
            scale32 = max(abs(g32), abs(fd32), MIN_GRAD_ABS)
            roundoff_rel = roundoff_abs / scale32
            fd_tol = max(FP32_FD_FLOOR_REL_TOL, roundoff_rel)
            pair_tol = fd_tol + FP32_AD_REL_TOL
            err_fd32_ad32 = relative_error(fd32, g32)
            expected_errors = {
                "adjoint64_vs_fd64_rel": err64,
                "adjoint32_vs_adjoint64_rel": err_ad32,
                "fd32_vs_adjoint64_rel": err_fd32,
                "fd32_vs_adjoint32_rel": err_fd32_ad32,
                "adjoint32_vs_fd32_rel": err_pair32,
            }
            for key, value in expected_errors.items():
                if not math.isclose(float(row["errors"][key]), value, rel_tol=1e-14, abs_tol=1e-30):
                    errors.append(f"{name}: derived error mismatch for {key}")
            expected_gates = {
                "fp64": err64 <= FP64_REL_TOL,
                "predeclared_fp32_adjoint_vs_fp64": err_ad32 <= FP32_AD_REL_TOL,
                "fp32_fd": err_fd32_ad32 <= fd_tol,
                "fp32_pair": err_pair32 <= pair_tol,
                "naive_fp32_fail": err_pair32 > NAIVE_FP32_REL_TOL,
            }
            if row["gates"] != expected_gates:
                errors.append(f"{name}: gate mismatch")
            correctness_pass = (
                expected_gates["fp64"] and expected_gates["fp32_pair"]
            )
            if bool(row["pass"]) != correctness_pass:
                errors.append(f"{name}: correctness verdict mismatch")
            if bool(row["predeclared_acceptance_pass"]) != (
                correctness_pass and expected_gates["predeclared_fp32_adjoint_vs_fp64"]
            ):
                errors.append(f"{name}: predeclared acceptance verdict mismatch")
            expected_roundoff = {
                "eps": torch.finfo(torch.float32).eps,
                "factor": FP32_ROUNDOFF_FACTOR,
                "absolute": roundoff_abs,
                "relative": roundoff_rel,
                "fd_tolerance": fd_tol,
                "pair_tolerance": pair_tol,
            }
            for key, value in expected_roundoff.items():
                if not math.isclose(
                    float(row["fp32_roundoff"][key]),
                    float(value),
                    rel_tol=1e-14,
                    abs_tol=1e-30,
                ):
                    errors.append(f"{name}: roundoff mismatch for {key}")
            if not expected_gates["fp32_pair"]:
                expected_classification = "ad32_fd32_pair_outside_envelope"
            elif expected_gates["naive_fp32_fail"]:
                expected_classification = "naive_fail_roundoff_expected"
            else:
                expected_classification = "naive_pass"
            if row.get("classification") != expected_classification:
                errors.append(f"{name}: classification mismatch")
        except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"{name}: malformed row ({type(exc).__name__}: {exc})")
    try:
        expected_summary = _summary(rows)
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"malformed rows prevent summary ({type(exc).__name__})")
    else:
        if result.get("summary") != expected_summary:
            errors.append("summary mismatch")
    return errors


def render_figure(result: dict[str, object], path: Path) -> None:
    """Render measured relative errors; no flow-field cloud applies to this numerical audit."""
    import matplotlib.pyplot as plt

    labels = [str(row["case"]) for row in result["rows"]]
    series = (
        ("AD64/FD64", "adjoint64_vs_fd64_rel"),
        ("AD32/AD64", "adjoint32_vs_adjoint64_rel"),
        ("FD32/AD64", "fd32_vs_adjoint64_rel"),
        ("AD32/FD32", "adjoint32_vs_fd32_rel"),
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = list(range(len(labels)))
    width = 0.19
    for index, (label, key) in enumerate(series):
        values = [max(float(row["errors"][key]), 1e-16) for row in result["rows"]]
        ax.bar([value + (index - 1.5) * width for value in x], values, width, label=label)
    ax.axhline(NAIVE_FP32_REL_TOL, color="black", linestyle=":", label="naive FP32 1e-6")
    ax.axhline(FP64_REL_TOL, color="black", linestyle="--", label="FP64 gate 1e-5")
    ax.axhline(FP32_AD_REL_TOL, color="black", linestyle="-.", label="FP32 AD gate 1e-3")
    ax.set_yscale("log")
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("relative gradient error")
    ax.set_title("Unified AD/FD cross-validation: six real objectives")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="write JSON evidence")
    parser.add_argument("--markdown", type=Path, help="write a Markdown table")
    parser.add_argument("--figure", type=Path, help="write a PNG comparison figure")
    parser.add_argument("--check", action="store_true", help="validate existing JSON evidence")
    args = parser.parse_args(argv)

    if args.check:
        if args.output is None:
            parser.error("--check requires --output")
        result = json.loads(args.output.read_text(encoding="utf-8"))
        errors = validate_evidence(result)
        if errors:
            print(json.dumps({"valid": False, "errors": errors}, ensure_ascii=False))
            return 1
        print(
            json.dumps(
                {
                    "valid": True,
                    "summary": result["summary"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return int(result["summary"]["exit_code"])

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = run_suite()
    finally:
        torch.set_num_threads(previous_threads)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialize(result), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    if args.figure is not None:
        render_figure(result, args.figure)
    print(
        json.dumps(
            {
                "summary": result["summary"],
                "output": str(args.output) if args.output else None,
                "markdown": str(args.markdown) if args.markdown else None,
                "figure": str(args.figure) if args.figure else None,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return int(result["summary"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
