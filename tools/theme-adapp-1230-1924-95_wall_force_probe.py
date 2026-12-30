"""Reproducible AD/FD probe for wall-model coefficients in a D3Q19 wall force."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.theme_adapp_1230_1924_95_wall_force_ad import (
    differentiable_wall_force_d3q19,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tensorlbm-theme-adapp-1230-1924-95-wall-force-v1"
LAWS = ("log", "reichardt", "spalding")
FLOOR_CASES = ("active_floor", "inactive_floor")
PARAMETERS = ("nu", "nu_floor", "kappa", "b")
FD_REL_STEP = 1.0e-6
THRESHOLDS = {
    "nonzero_ad_fd_relative_error": 1.0e-6,
    "zero_ad_fd_absolute_error": 1.0e-12,
    "minimum_objective": 0.0,
}


def make_case(floor_case: str) -> dict[str, Any]:
    if floor_case not in FLOOR_CASES:
        raise ValueError(f"unknown floor case {floor_case!r}")
    shape = (2, 3, 4)
    count = math.prod(shape)
    ut_x = torch.linspace(0.02, 0.08, count, dtype=torch.float64).reshape(shape)
    ut_y = torch.linspace(-0.004, 0.004, count, dtype=torch.float64).reshape(shape)
    ut_z = torch.zeros(shape, dtype=torch.float64)
    near_mask = torch.zeros(shape, dtype=torch.bool)
    near_mask[:, 0, :] = True
    rho = torch.ones(shape, dtype=torch.float64)
    f = equilibrium3d(rho, ut_x, ut_y, ut_z)
    nu, nu_floor = (
        (1.0e-4, 2.0e-4) if floor_case == "active_floor" else (2.0e-4, 1.0e-4)
    )
    return {
        "f": f,
        "ut_x": ut_x,
        "ut_y": ut_y,
        "ut_z": ut_z,
        "near_mask": near_mask,
        "y": 0.5,
        "nu": torch.tensor(nu, dtype=torch.float64),
        "nu_floor": torch.tensor(nu_floor, dtype=torch.float64),
        "kappa": torch.tensor(0.41, dtype=torch.float64),
        "b": torch.tensor(5.2, dtype=torch.float64),
    }


def _forward(case: dict[str, Any], law: str, values: dict[str, torch.Tensor]):
    forced, diagnostics = differentiable_wall_force_d3q19(
        case["f"],
        case["ut_x"],
        case["ut_y"],
        case["ut_z"],
        case["near_mask"],
        y=case["y"],
        nu=values["nu"],
        nu_floor=values["nu_floor"],
        law=law,
        kappa=values["kappa"],
        b=values["b"],
    )
    objective = 0.5 * (forced - case["f"]).square().sum()
    return objective, diagnostics


def ad_gradients(case: dict[str, Any], law: str) -> tuple[float, dict[str, float]]:
    leaves = {
        name: case[name].detach().clone().requires_grad_(True) for name in PARAMETERS
    }
    objective, _ = _forward(case, law, leaves)
    gradients = torch.autograd.grad(objective, tuple(leaves[name] for name in PARAMETERS))
    return float(objective.detach()), {
        name: float(gradient.detach()) for name, gradient in zip(PARAMETERS, gradients)
    }


def fd_gradients(case: dict[str, Any], law: str) -> dict[str, float]:
    base = {name: case[name].detach().clone() for name in PARAMETERS}
    result: dict[str, float] = {}
    with torch.no_grad():
        for name in PARAMETERS:
            step = FD_REL_STEP * max(abs(float(base[name])), 1.0e-8)
            plus = {key: value.clone() for key, value in base.items()}
            minus = {key: value.clone() for key, value in base.items()}
            plus[name] = plus[name] + step
            minus[name] = minus[name] - step
            objective_plus, _ = _forward(case, law, plus)
            objective_minus, _ = _forward(case, law, minus)
            result[name] = float((objective_plus - objective_minus) / (2.0 * step))
    return result


def _expected_zero(law: str, floor_case: str, parameter: str) -> bool:
    if parameter == "nu":
        return floor_case == "active_floor"
    if parameter == "nu_floor":
        return floor_case == "inactive_floor"
    if parameter == "b":
        return law == "reichardt"
    return False


def _source_hashes() -> dict[str, str]:
    paths = {
        "wall_force": ROOT / "src/tensorlbm/theme_adapp_1230_1924_95_wall_force_ad.py",
        "wall_solver": ROOT / "src/tensorlbm/theme_adapp_1229_2117_11_wall_field_ad.py",
        "guo_kernel": ROOT / "src/tensorlbm/boundary/wall_model.py",
    }
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def run_probe() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for law in LAWS:
        for floor_case in FLOOR_CASES:
            case = make_case(floor_case)
            objective, ad = ad_gradients(case, law)
            fd = fd_gradients(case, law)
            errors: dict[str, dict[str, Any]] = {}
            for name in PARAMETERS:
                expected_zero = _expected_zero(law, floor_case, name)
                absolute = abs(ad[name] - fd[name])
                if expected_zero:
                    relative = 0.0 if absolute == 0.0 else math.inf
                    ok = absolute <= THRESHOLDS["zero_ad_fd_absolute_error"]
                else:
                    relative = absolute / max(abs(fd[name]), 1.0e-300)
                    ok = (
                        math.isfinite(ad[name])
                        and math.isfinite(fd[name])
                        and ad[name] != 0.0
                        and fd[name] != 0.0
                        and relative <= THRESHOLDS["nonzero_ad_fd_relative_error"]
                    )
                errors[name] = {
                    "expected_zero": expected_zero,
                    "ad": ad[name],
                    "fd": fd[name],
                    "absolute_error": absolute,
                    "relative_error": relative,
                    "within_limit": ok,
                }
            row = {
                "law": law,
                "floor_case": floor_case,
                "objective": objective,
                "gradients": errors,
                "gradient_ranking": sorted(
                    PARAMETERS, key=lambda name: abs(ad[name]), reverse=True
                ),
                "all_finite": all(
                    math.isfinite(value)
                    for value in [objective, *ad.values(), *fd.values(), *[e["absolute_error"] for e in errors.values()]]
                ),
                "objective_positive": objective > THRESHOLDS["minimum_objective"],
                "all_gradients_within_limit": all(e["within_limit"] for e in errors.values()),
            }
            rows.append(row)
    nonzero_errors = [
        row["gradients"][name]["relative_error"]
        for row in rows
        for name in PARAMETERS
        if not row["gradients"][name]["expected_zero"]
    ]
    zero_errors = [
        row["gradients"][name]["absolute_error"]
        for row in rows
        for name in PARAMETERS
        if row["gradients"][name]["expected_zero"]
    ]
    summary = {
        "case_count": len(rows),
        "all_finite": all(row["all_finite"] for row in rows),
        "all_objectives_positive": all(row["objective_positive"] for row in rows),
        "all_gradients_within_limit": all(row["all_gradients_within_limit"] for row in rows),
        "min_objective": min(row["objective"] for row in rows),
        "max_nonzero_relative_error": max(nonzero_errors),
        "max_zero_absolute_error": max(zero_errors),
        "nonzero_gradient_count": len(nonzero_errors),
        "zero_gradient_count": len(zero_errors),
    }
    summary["pass"] = (
        summary["case_count"] == 6
        and summary["all_finite"]
        and summary["all_objectives_positive"]
        and summary["all_gradients_within_limit"]
        and summary["max_nonzero_relative_error"]
        <= THRESHOLDS["nonzero_ad_fd_relative_error"]
        and summary["max_zero_absolute_error"] <= THRESHOLDS["zero_ad_fd_absolute_error"]
    )
    return {
        "schema": SCHEMA,
        "config": {
            "laws": list(LAWS),
            "floor_cases": list(FLOOR_CASES),
            "parameters": list(PARAMETERS),
            "fd_relative_step": FD_REL_STEP,
            "field_shape": [2, 3, 4],
            "near_wall_cells": 8,
            "objective": "0.5 * ||f_forced - f_equilibrium||_2^2",
        },
        "thresholds": THRESHOLDS,
        "source_hashes": _source_hashes(),
        "rows": rows,
        "summary": summary,
    }


def validate_result(result: dict[str, Any]) -> None:
    if result.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    if result.get("thresholds") != THRESHOLDS:
        raise ValueError("thresholds mismatch")
    if result.get("config", {}).get("laws") != list(LAWS):
        raise ValueError("law grid mismatch")
    if result.get("config", {}).get("floor_cases") != list(FLOOR_CASES):
        raise ValueError("floor-case grid mismatch")
    rows = result.get("rows", [])
    expected = [(law, floor) for law in LAWS for floor in FLOOR_CASES]
    if [(row.get("law"), row.get("floor_case")) for row in rows] != expected:
        raise ValueError("row grid mismatch")
    for row in rows:
        if set(row.get("gradients", {})) != set(PARAMETERS):
            raise ValueError("gradient parameter set mismatch")
        for name in PARAMETERS:
            item = row["gradients"][name]
            if item["expected_zero"] != _expected_zero(row["law"], row["floor_case"], name):
                raise ValueError("zero-gradient semantics mismatch")
            ad = float(item["ad"])
            fd = float(item["fd"])
            if not math.isfinite(ad) or not math.isfinite(fd):
                raise ValueError("non-finite gradient")
            absolute = abs(ad - fd)
            if item["absolute_error"] != absolute:
                raise ValueError("absolute gradient error is not derived from AD/FD")
            if item["expected_zero"]:
                if absolute > THRESHOLDS["zero_ad_fd_absolute_error"]:
                    raise ValueError("zero-gradient tolerance exceeded")
            else:
                relative = absolute / max(abs(fd), 1.0e-300)
                if item["relative_error"] != relative:
                    raise ValueError("relative gradient error is not derived from AD/FD")
                if ad == 0.0 or fd == 0.0:
                    raise ValueError("nonzero gradient is zero")
                if relative > THRESHOLDS["nonzero_ad_fd_relative_error"]:
                    raise ValueError("nonzero-gradient tolerance exceeded")
        objective = float(row["objective"])
        if not math.isfinite(objective) or objective <= THRESHOLDS["minimum_objective"]:
            raise ValueError("non-finite or non-positive case")
        if row["all_finite"] is not True or row["objective_positive"] is not True:
            raise ValueError("case flags are inconsistent")
        if row["all_gradients_within_limit"] is not True:
            raise ValueError("gradient check failed")
    summary = result.get("summary", {})
    if summary.get("case_count") != len(rows) or summary.get("pass") is not True:
        raise ValueError("summary mismatch")
    if summary.get("max_nonzero_relative_error") != max(
        row["gradients"][name]["relative_error"]
        for row in rows
        for name in PARAMETERS
        if not row["gradients"][name]["expected_zero"]
    ):
        raise ValueError("summary nonzero error is not derived from rows")
    if summary.get("max_zero_absolute_error") != max(
        row["gradients"][name]["absolute_error"]
        for row in rows
        for name in PARAMETERS
        if row["gradients"][name]["expected_zero"]
    ):
        raise ValueError("summary zero error is not derived from rows")


def serialize(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# Differentiable D3Q19 wall-force coefficient probe",
        "",
        "Overall: " + ("PASS" if summary["pass"] else "FAIL"),
        f"Cases: {summary['case_count']}",
        f"Minimum objective: {summary['min_objective']:.12e}",
        f"Max nonzero AD/FD relative error: {summary['max_nonzero_relative_error']:.3e}",
        f"Max zero-gradient absolute error: {summary['max_zero_absolute_error']:.3e}",
        "",
        "| law | floor case | objective | nu AD | nu FD | nu_floor AD | nu_floor FD | kappa AD | kappa FD | b AD | b FD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        g = row["gradients"]
        lines.append(
            f"| {row['law']} | {row['floor_case']} | {row['objective']:.6e} | "
            f"{g['nu']['ad']:.6e} | {g['nu']['fd']:.6e} | "
            f"{g['nu_floor']['ad']:.6e} | {g['nu_floor']['fd']:.6e} | "
            f"{g['kappa']['ad']:.6e} | {g['kappa']['fd']:.6e} | "
            f"{g['b']['ad']:.6e} | {g['b']['fd']:.6e} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        result = json.loads(args.check.read_text(encoding="utf-8"))
        validate_result(result)
        print(f"PASS: {result['summary']['case_count']} cases; max AD/FD {result['summary']['max_nonzero_relative_error']:.3e}")
        return 0
    result = run_probe()
    validate_result(result)
    payload = serialize(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(f"{'PASS' if result['summary']['pass'] else 'FAIL'}: {result['summary']['case_count']} cases; max AD/FD {result['summary']['max_nonzero_relative_error']:.3e}")
    return 0 if result["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
