"""Probe parameter differentiability through the production wall-stress path.

The probe evaluates :func:`tensorlbm.wall_model.bfl_wall_function_3d` on two
small, deterministic cases: a flat wall with the wall-stress-only branch and a
sphere with the combined interpolated-bounce-back/wall-stress branch.  The
objective is the streamwise momentum change of the distribution, accumulated in
double precision.  Double-precision central differences are the reference for
both double- and single-precision AD; same-precision differences are retained
as diagnostics because a single-precision difference quotient can be limited by
output quantisation.

Run from the repository root::

    PYTHONPATH=src python tools/theme_adapp_1229_1554_59_wall_param_probe.py \
        --out docs/theme_adapp_1229_1554_59/results.json

Use ``--check`` to require byte-for-byte reproduction of an existing result.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import C as C19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.interpolated_bc import compute_q_sphere
from tensorlbm.wall_model import (
    _near_wall_mask_no_wrap,
    bfl_wall_function_3d,
    compute_bfl_link_normal,
)

SCHEMA = "wall-parameter-ad-probe/v1"
PARAMETERS = ("nu", "y_val", "wall_shear_activation", "area_weight")
BASELINE = {
    "nu": 1.0e-4,
    "y_val": 0.5,
    "wall_shear_activation": 0.8,
    "area_weight": 1.0,
}
LAWS = ("gradient", "log")
CASES = ("flat_wall_stress", "sphere_bfl_stress")
DTYPES = {"float64": torch.float64, "float32": torch.float32}
FD_REL_STEP = 1.0e-4
FP32_FD_REL_STEP = 1.0e-2
TOLERANCE = {"float64": 1.0e-6, "float32": 1.0e-3}


def _flat_case(dtype: torch.dtype) -> dict[str, Any]:
    shape = (3, 6, 8)
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[:, 0, :] = True
    near = _near_wall_mask_no_wrap(solid)
    rho = torch.ones(shape, dtype=dtype)
    ux = torch.full(shape, 0.05, dtype=dtype)
    zero = torch.zeros_like(rho)
    f = equilibrium3d(rho, ux, zero, zero)
    return {
        "shape": shape,
        "solid": solid,
        "near": near,
        "f": f,
        "fluid_boundary_mask": None,
        "q_field": None,
        "wall_normals": None,
        "apply_bfl": False,
        "bfl_wall_mode": "stationary",
        "u_in": 0.05,
    }


def _sphere_case(dtype: torch.dtype) -> dict[str, Any]:
    nz, ny, nx = 8, 10, 12
    shape = (nz, ny, nx)
    cx, cy, cz, radius = 5.0, 4.5, 6.0, 2.0
    device = torch.device("cpu")
    solid = sphere_mask(nx, ny, nz, cx, cy, cz, radius, device=device)
    mask, q = compute_q_sphere(nx, ny, nz, cx, cy, cz, radius, device=device)
    near = _near_wall_mask_no_wrap(solid)
    normals = tuple(component.to(dtype=dtype) for component in compute_bfl_link_normal(mask))
    rho = torch.ones(shape, dtype=dtype)
    ux = torch.full(shape, 0.05, dtype=dtype)
    zero = torch.zeros_like(rho)
    f = equilibrium3d(rho, ux, zero, zero)
    return {
        "shape": shape,
        "solid": solid,
        "near": near,
        "f": f,
        "fluid_boundary_mask": mask,
        "q_field": q.to(dtype=dtype),
        "wall_normals": normals,
        "apply_bfl": True,
        "bfl_wall_mode": "wall_model_slip",
        "u_in": 0.05,
    }


def build_case(case: str, dtype: torch.dtype) -> dict[str, Any]:
    if case == "flat_wall_stress":
        return _flat_case(dtype)
    if case == "sphere_bfl_stress":
        return _sphere_case(dtype)
    raise ValueError(f"unknown case {case!r}")


def _parameter_tensor(
    name: str,
    value: float | torch.Tensor,
    dtype: torch.dtype,
    *,
    requires_grad: bool,
) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value.detach().to(dtype=dtype).clone()
    else:
        tensor = torch.tensor(float(value), dtype=dtype)
    tensor.requires_grad_(requires_grad)
    return tensor


def evaluate(
    case: dict[str, Any],
    law: str,
    parameter: str,
    value: float | torch.Tensor,
    *,
    dtype: torch.dtype,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Return ``(output, objective, parameter_leaf)`` for one production call."""
    if parameter not in PARAMETERS:
        raise ValueError(f"unknown parameter {parameter!r}")
    values = {
        name: _parameter_tensor(name, baseline, dtype, requires_grad=False)
        for name, baseline in BASELINE.items()
    }
    values[parameter] = _parameter_tensor(
        parameter, value, dtype, requires_grad=requires_grad
    )
    shape = case["shape"]
    output, _, _ = bfl_wall_function_3d(
        case["f"],
        case["f"],
        case["solid"],
        nu=values["nu"],
        fluid_boundary_mask=case["fluid_boundary_mask"],
        q_field=case["q_field"],
        y_val=values["y_val"],
        wall_law=law,
        near_mask=case["near"],
        apply_bfl=case["apply_bfl"],
        bfl_wall_mode=case["bfl_wall_mode"],
        wall_activation=1.0,
        wall_shear_activation=values["wall_shear_activation"],
        area_weight=values["area_weight"].expand(shape),
        wall_normals=case["wall_normals"],
    )
    c_x = C19[:, 0].to(device=output.device, dtype=torch.float64).view(19, 1, 1, 1)
    objective = ((output.to(torch.float64) - case["f"].to(torch.float64)) * c_x).sum()
    return output, objective, values[parameter]


def ad_gradient(
    case: dict[str, Any], law: str, parameter: str, *, dtype: torch.dtype
) -> tuple[float, float]:
    _, objective, leaf = evaluate(
        case, law, parameter, BASELINE[parameter], dtype=dtype, requires_grad=True
    )
    gradient = torch.autograd.grad(objective, leaf, allow_unused=True)[0]
    if gradient is None:
        raise RuntimeError(f"no gradient for {parameter}")
    return float(objective.detach()), float(gradient.detach())


def central_difference(
    case: dict[str, Any],
    law: str,
    parameter: str,
    *,
    dtype: torch.dtype,
    rel_step: float,
) -> tuple[float, float, float]:
    base = BASELINE[parameter]
    step = base * rel_step
    with torch.no_grad():
        _, plus, _ = evaluate(
            case, law, parameter, base + step, dtype=dtype, requires_grad=False
        )
        _, minus, _ = evaluate(
            case, law, parameter, base - step, dtype=dtype, requires_grad=False
        )
    derivative = float((plus - minus) / (2.0 * step))
    return float(plus), float(minus), derivative


def _relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(reference), 1.0e-300)


def _flat_gradient_analytic(case: dict[str, Any], parameter: str) -> float:
    """Independent closed form for the flat-wall gradient-law momentum source."""
    n_near = int(case["near"].sum())
    nu = BASELINE["nu"]
    y = BASELINE["y_val"]
    activation = BASELINE["wall_shear_activation"]
    area = BASELINE["area_weight"]
    u = case["u_in"]
    if parameter == "nu":
        return -n_near * u * area * activation / y
    if parameter == "y_val":
        return n_near * nu * u * area * activation / y**2
    if parameter == "wall_shear_activation":
        return -n_near * nu * u * area / y
    if parameter == "area_weight":
        return -n_near * nu * u * activation / y
    raise ValueError(parameter)


def _row(
    *,
    case_name: str,
    law: str,
    dtype_name: str,
    parameter: str,
    objective: float,
    gradient: float,
    fd_same: float,
    fd64: float,
    plus: float,
    minus: float,
    analytic: float | None,
) -> dict[str, Any]:
    reference = fd64
    rel_err = _relative_error(gradient, reference)
    tolerance = TOLERANCE[dtype_name]
    row: dict[str, Any] = {
        "case": case_name,
        "wall_law": law,
        "dtype": dtype_name,
        "parameter": parameter,
        "baseline": BASELINE[parameter],
        "objective_momentum_change_x": objective,
        "grad_ad": gradient,
        "fd_same_dtype": fd_same,
        "fd_fp64_reference": fd64,
        "fd_plus_objective": plus,
        "fd_minus_objective": minus,
        "rel_err_ad_vs_fp64_fd": rel_err,
        "tolerance": tolerance,
        "gradient_nonzero": gradient != 0.0,
        "all_finite": all(
            math.isfinite(value)
            for value in (objective, gradient, fd_same, fd64, plus, minus)
        ),
        "passed": bool(
            gradient != 0.0
            and all(
                math.isfinite(value)
                for value in (objective, gradient, fd_same, fd64, plus, minus)
            )
            and rel_err <= tolerance
        ),
    }
    if analytic is not None:
        row["analytic_grad"] = analytic
        row["rel_err_ad_vs_analytic"] = _relative_error(gradient, analytic)
    return row


def run_probe() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for case_name in CASES:
        case64 = build_case(case_name, torch.float64)
        case32 = build_case(case_name, torch.float32)
        for law in LAWS:
            for parameter in PARAMETERS:
                objective64, gradient64 = ad_gradient(
                    case64, law, parameter, dtype=torch.float64
                )
                plus64, minus64, fd64 = central_difference(
                    case64,
                    law,
                    parameter,
                    dtype=torch.float64,
                    rel_step=FD_REL_STEP,
                )
                objective32, gradient32 = ad_gradient(
                    case32, law, parameter, dtype=torch.float32
                )
                plus32, minus32, fd32 = central_difference(
                    case32,
                    law,
                    parameter,
                    dtype=torch.float32,
                    rel_step=FP32_FD_REL_STEP,
                )
                analytic = (
                    _flat_gradient_analytic(case64, parameter)
                    if case_name == "flat_wall_stress" and law == "gradient"
                    else None
                )
                rows.append(
                    _row(
                        case_name=case_name,
                        law=law,
                        dtype_name="float64",
                        parameter=parameter,
                        objective=objective64,
                        gradient=gradient64,
                        fd_same=fd64,
                        fd64=fd64,
                        plus=plus64,
                        minus=minus64,
                        analytic=analytic,
                    )
                )
                rows.append(
                    _row(
                        case_name=case_name,
                        law=law,
                        dtype_name="float32",
                        parameter=parameter,
                        objective=objective32,
                        gradient=gradient32,
                        fd_same=fd32,
                        fd64=fd64,
                        plus=plus32,
                        minus=minus32,
                        analytic=analytic,
                    )
                )
    summary = {
        "rows": len(rows),
        "passed": sum(bool(row["passed"]) for row in rows),
        "failed": sum(not bool(row["passed"]) for row in rows),
        "max_rel_err_float64": max(
            row["rel_err_ad_vs_fp64_fd"] for row in rows if row["dtype"] == "float64"
        ),
        "max_rel_err_float32": max(
            row["rel_err_ad_vs_fp64_fd"] for row in rows if row["dtype"] == "float32"
        ),
        "max_analytic_rel_err_float64": max(
            row["rel_err_ad_vs_analytic"]
            for row in rows
            if row["dtype"] == "float64" and "rel_err_ad_vs_analytic" in row
        ),
        "max_analytic_rel_err_float32": max(
            row["rel_err_ad_vs_analytic"]
            for row in rows
            if row["dtype"] == "float32" and "rel_err_ad_vs_analytic" in row
        ),
        "max_same_dtype_fp32_fd_rel_err": max(
            _relative_error(row["grad_ad"], row["fd_same_dtype"])
            for row in rows
            if row["dtype"] == "float32"
        ),
    }
    return {
        "schema": SCHEMA,
        "config": {
            "cases": list(CASES),
            "wall_laws": list(LAWS),
            "parameters": list(PARAMETERS),
            "baseline": BASELINE,
            "objective": "streamwise momentum change accumulated in float64",
            "fp64_fd_rel_step": FD_REL_STEP,
            "fp32_same_dtype_fd_rel_step": FP32_FD_REL_STEP,
            "tolerance": TOLERANCE,
            "fp32_reference": "float64 central difference",
        },
        "rows": rows,
        "summary": summary,
    }


def serialize(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    result = run_probe()
    payload = serialize(result)
    if args.check:
        if not args.out.exists():
            raise SystemExit(f"missing result file: {args.out}")
        if args.out.read_text(encoding="utf-8") != payload:
            raise SystemExit(f"result differs from reproduced payload: {args.out}")
        print(json.dumps({"check": "PASS", "rows": len(result["rows"])}))
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    print(json.dumps({"out": str(args.out), **result["summary"]}, sort_keys=True))
    return 0 if result["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
