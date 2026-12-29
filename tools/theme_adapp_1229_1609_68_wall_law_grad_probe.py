"""Differentiability probe for log-law wall-model parameters.

The probe calls the production ``compute_u_tau`` implementation while
temporarily binding its module-level wall-law constants to scalar tensors.
It compares autograd with central differences for the von Kármán constant,
the log-law offset, and an effective-viscosity floor.

Only small synthetic velocity fields are used.  The module-level binding is
process-local and restored in a ``finally`` block; the probe is intended for
single-threaded diagnostic execution, not for use inside a solver hot path.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from typing import Iterator

import torch

from tensorlbm.boundary import wall_function_common as wall_common


SCHEMA = "tensorlbm.wall_law_parameter_grad_probe.v1"
DTYPES = {"fp64": torch.float64, "fp32": torch.float32}
TOLERANCES = {"fp64": 1.0e-6, "fp32": 1.0e-3}
BASELINE = {
    "kappa": 0.41,
    "b_log": 5.0,
    "nu": 1.0e-5,
    "nu_floor_active": 2.0e-5,
    "nu_floor_inactive": 1.0e-6,
}
Y_VAL = 0.5
VELOCITY_SHAPE = (3, 4, 2)
PARAMETERS = ("kappa", "b_log", "nu_floor_active", "nu_floor_inactive")


@contextmanager
def _bound_wall_constants(
    kappa: torch.Tensor,
    b_log: torch.Tensor,
) -> Iterator[None]:
    """Temporarily bind production wall-law constants and always restore them."""
    old_kappa = wall_common._KAPPA
    old_b_log = wall_common._B_LOG
    wall_common._KAPPA = kappa
    wall_common._B_LOG = b_log
    try:
        yield
    finally:
        wall_common._KAPPA = old_kappa
        wall_common._B_LOG = old_b_log


def _scalar(value: float | torch.Tensor, dtype: torch.dtype, requires_grad: bool) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value.detach().to(dtype=dtype).clone()
    else:
        tensor = torch.tensor(float(value), dtype=dtype)
    tensor.requires_grad_(requires_grad)
    return tensor


def _velocity_field(dtype: torch.dtype, *, laminar_only: bool = False) -> torch.Tensor:
    if laminar_only:
        values = torch.linspace(1.0e-4, 8.0e-4, math.prod(VELOCITY_SHAPE), dtype=torch.float64)
    else:
        values = torch.linspace(0.012, 0.08, math.prod(VELOCITY_SHAPE), dtype=torch.float64)
    return values.to(dtype=dtype).reshape(VELOCITY_SHAPE)


def _evaluate(
    parameter: str,
    value: float | torch.Tensor,
    dtype: torch.dtype,
    *,
    requires_grad: bool = False,
    laminar_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean wall shear and the scalar parameter leaf."""
    if parameter not in PARAMETERS:
        raise ValueError(f"unknown parameter {parameter!r}")

    target = _scalar(value, dtype, requires_grad)
    kappa = _scalar(BASELINE["kappa"], dtype, False)
    b_log = _scalar(BASELINE["b_log"], dtype, False)
    nu = _scalar(BASELINE["nu"], dtype, False)
    nu_floor = _scalar(BASELINE["nu_floor_inactive"], dtype, False)

    if parameter == "kappa":
        kappa = target
    elif parameter == "b_log":
        b_log = target
    elif parameter == "nu_floor_active":
        nu_floor = target
    elif parameter == "nu_floor_inactive":
        nu_floor = target

    effective_nu = torch.maximum(nu, nu_floor)
    u_mag = _velocity_field(dtype, laminar_only=laminar_only)
    with _bound_wall_constants(kappa, b_log):
        u_tau = wall_common.compute_u_tau(
            u_mag,
            effective_nu,
            y_val=Y_VAL,
            wall_law="log",
        )
    objective = u_tau.square().mean()
    return objective, target


def _autograd_gradient(
    parameter: str,
    dtype: torch.dtype,
    *,
    laminar_only: bool = False,
) -> tuple[float, float]:
    if parameter not in PARAMETERS:
        raise ValueError(f"unknown parameter {parameter!r}")
    objective, leaf = _evaluate(
        parameter,
        BASELINE[parameter],
        dtype,
        requires_grad=True,
        laminar_only=laminar_only,
    )
    if not objective.requires_grad:
        # A masked-out coefficient is genuinely unused by the production
        # path; represent that as an exact zero derivative.
        return float(objective.detach()), 0.0
    gradient = torch.autograd.grad(objective, leaf, allow_unused=True)[0]
    if gradient is None:
        raise RuntimeError(f"production wall-law path returned no gradient for {parameter}")
    return float(objective.detach()), float(gradient.detach())


def _central_difference(
    parameter: str,
    dtype: torch.dtype,
    *,
    laminar_only: bool = False,
) -> tuple[float, float, float]:
    base = BASELINE[parameter]
    step = base * float(torch.finfo(dtype).eps ** (1.0 / 3.0))
    with torch.no_grad():
        plus, _ = _evaluate(parameter, base + step, dtype, laminar_only=laminar_only)
        minus, _ = _evaluate(parameter, base - step, dtype, laminar_only=laminar_only)
    derivative = float((plus - minus) / (2.0 * step))
    return float(plus), float(minus), derivative


def _relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(actual), abs(reference), 1.0e-300)


def _row(parameter: str, dtype_name: str) -> dict[str, object]:
    dtype = DTYPES[dtype_name]
    objective, gradient = _autograd_gradient(parameter, dtype)
    plus, minus, fd_same = _central_difference(parameter, dtype)
    _, _, fd64 = _central_difference(parameter, torch.float64)
    relative_error = _relative_error(gradient, fd64)
    tolerance = TOLERANCES[dtype_name]
    return {
        "parameter": parameter,
        "dtype": dtype_name,
        "baseline": BASELINE[parameter],
        "objective_mean_tau_w": objective,
        "grad_ad": gradient,
        "fd_same_dtype": fd_same,
        "fd_fp64_reference": fd64,
        "fd_plus_objective": plus,
        "fd_minus_objective": minus,
        "relative_error_ad_vs_fp64_fd": relative_error,
        "tolerance": tolerance,
        "gradient_nonzero": gradient != 0.0,
        "all_finite": all(
            math.isfinite(value)
            for value in (objective, gradient, fd_same, fd64, plus, minus, relative_error)
        ),
        "pass": relative_error <= tolerance,
    }


def run_probe() -> dict[str, object]:
    """Run the predeclared FP64/FP32 parameter sweep."""
    rows = [_row(parameter, dtype_name) for dtype_name in DTYPES for parameter in PARAMETERS]
    inactive = [row for row in rows if row["parameter"] == "nu_floor_inactive"]
    active = [row for row in rows if row["parameter"] != "nu_floor_inactive"]
    summary = {
        "comparisons": len(rows),
        "pass": sum(bool(row["pass"]) for row in rows),
        "fail": sum(not bool(row["pass"]) for row in rows),
        "all_pass": all(bool(row["pass"]) for row in rows),
        "active_parameter_gradients_nonzero": all(bool(row["gradient_nonzero"]) for row in active),
        "inactive_floor_gradients_exactly_zero": all(
            float(row["grad_ad"]) == 0.0 for row in inactive
        ),
        "max_relative_error": max(float(row["relative_error_ad_vs_fp64_fd"]) for row in rows),
    }
    return {
        "schema": SCHEMA,
        "case": {
            "velocity_shape": list(VELOCITY_SHAPE),
            "velocity_min": 0.012,
            "velocity_max": 0.08,
            "y_val": Y_VAL,
            "nu": BASELINE["nu"],
            "wall_law": "log",
            "newton_iterations": 8,
            "objective": "mean(u_tau^2)",
            "effective_nu": "max(nu, nu_floor)",
        },
        "baseline": BASELINE,
        "thresholds": TOLERANCES,
        "rows": rows,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="destination JSON evidence file")
    args = parser.parse_args()
    payload = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = payload["summary"]
    print(
        "wall-law parameter probe: "
        f"pass {summary['pass']}/{summary['comparisons']}; "
        f"max relative error {summary['max_relative_error']:.6e}"
    )


if __name__ == "__main__":
    main()
