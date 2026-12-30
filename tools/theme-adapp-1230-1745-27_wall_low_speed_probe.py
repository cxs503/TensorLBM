#!/usr/bin/env python3
"""Low-speed regression probe for broadcastable wall-law field AD.

The scalar reference is intentionally independent of the torch implementation:
it uses Python ``math`` functions, a scaled bracket, and a direct scalar
bisection.  A vectorised legacy path reproduces the pre-fix absolute bracket
and nested-inverse behaviour as a negative control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import torch

from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (
    differentiable_solve_u_tau_field,
)
from tensorlbm.wall_model_les.laws import reichardt_u_plus, spalding_u_plus

SCHEMA = "wall-field-low-speed-v1"
LAWS = ("log", "reichardt", "spalding")
VELOCITIES = (1.0e-12, 1.0e-18, 1.0e-24, 1.0e-30, 1.0e-40, 1.0e-100, 1.0e-300)
BASELINE = {
    "y": 2.0,
    "nu": 1.0e-4,
    "nu_floor": 2.0e-4,
    "kappa": 0.41,
    "b": 5.2,
}
FD_REL_STEP = 1.0e-5
FORWARD_LIMIT = 1.0e-10
GRADIENT_LIMIT = 1.0e-6
LEGACY_ERROR_LIMIT = 1.0e-6
LEGACY_EXTREME_ERROR_LIMIT = 1.0e6
RTOL = 1.0e-12
ATOL = 1.0e-14
ROOT = Path(__file__).resolve().parents[1]
SOLVER_SOURCE = ROOT / "src" / "tensorlbm" / "theme_adapp_1229_2117_11_wall_field_ad.py"


def _relative_error(actual: float, reference: float) -> float:
    if reference == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - reference) / abs(reference)


def _spalding_damping(ku: float) -> float:
    if abs(ku) < 1.0e-3:
        return ku**4 * (
            1.0 / 24.0
            + ku * (1.0 / 120.0 + ku * (1.0 / 720.0 + ku * (1.0 / 5040.0 + ku / 40320.0)))
        )
    return math.exp(ku) - 1.0 - ku - 0.5 * ku * ku - ku**3 / 6.0


def _scalar_spalding_y_plus(u_plus: float, kappa: float, a: float) -> float:
    return u_plus + a * _spalding_damping(kappa * u_plus)


def _scalar_spalding_u_plus(y_plus: float, kappa: float, a: float) -> float:
    if y_plus <= 0.0:
        return 0.0
    # y+(u+) >= u+, so the target itself is a strict upper bracket.  This
    # avoids the fixed [0, 60] absolute resolution of the production inverse.
    lo, hi = 0.0, y_plus
    for _ in range(220):
        mid = 0.5 * (lo + hi)
        if _scalar_spalding_y_plus(mid, kappa, a) < y_plus:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _scalar_law_u_plus(y_plus: float, law: str, kappa: float, b: float) -> float:
    if y_plus <= 0.0:
        return 0.0
    if law == "log":
        return math.log(y_plus) / kappa + b
    if law == "reichardt":
        return math.log1p(kappa * y_plus) / kappa + 7.8 * (
            -math.expm1(-y_plus / 11.0)
            - (y_plus / 11.0) * math.exp(-y_plus / 3.0)
        )
    a = math.exp(-kappa * b)
    return _scalar_spalding_u_plus(y_plus, kappa, a)


def scalar_solve(
    u: float,
    y: float,
    nu: float,
    nu_floor: float,
    kappa: float,
    b: float,
    law: str,
) -> float:
    """Independent FP64 scalar solve using only the Python standard library."""
    values = (u, y, nu, nu_floor, kappa, b)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite scalar input")
    if u < 0.0 or y <= 0.0 or nu <= 0.0 or nu_floor < 0.0 or kappa <= 0.0:
        raise ValueError("invalid scalar input")
    if u == 0.0:
        return 0.0
    nu_eff = max(nu, nu_floor)

    def residual(root: float) -> float:
        return root * _scalar_law_u_plus(y * root / nu_eff, law, kappa, b) - u

    viscous_high = 8.0 * math.sqrt(u * nu_eff / y)
    if law == "log":
        log_limit = nu_eff / y * math.exp(-kappa * b)
        high = max(viscous_high, 2.0 * log_limit, 1.0e-12)
    else:
        high = viscous_high
    if high <= 0.0:
        raise RuntimeError("scalar upper bracket underflowed")
    for _ in range(220):
        if residual(high) >= 0.0:
            break
        high *= 4.0
    else:  # pragma: no cover - defensive
        raise RuntimeError("scalar upper bracket did not expand")

    lo = 0.0
    for _ in range(260):
        mid = 0.5 * (lo + high)
        if residual(mid) < 0.0:
            lo = mid
        else:
            high = mid
    return 0.5 * (lo + high)


def _legacy_law_u_plus(y_plus: torch.Tensor, law: str, kappa: torch.Tensor, b: torch.Tensor):
    if law == "log":
        safe = torch.where(y_plus > 0.0, y_plus, torch.ones_like(y_plus))
        value = torch.log(safe) / kappa + b
        return torch.where(y_plus > 0.0, value, torch.zeros_like(value))
    if law == "reichardt":
        return reichardt_u_plus(y_plus, kappa=kappa)
    a = torch.exp(-kappa * b)
    return spalding_u_plus(y_plus, kappa=kappa, a=a)


def legacy_forward(
    u: torch.Tensor,
    y: torch.Tensor,
    nu: torch.Tensor,
    nu_floor: torch.Tensor,
    kappa: torch.Tensor,
    b: torch.Tensor,
    law: str,
    *,
    iterations: int = 100,
) -> torch.Tensor:
    """Vectorised reproduction of the pre-fix field solver."""
    nu_eff = torch.maximum(nu, nu_floor)

    def residual(root: torch.Tensor) -> torch.Tensor:
        return root * _legacy_law_u_plus(y * root / nu_eff, law, kappa, b) - u

    positive = u > 0.0
    viscous = torch.sqrt(u * nu_eff / y)
    high = torch.maximum(8.0 * viscous, torch.full_like(u, 1.0e-12))
    for _ in range(80):
        need = positive & (residual(high) < 0.0)
        if not bool(need.any()):
            break
        high = torch.where(need, high * 4.0, high)
    lo = torch.zeros_like(u)
    hi = high
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = residual(mid) < 0.0
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    root = 0.5 * (lo + hi)
    root = torch.where(u == 0.0, torch.zeros_like(root), root)
    final_residual = residual(root)
    scale = torch.maximum(u.abs(), torch.full_like(u, ATOL))
    roundoff = 64.0 * torch.finfo(torch.float64).eps * torch.maximum(
        root.abs(), torch.full_like(root, ATOL)
    )
    allowed = RTOL * scale + roundoff
    ratio = final_residual.abs() / allowed
    if bool((~torch.isfinite(ratio) | (ratio > 1.0)).any()):
        raise RuntimeError("legacy residual gate rejected the case")
    return root


def _case_tensors(u: float) -> dict[str, torch.Tensor]:
    values = {"u": u, **BASELINE}
    return {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in values.items()
    }


def _forward(tensors: dict[str, torch.Tensor], law: str) -> torch.Tensor:
    return differentiable_solve_u_tau_field(
        tensors["u"],
        tensors["y"],
        tensors["nu"],
        nu_floor=tensors["nu_floor"],
        law=law,
        kappa=tensors["kappa"],
        b=tensors["b"],
    )


def _gradients(tensors: dict[str, torch.Tensor], law: str) -> dict[str, float]:
    output = _forward(tensors, law)
    names = tuple(tensors)
    values = torch.autograd.grad(output.sum(), tuple(tensors[name] for name in names))
    return {name: float(value) for name, value in zip(names, values)}


def _fd_gradient(law: str, u: float, parameter: str) -> float:
    values = {"u": u, **BASELINE}
    step = abs(values[parameter]) * FD_REL_STEP
    plus = dict(values)
    minus = dict(values)
    plus[parameter] += step
    minus[parameter] -= step
    return (scalar_solve(**plus, law=law) - scalar_solve(**minus, law=law)) / (2.0 * step)


def _comparable_parameters(law: str) -> tuple[str, ...]:
    if law == "log":
        return ("y", "nu_floor", "kappa", "b")
    return ("u", "y", "nu_floor")


def run_probe() -> dict:
    rows = []
    for law in LAWS:
        for u in VELOCITIES:
            tensors = _case_tensors(u)
            actual = float(_forward(tensors, law))
            reference = scalar_solve(u, **BASELINE, law=law)
            legacy_tensors = {name: value.detach() for name, value in tensors.items()}
            legacy = float(legacy_forward(**legacy_tensors, law=law))
            gradients = _gradients(tensors, law)
            fd_rows = {}
            for parameter in _comparable_parameters(law):
                fd = _fd_gradient(law, u, parameter)
                fd_rows[parameter] = {
                    "ad": gradients[parameter],
                    "fd": fd,
                    "relative_error": _relative_error(gradients[parameter], fd),
                }
            rows.append(
                {
                    "law": law,
                    "u": u,
                    "actual": actual,
                    "reference": reference,
                    "forward_relative_error": _relative_error(actual, reference),
                    "legacy": legacy,
                    "legacy_forward_relative_error": _relative_error(legacy, reference),
                    "gradients": gradients,
                    "fd": fd_rows,
                    "max_comparable_gradient_relative_error": max(
                        row["relative_error"] for row in fd_rows.values()
                    ),
                }
            )

    legacy_extreme = [
        row
        for row in rows
        if row["law"] in ("reichardt", "spalding") and row["u"] <= 1.0e-30
    ]
    legacy_defects = sum(
        row["legacy_forward_relative_error"] > LEGACY_ERROR_LIMIT for row in legacy_extreme
    )
    legacy_worst = max(row["legacy_forward_relative_error"] for row in legacy_extreme)

    iteration_failures = {}
    for law in LAWS:
        tensors = _case_tensors(1.0e-30)
        try:
            differentiable_solve_u_tau_field(
                tensors["u"],
                tensors["y"],
                tensors["nu"],
                nu_floor=tensors["nu_floor"],
                law=law,
                kappa=tensors["kappa"],
                b=tensors["b"],
                iterations=1,
            )
        except RuntimeError as exc:
            iteration_failures[law] = {"rejected": True, "message": str(exc)}
        else:
            iteration_failures[law] = {"rejected": False, "message": ""}

    ordinary_equal = {}
    for law in LAWS:
        tensors = _case_tensors(0.03)
        tensors["u"] = torch.tensor([0.03, 0.08], dtype=torch.float64)
        for name in ("y", "nu", "nu_floor", "kappa", "b"):
            tensors[name] = torch.tensor([BASELINE[name], BASELINE[name]], dtype=torch.float64)
        current = _forward(tensors, law)
        legacy = legacy_forward(**tensors, law=law)
        ordinary_equal[law] = torch.equal(current, legacy)

    checks = {
        "forward_all_within_limit": all(
            row["forward_relative_error"] <= FORWARD_LIMIT for row in rows
        ),
        "gradients_all_within_limit": all(
            row["max_comparable_gradient_relative_error"] <= GRADIENT_LIMIT for row in rows
        ),
        "legacy_defects_reproduced": legacy_defects == len(legacy_extreme),
        "legacy_extreme_error_exceeds_limit": legacy_worst > LEGACY_EXTREME_ERROR_LIMIT,
        "one_iteration_fails_closed": all(row["rejected"] for row in iteration_failures.values()),
        "ordinary_forward_bitwise_equal": all(ordinary_equal.values()),
    }
    source = Path(__file__).with_name("theme-adapp-1230-1745-27_wall_low_speed_probe.py")
    return {
        "schema": SCHEMA,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "solver_source_sha256": hashlib.sha256(SOLVER_SOURCE.read_bytes()).hexdigest(),
        "config": {
            "laws": list(LAWS),
            "velocities": list(VELOCITIES),
            "baseline": BASELINE,
            "fd_rel_step": FD_REL_STEP,
            "forward_limit": FORWARD_LIMIT,
            "gradient_limit": GRADIENT_LIMIT,
            "legacy_error_limit": LEGACY_ERROR_LIMIT,
            "legacy_extreme_error_limit": LEGACY_EXTREME_ERROR_LIMIT,
        },
        "rows": rows,
        "summary": {
            "forward_cases": len(rows),
            "max_forward_relative_error": max(row["forward_relative_error"] for row in rows),
            "max_comparable_gradient_relative_error": max(
                row["max_comparable_gradient_relative_error"] for row in rows
            ),
            "legacy_extreme_cases": len(legacy_extreme),
            "legacy_defects_reproduced": legacy_defects,
            "legacy_worst_extreme_relative_error": legacy_worst,
            "ordinary_forward_bitwise_equal": ordinary_equal,
            "iteration_failures": iteration_failures,
            "checks": checks,
            "numerical_gate": "PASS" if all(checks.values()) else "FAIL",
            "independent_verification": "pending",
        },
    }


def serialize(result: dict) -> str:
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"


def check_result(result: dict) -> list[str]:
    errors = []
    if result.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    expected_solver_hash = hashlib.sha256(SOLVER_SOURCE.read_bytes()).hexdigest()
    if result.get("solver_source_sha256") != expected_solver_hash:
        errors.append("solver source hash mismatch")
    summary = result.get("summary", {})
    for name, passed in summary.get("checks", {}).items():
        if passed is not True:
            errors.append(f"check failed: {name}")
    if summary.get("numerical_gate") != "PASS":
        errors.append("numerical gate is not PASS")
    if summary.get("independent_verification") != "pending":
        errors.append("independent verification status changed")
    return errors


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        if args.output is None or not args.output.exists():
            parser.error("--check requires an existing --output")
        result = json.loads(args.output.read_text(encoding="utf-8"))
        errors = check_result(result)
        if errors:
            print("CHECK FAIL: " + "; ".join(errors))
            return 1
        print("CHECK PASS: numerical gate only; independent verification pending")
        return 0
    result = run_probe()
    payload = serialize(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(
        "numerical_gate="
        + result["summary"]["numerical_gate"]
        + f" forward_cases={result['summary']['forward_cases']}"
        + f" max_forward_rel={result['summary']['max_forward_relative_error']:.3e}"
        + f" max_grad_rel={result['summary']['max_comparable_gradient_relative_error']:.3e}"
        + f" legacy_defects={result['summary']['legacy_defects_reproduced']}/{result['summary']['legacy_extreme_cases']}"
    )
    return 0 if result["summary"]["numerical_gate"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
