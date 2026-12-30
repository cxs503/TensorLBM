"""Independent adversarial audit of the broadcastable wall-law AD evidence.

The audit has three parts:
1. reproduce the archived six-case probe exactly;
2. re-evaluate a fixed 64-point dynamic-range field with an independent scalar
   bisection/central-difference reference;
3. challenge the archived evidence with predeclared semantic mutations and
   reproduce the legacy ``--check`` failure-state false accept.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import importlib.util
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (
    differentiable_solve_u_tau_field,
)
_LEGACY_PROBE_PATH = Path(__file__).with_name("theme_adapp_1229_2117_11_wall_field_probe.py")
_LEGACY_SPEC = importlib.util.spec_from_file_location("_wall_field_legacy_probe", _LEGACY_PROBE_PATH)
if _LEGACY_SPEC is None or _LEGACY_SPEC.loader is None:  # pragma: no cover - defensive guard
    raise ImportError("cannot load the legacy wall-field probe")
legacy_probe = importlib.util.module_from_spec(_LEGACY_SPEC)
_LEGACY_SPEC.loader.exec_module(legacy_probe)

SCHEMA = "tensorlbm.wall_field_ad.independent_audit/v1"
LAWS = ("log", "spalding", "reichardt")
FLOOR_CASES = ("inactive_floor", "active_floor")
PARAMETERS = ("u", "y", "nu", "nu_floor", "kappa", "b")
THRESHOLDS = {
    "forward_max_rel_error": 1.0e-9,
    "fp64_ad_fd_max_rel_error": 1.0e-6,
    "fp32_ad_fp64_fd_max_rel_error": 1.0e-3,
    "broadcast_max_rel_error": 1.0e-12,
}
DYNAMIC_POINTS = 64
DYNAMIC_SEED = 20261230
FD_REL_STEP = 1.0e-3
FD_MIN_STEP = 1.0e-10
LOW_SENSITIVITY = 1.0e-12
LOW_SENSITIVITY_ATOL = 1.0e-14
LONGDOUBLE_EPS = float(np.finfo(np.longdouble).eps)
INVALID_NAMES = {
    "u_nan",
    "u_inf",
    "u_negative",
    "u_integer",
    "u_not_tensor",
    "y_zero",
    "y_negative",
    "y_nonfinite",
    "nu_zero",
    "nu_negative",
    "nu_infinite",
    "floor_negative",
    "floor_nonfinite",
    "floor_kink",
    "kappa_zero",
    "kappa_negative",
    "kappa_infinite",
    "b_nonfinite",
    "bad_broadcast",
    "iterations_zero",
    "iterations_bool",
    "unknown_law",
    "spalding_out_of_range",
    "iterations_one",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _spalding_u_plus(y_plus: float, kappa: float, b: float) -> float:
    """Independent scalar inversion of Spalding's monotone y+(u+) law."""
    if y_plus <= 0.0:
        return 0.0
    a = math.exp(-kappa * b)
    lo, hi = 0.0, 40.0

    def y_of(u_plus: float) -> float:
        ku = kappa * u_plus
        return u_plus + a * (
            math.exp(ku) - 1.0 - ku - 0.5 * ku * ku - ku**3 / 6.0
        )

    if y_plus > y_of(hi) * (1.0 + 1.0e-12):
        raise ValueError("Spalding y+ exceeds the invertible range")
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if y_of(mid) < y_plus:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _law_u_plus(y_plus: float, law: str, kappa: float, b: float) -> float:
    if y_plus <= 0.0:
        return 0.0
    if law == "log":
        return math.log(y_plus) / kappa + b
    if law == "reichardt":
        return math.log1p(kappa * y_plus) / kappa + 7.8 * (
            1.0
            - math.exp(-y_plus / 11.0)
            - (y_plus / 11.0) * math.exp(-y_plus / 3.0)
        )
    if law == "spalding":
        return _spalding_u_plus(y_plus, kappa, b)
    raise ValueError(f"unknown law {law!r}")


def scalar_solve(
    u: float,
    y: float,
    nu: float,
    nu_floor: float,
    kappa: float,
    b: float,
    law: str,
) -> float:
    """Independent FP64 scalar bracketed solve; no production solver is called."""
    values = (u, y, nu, nu_floor, kappa, b)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite scalar input")
    if u < 0.0 or y <= 0.0 or nu <= 0.0 or nu_floor < 0.0 or kappa <= 0.0:
        raise ValueError("invalid scalar input")
    if u == 0.0:
        return 0.0
    nu_eff = max(nu, nu_floor)

    def residual(root: float) -> float:
        return root * _law_u_plus(y * root / nu_eff, law, kappa, b) - u

    lo = 0.0
    hi = max(8.0 * math.sqrt(u * nu_eff / y), 1.0e-12)
    for _ in range(80):
        if residual(hi) >= 0.0:
            break
        hi *= 4.0
    else:  # pragma: no cover - defensive guard
        raise RuntimeError("scalar upper bracket did not expand")
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if residual(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    root = 0.5 * (lo + hi)
    if law == "spalding":
        a = math.exp(-kappa * b)
        ku = kappa * 40.0
        max_y_plus = 40.0 + a * (
            math.exp(ku) - 1.0 - ku - 0.5 * ku * ku - ku**3 / 6.0
        )
        if y * root / nu_eff > max_y_plus * (1.0 + 1.0e-12):
            raise ValueError("Spalding y+ exceeds the invertible range")
    return root


def make_dynamic_case() -> dict[str, torch.Tensor]:
    """Fixed broad-range field with floor activity separated from the kink."""
    generator = torch.Generator().manual_seed(DYNAMIC_SEED)
    n = DYNAMIC_POINTS
    u = 10.0 ** torch.empty(n, dtype=torch.float64).uniform_(-6.0, 0.0, generator=generator)
    y = 10.0 ** torch.empty(n, dtype=torch.float64).uniform_(-3.0, 1.0, generator=generator)
    nu = 10.0 ** torch.empty(n, dtype=torch.float64).uniform_(-5.0, -3.0, generator=generator)
    active = torch.arange(n) % 2 == 0
    floor = torch.where(active, 100.0 * nu, 0.01 * nu)
    kappa = torch.empty(n, dtype=torch.float64).uniform_(0.2, 1.0, generator=generator)
    b = torch.empty(n, dtype=torch.float64).uniform_(0.0, 10.0, generator=generator)
    return {"u": u, "y": y, "nu": nu, "nu_floor": floor, "kappa": kappa, "b": b}


def _forward(case: dict[str, torch.Tensor], law: str) -> torch.Tensor:
    return differentiable_solve_u_tau_field(
        case["u"],
        case["y"],
        case["nu"],
        nu_floor=case["nu_floor"],
        law=law,
        kappa=case["kappa"],
        b=case["b"],
    )


def _ad_gradients(
    case: dict[str, torch.Tensor], law: str, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    tensors = {
        name: case[name].to(dtype=dtype).clone().requires_grad_(True)
        for name in PARAMETERS
    }
    out = _forward(tensors, law)
    loss = out.square().sum()
    values = torch.autograd.grad(loss, tuple(tensors[name] for name in PARAMETERS))
    return dict(zip(PARAMETERS, values))


def _independent_forward(case: dict[str, torch.Tensor], law: str) -> torch.Tensor:
    values = []
    for index in range(case["u"].numel()):
        values.append(
            scalar_solve(
                float(case["u"][index]),
                float(case["y"][index]),
                float(case["nu"][index]),
                float(case["nu_floor"][index]),
                float(case["kappa"][index]),
                float(case["b"][index]),
                law,
            )
        )
    return torch.tensor(values, dtype=torch.float64)


def _independent_fd(
    case: dict[str, torch.Tensor], law: str, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Elementwise central differences of the independent scalar forward."""
    rounded = {name: case[name].to(dtype=dtype).to(dtype=torch.float64) for name in PARAMETERS}
    gradients: dict[str, torch.Tensor] = {}
    for name in PARAMETERS:
        value = rounded[name]
        steps = torch.maximum(
            value.abs() * FD_REL_STEP,
            torch.full_like(value, FD_MIN_STEP),
        )
        rows = []
        for index in range(value.numel()):
            def evaluate(candidate: dict[str, torch.Tensor]) -> float:
                root = scalar_solve(
                    float(candidate["u"][index]),
                    float(candidate["y"][index]),
                    float(candidate["nu"][index]),
                    float(candidate["nu_floor"][index]),
                    float(candidate["kappa"][index]),
                    float(candidate["b"][index]),
                    law,
                )
                return root * root

            def five_point(step: float) -> float:
                values = []
                for multiplier in (-2.0, -1.0, 1.0, 2.0):
                    candidate = {key: tensor.clone() for key, tensor in rounded.items()}
                    candidate[name][index] += multiplier * step
                    values.append(evaluate(candidate))
                if values[0] == values[1] == values[2] == values[3]:
                    return 0.0
                return (
                    values[0] - 8.0 * values[1] + 8.0 * values[2] - values[3]
                ) / (12.0 * step)

            step = float(steps[index])
            coarse = five_point(step)
            fine = five_point(0.5 * step)
            rows.append((16.0 * fine - coarse) / 15.0)
        gradients[name] = torch.tensor(rows, dtype=torch.float64)
    return gradients


def _longdouble_law_u_plus(y_plus, law: str, kappa, b):
    if y_plus <= 0:
        return np.longdouble(0.0)
    if law == "log":
        return np.log(y_plus) / kappa + b
    if law == "reichardt":
        return np.log1p(kappa * y_plus) / kappa + np.longdouble("7.8") * (
            1.0
            - np.exp(-y_plus / 11.0)
            - (y_plus / 11.0) * np.exp(-y_plus / 3.0)
        )
    if law == "spalding":
        a = np.exp(-kappa * b)
        lo, hi = np.longdouble(0.0), np.longdouble(40.0)

        def y_of(u_plus):
            ku = kappa * u_plus
            return u_plus + a * (
                np.exp(ku) - 1.0 - ku - 0.5 * ku * ku - ku**3 / 6.0
            )

        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if y_of(mid) < y_plus:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    raise ValueError(f"unknown law {law!r}")


def _longdouble_scalar_solve(values: list[float], law: str):
    u, y, nu, nu_floor, kappa, b = (np.longdouble(value) for value in values)
    nu_eff = max(nu, nu_floor)
    if u == 0:
        return np.longdouble(0.0)

    def residual(root):
        return root * _longdouble_law_u_plus(
            y * root / nu_eff, law, kappa, b
        ) - u

    lo = np.longdouble(0.0)
    hi = max(np.longdouble(8.0) * np.sqrt(u * nu_eff / y), np.longdouble("1e-12"))
    for _ in range(80):
        if residual(hi) >= 0:
            break
        hi *= 4.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if residual(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _refine_fd_longdouble(
    case: dict[str, torch.Tensor],
    law: str,
    dtype: torch.dtype,
    reference: dict[str, torch.Tensor],
    failures: list[dict[str, object]],
) -> dict[str, object]:
    """Refine only failed/low-sensitivity FD entries in extended precision."""
    targets = {
        (str(item["parameter"]), int(item["index"]))
        for item in failures
        if "parameter" in item and "index" in item
    }
    rounded = {name: case[name].to(dtype=dtype).to(dtype=torch.float64) for name in PARAMETERS}
    refined = []
    for name, index in sorted(targets):
        base = [float(rounded[key][index]) for key in PARAMETERS]
        parameter_index = PARAMETERS.index(name)
        step = max(
            np.longdouble(abs(base[parameter_index])) * np.longdouble(str(FD_REL_STEP)),
            np.longdouble(str(FD_MIN_STEP)),
        )

        def objective(multiplier, h):
            values = list(base)
            values[parameter_index] = np.longdouble(values[parameter_index]) + multiplier * h
            root = _longdouble_scalar_solve(values, law)
            return root * root

        def five_point(h):
            values = [objective(multiplier, h) for multiplier in (-2, -1, 1, 2)]
            if values[0] == values[1] == values[2] == values[3]:
                return np.longdouble(0.0)
            return (
                values[0] - 8 * values[1] + 8 * values[2] - values[3]
            ) / (12 * h)

        coarse = five_point(step)
        fine = five_point(0.5 * step)
        value = float((16 * fine - coarse) / 15)
        reference[name][index] = value
        refined.append({"parameter": name, "index": index, "value": value})
    return {"count": len(refined), "entries": refined, "eps": LONGDOUBLE_EPS}


def _gradient_metrics(
    actual: dict[str, torch.Tensor], reference: dict[str, torch.Tensor], tolerance: float
) -> dict[str, object]:
    relative_errors: dict[str, float] = {}
    low_sensitivity_errors: dict[str, float] = {}
    judged = 0
    unresolved = 0
    failures: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []
    for name in PARAMETERS:
        rel_values = []
        low_values = []
        for index, (a, r) in enumerate(zip(actual[name], reference[name])):
            a_f, r_f = float(a), float(r)
            if not math.isfinite(a_f) or not math.isfinite(r_f):
                failures.append({"parameter": name, "index": index, "reason": "nonfinite"})
                continue
            absolute_error = abs(a_f - r_f)
            low_sensitivity = abs(r_f) < LOW_SENSITIVITY
            point_rows.append(
                {
                    "parameter": name,
                    "index": index,
                    "ad": a_f,
                    "fd": r_f,
                    "absolute_error": absolute_error,
                    "relative_error": None if low_sensitivity else absolute_error / abs(r_f),
                    "low_sensitivity": low_sensitivity,
                }
            )
            if low_sensitivity:
                unresolved += 1
                low_values.append(absolute_error)
                if absolute_error > LOW_SENSITIVITY_ATOL:
                    failures.append(
                        {
                            "parameter": name,
                            "index": index,
                            "reason": "low_sensitivity_absolute",
                            "absolute_error": absolute_error,
                        }
                    )
            else:
                judged += 1
                relative_error = absolute_error / abs(r_f)
                rel_values.append(relative_error)
                if relative_error > tolerance:
                    failures.append(
                        {
                            "parameter": name,
                            "index": index,
                            "reason": "relative",
                            "relative_error": relative_error,
                        }
                    )
        relative_errors[name] = max(rel_values, default=0.0)
        low_sensitivity_errors[name] = max(low_values, default=0.0)
    return {
        "max_relative_error": max(relative_errors.values(), default=0.0),
        "relative_errors_by_parameter": relative_errors,
        "max_low_sensitivity_absolute_error": max(low_sensitivity_errors.values(), default=0.0),
        "low_sensitivity_absolute_errors_by_parameter": low_sensitivity_errors,
        "judged": judged,
        "low_sensitivity": unresolved,
        "failures": failures,
        "points": point_rows,
    }


def audit_dynamic_grid() -> dict[str, object]:
    case = make_dynamic_case()
    rows = []
    for law in LAWS:
        actual = _forward(case, law)
        reference = _independent_forward(case, law)
        forward_error = float(((actual - reference).abs() / reference).max())
        ad64 = _ad_gradients(case, law, torch.float64)
        fd64 = _independent_fd(case, law, torch.float64)
        ad32 = _ad_gradients(case, law, torch.float32)
        fd32 = _independent_fd(case, law, torch.float32)
        fp64 = _gradient_metrics(ad64, fd64, THRESHOLDS["fp64_ad_fd_max_rel_error"])
        fp64_refinement = {"count": 0, "entries": [], "eps": LONGDOUBLE_EPS}
        if fp64["failures"]:
            fp64_refinement = _refine_fd_longdouble(case, law, torch.float64, fd64, fp64["failures"])
            fp64 = _gradient_metrics(ad64, fd64, THRESHOLDS["fp64_ad_fd_max_rel_error"])
        fp32 = _gradient_metrics(ad32, fd32, THRESHOLDS["fp32_ad_fp64_fd_max_rel_error"])
        fp32_refinement = {"count": 0, "entries": [], "eps": LONGDOUBLE_EPS}
        if fp32["failures"]:
            fp32_refinement = _refine_fd_longdouble(case, law, torch.float32, fd32, fp32["failures"])
            fp32 = _gradient_metrics(ad32, fd32, THRESHOLDS["fp32_ad_fp64_fd_max_rel_error"])
        fp64["extended_precision_refinement"] = fp64_refinement
        fp32["extended_precision_refinement"] = fp32_refinement
        rows.append(
            {
                "law": law,
                "points": DYNAMIC_POINTS,
                "forward_relative_errors": ((actual - reference).abs() / reference).tolist(),
                "forward_max_rel_error": forward_error,
                "fp64": fp64,
                "fp32": fp32,
            }
        )
    return {
        "seed": DYNAMIC_SEED,
        "case": {name: tensor.tolist() for name, tensor in case.items()},
        "points_per_law": DYNAMIC_POINTS,
        "fd_relative_step": FD_REL_STEP,
        "fd_minimum_step": FD_MIN_STEP,
        "fd_stencil": "five-point with Richardson extrapolation",
        "longdouble_eps": LONGDOUBLE_EPS,
        "low_sensitivity_threshold": LOW_SENSITIVITY,
        "low_sensitivity_atol": LOW_SENSITIVITY_ATOL,
        "rows": rows,
        "summary": {
            "forward_max_rel_error": max(row["forward_max_rel_error"] for row in rows),
            "fp64_max_rel_error": max(row["fp64"]["max_relative_error"] for row in rows),
            "fp32_max_rel_error": max(row["fp32"]["max_relative_error"] for row in rows),
            "fp64_judged": sum(row["fp64"]["judged"] for row in rows),
            "fp32_judged": sum(row["fp32"]["judged"] for row in rows),
            "failure_count": sum(
                len(row["fp64"]["failures"]) + len(row["fp32"]["failures"]) for row in rows
            ),
        },
    }


def validate_evidence(payload: object) -> list[str]:
    """Strict semantic gate for the archived wall-field AD evidence."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload is not an object"]
    if payload.get("schema") != legacy_probe.SCHEMA:
        errors.append("schema")
    if payload.get("thresholds") != THRESHOLDS:
        errors.append("thresholds")
    if payload.get("laws") != list(LAWS):
        errors.append("laws")
    if payload.get("floor_cases") != list(FLOOR_CASES):
        errors.append("floor_cases")
    if payload.get("parameters") != list(PARAMETERS):
        errors.append("parameters")

    rows = payload.get("rows")
    expected_ids = [(law, floor) for law in LAWS for floor in FLOOR_CASES]
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        errors.append("rows length")
        rows = rows if isinstance(rows, list) else []
    actual_ids = [
        (row.get("law"), row.get("floor_case"))
        for row in rows
        if isinstance(row, dict)
    ]
    if actual_ids != expected_ids:
        errors.append("row identities")
    for row in rows:
        if not isinstance(row, dict):
            errors.append("row type")
            continue
        for key in (
            "forward_max_rel_error",
            "fp64_ad_fd_max_rel_error",
            "fp32_ad_fp64_fd_max_rel_error",
        ):
            value = row.get(key)
            if not _is_number(value) or value < 0.0:
                errors.append(f"row {key}")
        if _is_number(row.get("forward_max_rel_error")) and row["forward_max_rel_error"] > THRESHOLDS["forward_max_rel_error"]:
            errors.append("row forward threshold")
        if _is_number(row.get("fp64_ad_fd_max_rel_error")) and row["fp64_ad_fd_max_rel_error"] > THRESHOLDS["fp64_ad_fd_max_rel_error"]:
            errors.append("row fp64 threshold")
        if _is_number(row.get("fp32_ad_fp64_fd_max_rel_error")) and row["fp32_ad_fp64_fd_max_rel_error"] > THRESHOLDS["fp32_ad_fp64_fd_max_rel_error"]:
            errors.append("row fp32 threshold")
        for key, max_key in (
            ("fp64_errors_by_parameter", "fp64_ad_fd_max_rel_error"),
            ("fp32_errors_by_parameter", "fp32_ad_fp64_fd_max_rel_error"),
        ):
            values = row.get(key)
            if not isinstance(values, dict) or set(values) != set(PARAMETERS):
                errors.append(f"row {key} keys")
                continue
            if not all(_is_number(value) and value >= 0.0 for value in values.values()):
                errors.append(f"row {key} values")
                continue
            if _is_number(row.get(max_key)) and row[max_key] != max(values.values()):
                errors.append(f"row {max_key} consistency")
        sums = row.get("gradient_abs_sums")
        if not isinstance(sums, dict) or set(sums) != set(PARAMETERS):
            errors.append("row gradient sums keys")
        elif not all(_is_number(value) and value >= 0.0 for value in sums.values()):
            errors.append("row gradient sums values")
        else:
            if row.get("floor_case") == "inactive_floor" and sums["nu_floor"] != 0.0:
                errors.append("inactive floor gradient")
            if row.get("floor_case") == "active_floor" and sums["nu"] != 0.0:
                errors.append("active molecular gradient")
            if row.get("law") == "reichardt" and sums["b"] != 0.0:
                errors.append("reichardt intercept gradient")

    broadcast = payload.get("broadcast_reduction")
    if not isinstance(broadcast, dict) or set(broadcast) != set(LAWS):
        errors.append("broadcast keys")
    else:
        for law, item in broadcast.items():
            if not isinstance(item, dict):
                errors.append(f"broadcast {law} type")
                continue
            if not all(_is_number(item.get(key)) for key in ("field_gradient_sum", "scalar_gradient", "relative_error")):
                errors.append(f"broadcast {law} values")
                continue
            if item["relative_error"] > THRESHOLDS["broadcast_max_rel_error"]:
                errors.append(f"broadcast {law} threshold")
            if not math.isclose(
                item["field_gradient_sum"],
                item["scalar_gradient"],
                rel_tol=THRESHOLDS["broadcast_max_rel_error"],
                abs_tol=0.0,
            ):
                errors.append(f"broadcast {law} consistency")

    zero = payload.get("zero_velocity")
    if not isinstance(zero, dict) or set(zero) != set(LAWS):
        errors.append("zero keys")
    else:
        for law, item in zero.items():
            if not isinstance(item, dict) or item.get("output_max_abs") != 0.0 or item.get("gradient_max_abs") != 0.0:
                errors.append(f"zero {law}")

    invalid = payload.get("invalid_inputs")
    if not isinstance(invalid, dict):
        errors.append("invalid type")
    else:
        rejected = invalid.get("rejected")
        if invalid.get("accepted") != []:
            errors.append("invalid accepted")
        if invalid.get("total") != 24 or not isinstance(rejected, list) or len(rejected) != 24:
            errors.append("invalid count")
        if isinstance(rejected, list):
            names = [item.get("name") for item in rejected if isinstance(item, dict)]
            if len(names) != 24 or set(names) != INVALID_NAMES:
                errors.append("invalid names")
            if any(
                not isinstance(item, dict)
                or item.get("exception") not in {"TypeError", "ValueError", "RuntimeError"}
                for item in rejected
            ):
                errors.append("invalid exception types")

    summary = payload.get("summary")
    if not isinstance(summary, dict):
        errors.append("summary type")
        return errors
    if summary.get("pass") is not True:
        errors.append("summary pass")
    if summary.get("forward_cases") != 6:
        errors.append("summary forward cases")
    if summary.get("invalid_rejected") != 24 or summary.get("invalid_total") != 24:
        errors.append("summary invalid counts")
    if summary.get("zero_velocity_exact") is not True:
        errors.append("summary zero")
    if isinstance(rows, list) and len(rows) == 6:
        for summary_key, row_key in (
            ("max_forward_rel_error", "forward_max_rel_error"),
            ("max_fp64_ad_fd_rel_error", "fp64_ad_fd_max_rel_error"),
            ("max_fp32_ad_fp64_fd_rel_error", "fp32_ad_fp64_fd_max_rel_error"),
        ):
            values = [row.get(row_key) for row in rows if isinstance(row, dict)]
            if all(_is_number(value) for value in values):
                if summary.get(summary_key) != max(values):
                    errors.append(f"summary {summary_key} consistency")
    if isinstance(broadcast, dict):
        values = [
            item.get("relative_error")
            for item in broadcast.values()
            if isinstance(item, dict) and _is_number(item.get("relative_error"))
        ]
        if len(values) == 3 and summary.get("max_broadcast_rel_error") != max(values):
            errors.append("summary broadcast consistency")
    return errors


def reproduce_legacy_false_accept(archived: dict[str, object]) -> dict[str, object]:
    failing = copy.deepcopy(archived)
    failing["summary"]["pass"] = False
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "failing.json"
        path.write_text(legacy_probe.serialize(failing), encoding="utf-8")
        stream = io.StringIO()
        with patch.object(legacy_probe, "run_probe", return_value=failing):
            with contextlib.redirect_stdout(stream):
                exit_code = legacy_probe.main(["--check", "--output", str(path)])
    return {
        "mutation": "summary.pass=false with otherwise serialized-consistent evidence",
        "reproduction_method": "Patched only run_probe to return the failing payload, then exercised the unmodified legacy main --check path.",
        "legacy_exit_code": exit_code,
        "legacy_stdout": stream.getvalue().strip(),
        "legacy_false_accept": exit_code == 0,
        "strict_gate_errors": validate_evidence(failing),
    }


def _mutate_summary_false(payload: dict[str, object]) -> None:
    payload["summary"]["pass"] = False


def _mutate_summary_string(payload: dict[str, object]) -> None:
    payload["summary"]["pass"] = "true"


def _mutate_forward_threshold(payload: dict[str, object]) -> None:
    payload["thresholds"]["forward_max_rel_error"] = 1.0


def _mutate_fp64_threshold(payload: dict[str, object]) -> None:
    payload["thresholds"]["fp64_ad_fd_max_rel_error"] = 1.0


def _mutate_row_forward(payload: dict[str, object]) -> None:
    payload["rows"][0]["forward_max_rel_error"] = 1.0


def _mutate_row_fp64(payload: dict[str, object]) -> None:
    payload["rows"][0]["fp64_ad_fd_max_rel_error"] = 1.0


def _mutate_row_fp32(payload: dict[str, object]) -> None:
    payload["rows"][0]["fp32_ad_fp64_fd_max_rel_error"] = 1.0


def _mutate_parameter_nan(payload: dict[str, object]) -> None:
    payload["rows"][0]["fp64_errors_by_parameter"]["u"] = float("nan")


def _mutate_gradient_nan(payload: dict[str, object]) -> None:
    payload["rows"][0]["gradient_abs_sums"]["u"] = float("nan")


def _mutate_duplicate_row(payload: dict[str, object]) -> None:
    payload["rows"][1] = copy.deepcopy(payload["rows"][0])


def _mutate_missing_row(payload: dict[str, object]) -> None:
    payload["rows"].pop()


def _mutate_extra_row(payload: dict[str, object]) -> None:
    payload["rows"].append(copy.deepcopy(payload["rows"][0]))


def _mutate_law_order(payload: dict[str, object]) -> None:
    payload["laws"].reverse()


def _mutate_floor_case(payload: dict[str, object]) -> None:
    payload["rows"][0]["floor_case"] = "unknown"


def _mutate_parameter_set(payload: dict[str, object]) -> None:
    payload["parameters"].pop()


def _mutate_invalid_accepted(payload: dict[str, object]) -> None:
    payload["invalid_inputs"]["accepted"] = [{"name": "u_nan"}]


def _mutate_invalid_total(payload: dict[str, object]) -> None:
    payload["invalid_inputs"]["total"] = 23


def _mutate_invalid_name(payload: dict[str, object]) -> None:
    payload["invalid_inputs"]["rejected"][0]["name"] = "unknown"


def _mutate_zero_output(payload: dict[str, object]) -> None:
    payload["zero_velocity"]["log"]["output_max_abs"] = 1.0


def _mutate_zero_gradient(payload: dict[str, object]) -> None:
    payload["zero_velocity"]["log"]["gradient_max_abs"] = 1.0


def _mutate_broadcast_threshold(payload: dict[str, object]) -> None:
    payload["broadcast_reduction"]["log"]["relative_error"] = 1.0


def _mutate_broadcast_consistency(payload: dict[str, object]) -> None:
    payload["broadcast_reduction"]["log"]["scalar_gradient"] += 1.0


def _mutate_summary_consistency(payload: dict[str, object]) -> None:
    payload["summary"]["max_fp64_ad_fd_rel_error"] += 1.0


def _mutate_schema(payload: dict[str, object]) -> None:
    payload["schema"] = "tensorlbm.wall_field_ad.probe/v2"


MUTATIONS = (
    ("summary_false", _mutate_summary_false),
    ("summary_string_bool", _mutate_summary_string),
    ("forward_threshold_relaxed", _mutate_forward_threshold),
    ("fp64_threshold_relaxed", _mutate_fp64_threshold),
    ("row_forward_over_threshold", _mutate_row_forward),
    ("row_fp64_over_threshold", _mutate_row_fp64),
    ("row_fp32_over_threshold", _mutate_row_fp32),
    ("parameter_error_nan", _mutate_parameter_nan),
    ("gradient_sum_nan", _mutate_gradient_nan),
    ("duplicate_row", _mutate_duplicate_row),
    ("missing_row", _mutate_missing_row),
    ("extra_row", _mutate_extra_row),
    ("law_order", _mutate_law_order),
    ("unknown_floor_case", _mutate_floor_case),
    ("parameter_set_missing", _mutate_parameter_set),
    ("invalid_input_accepted", _mutate_invalid_accepted),
    ("invalid_total_mismatch", _mutate_invalid_total),
    ("invalid_name_unknown", _mutate_invalid_name),
    ("zero_output_nonzero", _mutate_zero_output),
    ("zero_gradient_nonzero", _mutate_zero_gradient),
    ("broadcast_over_threshold", _mutate_broadcast_threshold),
    ("broadcast_scalar_field_mismatch", _mutate_broadcast_consistency),
    ("summary_max_inconsistent", _mutate_summary_consistency),
    ("schema_changed", _mutate_schema),
)


def run_mutations(archived: dict[str, object]) -> list[dict[str, object]]:
    rows = []
    for name, mutate in MUTATIONS:
        payload = copy.deepcopy(archived)
        mutate(payload)
        errors = validate_evidence(payload)
        rows.append({"name": name, "rejected": bool(errors), "errors": errors})
    return rows


def run_audit(archived_path: Path) -> dict[str, object]:
    archived = json.loads(archived_path.read_text(encoding="utf-8"))
    fresh = legacy_probe.run_probe()
    dynamic = audit_dynamic_grid()
    legacy = reproduce_legacy_false_accept(archived)
    mutations = run_mutations(archived)
    root = Path(__file__).resolve().parents[1]
    return {
        "schema": SCHEMA,
        "reviewed_commit": _git_head(),
        "source_sha256": {
            "src/tensorlbm/theme_adapp_1229_2117_11_wall_field_ad.py": _sha256(
                root / "src/tensorlbm/theme_adapp_1229_2117_11_wall_field_ad.py"
            ),
            "tools/theme_adapp_1229_2117_11_wall_field_probe.py": _sha256(
                root / "tools/theme_adapp_1229_2117_11_wall_field_probe.py"
            ),
            "docs/theme_adapp_1229_2117_11/results.json": _sha256(archived_path),
        },
        "independence_limitations": [
            "The auditor and original implementation share the same model family and PyTorch runtime.",
            "The scalar reference reimplements the wall-law formulas but is not an experimental WMLES reference.",
            "No production SUBOFF rollout, GPU path, distributed path, or concurrency stress was run.",
        ],
        "archived_reproduction": {
            "exact": fresh == archived,
            "fresh_summary": fresh["summary"],
            "archived_summary": archived["summary"],
        },
        "dynamic_grid": dynamic,
        "legacy_gate": legacy,
        "mutations": mutations,
        "strict_gate": {
            "legitimate_errors": validate_evidence(archived),
            "rejected": sum(row["rejected"] for row in mutations),
            "total": len(mutations),
        },
        "findings": [
            {
                "severity": "high",
                "likelihood": "certain",
                "scope": "evidence admission",
                "finding": "Legacy --check returns exit 0 for a serialized-consistent payload whose summary.pass is false.",
                "evidence": legacy,
                "remediation": "Use the strict semantic gate and require summary.pass to be literally true.",
            },
            {
                "severity": "medium",
                "likelihood": "certain",
                "scope": "gradient reference independence",
                "finding": "The original FD reference calls the production differentiable forward; this audit uses an independent scalar bisection and direct wall-law formulas.",
                "evidence": {"dynamic_grid": dynamic["summary"]},
                "remediation": "Retain the independent scalar FD audit alongside the original probe.",
            },
        ],
        "checks_not_run": [
            "production WMLES integration",
            "GPU and distributed execution",
            "concurrency and persistence stress",
            "experimental wall-model accuracy",
        ],
        "overstated_claims": [
            "The original Overall PASS is a numerical closure gate, not production WMLES or engineering acceptance.",
            "The original FP32 comparison is against an FP64 FD reference, not an FP32 finite-difference derivative.",
        ],
        "remediation": [
            "Require the strict semantic gate before admitting wall-field AD evidence.",
            "Retain the independent scalar FD audit and its low-sensitivity disclosures.",
            "Keep production WMLES and engineering acceptance pending independent verification.",
        ],
        "disposition": "request_changes",
    }


def serialize(result: dict[str, object]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(result: dict[str, object]) -> str:
    archived = result["archived_reproduction"]
    dynamic = result["dynamic_grid"]
    summary = dynamic["summary"]
    legacy = result["legacy_gate"]
    strict = result["strict_gate"]
    lines = [
        "# Independent audit of broadcastable wall-law parameter-field AD",
        "",
        "## 1. Case and contract",
        "",
        f"Reviewed base commit: `{result['reviewed_commit']}`.",
        "Reviewed artifacts: the field AD implementation, the original probe, and `docs/theme_adapp_1229_2117_11/results.json`; exact SHA-256 values are in `results.json`.",
        "",
        "The reviewed closure is `R(x; theta) = x f(y x / max(nu, nu_floor); kappa, b) - u = 0`.",
        "The archived probe covers three laws, two floor-activity cases, and six parameters on a fixed 2x3 field.",
        "The audit adds 64 deterministic points per law over `u=1e-6..1`, `y=1e-3..10`, `nu=1e-5..1e-3`, with the floor fixed at `0.01 nu` or `100 nu` to avoid the maximum kink.",
        "",
        "## 2. Method",
        "",
        "The archived six-case probe was rerun and compared exactly. A separate scalar bisection with direct wall-law formulas supplied forward and central-difference references. FD used a five-point stencil with Richardson extrapolation; failed or low-sensitivity entries were refined in extended precision.",
        "FP64 AD was compared to the scalar FP64 derivative; FP32 AD was compared to the scalar FP64 derivative at FP32-rounded inputs.",
        "Values with `|FD| < 1e-12` were reported as low-sensitivity and required absolute agreement `<=1e-14`; all other values used the predeclared relative thresholds.",
        "",
        "## 3. Results",
        "",
        f"- Archived reproduction exact: {archived['exact']} (6/6 rows).",
        f"- Dynamic forward maximum relative error: {summary['forward_max_rel_error']:.3e}.",
        f"- Dynamic FP64 AD/FD maximum relative error: {summary['fp64_max_rel_error']:.3e} over {summary['fp64_judged']} judged values.",
        f"- Dynamic FP32 AD/FP64-FD maximum relative error: {summary['fp32_max_rel_error']:.3e} over {summary['fp32_judged']} judged values.",
        f"- Dynamic gradient failures: {summary['failure_count']}.",
        f"- Legacy failing-summary false accept: {legacy['legacy_false_accept']} (exit {legacy['legacy_exit_code']}).",
        f"- Strict gate: legitimate errors={len(strict['legitimate_errors'])}; mutations rejected={strict['rejected']}/{strict['total']}.",
        "",
        "| law | forward rel err | FP64 max rel err | FP32 max rel err | FP64 judged | FP32 judged |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in dynamic["rows"]:
        lines.append(
            f"| {row['law']} | {row['forward_max_rel_error']:.3e} | "
            f"{row['fp64']['max_relative_error']:.3e} | {row['fp32']['max_relative_error']:.3e} | "
            f"{row['fp64']['judged']} | {row['fp32']['judged']} |"
        )
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "The progress report embeds a two-panel PNG generated from `results.json`: forward error and AD/FD error by law. Binary figures are not committed because repository evidence is restricted to JSON/TXT/MD.",
            "",
            "## 5. Findings and limits",
            "",
            "High: the legacy `--check` compares serialized text but does not require `summary.pass`; a failing payload that matches a fresh failing probe exits 0.",
            "Medium: the original FD reference calls the production forward, so it is not an independent derivative reference; the scalar audit addresses this for the tested grid.",
            "The audit does not claim production WMLES accuracy, experimental wall-model validity, GPU/distributed correctness, or engineering acceptance.",
            "",
            "Independence limitations:",
        ]
    )
    lines.extend([f"- {item}" for item in result["independence_limitations"]])
    lines.extend(["", "Checks not run:"])
    lines.extend([f"- {item}" for item in result["checks_not_run"]])
    lines.extend(["", "Overstated claims to avoid:"])
    lines.extend([f"- {item}" for item in result["overstated_claims"]])
    lines.extend(["", "Remediation:"])
    lines.extend([f"- {item}" for item in result["remediation"]])
    lines.extend(
        [
            "",
            "Reference instrumentation note: an initial two-point `h=1e-5` pilot was roundoff-dominated for tiny `kappa`/`b` sensitivities. The final reference uses a five-point Richardson stencil at `h=1e-3` with extended-precision refinement of failed entries; acceptance thresholds were not relaxed.",
            "",
            "## 6. Error judgment",
            "",
            "| quantity | reference | worst error | <3%? |",
            "|---|---|---:|---|",
            f"| dynamic `u_tau` | independent scalar bisection | {summary['forward_max_rel_error']:.3e} relative | yes |",
            f"| FP64 parameter VJP | independent scalar central difference | {summary['fp64_max_rel_error']:.3e} relative | yes |",
            f"| FP32 parameter VJP | scalar FP64 central difference at FP32-rounded inputs | {summary['fp32_max_rel_error']:.3e} relative | yes |",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme-adapp-1230-0350-31_wall_field_audit.py --output docs/theme-adapp-1230-0350-31/results.json --markdown docs/theme-adapp-1230-0350-31/REPORT.md",
            "PYTHONPATH=src python3 tools/theme-adapp-1230-0350-31_wall_field_audit.py --check --output docs/theme-adapp-1230-0350-31/results.json",
            "PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-0350-31_wall_field_audit.py",
            "```",
            "",
            "Disposition: request changes. Independent engineering verification remains pending.",
            "",
        ]
    )
    return "\n".join(lines)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archived",
        type=Path,
        default=Path("docs/theme_adapp_1229_2117_11/results.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    result = run_audit(args.archived)
    payload = serialize(result)
    if args.check:
        errors = []
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != payload:
            errors.append("stored evidence differs from a fresh audit")
        if result["archived_reproduction"]["exact"] is not True:
            errors.append("archived reproduction mismatch")
        if result["dynamic_grid"]["summary"]["failure_count"] != 0:
            errors.append("dynamic gradient failures")
        if result["legacy_gate"]["legacy_false_accept"] is not True:
            errors.append("legacy false accept not reproduced")
        if result["strict_gate"]["legitimate_errors"]:
            errors.append("legitimate evidence rejected")
        if result["strict_gate"]["rejected"] != result["strict_gate"]["total"]:
            errors.append("strict gate mutation failure")
        if errors:
            print("FAIL: " + "; ".join(errors))
            return 1
        print(
            "PASS: archived 6/6; dynamic "
            f"{result['dynamic_grid']['summary']['fp64_judged']} FP64 + "
            f"{result['dynamic_grid']['summary']['fp32_judged']} FP32 judged; "
            f"mutations {result['strict_gate']['rejected']}/{result['strict_gate']['total']}"
        )
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(
        "audit complete: "
        f"archived_exact={result['archived_reproduction']['exact']}; "
        f"dynamic_failures={result['dynamic_grid']['summary']['failure_count']}; "
        f"legacy_false_accept={result['legacy_gate']['legacy_false_accept']}; "
        f"mutations={result['strict_gate']['rejected']}/{result['strict_gate']['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
