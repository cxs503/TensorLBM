#!/usr/bin/env python3
"""Independent adversarial audit of the merged WMLES implicit u_tau change.

Scope
-----
The reviewed change touched the production friction-velocity inversion
``tensorlbm.wall_model_les.laws.solve_u_tau`` in two ways:

1. the bisection lower bound became ``0`` for the pure log law (it used to be
   the viscous-sublayer estimate ``sqrt(u nu / y)`` for every law);
2. the returned root is forced to ``0`` where the tangential velocity is
   exactly ``0``.

It also added a custom-backward probe, ``differentiable_solve_u_tau``, which
reuses the production forward solve and differentiates the root implicitly.

This script (a) re-derives every published number of that work from its frozen
evidence file, (b) re-implements the pre-change solver to measure the
production regression surface, and (c) probes failure modes outside the
reviewed scope: zero and near-zero velocity, the two gradient directions the
published table never exercised, invalid coefficients, the public iteration
knob, and extreme ``y+``.

Every number in the rendered Markdown comes from the computed dictionary; no
value is typed by hand.

Outputs
-------
``docs/theme_adapp_1229_1809_62/audit.json``, ``table.md`` and ``REVIEW.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.theme_adapp_1229_1732_31_implicit_wall_ad import (  # noqa: E402
    differentiable_solve_u_tau,
)
from tensorlbm.wall_model_les.laws import (  # noqa: E402
    law_u_plus,
    solve_u_tau,
    spalding_u_plus,
    spalding_y_plus,
)

FROZEN = ROOT / "docs" / "theme_adapp_1229_1732_31" / "results.json"
OUT_DIR = ROOT / "docs" / "theme_adapp_1229_1809_62"

LAWS = ("log", "spalding", "reichardt")
DTYPES = (("fp64", torch.float64), ("fp32", torch.float32))
KAPPA = 0.41
B = 5.2
GRID_U = (
    0.0,
    1.0e-12,
    1.0e-6,
    1.0e-4,
    1.0e-3,
    3.0e-3,
    1.0e-2,
    3.0e-2,
    8.0e-2,
    0.15,
    0.5,
    2.0,
)
GRID_Y = (0.05, 0.5, 1.5)
GRID_NU = (1.0e-4, 1.0e-3)
MATERIAL_TOL = 1.0e-9
NEW_DIRECTION_TOL = {"fp64": 1.0e-6, "fp32": 1.0e-3}
LOG_REGION_Y_PLUS = 30.0
FD_SCAN_SCALES = (1.0e-2, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-8)
SCAN_ROWS = (
    ("log", "inactive_floor", "kappa"),
    ("log", "active_floor", "kappa"),
    ("spalding", "inactive_floor", "kappa"),
    ("spalding", "active_floor", "b"),
    ("reichardt", "inactive_floor", "nu"),
    ("reichardt", "active_floor", "kappa"),
)
FP32_LOCATION_PARAMETERS = ("kappa", "nu")


def _f64(value):
    return torch.as_tensor(value, dtype=torch.float64)


def _tolist(tensor):
    return [float(x) for x in torch.as_tensor(tensor).reshape(-1)]


def _relative_error(actual, reference):
    if reference == 0.0:
        return 0.0 if actual == 0.0 else float("inf")
    return abs(actual - reference) / abs(reference)


def legacy_solve_u_tau(u, y, nu, *, law, kappa=KAPPA, b=B, iterations=80):
    """Pre-change solver: viscous lower bound for every law, no zero clamp."""
    u = _f64(u).abs()
    low = torch.sqrt(torch.clamp(u * nu / y, min=1.0e-24))
    high = 8.0 * low + 1.0e-12

    def residual(x):
        return x * law_u_plus(y * x / nu, law=law, kappa=kappa, b=b) - u

    for _ in range(40):
        need = residual(high) < 0.0
        if not bool(need.any()):
            break
        high = torch.where(need, high * 4.0, high)
    lo = low
    hi = high
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = residual(mid) < 0.0
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return 0.5 * (lo + hi), low, high


def root_residual(root, u, y, nu, *, law, kappa=KAPPA, b=B):
    """Model residual ``x f(y x / nu) - |u|`` at a candidate root."""
    return root * law_u_plus(y * root / nu, law=law, kappa=kappa, b=b) - _f64(u).abs()


def _nu_eff(base):
    return max(float(base["nu"]), float(base["nu_floor"]))


def _production(base, law, u_vec, iterations=80):
    return solve_u_tau(
        u_vec,
        float(base["y"]),
        _nu_eff(base),
        law=law,
        kappa=float(base["kappa"]),
        b=float(base["b"]),
        iterations=iterations,
    )


def audit_claims(frozen):
    """Recompute every published forward, gradient and bracket number."""
    plan = frozen["experiment_plan"]
    fixed = plan["fixed_variables"]
    baselines = fixed["baselines"]
    u = _f64(fixed["u"])
    weights = _f64(fixed["objective_weights"])
    fd_scale = float(plan["fd_step_scale"])
    thresholds = plan["thresholds"]
    dtype_of = dict(DTYPES)

    def objective(base, law):
        return float((_production(base, law, u).square() * weights).sum())

    fd_cache = {}

    def fd_reference(law, base_name, parameter):
        key = (law, base_name, parameter)
        if key not in fd_cache:
            base = baselines[base_name]
            value = float(base[parameter])
            step = abs(value) * fd_scale

            def evaluate(candidate):
                changed = dict(base)
                changed[parameter] = candidate
                return objective(changed, law)

            fd_cache[key] = (evaluate(value + step) - evaluate(value - step)) / (2.0 * step)
        return fd_cache[key]

    def ad_gradient(law, base, parameter, dtype):
        tensors = {
            name: torch.tensor(value, dtype=dtype, requires_grad=True)
            for name, value in base.items()
        }
        out = differentiable_solve_u_tau(
            u.to(dtype=dtype),
            tensors["y"],
            tensors["nu"],
            nu_floor=tensors["nu_floor"],
            law=law,
            kappa=tensors["kappa"],
            b=tensors["b"],
        )
        loss = (out.square() * weights.to(dtype=dtype)).sum()
        return float(torch.autograd.grad(loss, tensors[parameter])[0])

    forward_rows = []
    for row in frozen["forward_rows"]:
        base = baselines[row["baseline"]]
        dtype = dtype_of[row["dtype"]]
        u_dtype = u.to(dtype=dtype)
        actual = differentiable_solve_u_tau(
            u_dtype,
            base["y"],
            base["nu"],
            nu_floor=base["nu_floor"],
            law=row["law"],
            kappa=base["kappa"],
            b=base["b"],
        )
        expected = _production(base, row["law"], u_dtype.to(torch.float64)).to(dtype=dtype)
        residual = root_residual(
            _f64(actual),
            u_dtype.to(torch.float64),
            float(base["y"]),
            _nu_eff(base),
            law=row["law"],
            kappa=float(base["kappa"]),
            b=float(base["b"]),
        )
        forward_rows.append(
            {
                "law": row["law"],
                "dtype": row["dtype"],
                "baseline": row["baseline"],
                "actual_matches_stored": _tolist(actual) == row["actual"],
                "expected_matches_stored": _tolist(expected) == row["expected"],
                "bitwise_equal_recomputed": bool(torch.equal(actual, expected)),
                "bitwise_equal_stored": bool(row["bitwise_equal"]),
                "max_abs_residual": float(residual.abs().max()),
            }
        )

    gradient_rows = []
    for row in frozen["gradient_rows"]:
        base = baselines[row["baseline"]]
        dtype = dtype_of[row["dtype"]]
        ad = ad_gradient(row["law"], base, row["parameter"], dtype)
        fd = fd_reference(row["law"], row["baseline"], row["parameter"])
        rel = _relative_error(ad, fd)
        tolerance = thresholds[row["dtype"]]
        if row["expected_zero"]:
            passed = ad == 0.0 and fd == 0.0
        else:
            passed = rel <= tolerance and ad != 0.0
        gradient_rows.append(
            {
                "law": row["law"],
                "dtype": row["dtype"],
                "baseline": row["baseline"],
                "parameter": row["parameter"],
                "expected_zero": bool(row["expected_zero"]),
                "grad_ad_stored": row["grad_ad"],
                "grad_ad_recomputed": ad,
                "abs_diff_ad": abs(ad - row["grad_ad"]),
                "grad_fd_stored": row["grad_fd_fp64"],
                "grad_fd_recomputed": fd,
                "abs_diff_fd": abs(fd - row["grad_fd_fp64"]),
                "relative_error_stored": row["relative_error"],
                "relative_error_recomputed": rel,
                "tolerance": tolerance,
                "pass_stored": bool(row["pass"]),
                "pass_recomputed": bool(passed),
            }
        )

    bracket = frozen["bracket_regression"]
    base = baselines["inactive_floor"]
    y = float(base["y"])
    nu = float(base["nu"])
    kappa = float(base["kappa"])
    b = float(base["b"])
    u_b = _f64(bracket["u"])
    legacy_root, _low, _high = legacy_solve_u_tau(u_b, y, nu, law="log", kappa=kappa, b=b)
    fixed_root = solve_u_tau(u_b, y, nu, law="log", kappa=kappa, b=b)
    viscous = torch.sqrt(u_b * nu / y)
    legacy_res = root_residual(legacy_root, u_b, y, nu, law="log", kappa=kappa, b=b)
    fixed_res = root_residual(fixed_root, u_b, y, nu, law="log", kappa=kappa, b=b)
    endpoint = torch.isclose(legacy_root, viscous, rtol=0.0, atol=0.0)
    bracket_check = {
        "legacy_root_matches_stored": _tolist(legacy_root) == bracket["legacy_root"],
        "fixed_root_matches_stored": _tolist(fixed_root) == bracket["fixed_root"],
        "legacy_residual_matches_stored": _tolist(legacy_res) == bracket["legacy_residual"],
        "fixed_residual_matches_stored": _tolist(fixed_res) == bracket["fixed_residual"],
        "legacy_max_abs_residual_recomputed": float(legacy_res.abs().max()),
        "legacy_max_abs_residual_stored": bracket["legacy_max_abs_residual"],
        "fixed_max_abs_residual_recomputed": float(fixed_res.abs().max()),
        "fixed_max_abs_residual_stored": bracket["fixed_max_abs_residual"],
        "legacy_endpoint_count_recomputed": int(endpoint.sum()),
        "legacy_endpoint_count_stored": bracket["legacy_endpoint_count"],
    }

    nonzero = [r for r in gradient_rows if not r["expected_zero"]]
    return {
        "forward": {
            "rows": len(forward_rows),
            "actual_matches": sum(r["actual_matches_stored"] for r in forward_rows),
            "expected_matches": sum(r["expected_matches_stored"] for r in forward_rows),
            "bitwise_equal_recomputed": sum(r["bitwise_equal_recomputed"] for r in forward_rows),
            "bitwise_equal_stored": sum(r["bitwise_equal_stored"] for r in forward_rows),
            "max_abs_residual": max(r["max_abs_residual"] for r in forward_rows),
            "max_abs_residual_fp64": max(
                r["max_abs_residual"] for r in forward_rows if r["dtype"] == "fp64"
            ),
            "max_abs_residual_fp32": max(
                r["max_abs_residual"] for r in forward_rows if r["dtype"] == "fp32"
            ),
            "rows_detail": forward_rows,
        },
        "gradient": {
            "rows": len(gradient_rows),
            "expected_zero_rows": len(gradient_rows) - len(nonzero),
            "nonzero_rows": len(nonzero),
            "pass_stored": sum(r["pass_stored"] for r in gradient_rows),
            "pass_recomputed": sum(r["pass_recomputed"] for r in gradient_rows),
            "max_abs_diff_ad": max(r["abs_diff_ad"] for r in gradient_rows),
            "max_abs_diff_fd": max(r["abs_diff_fd"] for r in gradient_rows),
            "max_relative_error_fp64": max(
                r["relative_error_recomputed"] for r in nonzero if r["dtype"] == "fp64"
            ),
            "max_relative_error_fp32": max(
                r["relative_error_recomputed"] for r in nonzero if r["dtype"] == "fp32"
            ),
            "max_relative_error_fp64_stored": max(
                r["relative_error_stored"] for r in nonzero if r["dtype"] == "fp64"
            ),
            "max_relative_error_fp32_stored": max(
                r["relative_error_stored"] for r in nonzero if r["dtype"] == "fp32"
            ),
            "rows_detail": gradient_rows,
        },
        "bracket_negative_control": bracket_check,
    }


def audit_regression_matrix():
    """Old versus new production solver on a fixed (u, y, nu, law) grid."""
    rows = []
    for law in LAWS:
        for y in GRID_Y:
            for nu in GRID_NU:
                u_vec = _f64(list(GRID_U))
                new_root = solve_u_tau(u_vec, y, nu, law=law, kappa=KAPPA, b=B)
                legacy_root, low, high = legacy_solve_u_tau(u_vec, y, nu, law=law, kappa=KAPPA, b=B)
                new_res = root_residual(new_root, u_vec, y, nu, law=law)
                legacy_res = root_residual(legacy_root, u_vec, y, nu, law=law)
                endpoint = (legacy_root <= low * (1.0 + 1.0e-9)) | (
                    legacy_root >= high * (1.0 - 1.0e-9)
                )
                for index, u_value in enumerate(GRID_U):
                    new = float(new_root[index])
                    leg = float(legacy_root[index])
                    scale = max(abs(new), abs(leg), 1.0e-300)
                    rel = abs(new - leg) / scale
                    bitwise = new != leg
                    material = rel > MATERIAL_TOL
                    if u_value == 0.0:
                        classification = "zero_velocity_clamp"
                    elif material and bool(endpoint[index]):
                        classification = "legacy_endpoint_collapse"
                    elif material:
                        classification = "other_material_change"
                    elif bitwise:
                        classification = "sub_tolerance_bisection_path"
                    else:
                        classification = "identical"
                    rows.append(
                        {
                            "law": law,
                            "u": u_value,
                            "y": y,
                            "nu": nu,
                            "root_new": new,
                            "root_legacy": leg,
                            "y_plus_new": y * new / nu,
                            "residual_new": float(new_res[index]),
                            "residual_legacy": float(legacy_res[index]),
                            "legacy_endpoint": bool(endpoint[index]),
                            "bitwise_differs": bitwise,
                            "material_change": material,
                            "rel_diff": rel,
                            "classification": classification,
                        }
                    )
    summary = {}
    for law in LAWS:
        selected = [row for row in rows if row["law"] == law]
        material = [row for row in selected if row["material_change"]]
        nonzero_material = [row for row in material if row["u"] != 0.0]
        classes = {}
        for row in selected:
            classes[row["classification"]] = classes.get(row["classification"], 0) + 1
        summary[law] = {
            "points": len(selected),
            "bitwise_differs": sum(row["bitwise_differs"] for row in selected),
            "material_changes": len(material),
            "material_nonzero_u": len(nonzero_material),
            "material_nonzero_endpoint": sum(row["legacy_endpoint"] for row in nonzero_material),
            "material_nonzero_other": sum(
                not row["legacy_endpoint"] for row in nonzero_material
            ),
            "classes": classes,
            "max_rel_diff_material": max((row["rel_diff"] for row in material), default=0.0),
            "material_y_plus_min": min((row["y_plus_new"] for row in material), default=None),
            "material_y_plus_max": max((row["y_plus_new"] for row in material), default=None),
            "max_abs_residual_new": max(row["residual_new"] for row in selected),
            "max_abs_residual_legacy": max(row["residual_legacy"] for row in selected),
            "max_abs_residual_legacy_on_material": max(
                (row["residual_legacy"] for row in material), default=0.0
            ),
        }
    return {"points": len(rows), "per_law": summary, "rows": rows}


def audit_zero_velocity():
    """Forward jump and gradient jump at exactly zero tangential velocity."""
    y = 1.5
    nu = 1.0e-3
    probe_u = (0.0, 1.0e-300, 1.0e-12, 1.0e-6, 3.0e-2)
    laws = {}
    for law in LAWS:
        roots = {}
        for u_value in probe_u:
            roots[f"{u_value:g}"] = float(
                solve_u_tau(_f64([u_value]), y, nu, law=law, kappa=KAPPA, b=B)
            )
        legacy_zero = float(legacy_solve_u_tau(_f64([0.0]), y, nu, law=law)[0])
        gradients = {}
        for u_value in (0.0, 1.0e-12, 3.0e-2):
            u_tensor = _f64([u_value]).requires_grad_(True)
            nu_tensor = torch.tensor(nu, dtype=torch.float64, requires_grad=True)
            out = differentiable_solve_u_tau(u_tensor, y, nu_tensor, law=law, kappa=KAPPA, b=B)
            grad_u, grad_nu = torch.autograd.grad(out.sum(), (u_tensor, nu_tensor))
            gradients[f"{u_value:g}"] = {
                "u_tau": float(out),
                "du_tau_du": float(grad_u),
                "du_tau_dnu": float(grad_nu),
            }
        step = 1.0e-14
        one_sided = (
            float(solve_u_tau(_f64([1.0e-12 + step]), y, nu, law=law, kappa=KAPPA, b=B))
            - float(solve_u_tau(_f64([1.0e-12]), y, nu, law=law, kappa=KAPPA, b=B))
        ) / step
        laws[law] = {
            "roots": roots,
            "legacy_root_at_zero": legacy_zero,
            "jump_at_zero": roots["1e-300"] - roots["0"],
            "gradients": gradients,
            "one_sided_fd_du_tau_du_at_1e-12": one_sided,
            "viscous_reference_du_tau_dnu_at_1e-12": 0.5 * math.sqrt(1.0e-12 / (y * nu)),
        }
    log_law = laws["log"]
    analytic_root = math.exp(-KAPPA * B) * nu / y
    analytic_grad_nu = math.exp(-KAPPA * B) / y
    laws["log"]["analytic_root_limit"] = analytic_root
    laws["log"]["analytic_du_tau_du_limit"] = KAPPA
    laws["log"]["analytic_du_tau_dnu_limit"] = analytic_grad_nu
    laws["log"]["root_limit_rel_error"] = _relative_error(
        log_law["roots"]["1e-300"], analytic_root
    )
    laws["log"]["grad_nu_limit_rel_error"] = _relative_error(
        log_law["gradients"]["1e-12"]["du_tau_dnu"], analytic_grad_nu
    )
    laws["log"]["grad_u_limit_rel_error"] = _relative_error(
        log_law["gradients"]["1e-12"]["du_tau_du"], KAPPA
    )
    laws["log"]["spurious_grad_nu_ratio"] = (
        log_law["gradients"]["1e-12"]["du_tau_dnu"] / log_law["viscous_reference_du_tau_dnu_at_1e-12"]
    )
    return {
        "y": y,
        "nu": nu,
        "viscous_estimate_clamp_floor": math.sqrt(1.0e-24),
        "laws": laws,
    }


def audit_new_directions(frozen):
    """The two directions the published table never exercised: u and y."""
    plan = frozen["experiment_plan"]
    fixed = plan["fixed_variables"]
    baselines = fixed["baselines"]
    u = _f64(fixed["u"])
    weights = _f64(fixed["objective_weights"])
    step_scale = float(plan["fd_step_scale"])
    rows = []

    def objective(base_values, law, u_vec):
        return float((_production(base_values, law, u_vec).square() * weights).sum())

    for law in LAWS:
        for baseline_name, base in baselines.items():
            for dtype_name, dtype in DTYPES:
                tensors = {
                    name: torch.tensor(value, dtype=dtype, requires_grad=True)
                    for name, value in base.items()
                }
                u_tensor = u.to(dtype=dtype).clone().requires_grad_(True)
                out = differentiable_solve_u_tau(
                    u_tensor,
                    tensors["y"],
                    tensors["nu"],
                    nu_floor=tensors["nu_floor"],
                    law=law,
                    kappa=tensors["kappa"],
                    b=tensors["b"],
                )
                loss = (out.square() * weights.to(dtype=dtype)).sum()
                grad_u, grad_y = torch.autograd.grad(loss, (u_tensor, tensors["y"]))
                same_point = {name: float(t.detach()) for name, t in tensors.items()}
                references = (
                    ("same_point", same_point, u_tensor.detach().to(torch.float64)),
                    ("unrounded", {k: float(v) for k, v in base.items()}, u),
                )
                for reference_name, base_values, u_ref in references:
                    variants = []
                    steps = []
                    for index in range(u_ref.numel()):
                        step = abs(float(u_ref[index])) * step_scale
                        up = u_ref.clone()
                        up[index] += step
                        down = u_ref.clone()
                        down[index] -= step
                        variants.append(up)
                        variants.append(down)
                        steps.append(step)
                    roots = _production(base_values, law, torch.stack(variants))
                    fd_u = []
                    for index in range(u_ref.numel()):
                        weight = float(weights[index])
                        plus = float(roots[2 * index, index])
                        minus = float(roots[2 * index + 1, index])
                        fd_u.append(weight * (plus**2 - minus**2) / (2.0 * steps[index]))
                    y_value = float(base_values["y"])
                    step_y = abs(y_value) * step_scale
                    base_up = dict(base_values)
                    base_up["y"] = y_value + step_y
                    base_down = dict(base_values)
                    base_down["y"] = y_value - step_y
                    fd_y = (
                        objective(base_up, law, u_ref) - objective(base_down, law, u_ref)
                    ) / (2.0 * step_y)
                    error_u = max(
                        _relative_error(float(grad_u[index]), fd_u[index])
                        for index in range(len(fd_u))
                    )
                    error_y = _relative_error(float(grad_y), fd_y)
                    tolerance = NEW_DIRECTION_TOL[dtype_name]
                    rows.append(
                        {
                            "law": law,
                            "baseline": baseline_name,
                            "dtype": dtype_name,
                            "reference": reference_name,
                            "grad_u_ad": _tolist(grad_u),
                            "grad_u_fd": fd_u,
                            "grad_y_ad": float(grad_y),
                            "grad_y_fd": fd_y,
                            "max_rel_err_u": error_u,
                            "rel_err_y": error_y,
                            "tolerance": tolerance,
                            "pass": bool(error_u <= tolerance and error_y <= tolerance),
                        }
                    )
    same = [row for row in rows if row["reference"] == "same_point"]
    return {
        "rows": len(rows),
        "same_point_rows": len(same),
        "same_point_pass": sum(row["pass"] for row in same),
        "max_rel_err_u_fp64": max(r["max_rel_err_u"] for r in same if r["dtype"] == "fp64"),
        "max_rel_err_y_fp64": max(r["rel_err_y"] for r in same if r["dtype"] == "fp64"),
        "max_rel_err_u_fp32": max(r["max_rel_err_u"] for r in same if r["dtype"] == "fp32"),
        "max_rel_err_y_fp32": max(r["rel_err_y"] for r in same if r["dtype"] == "fp32"),
        "rows_detail": rows,
    }


def audit_fd_step_scan(frozen):
    """Is the reviewed central-difference step on its accuracy plateau?"""
    plan = frozen["experiment_plan"]
    fixed = plan["fixed_variables"]
    baselines = fixed["baselines"]
    u = _f64(fixed["u"])
    weights = _f64(fixed["objective_weights"])
    reviewed_scale = float(plan["fd_step_scale"])
    rows = []
    for law, baseline_name, parameter in SCAN_ROWS:
        base = baselines[baseline_name]
        tensors = {
            name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
            for name, value in base.items()
        }
        out = differentiable_solve_u_tau(
            u,
            tensors["y"],
            tensors["nu"],
            nu_floor=tensors["nu_floor"],
            law=law,
            kappa=tensors["kappa"],
            b=tensors["b"],
        )
        loss = (out.square() * weights).sum()
        ad = float(torch.autograd.grad(loss, tensors[parameter])[0])
        if ad == 0.0:
            continue
        value = float(base[parameter])

        def objective(values):
            return float((_production(values, law, u).square() * weights).sum())

        scan = {}
        for scale in FD_SCAN_SCALES:
            step = abs(value) * scale
            up = dict(base)
            up[parameter] = value + step
            down = dict(base)
            down[parameter] = value - step
            fd = (objective(up) - objective(down)) / (2.0 * step)
            scan[f"{scale:g}"] = {"fd": fd, "rel_err_vs_ad": _relative_error(fd, ad)}
        best_scale, best = min(scan.items(), key=lambda item: item[1]["rel_err_vs_ad"])
        rows.append(
            {
                "law": law,
                "baseline": baseline_name,
                "parameter": parameter,
                "ad": ad,
                "scan": scan,
                "best_scale": best_scale,
                "best_rel_err": best["rel_err_vs_ad"],
                "reviewed_scale": f"{reviewed_scale:g}",
                "reviewed_rel_err": scan[f"{reviewed_scale:g}"]["rel_err_vs_ad"],
                "reviewed_within_10x_of_best": bool(
                    scan[f"{reviewed_scale:g}"]["rel_err_vs_ad"] <= 10.0 * best["rel_err_vs_ad"]
                ),
            }
        )
    per_scale = {}
    for scale in FD_SCAN_SCALES:
        key = f"{scale:g}"
        per_scale[key] = max(row["scan"][key]["rel_err_vs_ad"] for row in rows)
    return {
        "rows": len(rows),
        "scales": list(FD_SCAN_SCALES),
        "max_rel_err_per_scale": per_scale,
        "reviewed_scale": f"{reviewed_scale:g}",
        "max_rel_err_at_reviewed_scale": max(row["reviewed_rel_err"] for row in rows),
        "rows_within_10x_of_best": sum(row["reviewed_within_10x_of_best"] for row in rows),
        "rows_detail": rows,
    }


def audit_fp32_location(frozen):
    """FD reference at the FP32-rounded parameter point versus the unrounded one."""
    fixed = frozen["experiment_plan"]["fixed_variables"]
    baselines = fixed["baselines"]
    u = _f64(fixed["u"])
    weights = _f64(fixed["objective_weights"])
    step_scale = float(frozen["experiment_plan"]["fd_step_scale"])
    rows = []
    for law in LAWS:
        for baseline_name, base in baselines.items():
            rounded = {
                name: float(torch.tensor(value, dtype=torch.float32))
                for name, value in base.items()
            }
            for parameter in FP32_LOCATION_PARAMETERS:
                values = {}
                for label, base_values in (("unrounded", base), ("fp32_rounded", rounded)):
                    value = float(base_values[parameter])
                    step = abs(value) * step_scale
                    up = dict(base_values)
                    up[parameter] = value + step
                    down = dict(base_values)
                    down[parameter] = value - step
                    f_up = float((_production(up, law, u).square() * weights).sum())
                    f_down = float((_production(down, law, u).square() * weights).sum())
                    values[label] = (f_up - f_down) / (2.0 * step)
                rows.append(
                    {
                        "law": law,
                        "baseline": baseline_name,
                        "parameter": parameter,
                        "fd_unrounded": values["unrounded"],
                        "fd_fp32_rounded": values["fp32_rounded"],
                        "abs_shift": abs(values["fp32_rounded"] - values["unrounded"]),
                        "rel_shift": _relative_error(values["fp32_rounded"], values["unrounded"]),
                    }
                )
    nonzero = [row for row in rows if row["fd_unrounded"] != 0.0]
    return {
        "rows": len(rows),
        "nonzero_rows": len(nonzero),
        "max_rel_shift": max(row["rel_shift"] for row in nonzero),
        "max_abs_shift": max(row["abs_shift"] for row in rows),
        "rows_detail": rows,
    }


def audit_input_probes():
    """Boundary and invalid-input probes on the production solver and the probe."""
    y = 1.5
    nu = 1.0e-3
    probes = []

    def record(pid, target, description, call, extra=None):
        entry = {"id": pid, "target": target, "input": description}
        try:
            value = call()
        except Exception as exc:  # noqa: BLE001 - the exception type is the result
            entry["outcome"] = f"raises {type(exc).__name__}"
            entry["value"] = None
            probes.append(entry)
            return
        if isinstance(value, torch.Tensor):
            flat = _tolist(value)
            entry["output_dtype"] = str(value.dtype)
        elif isinstance(value, (list, tuple)):
            flat = [float(x) for x in value]
        else:
            flat = [float(value)]
        if any(math.isnan(x) for x in flat):
            entry["outcome"] = "nan"
            entry["value"] = None
        elif any(math.isinf(x) for x in flat):
            entry["outcome"] = "inf"
            entry["value"] = None
        else:
            entry["outcome"] = "value"
            entry["value"] = flat
        if extra:
            entry.update(extra)
        probes.append(entry)

    def prod(u_value, law, **kwargs):
        return lambda: solve_u_tau(_f64([u_value]), y, nu, law=law, kappa=KAPPA, b=B, **kwargs)

    def probe(u_value, law, **kwargs):
        return lambda: differentiable_solve_u_tau(u_value, y, nu, law=law, kappa=KAPPA, b=B, **kwargs)

    record("P01", "production", "u = 0, log", prod(0.0, "log"))
    record("P02", "production", "u = 0, spalding", prod(0.0, "spalding"))
    record("P03", "production", "u = 0, reichardt", prod(0.0, "reichardt"))
    record("P04", "production", "u = 1e-300, log", prod(1.0e-300, "log"))
    record("P05", "production", "u = 1e-12, log", prod(1.0e-12, "log"))
    record("P06", "production", "u = -0.03, spalding", prod(-0.03, "spalding"))
    record("P07", "production", "u = +0.03, spalding", prod(0.03, "spalding"))
    record("P08", "probe", "u = -0.03, spalding", probe(_f64([-0.03]), "spalding"))
    record("P09", "production", "u = nan, spalding", prod(float("nan"), "spalding"))
    record("P10", "probe", "u = nan, spalding", probe(_f64([float("nan")]), "spalding"))
    record("P11", "production", "u = inf, spalding", prod(float("inf"), "spalding"))
    record("P12", "probe", "u = inf, spalding", probe(_f64([float("inf")]), "spalding"))
    record("P13", "production", "y = 0", lambda: solve_u_tau(_f64([0.03]), 0.0, nu, law="spalding"))
    record("P14", "production", "nu = 0", lambda: solve_u_tau(_f64([0.03]), y, 0.0, law="spalding"))
    record("P15", "production", "kappa = 0, log", lambda: solve_u_tau(_f64([0.03]), y, nu, law="log", kappa=0.0, b=B))
    record("P16", "probe", "kappa = 0, log", lambda: differentiable_solve_u_tau(_f64([0.03]), y, nu, law="log", kappa=0.0, b=B))
    record("P17", "production", "kappa = -0.41, log", lambda: solve_u_tau(_f64([0.03]), y, nu, law="log", kappa=-0.41, b=B))
    record("P18", "production", "b = nan, log", lambda: solve_u_tau(_f64([0.03]), y, nu, law="log", kappa=KAPPA, b=float("nan")))
    record("P19", "probe", "b = nan, log", lambda: differentiable_solve_u_tau(_f64([0.03]), y, nu, law="log", kappa=KAPPA, b=float("nan")))
    record("P20", "probe", "nu_floor == nu", lambda: differentiable_solve_u_tau(_f64([0.03]), y, nu, nu_floor=nu, law="spalding", kappa=KAPPA, b=B))
    record("P21", "probe", "nu_floor = -1", lambda: differentiable_solve_u_tau(_f64([0.03]), y, nu, nu_floor=-1.0, law="spalding", kappa=KAPPA, b=B))
    record("P22", "probe", "iterations = 1, log", probe(_f64([0.03]), "log", iterations=1))
    record("P23", "probe", "iterations = 0, log", probe(_f64([0.03]), "log", iterations=0))
    record("P24", "probe", "unknown law", lambda: differentiable_solve_u_tau(_f64([0.03]), y, nu, law="unknown", kappa=KAPPA, b=B))
    record("P25", "probe", "u as python list", lambda: differentiable_solve_u_tau([0.03, 0.08], y, nu, law="spalding", kappa=KAPPA, b=B))
    record("P26", "probe", "u float16", lambda: differentiable_solve_u_tau(torch.tensor([0.03], dtype=torch.float16), y, nu, law="spalding", kappa=KAPPA, b=B))
    record("P27", "probe", "y as fp32 tensor, u fp64", lambda: differentiable_solve_u_tau(_f64([0.03]), torch.tensor(y, dtype=torch.float32), nu, law="spalding", kappa=KAPPA, b=B))
    record("P28", "probe", "non-contiguous u", lambda: differentiable_solve_u_tau(_f64([[0.03, 0.08], [0.15, 0.2]]).t()[0], y, nu, law="spalding", kappa=KAPPA, b=B))

    def mixed_zero():
        u_tensor = _f64([0.0, 0.03]).requires_grad_(True)
        out = differentiable_solve_u_tau(u_tensor, y, nu, law="log", kappa=KAPPA, b=B)
        grad = torch.autograd.grad(out.sum(), u_tensor)[0]
        return torch.stack([out.detach(), grad.detach()])

    record("P29", "probe", "mixed zero/positive u (forward, gradient)", mixed_zero)
    record("P30", "production", "u = 0.03 log, kappa = 0.41 (reference)", prod(0.03, "log"))
    return {"count": len(probes), "probes": probes}


def audit_iterations_knob():
    """The public ``iterations`` knob has no convergence guard."""
    y = 1.5
    nu = 1.0e-3
    u = _f64([0.03, 0.08, 0.15])
    weights = _f64([1.0, 2.0, 3.0])
    rows = []
    for law in LAWS:
        reference = solve_u_tau(u, y, nu, law=law, kappa=KAPPA, b=B)
        for iterations in (1, 5, 10, 20, 80):
            current = solve_u_tau(u, y, nu, law=law, kappa=KAPPA, b=B, iterations=iterations)
            residual = root_residual(current, u, y, nu, law=law)
            rows.append(
                {
                    "law": law,
                    "iterations": iterations,
                    "max_rel_err_vs_80": float(((current - reference).abs() / reference).max()),
                    "max_abs_residual": float(residual.abs().max()),
                }
            )
    base = {"y": y, "nu": nu, "nu_floor": 0.0, "kappa": KAPPA, "b": B}
    tensors = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in base.items()
    }
    out = differentiable_solve_u_tau(
        u,
        tensors["y"],
        tensors["nu"],
        nu_floor=tensors["nu_floor"],
        law="log",
        kappa=tensors["kappa"],
        b=tensors["b"],
    )
    grad_reference = float(torch.autograd.grad((out.square() * weights).sum(), tensors["kappa"])[0])
    tensors_one = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in base.items()
    }
    out_one = differentiable_solve_u_tau(
        u,
        tensors_one["y"],
        tensors_one["nu"],
        nu_floor=tensors_one["nu_floor"],
        law="log",
        kappa=tensors_one["kappa"],
        b=tensors_one["b"],
        iterations=1,
    )
    grad_one = float(torch.autograd.grad((out_one.square() * weights).sum(), tensors_one["kappa"])[0])
    return {
        "rows": rows,
        "max_rel_err_at_iterations_1": max(
            row["max_rel_err_vs_80"] for row in rows if row["iterations"] == 1
        ),
        "max_rel_err_at_iterations_10": max(
            row["max_rel_err_vs_80"] for row in rows if row["iterations"] == 10
        ),
        "grad_kappa_reference": grad_reference,
        "grad_kappa_iterations_1": grad_one,
        "grad_kappa_rel_err_iterations_1": _relative_error(grad_one, grad_reference),
    }


def audit_spalding_saturation():
    """Pre-existing saturation of the Spalding inverse at extreme y+."""
    rows = []
    for target in (1.0e5, 1.0e6, 1.5e6, 1.56e6, 1.6e6, 2.0e6, 1.0e7):
        u_plus = float(spalding_u_plus(_f64([target])))
        recovered = float(spalding_y_plus(_f64([u_plus])))
        rows.append(
            {
                "y_plus_target": target,
                "u_plus": u_plus,
                "y_plus_recovered": recovered,
                "ratio": recovered / target,
            }
        )
    exact = [row["y_plus_target"] for row in rows if abs(row["ratio"] - 1.0) < 1.0e-6]
    reach = []
    for y, nu, u_value in ((1.0e3, 1.0e-4, 10.0), (1.0e5, 1.0e-4, 10.0), (1.0e7, 1.0e-4, 10.0)):
        root = solve_u_tau(_f64([u_value]), y, nu, law="spalding", kappa=KAPPA, b=B)
        residual = root_residual(root, _f64([u_value]), y, nu, law="spalding")
        reach.append(
            {
                "y": y,
                "nu": nu,
                "u": u_value,
                "root": float(root),
                "y_plus": y * float(root) / nu,
                "residual": float(residual),
                "implied_u_plus": u_value / float(root),
            }
        )
    return {
        "rows": rows,
        "largest_exact_target": max(exact) if exact else None,
        "reach": reach,
    }


def audit_production_autograd():
    """Naive autograd through the production bisection (no custom backward)."""
    y = 1.5
    nu = 1.0e-3
    u = _f64([0.03, 0.08, 0.15])
    step = 1.0e-6
    rows = []
    for law in LAWS:
        u_tensor = u.clone().requires_grad_(True)
        out = solve_u_tau(u_tensor, y, nu, law=law, kappa=KAPPA, b=B)
        grad = torch.autograd.grad(out.sum(), u_tensor)[0]
        variants = []
        for index in range(u.numel()):
            up = u.clone()
            up[index] += step
            down = u.clone()
            down[index] -= step
            variants.append(up)
            variants.append(down)
        roots = solve_u_tau(torch.stack(variants), y, nu, law=law, kappa=KAPPA, b=B)
        fd = [
            float(roots[2 * index, index] - roots[2 * index + 1, index]) / (2.0 * step)
            for index in range(u.numel())
        ]
        errors = [_relative_error(float(grad[index]), fd[index]) for index in range(len(fd))]
        rows.append(
            {
                "law": law,
                "grad_production_autograd": _tolist(grad),
                "grad_fd": fd,
                "rel_errors": errors,
                "max_rel_err": max(errors),
            }
        )
    return {"rows": rows, "max_rel_err": max(row["max_rel_err"] for row in rows)}


def independent_root(u_vec, y, nu, *, law, kappa=KAPPA, b=B, iterations=200):
    """Wide-bracket bisection on the same wall law, independent of the production bracket."""
    u = _f64(u_vec).abs()

    def residual(x):
        return x * law_u_plus(y * x / nu, law=law, kappa=kappa, b=b) - u

    high = torch.ones_like(u)
    for _ in range(60):
        need = residual(high) < 0.0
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
    return 0.5 * (lo + hi)


def audit_reference_roots():
    """Production roots against an independent wide-bracket reference on the audit grid."""
    rows = []
    for law in LAWS:
        for y in GRID_Y:
            for nu in GRID_NU:
                u_vec = _f64(list(GRID_U))
                production = solve_u_tau(u_vec, y, nu, law=law, kappa=KAPPA, b=B)
                reference = independent_root(u_vec, y, nu, law=law)
                viscous = torch.sqrt(torch.clamp(u_vec * nu / y, min=1.0e-24))
                residual = root_residual(production, u_vec, y, nu, law=law)
                for index, u_value in enumerate(GRID_U):
                    if u_value == 0.0:
                        continue
                    prod = float(production[index])
                    ref = float(reference[index])
                    visc = float(viscous[index])
                    rows.append(
                        {
                            "law": law,
                            "u": u_value,
                            "y": y,
                            "nu": nu,
                            "root_production": prod,
                            "root_reference": ref,
                            "y_plus_reference": y * ref / nu,
                            "rel_err": abs(prod - ref) / abs(ref),
                            "residual_production": float(residual[index]),
                            "collapsed_on_viscous": bool(abs(prod - visc) <= 1.0e-9 * visc),
                            "collapsed_material": bool(
                                abs(prod - visc) <= 1.0e-9 * visc
                                and abs(prod - ref) / abs(ref) > MATERIAL_TOL
                            ),
                        }
                    )
    summary = {}
    for law in LAWS:
        selected = [row for row in rows if row["law"] == law]
        bad = [row for row in selected if row["rel_err"] > MATERIAL_TOL]
        collapsed = [row for row in selected if row["collapsed_material"]]
        summary[law] = {
            "points": len(selected),
            "material_error_points": len(bad),
            "collapsed_points": len(collapsed),
            "max_rel_err": max(row["rel_err"] for row in selected),
            "max_abs_residual": max(abs(row["residual_production"]) for row in selected),
            "affected_y_plus_min": min((row["y_plus_reference"] for row in bad), default=None),
            "affected_y_plus_max": max((row["y_plus_reference"] for row in bad), default=None),
        }
    return {"points": len(rows), "per_law": summary, "rows": rows}


def audit_validity_scope(frozen):
    """Where do the published gradient rows sit in y+ space?"""
    fixed = frozen["experiment_plan"]["fixed_variables"]
    baselines = fixed["baselines"]
    u = _f64(fixed["u"])
    per_baseline = {}
    for baseline_name, base in baselines.items():
        entry = {}
        for law in LAWS:
            roots = _tolist(_production(base, law, u))
            entry[law] = {
                "roots": roots,
                "y_plus": [float(base["y"]) * root / _nu_eff(base) for root in roots],
            }
        spalding = entry["spalding"]["roots"]
        entry["log_vs_spalding_rel"] = [
            _relative_error(entry["log"]["roots"][index], spalding[index])
            for index in range(len(spalding))
        ]
        entry["log_states_below_log_region"] = sum(
            1 for value in entry["log"]["y_plus"] if value < LOG_REGION_Y_PLUS
        )
        per_baseline[baseline_name] = entry
    log_rows = [
        row
        for row in frozen["gradient_rows"]
        if row["law"] == "log" and not row["expected_zero"]
    ]
    entirely_below = 0
    for row in log_rows:
        entry = per_baseline[row["baseline"]]
        if entry["log_states_below_log_region"] == len(entry["log"]["y_plus"]):
            entirely_below += 1
    return {
        "log_region_y_plus": LOG_REGION_Y_PLUS,
        "per_baseline": per_baseline,
        "log_nonzero_rows": len(log_rows),
        "log_nonzero_rows_entirely_below_log_region": entirely_below,
        "max_log_vs_spalding_rel": max(
            max(entry["log_vs_spalding_rel"]) for entry in per_baseline.values()
        ),
    }


def build_findings(results):
    """Severity-ranked findings, every number taken from ``results``."""
    claims = results["claims"]
    matrix = results["regression_matrix"]["per_law"]
    zero = results["zero_velocity"]["laws"]
    scope = results["validity_scope"]
    probes = {probe["id"]: probe for probe in results["input_probes"]["probes"]}
    iterations = results["iterations_knob"]
    saturation = results["spalding_saturation"]
    production_autograd = results["production_autograd"]
    log_zero = zero["log"]
    findings = []

    findings.append(
        {
            "id": "F1",
            "severity": "medium",
            "title": "Log-law inversion is discontinuous at zero velocity and its "
            "parameter gradients do not vanish as u -> 0",
            "introduced_by_reviewed_change": "partly: the zero clamp introduces the forward "
            "jump, the non-vanishing root itself is pre-existing",
            "evidence": {
                "u_tau_at_zero": log_zero["roots"]["0"],
                "u_tau_at_1e-300": log_zero["roots"]["1e-300"],
                "forward_jump": log_zero["jump_at_zero"],
                "analytic_root_limit": log_zero["analytic_root_limit"],
                "root_limit_rel_error": log_zero["root_limit_rel_error"],
                "legacy_root_at_zero": log_zero["legacy_root_at_zero"],
                "du_tau_du_at_zero": log_zero["gradients"]["0"]["du_tau_du"],
                "du_tau_du_at_1e-12": log_zero["gradients"]["1e-12"]["du_tau_du"],
                "du_tau_du_limit": log_zero["analytic_du_tau_du_limit"],
                "one_sided_fd_at_1e-12": log_zero["one_sided_fd_du_tau_du_at_1e-12"],
                "du_tau_dnu_at_1e-12": log_zero["gradients"]["1e-12"]["du_tau_dnu"],
                "viscous_reference_du_tau_dnu": log_zero["viscous_reference_du_tau_dnu_at_1e-12"],
                "spurious_grad_nu_ratio": log_zero["spurious_grad_nu_ratio"],
            },
            "statement": (
                "For the pure log law the root of u = u_tau (ln(y u_tau / nu) / kappa + B) tends to "
                "exp(-kappa B) nu / y as u -> 0+, not to zero. The reviewed clamp returns exactly "
                "zero at u = 0, so the production map jumps by that limit; the probe returns zero "
                "gradients at u = 0 while the one-sided limit of du_tau/du is kappa and "
                "du_tau/dnu stays at exp(-kappa B) / y."
            ),
            "recommendation": (
                "Document the sub-log-region validity limit of the pure log law in the probe and "
                "either reject or fall back to a composite law when the root y+ falls below the log "
                "region, and state that the u = 0 convention is a convention, not a limit."
            ),
        }
    )

    findings.append(
        {
            "id": "F2",
            "severity": "medium",
            "title": "The published 48/48 gradient claim is scope-limited",
            "introduced_by_reviewed_change": "no (claim scope, not a code defect)",
            "evidence": {
                "gradient_rows": claims["gradient"]["rows"],
                "expected_zero_rows": claims["gradient"]["expected_zero_rows"],
                "nonzero_rows": claims["gradient"]["nonzero_rows"],
                "log_nonzero_rows": scope["log_nonzero_rows"],
                "log_nonzero_rows_entirely_below_log_region": scope[
                    "log_nonzero_rows_entirely_below_log_region"
                ],
                "max_log_vs_spalding_rel": scope["max_log_vs_spalding_rel"],
                "log_region_y_plus": scope["log_region_y_plus"],
            },
            "statement": (
                "Of the published gradient rows, the expected-zero rows only assert that a hard "
                "maximum passes no gradient, and the non-zero log-law rows at the inactive-floor "
                "baseline are evaluated entirely below the log region, where the pure log law "
                "differs from the composite law by the reported relative amount at the same states."
            ),
            "recommendation": (
                "Report the zero-mask rows separately from derivative-accuracy rows, and add "
                "y+ at the root to every row so the validity range is visible."
            ),
        }
    )

    findings.append(
        {
            "id": "F3",
            "severity": "medium",
            "title": "Production solver and probe accept different input domains",
            "introduced_by_reviewed_change": "no (pre-existing production behaviour)",
            "evidence": {
                "production_negative_u": probes["P06"]["value"],
                "production_positive_u": probes["P07"]["value"],
                "probe_negative_u_outcome": probes["P08"]["outcome"],
                "production_nan_outcome": probes["P09"]["outcome"],
                "probe_nan_outcome": probes["P10"]["outcome"],
                "production_inf_outcome": probes["P11"]["outcome"],
                "probe_inf_outcome": probes["P12"]["outcome"],
                "production_kappa_zero": probes["P15"]["value"],
                "probe_kappa_zero_outcome": probes["P16"]["outcome"],
                "production_kappa_negative": probes["P17"]["value"],
                "production_b_nan": probes["P18"]["value"],
                "probe_b_nan_outcome": probes["P19"]["outcome"],
            },
            "statement": (
                "The production solver folds the sign of u, propagates NaN and infinity, and "
                "returns finite values for invalid wall coefficients, while the probe raises for "
                "the same inputs. The probe's forward-parity claim therefore holds only on the "
                "probe's restricted domain, and a rollout that production tolerates can raise "
                "inside the probe."
            ),
            "recommendation": (
                "Validate kappa and b in the production solver, and document the domain on which "
                "the probe mirrors the production forward."
            ),
        }
    )

    reference = results["reference_roots"]["per_law"]
    findings.append(
        {
            "id": "F4",
            "severity": "medium",
            "title": "The Reichardt branch keeps an invalid lower bracket and silently returns "
            "the viscous endpoint",
            "introduced_by_reviewed_change": "no (pre-existing); the reviewed docstring asserts "
            "the opposite",
            "evidence": {
                "reichardt_points": reference["reichardt"]["points"],
                "reichardt_material_error_points": reference["reichardt"]["material_error_points"],
                "reichardt_collapsed_points": reference["reichardt"]["collapsed_points"],
                "reichardt_max_rel_err": reference["reichardt"]["max_rel_err"],
                "reichardt_max_abs_residual": reference["reichardt"]["max_abs_residual"],
                "reichardt_affected_y_plus_min": reference["reichardt"]["affected_y_plus_min"],
                "reichardt_affected_y_plus_max": reference["reichardt"]["affected_y_plus_max"],
                "spalding_max_rel_err": reference["spalding"]["max_rel_err"],
                "log_max_rel_err": reference["log"]["max_rel_err"],
            },
            "statement": (
                "For the Reichardt law u+ exceeds y+ over an intermediate range of y+, so the "
                "viscous estimate sqrt(u nu / y) is an upper bound there and the production "
                "bisection collapses onto its lower endpoint. The reviewed docstring states that "
                "the composite laws retain the viscous estimate as a valid lower bracket; the audit "
                "grid falsifies that statement for Reichardt, while Spalding and the fixed log law "
                "agree with an independent wide-bracket reference."
            ),
            "recommendation": (
                "Use a proven lower bound for the Reichardt law as well, and add a residual "
                "assertion to the production solver tests."
            ),
        }
    )

    findings.append(
        {
            "id": "F5",
            "severity": "low",
            "title": "The public iterations knob has no convergence guard",
            "introduced_by_reviewed_change": "no (pre-existing solver parameter)",
            "evidence": {
                "max_rel_err_at_iterations_1": iterations["max_rel_err_at_iterations_1"],
                "max_rel_err_at_iterations_10": iterations["max_rel_err_at_iterations_10"],
                "grad_kappa_reference": iterations["grad_kappa_reference"],
                "grad_kappa_iterations_1": iterations["grad_kappa_iterations_1"],
                "grad_kappa_rel_err_iterations_1": iterations["grad_kappa_rel_err_iterations_1"],
            },
            "statement": (
                "The probe forwards the iteration count to the production bisection and then "
                "differentiates at whatever root comes back, so a small count silently returns an "
                "inconsistent forward and backward pair."
            ),
            "recommendation": (
                "Check the model residual after the forward solve and raise when it exceeds a "
                "declared tolerance."
            ),
        }
    )

    findings.append(
        {
            "id": "F6",
            "severity": "low",
            "title": "Spalding inverse saturates silently at extreme y+",
            "introduced_by_reviewed_change": "no (pre-existing, out of the reviewed scope)",
            "evidence": {
                "largest_exact_target": saturation["largest_exact_target"],
                "saturated_u_plus": saturation["rows"][-1]["u_plus"],
                "saturated_ratio": saturation["rows"][-1]["ratio"],
                "reach": saturation["reach"],
            },
            "statement": (
                "Above the largest exact target the inverse returns the bisection ceiling, the "
                "production solver then collapses to u_tau = u / 60 with a vanishing residual in "
                "its own saturated model, so the failure is invisible to a residual check."
            ),
            "recommendation": (
                "Raise or clamp explicitly when the requested y+ exceeds the invertible range."
            ),
        }
    )

    findings.append(
        {
            "id": "P1",
            "severity": "positive",
            "title": "Untested u and y directions agree with central differences",
            "introduced_by_reviewed_change": "n/a",
            "evidence": {
                "same_point_rows": results["new_directions"]["same_point_rows"],
                "same_point_pass": results["new_directions"]["same_point_pass"],
                "max_rel_err_u_fp64": results["new_directions"]["max_rel_err_u_fp64"],
                "max_rel_err_y_fp64": results["new_directions"]["max_rel_err_y_fp64"],
                "max_rel_err_u_fp32": results["new_directions"]["max_rel_err_u_fp32"],
                "max_rel_err_y_fp32": results["new_directions"]["max_rel_err_y_fp32"],
            },
            "statement": (
                "The custom backward returns gradients for the velocity and the wall distance that "
                "the published table never exercised; this audit adds those rows and they agree "
                "with central differences at the same parameter point."
            ),
            "recommendation": "Add these rows to the probe's contract tests.",
        }
    )

    findings.append(
        {
            "id": "P2",
            "severity": "positive",
            "title": "The implicit backward is necessary: naive autograd through the "
            "production bisection is wrong",
            "introduced_by_reviewed_change": "n/a",
            "evidence": {
                "max_rel_err": production_autograd["max_rel_err"],
                "rows": production_autograd["rows"],
            },
            "statement": (
                "Differentiating the production bisection directly returns gradients that differ "
                "from central differences by the reported relative error, which supports the "
                "design of the custom implicit backward."
            ),
            "recommendation": "State in the probe docstring that the production path must not be "
            "differentiated directly.",
        }
    )
    return findings


def _sanitize(obj, path, replaced):
    """Replace non-finite floats by ``None`` so the evidence file stays strict JSON."""
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        replaced.append(path)
        return None
    if isinstance(obj, dict):
        return {key: _sanitize(value, f"{path}.{key}", replaced) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(value, f"{path}[{index}]", replaced) for index, value in enumerate(obj)]
    return obj


def render_table(results):
    """Markdown tables rendered from the computed dictionary."""
    claims = results["claims"]
    lines = ["# Audit tables — WMLES implicit friction-velocity change", ""]
    lines += [
        "## 1. Published claim reconciliation",
        "",
        "| block | rows | stored | recomputed | largest deviation |",
        "|---|---|---|---|---|",
        f"| forward bitwise parity | {claims['forward']['rows']} | "
        f"{claims['forward']['bitwise_equal_stored']} | "
        f"{claims['forward']['bitwise_equal_recomputed']} | "
        f"max residual fp64 {claims['forward']['max_abs_residual_fp64']:.3e}, "
        f"fp32 {claims['forward']['max_abs_residual_fp32']:.3e} |",
        f"| gradient rows | {claims['gradient']['rows']} | "
        f"{claims['gradient']['pass_stored']} | {claims['gradient']['pass_recomputed']} | "
        f"ad {claims['gradient']['max_abs_diff_ad']:.3e}, "
        f"fd {claims['gradient']['max_abs_diff_fd']:.3e} |",
        "",
        f"Stored forward values reproduced exactly: "
        f"{claims['forward']['actual_matches']}/{claims['forward']['rows']} actual, "
        f"{claims['forward']['expected_matches']}/{claims['forward']['rows']} expected.",
        "",
        f"Zero-mask rows: {claims['gradient']['expected_zero_rows']}; "
        f"derivative-accuracy rows: {claims['gradient']['nonzero_rows']}; "
        f"recomputed max relative error fp64 "
        f"{claims['gradient']['max_relative_error_fp64']:.3e}, fp32 "
        f"{claims['gradient']['max_relative_error_fp32']:.3e}.",
        "",
        "## 2. Pre-change versus post-change production solver",
        "",
        "| law | points | bitwise differs | material changes | non-zero-u material | "
        "endpoint collapses | other | max rel diff | y+ range of material changes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for law in LAWS:
        entry = results["regression_matrix"]["per_law"][law]
        y_range = (
            "n/a"
            if entry["material_y_plus_min"] is None
            else f"{entry['material_y_plus_min']:.4g} – {entry['material_y_plus_max']:.4g}"
        )
        lines.append(
            f"| {law} | {entry['points']} | {entry['bitwise_differs']} | "
            f"{entry['material_changes']} | {entry['material_nonzero_u']} | "
            f"{entry['material_nonzero_endpoint']} | {entry['material_nonzero_other']} | "
            f"{entry['max_rel_diff_material']:.3e} | {y_range} |"
        )
    lines += ["", "## 3. Zero and near-zero tangential velocity", ""]
    lines += [
        "| law | u_tau(0) | u_tau(1e-300) | jump | du_tau/du at 0 | du_tau/du at 1e-12 | "
        "du_tau/dnu at 1e-12 | viscous reference du_tau/dnu |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for law in LAWS:
        entry = results["zero_velocity"]["laws"][law]
        lines.append(
            f"| {law} | {entry['roots']['0']:.6e} | {entry['roots']['1e-300']:.6e} | "
            f"{entry['jump_at_zero']:.6e} | {entry['gradients']['0']['du_tau_du']:.6e} | "
            f"{entry['gradients']['1e-12']['du_tau_du']:.6e} | "
            f"{entry['gradients']['1e-12']['du_tau_dnu']:.6e} | "
            f"{entry['viscous_reference_du_tau_dnu_at_1e-12']:.6e} |"
        )
    lines += ["", "## 4. Directions the published table never exercised", ""]
    new_directions = results["new_directions"]
    lines += [
        "| dtype | rows (same point) | pass | max rel err u | max rel err y | tolerance |",
        "|---|---|---|---|---|---|",
    ]
    for dtype_name in ("fp64", "fp32"):
        rows = [
            row
            for row in new_directions["rows_detail"]
            if row["reference"] == "same_point" and row["dtype"] == dtype_name
        ]
        lines.append(
            f"| {dtype_name} | {len(rows)} | {sum(row['pass'] for row in rows)} | "
            f"{max(row['max_rel_err_u'] for row in rows):.3e} | "
            f"{max(row['rel_err_y'] for row in rows):.3e} | "
            f"{NEW_DIRECTION_TOL[dtype_name]:.0e} |"
        )
    lines += ["", "## 5. Central-difference step scan (fp64, non-zero rows)", ""]
    scan = results["fd_step_scan"]
    lines += [
        "| step scale | max relative deviation from AD |",
        "|---|---|",
    ]
    for scale in scan["scales"]:
        key = f"{scale:g}"
        lines.append(f"| {key} | {scan['max_rel_err_per_scale'][key]:.3e} |")
    lines += [
        "",
        f"Reviewed step scale {scan['reviewed_scale']}: max relative deviation "
        f"{scan['max_rel_err_at_reviewed_scale']:.3e}; rows within a factor of ten of their best "
        f"scale: {scan['rows_within_10x_of_best']}/{scan['rows']}.",
        "",
        "## 6. FP32 parameter-location shift of the reference",
        "",
        f"Rows: {results['fp32_location']['rows']} "
        f"(non-zero: {results['fp32_location']['nonzero_rows']}); "
        f"max relative shift {results['fp32_location']['max_rel_shift']:.3e}; "
        f"max absolute shift {results['fp32_location']['max_abs_shift']:.3e}.",
        "",
        "## 7. Input probes",
        "",
        "| id | target | input | outcome | value |",
        "|---|---|---|---|---|",
    ]
    for probe in results["input_probes"]["probes"]:
        value = "—" if probe["value"] is None else ", ".join(f"{item:.6g}" for item in probe["value"])
        lines.append(
            f"| {probe['id']} | {probe['target']} | {probe['input']} | {probe['outcome']} | {value} |"
        )
    lines += ["", "## 8. Iteration knob", "", "| law | iterations | max rel err vs 80 | max residual |", "|---|---|---|---|"]
    for row in results["iterations_knob"]["rows"]:
        lines.append(
            f"| {row['law']} | {row['iterations']} | {row['max_rel_err_vs_80']:.3e} | "
            f"{row['max_abs_residual']:.3e} |"
        )
    lines += [
        "",
        f"Gradient at one iteration: {results['iterations_knob']['grad_kappa_iterations_1']:.6e} "
        f"versus reference {results['iterations_knob']['grad_kappa_reference']:.6e} "
        f"(relative error {results['iterations_knob']['grad_kappa_rel_err_iterations_1']:.3e}).",
        "",
        "## 9. Spalding inverse saturation (pre-existing)",
        "",
        "| target y+ | u+ returned | y+ recovered | ratio |",
        "|---|---|---|---|",
    ]
    for row in results["spalding_saturation"]["rows"]:
        lines.append(
            f"| {row['y_plus_target']:.4g} | {row['u_plus']:.6g} | "
            f"{row['y_plus_recovered']:.6g} | {row['ratio']:.6g} |"
        )
    lines += ["", "## 10. Naive autograd through the production bisection", ""]
    lines += ["| law | max relative error vs central difference |", "|---|---|"]
    for row in results["production_autograd"]["rows"]:
        lines.append(f"| {row['law']} | {row['max_rel_err']:.3e} |")
    lines += ["", "## 11. Validity range of the published states", ""]
    lines += ["| baseline | law | y+ at the three roots |", "|---|---|---|"]
    for baseline_name, entry in results["validity_scope"]["per_baseline"].items():
        for law in LAWS:
            values = ", ".join(f"{item:.4g}" for item in entry[law]["y_plus"])
            lines.append(f"| {baseline_name} | {law} | {values} |")
    lines += [
        "",
        f"Largest log-versus-Spalding root difference at the published states: "
        f"{results['validity_scope']['max_log_vs_spalding_rel']:.3e}.",
        "",
        "## 12. Production roots against an independent wide-bracket reference",
        "",
        "| law | points | material error points | collapsed on viscous estimate | max rel err | "
        "max abs residual | affected y+ range |",
        "|---|---|---|---|---|---|---|",
    ]
    for law in LAWS:
        entry = results["reference_roots"]["per_law"][law]
        y_range = (
            "n/a"
            if entry["affected_y_plus_min"] is None
            else f"{entry['affected_y_plus_min']:.4g} – {entry['affected_y_plus_max']:.4g}"
        )
        lines.append(
            f"| {law} | {entry['points']} | {entry['material_error_points']} | "
            f"{entry['collapsed_points']} | {entry['max_rel_err']:.3e} | "
            f"{entry['max_abs_residual']:.3e} | {y_range} |"
        )
    lines += [""]
    return "\n".join(lines)


def render_review(results):
    """The adversarial review document, rendered from the computed dictionary."""
    claims = results["claims"]
    findings = results["findings"]
    lines = [
        "# Independent adversarial review — WMLES implicit friction-velocity change",
        "",
        "## Reviewed artifacts",
        "",
        "- `src/tensorlbm/wall_model_les/laws.py` — production `solve_u_tau` bracket and zero clamp.",
        "- `src/tensorlbm/theme_adapp_1229_1732_31_implicit_wall_ad.py` — custom-backward probe.",
        "- `tests/test_theme_adapp_1229_1732_31_implicit_wall_ad.py` — probe contract tests.",
        "- `docs/theme_adapp_1229_1732_31/results.json` — frozen evidence of the reviewed work.",
        f"- Frozen evidence schema `{results['frozen_evidence']['schema']}`, generated "
        f"{results['frozen_evidence']['generated_at_utc']}.",
        "- This audit: `tools/theme_adapp_1229_1809_62_wall_law_audit.py`, evidence in "
        "`docs/theme_adapp_1229_1809_62/audit.json` and `table.md`.",
        "",
        "## Independence limitations",
        "",
        "The reviewer is a different agent session from the implementer and re-derived every "
        "published number from the frozen evidence file and from the production source, but it "
        "shares the same model family and the same repository snapshot. This is an independent "
        "recomputation, not an independent sign-off by a second reviewer.",
        "",
        "## Scope and checks performed",
        "",
        f"- Recomputed the {claims['forward']['rows']} published forward rows and the "
        f"{claims['gradient']['rows']} published gradient rows from the frozen parameters, "
        "including the central-difference reference and the pass rule.",
        "- Re-implemented the pre-change solver and ran a "
        f"{results['regression_matrix']['points']}-point (u, y, nu, law) regression grid.",
        "- Probed zero and near-zero velocity, the velocity and wall-distance gradient directions, "
        "invalid coefficients, the iteration knob, extreme y+, and naive autograd through the "
        "production bisection.",
        f"- Scanned the central-difference step over {len(results['fd_step_scan']['scales'])} "
        f"scales from {max(results['fd_step_scan']['scales']):g} down to "
        f"{min(results['fd_step_scan']['scales']):g} to check that the reviewed reference sits on "
        "its accuracy plateau.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in findings:
        lines.append(f"### {finding['id']} ({finding['severity']}) — {finding['title']}")
        lines.append("")
        lines.append(f"Introduced by the reviewed change: {finding['introduced_by_reviewed_change']}.")
        lines.append("")
        lines.append(finding["statement"])
        lines.append("")
        lines.append("Evidence (from `audit.json`):")
        lines.append("")
        for key, value in finding["evidence"].items():
            if isinstance(value, float):
                rendered = f"{value:.6e}"
            elif isinstance(value, list):
                rendered = ", ".join(
                    f"{item:.6e}" if isinstance(item, float) else str(item) for item in value
                )
            else:
                rendered = str(value)
            lines.append(f"- `{key}` = {rendered}")
        lines.append("")
        lines.append(f"Recommendation: {finding['recommendation']}")
        lines.append("")
    lines += [
        "## Reproduction",
        "",
        "- Full audit (a few minutes on one CPU core; blocks can be run in subsets with "
        "`--blocks`): `PYTHONPATH=src python3 tools/theme_adapp_1229_1809_62_wall_law_audit.py`",
        "- Contract tests: `PYTHONPATH=src python3 -m pytest -q "
        "tests/test_theme_adapp_1229_1809_62_wall_law_audit.py`",
        "- The two `xfail` tests in that module encode the invariants that F1 and F4 violate; they "
        "are expected to fail until the findings are fixed.",
        "",
        "## Checks not run",
        "",
        "- No WMLES rollout was executed; the audit is restricted to the wall-law inversion and its "
        "derivatives.",
        "- No accelerator or multi-process execution path was exercised.",
        "- Second-order derivatives of the probe were not tested; the reviewed work does not claim "
        "them either.",
        "",
        "## Overstated claims",
        "",
        f"- The published gradient table reports {claims['gradient']['rows']} passing rows, of "
        f"which {claims['gradient']['expected_zero_rows']} only assert that a hard maximum passes "
        f"no gradient; the derivative-accuracy content is {claims['gradient']['nonzero_rows']} rows.",
        f"- {results['validity_scope']['log_nonzero_rows_entirely_below_log_region']} of the "
        f"{results['validity_scope']['log_nonzero_rows']} non-zero log-law rows are evaluated "
        f"entirely below y+ = {results['validity_scope']['log_region_y_plus']:.0f}.",
        "- The probe docstring states that the velocity derivative is singular at zero velocity; "
        "for the pure log law the one-sided limit is finite and equals kappa.",
        "- The reviewed docstring states that the composite laws retain the viscous estimate as a "
        "valid lower bracket; the audit falsifies that statement for the Reichardt law.",
        "",
        "## Disposition and remediation",
        "",
        f"- Merged production bracket fix: **{results['disposition']['merged_production_change']}**.",
        f"- Probe contract and documentation: **{results['disposition']['probe_contract']}**.",
        "",
        results["disposition"]["rationale"],
        "",
    ]
    return "\n".join(lines)


BLOCK_ORDER = (
    "claims",
    "regression_matrix",
    "zero_velocity",
    "new_directions",
    "fd_step_scan",
    "fp32_location",
    "input_probes",
    "iterations_knob",
    "spalding_saturation",
    "production_autograd",
    "reference_roots",
    "validity_scope",
)


def _block_functions(frozen):
    return {
        "claims": lambda: audit_claims(frozen),
        "regression_matrix": audit_regression_matrix,
        "zero_velocity": audit_zero_velocity,
        "new_directions": lambda: audit_new_directions(frozen),
        "fd_step_scan": lambda: audit_fd_step_scan(frozen),
        "fp32_location": lambda: audit_fp32_location(frozen),
        "input_probes": audit_input_probes,
        "iterations_knob": audit_iterations_knob,
        "spalding_saturation": audit_spalding_saturation,
        "production_autograd": audit_production_autograd,
        "reference_roots": audit_reference_roots,
        "validity_scope": lambda: audit_validity_scope(frozen),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Independent audit of the WMLES u_tau change.")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="re-render the documents from the existing evidence without recomputing blocks",
    )
    parser.add_argument(
        "--blocks",
        default="all",
        help="comma-separated subset of " + ",".join(BLOCK_ORDER) + " (default: all)",
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / "audit.json"
    results = {}
    if target.exists():
        results = json.loads(target.read_text(encoding="utf-8"))
    results["schema"] = "tensorlbm.wall_law_audit.v1"
    results["environment"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "torch_threads": 1,
    }
    results["frozen_evidence"] = {
        "path": "docs/theme_adapp_1229_1732_31/results.json",
        "schema": frozen["schema"],
        "generated_at_utc": frozen["generated_at_utc"],
    }
    results["predeclared"] = {
        "material_tol": MATERIAL_TOL,
        "new_direction_tol": NEW_DIRECTION_TOL,
        "log_region_y_plus": LOG_REGION_Y_PLUS,
        "fd_scan_scales": list(FD_SCAN_SCALES),
        "fd_scan_rows": [list(row) for row in SCAN_ROWS],
        "fp32_location_parameters": list(FP32_LOCATION_PARAMETERS),
        "grid_u": list(GRID_U),
        "grid_y": list(GRID_Y),
        "grid_nu": list(GRID_NU),
    }
    requested = ()
    if not args.render_only:
        requested = BLOCK_ORDER if args.blocks == "all" else tuple(
            name.strip() for name in args.blocks.split(",") if name.strip()
        )
    functions = _block_functions(frozen)
    for name in requested:
        results[name] = functions[name]()
        print(f"block {name} done", flush=True)
    missing = [name for name in BLOCK_ORDER if name not in results]
    results["partial"] = bool(missing)
    results["missing_blocks"] = missing
    if missing:
        replaced = []
        results = _sanitize(results, "$", replaced)
        results["non_finite_paths"] = replaced
        target.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("partial evidence written; missing blocks: " + ", ".join(missing))
        return
    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    results["findings"] = build_findings(results)
    results["disposition"] = {
        "merged_production_change": "approve with notes",
        "probe_contract": "request changes",
        "rationale": (
            "The bracket fix removes a real endpoint collapse for the pure log law and leaves the "
            "composite laws bitwise unchanged away from exactly zero velocity, so the merged "
            "production change is sound within its stated scope, but its docstring claim that the "
            "composite laws keep a valid lower bracket is wrong for Reichardt and needs a "
            "follow-up fix. The probe needs the u and y directions added to its contract tests, an "
            "explicit statement of the sub-log-region validity limit and of the zero-velocity "
            "convention, a residual guard on the iteration knob, and a documented input domain."
        ),
    }
    replaced = []
    results = _sanitize(results, "$", replaced)
    results["non_finite_paths"] = replaced
    target.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT_DIR / "table.md").write_text(render_table(results), encoding="utf-8")
    (OUT_DIR / "REVIEW.md").write_text(render_review(results), encoding="utf-8")
    claims = results["claims"]
    print(f"forward rows reproduced: {claims['forward']['actual_matches']}/{claims['forward']['rows']}")
    print(f"gradient rows reproduced: {claims['gradient']['pass_recomputed']}/{claims['gradient']['rows']}")
    print(f"regression points: {results['regression_matrix']['points']}")
    print(f"input probes: {results['input_probes']['count']}")
    print(f"non-finite values replaced: {len(replaced)}")
    print(f"findings: {[finding['id'] for finding in results['findings']]}")


if __name__ == "__main__":
    main()
