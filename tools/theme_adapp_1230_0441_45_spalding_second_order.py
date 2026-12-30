#!/usr/bin/env python3
"""Reproduce and regress the Spalding wall-law second-order AD defect."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable

import torch

torch.set_num_threads(1)

from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (
    _solve_forward,
    differentiable_solve_u_tau_field,
)
from tensorlbm.wall_model_les.laws import spalding_u_plus

SCHEMA = "tensorlbm.wall-law-second-order/v1"
PARAMETERS = ("u", "y", "nu", "nu_floor", "kappa", "b")
LAWS = ("log", "reichardt", "spalding")
HVP_LIMIT = 1.0e-6
FD_STEP = 1.0e-6


class _LegacyFieldWallLawUTau(torch.autograd.Function):
    """Frozen pre-fix backward, retained only as a negative control."""

    @staticmethod
    def forward(ctx, u, y, nu, nu_floor, kappa, b, law, iterations):
        nu_eff = torch.maximum(nu, nu_floor)
        root = _solve_forward(u, y, nu_eff, kappa, b, law=law, iterations=iterations)
        ctx.save_for_backward(u, y, nu, nu_floor, kappa, b, root)
        ctx.law = law
        return root

    @staticmethod
    def backward(ctx, grad_output):
        u, y, nu, nu_floor, kappa, b, root = ctx.saved_tensors
        grad = grad_output.to(torch.float64)
        nu_eff = torch.maximum(nu, nu_floor)
        positive = u > 0.0
        ones = torch.ones_like(root)
        x = torch.where(positive, root, ones)
        z = torch.where(positive, y * x / nu_eff, ones)

        if ctx.law == "log":
            log_z = torch.log(z)
            f = log_z / kappa + b
            f_z = 1.0 / (kappa * z)
            f_kappa = -log_z / kappa.square()
            f_b = torch.ones_like(z)
        elif ctx.law == "reichardt":
            exp_11 = torch.exp(-z / 11.0)
            exp_3 = torch.exp(-z / 3.0)
            f = torch.log1p(kappa * z) / kappa + 7.8 * (
                1.0 - exp_11 - (z / 11.0) * exp_3
            )
            f_z = 1.0 / (1.0 + kappa * z) + 7.8 * (
                exp_11 / 11.0 - exp_3 / 11.0 + (z / 33.0) * exp_3
            )
            f_kappa = (
                kappa * z / (1.0 + kappa * z) - torch.log1p(kappa * z)
            ) / kappa.square()
            f_b = torch.zeros_like(z)
        else:
            a = torch.exp(-kappa * b)
            u_plus = spalding_u_plus(z, kappa=kappa, a=a)
            ku = kappa * u_plus
            exp_ku = torch.exp(ku)
            bracket = exp_ku - 1.0 - ku - 0.5 * ku.square() - ku.pow(3) / 6.0
            y_u = 1.0 + a * (
                kappa * exp_ku
                - kappa
                - kappa.square() * u_plus
                - 0.5 * kappa.pow(3) * u_plus.square()
            )
            y_kappa_explicit = a * (
                u_plus * exp_ku
                - u_plus
                - kappa * u_plus.square()
                - 0.5 * kappa.square() * u_plus.pow(3)
            )
            y_kappa = y_kappa_explicit - b * a * bracket
            y_b = -kappa * a * bracket
            f = u_plus
            f_z = 1.0 / y_u
            f_kappa = -y_kappa / y_u
            f_b = -y_b / y_u

        r_x = f + x * f_z * (y / nu_eff)
        r_kappa = x * f_kappa
        r_b = x * f_b
        r_nu = -x * f_z * z / nu_eff
        r_y = x * f_z * x / nu_eff
        safe_r_x = torch.where(positive, r_x, torch.ones_like(r_x))
        factor = torch.where(positive, -grad / safe_r_x, torch.zeros_like(grad))
        grad_u = torch.where(positive, grad / safe_r_x, torch.zeros_like(grad))
        grad_y = factor * r_y
        grad_nu_eff = factor * r_nu
        grad_kappa = factor * r_kappa
        grad_b = factor * r_b
        active_floor = nu_floor > nu
        grad_nu = torch.where(active_floor, torch.zeros_like(grad_nu_eff), grad_nu_eff)
        grad_floor = torch.where(active_floor, grad_nu_eff, torch.zeros_like(grad_nu_eff))
        return grad_u, grad_y, grad_nu, grad_floor, grad_kappa, grad_b, None, None


def _case(*, active_floor: bool) -> tuple[list[torch.Tensor], torch.Tensor]:
    parameters = [
        torch.tensor([0.03, 0.08], dtype=torch.float64),
        torch.tensor(1.5, dtype=torch.float64),
        torch.tensor(1.0e-3 if active_floor else 2.0e-3, dtype=torch.float64),
        torch.tensor(2.0e-3 if active_floor else 1.0e-3, dtype=torch.float64),
        torch.tensor(0.41, dtype=torch.float64),
        torch.tensor(5.2, dtype=torch.float64),
    ]
    weights = torch.tensor([0.7, 0.9], dtype=torch.float64)
    return parameters, weights


def _objective(law: str, weights: torch.Tensor, *, legacy: bool = False):
    def objective(parameters: list[torch.Tensor]) -> torch.Tensor:
        u, y, nu, nu_floor, kappa, b = parameters
        if legacy:
            fields = torch.broadcast_tensors(u, y, nu, nu_floor, kappa, b)
            root = _LegacyFieldWallLawUTau.apply(*fields, law, 60)
        else:
            root = differentiable_solve_u_tau_field(
                u,
                y,
                nu,
                nu_floor=nu_floor,
                law=law,
                kappa=kappa,
                b=b,
                iterations=60,
            )
        return (weights * root.square()).sum()

    return objective


def _direction(parameter: torch.Tensor) -> torch.Tensor:
    if parameter.ndim == 0:
        return torch.ones_like(parameter)
    direction = torch.arange(
        1, parameter.numel() + 1, dtype=parameter.dtype
    ).reshape(parameter.shape)
    return direction / direction.norm()


def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm(actual - reference)
    denominator = torch.linalg.vector_norm(reference)
    if float(denominator) == 0.0:
        return 0.0 if float(numerator) == 0.0 else math.inf
    return float(numerator / denominator)


def _hvp_and_gradient_fd(
    objective: Callable[[list[torch.Tensor]], torch.Tensor],
    parameters: list[torch.Tensor],
    index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    direction = _direction(parameters[index])
    leaves = [value.detach().clone().requires_grad_(True) for value in parameters]
    gradients = torch.autograd.grad(objective(leaves), leaves, create_graph=True)
    if gradients[index].requires_grad:
        (hvp,) = torch.autograd.grad(
            (gradients[index] * direction).sum(), leaves[index]
        )
    else:
        hvp = torch.zeros_like(leaves[index])

    plus = [value.detach().clone() for value in parameters]
    minus = [value.detach().clone() for value in parameters]
    plus[index] = (plus[index] + FD_STEP * direction).requires_grad_(True)
    minus[index] = (minus[index] - FD_STEP * direction).requires_grad_(True)
    grad_plus = torch.autograd.grad(objective(plus), plus[index])[0]
    grad_minus = torch.autograd.grad(objective(minus), minus[index])[0]
    gradient_fd = (grad_plus - grad_minus) / (2.0 * FD_STEP)
    return hvp.detach().reshape(-1), gradient_fd.detach().reshape(-1)


def _gradient_and_fd(
    objective: Callable[[list[torch.Tensor]], torch.Tensor],
    parameters: list[torch.Tensor],
    index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    leaf = parameters[index].detach().clone().requires_grad_(True)
    local = [value.detach().clone() for value in parameters]
    local[index] = leaf
    (gradient,) = torch.autograd.grad(objective(local), leaf)
    if parameters[index].ndim == 0:
        plus = [value.detach().clone() for value in parameters]
        minus = [value.detach().clone() for value in parameters]
        plus[index] = plus[index] + FD_STEP
        minus[index] = minus[index] - FD_STEP
        gradient_fd = (objective(plus) - objective(minus)) / (2.0 * FD_STEP)
        return gradient.detach().reshape(-1), gradient_fd.detach().reshape(1)

    columns = []
    for element in range(parameters[index].numel()):
        plus = [value.detach().clone() for value in parameters]
        minus = [value.detach().clone() for value in parameters]
        plus[index].reshape(-1)[element] += FD_STEP
        minus[index].reshape(-1)[element] -= FD_STEP
        columns.append((objective(plus) - objective(minus)) / (2.0 * FD_STEP))
    return gradient.detach().reshape(-1), torch.stack(columns).detach()


def _gradgradcheck(law: str, *, legacy: bool = False) -> dict[str, object]:
    parameters, _ = _case(active_floor=True)
    leaves = [value.detach().clone().requires_grad_(True) for value in parameters]
    objective = _objective(law, torch.ones(2, dtype=torch.float64), legacy=legacy)

    def field(u, y, nu, nu_floor, kappa, b):
        return objective([u, y, nu, nu_floor, kappa, b])

    try:
        passed = bool(
            torch.autograd.gradgradcheck(
                field,
                tuple(leaves),
                eps=1.0e-6,
                atol=1.0e-4,
                rtol=1.0e-3,
            )
        )
        return {"passed": passed, "error": None}
    except Exception as exc:  # negative-control evidence must retain the failure
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def run_probe() -> dict[str, object]:
    hvp_records = []
    for law in LAWS:
        for regime in ("active_floor", "inactive_floor"):
            parameters, weights = _case(active_floor=regime == "active_floor")
            objective = _objective(law, weights)
            for index, name in enumerate(PARAMETERS):
                hvp, gradient_fd = _hvp_and_gradient_fd(objective, parameters, index)
                error = _relative_l2(hvp, gradient_fd)
                hvp_records.append(
                    {
                        "law": law,
                        "floor_regime": regime,
                        "parameter": name,
                        "hvp_l2": float(torch.linalg.vector_norm(hvp)),
                        "gradient_fd_l2": float(torch.linalg.vector_norm(gradient_fd)),
                        "relative_l2_error": error,
                        "within_1e_6": error <= HVP_LIMIT,
                    }
                )

    first_order_records = []
    for regime in ("active_floor",):
        parameters, weights = _case(active_floor=regime == "active_floor")
        objective = _objective("spalding", weights)
        for index, name in enumerate(PARAMETERS):
            gradient, gradient_fd = _gradient_and_fd(objective, parameters, index)
            error = _relative_l2(gradient, gradient_fd)
            first_order_records.append(
                {
                    "floor_regime": regime,
                    "parameter": name,
                    "ad_l2": float(torch.linalg.vector_norm(gradient)),
                    "fd_l2": float(torch.linalg.vector_norm(gradient_fd)),
                    "relative_l2_error": error,
                    "within_1e_6": error <= HVP_LIMIT,
                }
            )

    legacy_records = []
    for regime in ("active_floor",):
        parameters, weights = _case(active_floor=regime == "active_floor")
        objective = _objective("spalding", weights, legacy=True)
        for index, name in enumerate(PARAMETERS):
            hvp, gradient_fd = _hvp_and_gradient_fd(objective, parameters, index)
            error = _relative_l2(hvp, gradient_fd)
            legacy_records.append(
                {
                    "floor_regime": regime,
                    "parameter": name,
                    "relative_l2_error": error,
                    "within_1e_6": error <= HVP_LIMIT,
                }
            )

    parameters, _ = _case(active_floor=True)
    current_root = differentiable_solve_u_tau_field(
        parameters[0],
        parameters[1],
        parameters[2],
        nu_floor=parameters[3],
        law="spalding",
        kappa=parameters[4],
        b=parameters[5],
        iterations=60,
    )
    legacy_root = _LegacyFieldWallLawUTau.apply(
        *torch.broadcast_tensors(*parameters), "spalding", 60
    )
    forward_max_abs_diff = float((current_root - legacy_root).abs().max())
    current_leaves = [value.detach().clone().requires_grad_(True) for value in parameters]
    legacy_leaves = [value.detach().clone().requires_grad_(True) for value in parameters]
    current_gradients = torch.autograd.grad(
        _objective("spalding", torch.ones(2, dtype=torch.float64))(current_leaves),
        current_leaves,
    )
    legacy_gradients = torch.autograd.grad(
        _objective("spalding", torch.ones(2, dtype=torch.float64), legacy=True)(legacy_leaves),
        legacy_leaves,
    )
    first_order_max_abs_diff = max(
        float((left - right).abs().max())
        for left, right in zip(current_gradients, legacy_gradients, strict=True)
    )

    gradgradcheck = {law: _gradgradcheck(law, legacy=False) for law in LAWS}
    legacy_gradgradcheck = _gradgradcheck("spalding", legacy=True)
    current_max_hvp = max(record["relative_l2_error"] for record in hvp_records)
    current_max_first = max(
        record["relative_l2_error"] for record in first_order_records
    )
    legacy_max = max(record["relative_l2_error"] for record in legacy_records)
    return {
        "schema": SCHEMA,
        "settings": {
            "dtype": "float64",
            "fd_step": FD_STEP,
            "hvp_relative_l2_limit": HVP_LIMIT,
            "velocity": [0.03, 0.08],
            "iterations": 60,
            "y": 1.5,
            "kappa": 0.41,
            "b": 5.2,
            "laws": list(LAWS),
            "parameters": list(PARAMETERS),
        },
        "gradgradcheck": gradgradcheck,
        "legacy_spalding_gradgradcheck": legacy_gradgradcheck,
        "forward_equivalence": {
            "current_vs_legacy_max_abs_diff": forward_max_abs_diff,
            "bitwise_equal": forward_max_abs_diff == 0.0,
            "first_order_current_vs_legacy_max_abs_diff": first_order_max_abs_diff,
            "first_order_bitwise_equal": first_order_max_abs_diff == 0.0,
        },
        "hvp": hvp_records,
        "first_order": first_order_records,
        "legacy_negative_control": legacy_records,
        "summary": {
            "hvp_checks": len(hvp_records),
            "hvp_within_1e_6": sum(record["within_1e_6"] for record in hvp_records),
            "max_hvp_relative_l2_error": current_max_hvp,
            "first_order_checks": len(first_order_records),
            "first_order_within_1e_6": sum(
                record["within_1e_6"] for record in first_order_records
            ),
            "max_first_order_relative_l2_error": current_max_first,
            "legacy_checks": len(legacy_records),
            "legacy_failures": sum(
                not record["within_1e_6"] for record in legacy_records
            ),
            "legacy_max_relative_l2_error": legacy_max,
            "all_current_gradgradcheck_passed": all(
                item["passed"] for item in gradgradcheck.values()
            ),
        },
    }


def _finalize(result: dict[str, object]) -> dict[str, object]:
    # Fill the gradgradcheck summary without rerunning it.
    result["summary"]["all_current_gradgradcheck_passed"] = all(
        result["gradgradcheck"][law]["passed"] for law in LAWS
    )
    result["summary"]["legacy_gradgradcheck_rejected"] = not result[
        "legacy_spalding_gradgradcheck"
    ]["passed"]
    result["summary"]["overall_pass"] = bool(
        result["summary"]["hvp_within_1e_6"] == result["summary"]["hvp_checks"]
        and result["summary"]["first_order_within_1e_6"]
        == result["summary"]["first_order_checks"]
        and result["summary"]["all_current_gradgradcheck_passed"]
        and result["summary"]["legacy_gradgradcheck_rejected"]
        and result["summary"]["legacy_failures"] >= 4
        and result["forward_equivalence"]["bitwise_equal"]
        and result["forward_equivalence"]["first_order_bitwise_equal"]
    )
    return result


def serialize(result: dict[str, object]) -> str:
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(result: dict[str, object]) -> str:
    summary = result["summary"]
    lines = [
        "# Spalding wall-law second-order AD regression",
        "",
        "## Result",
        "",
        f"- HVP checks within 1e-6: {summary['hvp_within_1e_6']}/{summary['hvp_checks']}",
        f"- Maximum current HVP relative L2 error: {summary['max_hvp_relative_l2_error']:.3e}",
        f"- First-order checks within 1e-6: {summary['first_order_within_1e_6']}/{summary['first_order_checks']}",
        f"- Maximum first-order relative L2 error: {summary['max_first_order_relative_l2_error']:.3e}",
        f"- Legacy negative-control failures: {summary['legacy_failures']}/{summary['legacy_checks']}",
        f"- Legacy maximum relative L2 error: {summary['legacy_max_relative_l2_error']:.3e}",
        f"- Current gradgradcheck: {summary['all_current_gradgradcheck_passed']}",
        f"- Legacy Spalding gradgradcheck rejected: {summary['legacy_gradgradcheck_rejected']}",
        f"- Forward bitwise equivalence: {result['forward_equivalence']['bitwise_equal']}",
        f"- First-order bitwise equivalence: {result['forward_equivalence']['first_order_bitwise_equal']}",
        "",
        "## Current HVP errors",
        "",
        "| law | floor regime | parameter | relative L2 | <=1e-6 |",
        "|---|---|---|---:|---|",
    ]
    for record in result["hvp"]:
        lines.append(
            f"| {record['law']} | {record['floor_regime']} | {record['parameter']} | "
            f"{record['relative_l2_error']:.3e} | {record['within_1e_6']} |"
        )
    lines.extend(
        [
            "",
            "## Legacy negative control",
            "",
            "| floor regime | parameter | relative L2 | <=1e-6 |",
            "|---|---|---:|---|",
        ]
    )
    for record in result["legacy_negative_control"]:
        lines.append(
            f"| {record['floor_regime']} | {record['parameter']} | "
            f"{record['relative_l2_error']:.3e} | {record['within_1e_6']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The pre-fix Spalding backward differentiates the Boolean branch selections of a bisection inverse. "
            "The repaired path keeps the same forward root but uses the analytic derivative of Spalding's inverse "
            "inside the implicit wall-law backward. Exact-zero controls are retained for the inactive viscosity "
            "branch and for Reichardt's unused intercept.",
            "",
            "This is numerical AD evidence, not a physical SUBOFF drag validation. Independent engineering verification remains pending.",
        ]
    )
    return "\n".join(lines) + "\n"


def check(saved: dict[str, object]) -> bool:
    expected = _finalize(run_probe())
    keys = (
        "hvp_within_1e_6",
        "hvp_checks",
        "first_order_within_1e_6",
        "first_order_checks",
        "legacy_failures",
        "legacy_checks",
        "all_current_gradgradcheck_passed",
        "legacy_gradgradcheck_rejected",
        "overall_pass",
    )
    if any(saved["summary"][key] != expected["summary"][key] for key in keys):
        return False
    if saved["forward_equivalence"] != expected["forward_equivalence"]:
        return False
    for section in ("hvp", "first_order", "legacy_negative_control"):
        if len(saved[section]) != len(expected[section]):
            return False
        for left, right in zip(saved[section], expected[section], strict=True):
            for key in ("law", "floor_regime", "parameter", "within_1e_6"):
                if key in right and left.get(key) != right[key]:
                    return False
            if not math.isclose(
                float(left["relative_l2_error"]),
                float(right["relative_l2_error"]),
                rel_tol=1.0e-12,
                abs_tol=1.0e-15,
            ):
                return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        ok = check(result)
        args.output.with_suffix(".check.txt").write_text(
            ("PASS" if ok else "FAIL") + "\n", encoding="utf-8"
        )
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1

    result = _finalize(run_probe())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialize(result), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    summary = result["summary"]
    print(
        "HVP {}/{}; first-order {}/{}; legacy failures {}/{}; overall {}".format(
            summary["hvp_within_1e_6"],
            summary["hvp_checks"],
            summary["first_order_within_1e_6"],
            summary["first_order_checks"],
            summary["legacy_failures"],
            summary["legacy_checks"],
            summary["overall_pass"],
        )
    )
    return 0 if summary["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
