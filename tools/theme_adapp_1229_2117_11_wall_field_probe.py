"""Reproducible probe for broadcastable wall-law parameter fields."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (
    differentiable_solve_u_tau_field,
)
from tensorlbm.wall_model_les.laws import law_u_plus_scalar

SCHEMA = "tensorlbm.wall_field_ad.probe/v1"
LAWS = ("log", "spalding", "reichardt")
FLOOR_CASES = ("inactive_floor", "active_floor")
PARAMETERS = ("u", "y", "nu", "nu_floor", "kappa", "b")
THRESHOLDS = {
    "forward_max_rel_error": 1.0e-9,
    "fp64_ad_fd_max_rel_error": 1.0e-6,
    "fp32_ad_fp64_fd_max_rel_error": 1.0e-3,
    "broadcast_max_rel_error": 1.0e-12,
}
WEIGHTS = torch.arange(1.0, 7.0, dtype=torch.float64).reshape(2, 3)


def make_case(floor_case: str) -> dict[str, torch.Tensor]:
    """Fixed non-uniform field with either a fully active or inactive floor."""
    if floor_case not in FLOOR_CASES:
        raise ValueError(f"unknown floor case {floor_case!r}")
    u = torch.tensor([[0.03, 0.08, 0.15], [0.05, 0.10, 0.20]], dtype=torch.float64)
    y = torch.tensor([[1.0], [1.5]], dtype=torch.float64)
    if floor_case == "inactive_floor":
        nu = torch.tensor(
            [[1.0e-3, 1.2e-3, 8.0e-4], [3.0e-4, 4.0e-4, 1.5e-3]],
            dtype=torch.float64,
        )
        floor = torch.full((2, 3), 2.0e-4, dtype=torch.float64)
    else:
        nu = torch.tensor(
            [[1.0e-4, 1.2e-4, 8.0e-5], [2.0e-4, 3.0e-4, 1.5e-4]],
            dtype=torch.float64,
        )
        floor = torch.tensor(
            [[2.0e-4, 2.0e-4, 2.0e-4], [4.0e-4, 4.0e-4, 4.0e-4]],
            dtype=torch.float64,
        )
    kappa = torch.tensor(
        [[0.40, 0.41, 0.42], [0.39, 0.43, 0.41]], dtype=torch.float64
    )
    b = torch.tensor([[5.1, 5.2, 5.3], [5.0, 5.4, 5.2]], dtype=torch.float64)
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


def _objective(case: dict[str, torch.Tensor], law: str) -> torch.Tensor:
    out = _forward(case, law)
    return (out.square() * WEIGHTS.to(out.dtype)).sum()


def _relative_error(actual: float, reference: float) -> float:
    if reference == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - reference) / abs(reference)


def scalar_reference(
    u: float, y: float, nu: float, *, law: str, kappa: float, b: float
) -> float:
    """Independent scalar bisection using the scalar wall-law evaluator."""
    if u == 0.0:
        return 0.0
    lo = 0.0
    hi = max(8.0 * math.sqrt(u * nu / y), 1.0e-12)

    def residual(root: float) -> float:
        return root * law_u_plus_scalar(
            y * root / nu, law=law, kappa=kappa, b=b
        ) - u

    for _ in range(80):
        if residual(hi) >= 0.0:
            break
        hi *= 4.0
    else:  # pragma: no cover - defensive guard
        raise RuntimeError("scalar reference failed to expand its bracket")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def forward_reference(case: dict[str, torch.Tensor], law: str) -> torch.Tensor:
    rows = []
    for i in range(case["u"].shape[0]):
        row = []
        for j in range(case["u"].shape[1]):
            row.append(
                scalar_reference(
                    float(case["u"][i, j]),
                    float(case["y"][i, 0]),
                    max(float(case["nu"][i, j]), float(case["nu_floor"][i, j])),
                    law=law,
                    kappa=float(case["kappa"][i, j]),
                    b=float(case["b"][i, j]),
                )
            )
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float64)


def ad_gradients(
    case: dict[str, torch.Tensor], law: str, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    tensors = {
        name: case[name].to(dtype=dtype).clone().requires_grad_(True)
        for name in PARAMETERS
    }
    out = differentiable_solve_u_tau_field(
        tensors["u"],
        tensors["y"],
        tensors["nu"],
        nu_floor=tensors["nu_floor"],
        law=law,
        kappa=tensors["kappa"],
        b=tensors["b"],
    )
    loss = (out.square() * WEIGHTS.to(dtype=dtype)).sum()
    values = torch.autograd.grad(loss, tuple(tensors[name] for name in PARAMETERS))
    return dict(zip(PARAMETERS, values))


def fd_gradients(
    case: dict[str, torch.Tensor], law: str, *, rel_step: float = 1.0e-5
) -> dict[str, torch.Tensor]:
    """Elementwise central differences evaluated as one batched forward solve."""
    gradients = {}
    for name in PARAMETERS:
        value = case[name].detach().clone()
        count = value.numel()
        steps = torch.maximum(
            value.abs().reshape(-1) * rel_step,
            torch.full_like(value.reshape(-1), 1.0e-10),
        )
        plus = value.unsqueeze(0).repeat(2 * count, *([1] * value.ndim))
        minus = plus.clone()
        plus_flat = plus.reshape(2 * count, count)
        minus_flat = minus.reshape(2 * count, count)
        for index in range(count):
            plus_flat[index, index] += steps[index]
            minus_flat[count + index, index] -= steps[index]
        combined = torch.cat([plus[:count], minus[count:]], dim=0)
        batch = {}
        for key, tensor in case.items():
            if key == name:
                batch[key] = combined
            else:
                batch[key] = tensor.detach().unsqueeze(0).expand(2 * count, *tensor.shape)
        out = _forward(batch, law)
        objective = (out.square() * WEIGHTS.to(out.dtype)).sum(
            dim=tuple(range(1, out.ndim))
        )
        gradient = (objective[:count] - objective[count:]) / (2.0 * steps)
        gradients[name] = gradient.reshape(value.shape)
    return gradients


def _gradient_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    worst = 0.0
    for a, r in zip(actual.reshape(-1), reference.reshape(-1)):
        worst = max(worst, _relative_error(float(a), float(r)))
    return worst


def broadcast_reduction_check(law: str) -> dict[str, float]:
    case = make_case("active_floor")
    field = torch.full((2, 3), 0.41, dtype=torch.float64, requires_grad=True)
    scalar = torch.tensor(0.41, dtype=torch.float64, requires_grad=True)

    def loss_with(kappa):
        return (
            differentiable_solve_u_tau_field(
                case["u"],
                case["y"],
                case["nu"],
                nu_floor=case["nu_floor"],
                law=law,
                kappa=kappa,
                b=case["b"],
            ).square()
            * WEIGHTS
        ).sum()

    field_grad = torch.autograd.grad(loss_with(field), field)[0]
    scalar_grad = torch.autograd.grad(loss_with(scalar), scalar)[0]
    return {
        "field_gradient_sum": float(field_grad.sum()),
        "scalar_gradient": float(scalar_grad),
        "relative_error": _relative_error(
            float(scalar_grad), float(field_grad.sum())
        ),
    }


def zero_velocity_check(law: str) -> dict[str, object]:
    case = make_case("inactive_floor")
    case["u"] = torch.zeros_like(case["u"])
    gradients = ad_gradients(case, law, torch.float64)
    out = _forward(case, law)
    return {
        "output_max_abs": float(out.abs().max()),
        "gradient_max_abs": max(float(g.abs().max()) for g in gradients.values()),
    }


def invalid_input_checks() -> dict[str, object]:
    u = torch.tensor([0.03, 0.08], dtype=torch.float64)
    valid = dict(y=1.5, nu=1.0e-3, nu_floor=1.0e-4, law="spalding", kappa=0.41, b=5.2)
    checks: list[tuple[str, object, dict[str, object]]] = [
        ("u_nan", torch.tensor([float("nan"), 0.08], dtype=torch.float64), valid),
        ("u_inf", torch.tensor([float("inf"), 0.08], dtype=torch.float64), valid),
        ("u_negative", torch.tensor([-0.03, 0.08], dtype=torch.float64), valid),
        ("u_integer", torch.tensor([1, 2]), valid),
        ("u_not_tensor", [0.03, 0.08], valid),
        ("y_zero", u, {**valid, "y": 0.0}),
        ("y_negative", u, {**valid, "y": -1.0}),
        ("y_nonfinite", u, {**valid, "y": float("nan")}),
        ("nu_zero", u, {**valid, "nu": 0.0}),
        ("nu_negative", u, {**valid, "nu": -1.0e-3}),
        ("nu_infinite", u, {**valid, "nu": float("inf")}),
        ("floor_negative", u, {**valid, "nu_floor": -1.0e-4}),
        ("floor_nonfinite", u, {**valid, "nu_floor": float("nan")}),
        ("floor_kink", u, {**valid, "nu_floor": 1.0e-3}),
        ("kappa_zero", u, {**valid, "kappa": 0.0}),
        ("kappa_negative", u, {**valid, "kappa": -0.41}),
        ("kappa_infinite", u, {**valid, "kappa": float("inf")}),
        ("b_nonfinite", u, {**valid, "b": float("nan")}),
        ("bad_broadcast", u, {**valid, "y": torch.ones(3, dtype=torch.float64)}),
        ("iterations_zero", u, {**valid, "iterations": 0}),
        ("iterations_bool", u, {**valid, "iterations": True}),
        ("unknown_law", u, {**valid, "law": "unknown"}),
        (
            "spalding_out_of_range",
            torch.tensor([1.0e6], dtype=torch.float64),
            {**valid, "y": 1.0, "nu": 1.0e-8, "nu_floor": 0.0},
        ),
        ("iterations_one", u, {**valid, "iterations": 1}),
    ]
    rejected = []
    accepted = []
    for name, velocity, kwargs in checks:
        try:
            differentiable_solve_u_tau_field(velocity, **kwargs)
        except (TypeError, ValueError, RuntimeError) as exc:
            rejected.append({"name": name, "exception": type(exc).__name__})
        else:
            accepted.append(name)
    return {"total": len(checks), "rejected": rejected, "accepted": accepted}


def run_probe() -> dict[str, object]:
    rows = []
    for law in LAWS:
        for floor_case in FLOOR_CASES:
            case = make_case(floor_case)
            actual = _forward(case, law)
            reference = forward_reference(case, law)
            forward_error = float(((actual - reference).abs() / reference).max())
            ad64 = ad_gradients(case, law, torch.float64)
            fd64 = fd_gradients(case, law)
            ad32 = ad_gradients(case, law, torch.float32)
            fp64_errors = {
                name: _gradient_error(ad64[name], fd64[name]) for name in PARAMETERS
            }
            fp32_errors = {
                name: _gradient_error(ad32[name], fd64[name]) for name in PARAMETERS
            }
            rows.append(
                {
                    "law": law,
                    "floor_case": floor_case,
                    "forward_max_rel_error": forward_error,
                    "fp64_ad_fd_max_rel_error": max(fp64_errors.values()),
                    "fp32_ad_fp64_fd_max_rel_error": max(fp32_errors.values()),
                    "fp64_errors_by_parameter": fp64_errors,
                    "fp32_errors_by_parameter": fp32_errors,
                    "gradient_abs_sums": {
                        name: float(ad64[name].abs().sum()) for name in PARAMETERS
                    },
                }
            )

    broadcast = {law: broadcast_reduction_check(law) for law in LAWS}
    zero = {law: zero_velocity_check(law) for law in LAWS}
    invalid = invalid_input_checks()
    max_forward = max(row["forward_max_rel_error"] for row in rows)
    max_fp64 = max(row["fp64_ad_fd_max_rel_error"] for row in rows)
    max_fp32 = max(row["fp32_ad_fp64_fd_max_rel_error"] for row in rows)
    max_broadcast = max(item["relative_error"] for item in broadcast.values())
    invalid_ok = not invalid["accepted"] and invalid["total"] >= 16
    zero_ok = all(
        item["output_max_abs"] == 0.0 and item["gradient_max_abs"] == 0.0
        for item in zero.values()
    )
    passed = (
        max_forward <= THRESHOLDS["forward_max_rel_error"]
        and max_fp64 <= THRESHOLDS["fp64_ad_fd_max_rel_error"]
        and max_fp32 <= THRESHOLDS["fp32_ad_fp64_fd_max_rel_error"]
        and max_broadcast <= THRESHOLDS["broadcast_max_rel_error"]
        and invalid_ok
        and zero_ok
    )
    return {
        "schema": SCHEMA,
        "thresholds": THRESHOLDS,
        "laws": list(LAWS),
        "floor_cases": list(FLOOR_CASES),
        "parameters": list(PARAMETERS),
        "rows": rows,
        "broadcast_reduction": broadcast,
        "zero_velocity": zero,
        "invalid_inputs": invalid,
        "summary": {
            "forward_cases": len(rows),
            "max_forward_rel_error": max_forward,
            "max_fp64_ad_fd_rel_error": max_fp64,
            "max_fp32_ad_fp64_fd_rel_error": max_fp32,
            "max_broadcast_rel_error": max_broadcast,
            "invalid_rejected": len(invalid["rejected"]),
            "invalid_total": invalid["total"],
            "zero_velocity_exact": zero_ok,
            "pass": passed,
        },
    }


def serialize(result: dict[str, object]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def render_markdown(result: dict[str, object]) -> str:
    summary = result["summary"]
    lines = [
        "# Broadcastable wall-law parameter-field AD probe",
        "",
        "Fixed 2x3 fields; FP64 forward and implicit VJP; independent scalar bisection reference.",
        "",
        "| law | floor | forward rel err | FP64 AD/FD rel err | FP32 AD/FP64-FD rel err |",
        "|---|---|---:|---:|---:|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['law']} | {row['floor_case']} | "
            f"{row['forward_max_rel_error']:.3e} | "
            f"{row['fp64_ad_fd_max_rel_error']:.3e} | "
            f"{row['fp32_ad_fp64_fd_max_rel_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- Forward cases: {summary['forward_cases']}",
            f"- Maximum FP64 AD/FD relative error: {summary['max_fp64_ad_fd_rel_error']:.3e}",
            f"- Maximum FP32 AD/FP64-FD relative error: {summary['max_fp32_ad_fp64_fd_rel_error']:.3e}",
            f"- Maximum broadcast-reduction relative error: {summary['max_broadcast_rel_error']:.3e}",
            f"- Invalid inputs rejected: {summary['invalid_rejected']}/{summary['invalid_total']}",
            f"- Zero-velocity gradients exactly zero: {summary['zero_velocity_exact']}",
            f"- Overall: {'PASS' if summary['pass'] else 'FAIL'}",
            "",
            "Independent review: pending.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    result = run_probe()
    payload = serialize(result)
    if args.check:
        if args.output.read_text(encoding="utf-8") != payload:
            print("FAIL: stored evidence differs from a fresh probe")
            return 1
        print(f"PASS: {result['summary']['forward_cases']} forward cases; invalid {result['summary']['invalid_rejected']}/{result['summary']['invalid_total']}")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(f"{'PASS' if result['summary']['pass'] else 'FAIL'}: max FP64 AD/FD {result['summary']['max_fp64_ad_fd_rel_error']:.3e}; invalid {result['summary']['invalid_rejected']}/{result['summary']['invalid_total']}")
    return 0 if result["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
