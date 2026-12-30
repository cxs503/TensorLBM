"""Reproducible epsilon-contract probe for the public SUBOFF AD geometry API.

The probe records the pre-repair behaviour of ``SuboffAdGeometry`` and
``suboff_fluid_weight`` for an explicit invalid-input inventory.  Valid float
and tensor controls provide bitwise numerical fingerprints, and tensor
epsilon gradients are checked against central finite differences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch

from tensorlbm.diff_voxelize import DiffParams
from tensorlbm.suboff_ad import SuboffAdGeometry, suboff_fluid_weight
from tensorlbm.suboff_fast_cpu import SuboffGrid

SCHEMA = "tensorlbm.suboff_public_epsilon_contract/v1"
TASK_KEY = "theme-adapp-1230-2130-94"
SOURCE = Path("src/tensorlbm/suboff_ad.py")


def _tensor(value: float, *, requires_grad: bool = False) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64, requires_grad=requires_grad)


INVALID_CASES: list[tuple[str, Callable[[], Any]]] = [
    ("zero", lambda: 0.0),
    ("negative", lambda: -0.5),
    ("nan", lambda: float("nan")),
    ("positive_infinity", lambda: float("inf")),
    ("negative_infinity", lambda: float("-inf")),
    ("boolean_true", lambda: True),
    ("string", lambda: "0.5"),
    ("none", lambda: None),
    ("complex", lambda: 0.5 + 0.0j),
    ("tensor_zero", lambda: _tensor(0.0)),
    ("tensor_negative", lambda: _tensor(-0.5)),
    ("tensor_nan", lambda: _tensor(float("nan"))),
    ("tensor_positive_infinity", lambda: _tensor(float("inf"))),
    ("tensor_vector", lambda: torch.tensor([0.5], dtype=torch.float64)),
    ("tensor_boolean", lambda: torch.tensor(True)),
    ("tensor_complex", lambda: torch.tensor(0.5 + 0.0j, dtype=torch.complex128)),
]


def _grid() -> SuboffGrid:
    return SuboffGrid.big(4.0)


def _describe(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor(dtype={value.dtype}, shape={tuple(value.shape)}, value={value.detach().tolist()})"
    return repr(value)


def _observe(label: str, fn: Callable[[], Any]) -> dict[str, Any]:
    try:
        value = fn()
    except Exception as exc:  # record the observed public failure mode, including crashes
        return {
            "entrypoint": label,
            "accepted": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    record: dict[str, Any] = {
        "entrypoint": label,
        "accepted": True,
        "error_type": None,
        "error": None,
    }
    if isinstance(value, torch.Tensor):
        record.update(
            {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "all_finite": bool(torch.isfinite(value).all()),
                "min": float(value.detach().min()),
                "max": float(value.detach().max()),
            }
        )
    return record


def _invalid_observations() -> dict[str, Any]:
    geometry: list[dict[str, Any]] = []
    function: list[dict[str, Any]] = []
    for name, factory in INVALID_CASES:
        epsilon = factory()
        geometry_record = _observe(
            "SuboffAdGeometry",
            lambda epsilon=epsilon: SuboffAdGeometry(
                _grid(), {}, epsilon=epsilon, device="cpu", dtype=torch.float64, weight_dtype=None
            ),
        )
        geometry_record["name"] = name
        geometry_record["epsilon"] = _describe(epsilon)
        geometry.append(geometry_record)

        params = DiffParams.from_values({}, requires_grad=True, dtype=torch.float64)
        function_record = _observe(
            "suboff_fluid_weight",
            lambda epsilon=epsilon, params=params: suboff_fluid_weight(
                _grid(), params, epsilon, device="cpu", dtype=torch.float64
            ),
        )
        function_record["name"] = name
        function_record["epsilon"] = _describe(epsilon)
        function.append(function_record)
    return {"geometry": geometry, "function": function}


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = [record["name"] for record in records if record["accepted"]]
    value_errors = [record for record in records if record["error_type"] == "ValueError"]
    return {
        "total": len(records),
        "accepted": len(accepted),
        "accepted_names": accepted,
        "value_error_rejected": len(value_errors),
        "other_error_rejected": len(records) - len(value_errors) - len(accepted),
    }


def _tensor_record(value: torch.Tensor) -> dict[str, Any]:
    detached = value.detach().cpu().contiguous()
    return {
        "dtype": str(detached.dtype),
        "shape": list(detached.shape),
        "sha256": hashlib.sha256(detached.numpy().tobytes()).hexdigest(),
        "weights": detached.tolist(),
    }


def _valid_controls() -> dict[str, Any]:
    grid = _grid()
    probe = torch.linspace(-1.0, 1.0, grid.nz * grid.ny * grid.nx, dtype=torch.float64).reshape(
        grid.nz, grid.ny, grid.nx
    )
    cases: list[tuple[str, Any, torch.dtype, torch.dtype | None]] = [
        ("float_0.1", 0.1, torch.float64, None),
        ("float_0.5", 0.5, torch.float64, None),
        ("float_2.0", 2.0, torch.float64, None),
        ("tensor_0.75", _tensor(0.75, requires_grad=True), torch.float64, None),
        ("tensor_0.75_split", _tensor(0.75, requires_grad=True), torch.float32, torch.float64),
    ]
    controls: dict[str, Any] = {}
    for name, epsilon, dtype, weight_dtype in cases:
        geom = SuboffAdGeometry(
            grid, {}, epsilon=epsilon, device="cpu", dtype=dtype, weight_dtype=weight_dtype
        )
        geometry_weight = geom.fluid_weight(dtype=dtype)
        params = DiffParams.from_values({}, requires_grad=True, dtype=dtype)
        function_weight = suboff_fluid_weight(grid, params, epsilon, device="cpu", dtype=dtype)
        controls[name] = {
            "epsilon": _describe(epsilon),
            "dtype": str(dtype),
            "weight_dtype": None if weight_dtype is None else str(weight_dtype),
            "geometry": _tensor_record(geometry_weight),
            "function": _tensor_record(function_weight),
            "objective": float((geometry_weight.detach().double() * probe).sum()),
        }
    return controls


def _gradient_case(entrypoint: str) -> dict[str, Any]:
    grid = _grid()
    probe = torch.linspace(-1.0, 1.0, grid.nz * grid.ny * grid.nx, dtype=torch.float64).reshape(
        grid.nz, grid.ny, grid.nx
    )

    def objective(epsilon: torch.Tensor | float) -> torch.Tensor:
        if entrypoint == "geometry":
            geom = SuboffAdGeometry(
                grid, {}, epsilon=epsilon, device="cpu", dtype=torch.float64, weight_dtype=None
            )
            weight = geom.fluid_weight(dtype=torch.float64)
        else:
            params = DiffParams.from_values({}, requires_grad=True, dtype=torch.float64)
            weight = suboff_fluid_weight(grid, params, epsilon, device="cpu", dtype=torch.float64)
        return (weight * probe).sum()

    epsilon = _tensor(0.75, requires_grad=True)
    loss = objective(epsilon)
    (grad_ad,) = torch.autograd.grad(loss, epsilon)
    h = 1e-5
    with torch.no_grad():
        plus = float(objective(0.75 + h))
        minus = float(objective(0.75 - h))
    grad_fd = (plus - minus) / (2.0 * h)
    grad_ad_value = float(grad_ad.detach())
    relative_error = abs(grad_ad_value - grad_fd) / max(abs(grad_ad_value), abs(grad_fd), 1e-300)
    return {
        "entrypoint": entrypoint,
        "value": 0.75,
        "fd_step": h,
        "loss_plus": plus,
        "loss_minus": minus,
        "grad_ad": grad_ad_value,
        "grad_fd": grad_fd,
        "relative_error": relative_error,
        "tolerance": 1e-6,
        "passed": bool(math.isfinite(relative_error) and relative_error <= 1e-6),
    }


def _compare_controls(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    for name, control in current.items():
        old = baseline["valid_controls"][name]
        for entrypoint in ("geometry", "function"):
            now_dtype = getattr(torch, control[entrypoint]["dtype"].removeprefix("torch."))
            old_dtype = getattr(torch, old[entrypoint]["dtype"].removeprefix("torch."))
            now_tensor = torch.tensor(control[entrypoint]["weights"], dtype=now_dtype)
            old_tensor = torch.tensor(old[entrypoint]["weights"], dtype=old_dtype)
            checks.append(
                {
                    "case": name,
                    "entrypoint": entrypoint,
                    "bitwise_equal": bool(torch.equal(now_tensor, old_tensor)),
                    "sha256_equal": control[entrypoint]["sha256"] == old[entrypoint]["sha256"],
                }
            )
    return {
        "total": len(checks),
        "bitwise_equal": sum(check["bitwise_equal"] for check in checks),
        "sha256_equal": sum(check["sha256_equal"] for check in checks),
        "checks": checks,
        "passed": all(check["bitwise_equal"] and check["sha256_equal"] for check in checks),
    }


def run_probe(baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    invalid = _invalid_observations()
    geometry_summary = _summary(invalid["geometry"])
    function_summary = _summary(invalid["function"])
    valid_controls = _valid_controls()
    gradients = [_gradient_case("geometry"), _gradient_case("function")]
    baseline_comparison = None if baseline is None else _compare_controls(valid_controls, baseline)
    invalid_ok = all(
        summary["accepted"] == 0
        and summary["value_error_rejected"] == summary["total"]
        and summary["other_error_rejected"] == 0
        for summary in (geometry_summary, function_summary)
    )
    gradients_ok = all(item["passed"] for item in gradients)
    baseline_ok = baseline_comparison is None or baseline_comparison["passed"]
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "invalid_cases": invalid,
        "invalid_summary": {"geometry": geometry_summary, "function": function_summary},
        "valid_controls": valid_controls,
        "baseline_comparison": baseline_comparison,
        "tensor_epsilon_gradients": gradients,
        "contract": {
            "all_invalid_rejected_with_value_error": bool(invalid_ok),
            "all_tensor_gradients_passed": bool(gradients_ok),
            "valid_controls_match_baseline": bool(baseline_ok),
            "passed": bool(invalid_ok and gradients_ok and baseline_ok),
        },
    }


def _markdown(data: dict[str, Any]) -> str:
    lines = [
        f"# {TASK_KEY} — public SUBOFF AD epsilon contract",
        "",
        "## Invalid-input observations",
        "",
        "| entrypoint | total | accepted | ValueError | other error |",
        "|---|---:|---:|---:|---:|",
    ]
    for entrypoint in ("geometry", "function"):
        summary = data["invalid_summary"][entrypoint]
        lines.append(
            f"| {entrypoint} | {summary['total']} | {summary['accepted']} | "
            f"{summary['value_error_rejected']} | {summary['other_error_rejected']} |"
        )
    lines += [
        "",
        "## Tensor epsilon gradients",
        "",
        "| entrypoint | AD | central difference | relative error | tolerance | passed |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for item in data["tensor_epsilon_gradients"]:
        lines.append(
            f"| {item['entrypoint']} | {item['grad_ad']:.17g} | {item['grad_fd']:.17g} | "
            f"{item['relative_error']:.6e} | {item['tolerance']:.1e} | {str(item['passed']).lower()} |"
        )
    comparison = data["baseline_comparison"]
    lines += ["", "## Valid-control baseline comparison", ""]
    if comparison is None:
        lines.append("Not requested; this run can be used to record the pre-repair baseline.")
    else:
        lines.append(
            f"- bitwise equal: {comparison['bitwise_equal']}/{comparison['total']}"
        )
        lines.append(f"- SHA-256 equal: {comparison['sha256_equal']}/{comparison['total']}")
        lines.append(f"- passed: `{str(comparison['passed']).lower()}`")
    lines += ["", "## Contract", "", f"- passed: `{str(data['contract']['passed']).lower()}`", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    data = run_probe(baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown_out.write_text(_markdown(data), encoding="utf-8")
    print(json.dumps(data["invalid_summary"], sort_keys=True))
    print(json.dumps(data["tensor_epsilon_gradients"], sort_keys=True))
    print(json.dumps(data["contract"], sort_keys=True))
    if args.check and not data["contract"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
