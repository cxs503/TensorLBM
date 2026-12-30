"""Contract-parity probe for the roll-stream differentiable GEMM step.

The reference step is the contract owner.  This probe records invalid-input
behaviour and bitwise forward/VJP/HVP parity for valid fluid weights and
cumulant SGS coefficients.  It is intentionally small enough for CI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1230_0850_71_roll_step import differentiable_step_gemm_roll

TASK_KEY = "theme-adapp-1230-2119-85"
SCHEMA_VERSION = "tensorlbm.roll-step-contract-parity/v1"
ROOT = Path(__file__).resolve().parents[1]
SHAPE = (4, 4, 4)
TAU = 0.8
CLOSURES = (("C_s", 0.1), ("C_w", 0.5), ("C_v", 0.025))
Step = Callable[..., torch.Tensor | tuple[torch.Tensor, torch.Tensor]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2119)
    rho = torch.ones(SHAPE, dtype=dtype)
    velocity = 0.01 * torch.randn((3, *SHAPE), generator=generator, dtype=dtype)
    from tensorlbm.d3q19 import equilibrium3d

    return equilibrium3d(rho, velocity[0], velocity[1], velocity[2])


def _invalid_weights() -> dict[str, torch.Tensor]:
    return {
        "complex128": torch.full(SHAPE, 0.5 + 0.5j, dtype=torch.complex128),
        "bool": torch.ones(SHAPE, dtype=torch.bool),
        "int64": torch.ones(SHAPE, dtype=torch.int64),
        "wrong_shape": torch.ones((1, SHAPE[1], SHAPE[2]), dtype=torch.float64),
    }


def _valid_weight(scope: str, dtype: torch.dtype) -> torch.Tensor | None:
    if scope == "none":
        return None
    if scope == "full":
        return torch.zeros(SHAPE, dtype=dtype)
    weight = torch.ones(SHAPE, dtype=dtype)
    weight[1:3, 1:3, 1:3] = 0.0
    if scope == "noncontiguous":
        weight = weight.transpose(0, 1)
        assert not weight.is_contiguous()
    return weight


def _observe_invalid_weight(step: Step, weight: torch.Tensor) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            output = step(_state(), TAU, weight=weight)
        except Exception as exc:  # evidence must distinguish controlled rejection
            return {
                "accepted": False,
                "exception": type(exc).__name__,
                "message": str(exc),
                "warning_count": len(caught),
            }
    return {
        "accepted": True,
        "exception": None,
        "message": "accepted",
        "warning_count": len(caught),
        "output_shape": list(output.shape),
        "output_sha256": _tensor_sha256(output),
    }


def _forward_backward_hvp(
    step: Step,
    *,
    dtype: torch.dtype,
    weight: torch.Tensor | None,
    closure: tuple[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    f = _state(dtype).requires_grad_(True)
    tau = torch.tensor(TAU, dtype=dtype, requires_grad=True)
    inputs: list[torch.Tensor] = [f, tau]
    kwargs = {"weight": weight, "return_probe": True}
    if weight is not None:
        weight = weight.detach().clone().requires_grad_(True)
        kwargs["weight"] = weight
        inputs.append(weight)
    if closure is not None:
        name, value = closure
        coefficient = torch.tensor(value, dtype=dtype, requires_grad=True)
        kwargs.update(collision="cumulant", **{name: coefficient})
        inputs.append(coefficient)
    output, probe = step(f, tau, **kwargs)
    loss = output.square().mean() + 0.3 * probe.square().mean()
    gradients = torch.autograd.grad(loss, inputs, create_graph=True)
    generator = torch.Generator().manual_seed(2120)
    direction = torch.randn(f.shape, generator=generator, dtype=dtype)
    hvp = torch.autograd.grad((gradients[0] * direction).sum(), f)[0]
    result = {
        "output": output.detach(),
        "probe": probe.detach(),
        "hvp_f": hvp.detach(),
    }
    for index, gradient in enumerate(gradients):
        result[f"grad_{index}"] = gradient.detach()
    return result


def _compare(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> dict:
    keys = sorted(left)
    assert keys == sorted(right)
    equal = {key: torch.equal(left[key], right[key]) for key in keys}
    max_abs = {
        key: float((left[key] - right[key]).abs().max()) for key in keys
    }
    return {
        "bitwise_equal": all(equal.values()),
        "fields_equal": equal,
        "max_abs_diff": max_abs,
        "left_sha256": {key: _tensor_sha256(left[key]) for key in keys},
        "right_sha256": {key: _tensor_sha256(right[key]) for key in keys},
    }


def _valid_rows() -> list[dict]:
    rows = []
    for dtype in (torch.float32, torch.float64):
        for scope in ("none", "band", "full", "noncontiguous"):
            weight = _valid_weight(scope, dtype)
            reference = _forward_backward_hvp(
                differentiable_step_gemm, dtype=dtype, weight=weight
            )
            roll = _forward_backward_hvp(
                differentiable_step_gemm_roll, dtype=dtype, weight=weight
            )
            rows.append(
                {
                    "dtype": str(dtype),
                    "scope": scope,
                    **_compare(reference, roll),
                }
            )
    return rows


def _sgs_rows() -> list[dict]:
    rows = []
    for closure in CLOSURES:
        reference = _forward_backward_hvp(
            differentiable_step_gemm,
            dtype=torch.float64,
            weight=_valid_weight("band", torch.float64),
            closure=closure,
        )
        try:
            roll = _forward_backward_hvp(
                differentiable_step_gemm_roll,
                dtype=torch.float64,
                weight=_valid_weight("band", torch.float64),
                closure=closure,
            )
        except Exception as exc:
            rows.append(
                {
                    "closure": closure[0],
                    "bitwise_equal": False,
                    "exception": type(exc).__name__,
                    "message": str(exc),
                }
            )
        else:
            rows.append({"closure": closure[0], **_compare(reference, roll)})
    return rows


def _invalid_sgs_cases() -> list[tuple[str, str, dict]]:
    return [
        ("negative", "cumulant", {"C_s": -0.1}),
        ("nan", "cumulant", {"C_w": float("nan")}),
        ("inf", "cumulant", {"C_v": float("inf")}),
        ("bool", "cumulant", {"C_s": True}),
        ("complex", "cumulant", {"C_w": 1.0 + 2.0j}),
        ("list", "cumulant", {"C_v": [0.1]}),
        ("string", "cumulant", {"C_s": "0.1"}),
        (
            "vector-tensor",
            "cumulant",
            {"C_w": torch.tensor([0.1], dtype=torch.float64)},
        ),
        (
            "sparse-tensor",
            "cumulant",
            {"C_v": torch.tensor(0.1, dtype=torch.float64).to_sparse()},
        ),
        (
            "meta-tensor",
            "cumulant",
            {"C_s": torch.tensor(0.1, dtype=torch.float64, device="meta")},
        ),
        (
            "learnable-zero",
            "cumulant",
            {"C_s": torch.tensor(0.0, dtype=torch.float64, requires_grad=True)},
        ),
        ("multiple-active", "cumulant", {"C_s": 0.1, "C_w": 0.5}),
        ("bgk-active", "bgk", {"C_s": 0.1}),
        ("mrt-active", "mrt", {"C_w": 0.5}),
        (
            "bgk-vector",
            "bgk",
            {"C_s": torch.tensor([0.1], dtype=torch.float64)},
        ),
        ("mrt-nan", "mrt", {"C_v": float("nan")}),
    ]


def _observe_invalid_sgs(step: Step, collision: str, kwargs: dict) -> dict:
    try:
        step(_state(), TAU, collision=collision, **kwargs)
    except Exception as exc:
        return {"accepted": False, "exception": type(exc).__name__, "message": str(exc)}
    return {"accepted": True, "exception": None, "message": "accepted"}


def _invalid_sgs_rows() -> list[dict]:
    rows = []
    for label, collision, kwargs in _invalid_sgs_cases():
        reference = _observe_invalid_sgs(differentiable_step_gemm, collision, kwargs)
        roll = _observe_invalid_sgs(differentiable_step_gemm_roll, collision, kwargs)
        rows.append(
            {
                "case": label,
                "reference": reference,
                "roll": roll,
                "contract_equal": reference == roll,
            }
        )
    return rows


def run_probe() -> dict:
    invalid_weights = []
    for name, weight in _invalid_weights().items():
        reference = _observe_invalid_weight(differentiable_step_gemm, weight)
        roll = _observe_invalid_weight(differentiable_step_gemm_roll, weight)
        invalid_weights.append(
            {
                "case": name,
                "reference": reference,
                "roll": roll,
                "contract_equal": reference == roll,
            }
        )
    valid = _valid_rows()
    sgs = _sgs_rows()
    invalid_sgs = _invalid_sgs_rows()
    checks = {
        "invalid_weights_reference_rejected_4_of_4": all(
            not row["reference"]["accepted"] for row in invalid_weights
        ),
        "invalid_weights_roll_rejected_4_of_4": all(
            not row["roll"]["accepted"] for row in invalid_weights
        ),
        "invalid_weights_contract_equal_4_of_4": all(
            row["contract_equal"] for row in invalid_weights
        ),
        "valid_weight_forward_vjp_hvp_bitwise_8_of_8": all(
            row["bitwise_equal"] for row in valid
        ),
        "cumulant_sgs_forward_vjp_hvp_bitwise_3_of_3": all(
            row["bitwise_equal"] for row in sgs
        ),
        "invalid_sgs_contract_equal_16_of_16": all(
            row["contract_equal"] for row in invalid_sgs
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "source_sha256": {
            "src/tensorlbm/gemm_step.py": _sha256(ROOT / "src/tensorlbm/gemm_step.py"),
            "src/tensorlbm/theme_adapp_1230_0850_71_roll_step.py": _sha256(
                ROOT / "src/tensorlbm/theme_adapp_1230_0850_71_roll_step.py"
            ),
        },
        "config": {
            "shape": list(SHAPE),
            "tau": TAU,
            "dtypes": [str(torch.float32), str(torch.float64)],
            "valid_scopes": ["none", "band", "full", "noncontiguous"],
            "closures": dict(CLOSURES),
            "loss": "mean(output^2) + 0.3*mean(probe^2)",
            "hvp": "d/d f of <grad_f loss, fixed direction>",
        },
        "invalid_weights": invalid_weights,
        "valid_weights": valid,
        "cumulant_sgs": sgs,
        "invalid_sgs": invalid_sgs,
        "summary": {
            "checks": len(checks),
            "passed": sum(bool(value) for value in checks.values()),
            "pass": all(bool(value) for value in checks.values()),
            "check_results": checks,
            "roll_invalid_weight_false_accepts": sum(
                row["roll"]["accepted"] for row in invalid_weights
            ),
            "valid_weight_bitwise_equal": sum(
                row["bitwise_equal"] for row in valid
            ),
            "cumulant_sgs_bitwise_equal": sum(row["bitwise_equal"] for row in sgs),
            "invalid_sgs_contract_equal": sum(
                row["contract_equal"] for row in invalid_sgs
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["summary"], allow_nan=False))
    return 0 if payload["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
