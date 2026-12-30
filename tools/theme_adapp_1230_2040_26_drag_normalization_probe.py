"""Fail-closed contract probe for differentiable SUBOFF drag normalisation.

The probe keeps a verbatim copy of the pre-fix formula as the legacy reference,
classifies 42 predeclared invalid inputs, checks 12 valid controls bitwise, and
compares four analytical gradients plus one real micro-rollout against the
legacy graph.  It uses no experimental data and makes no engineering-accuracy
claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import struct
from pathlib import Path
from typing import Any

import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

TASK_KEY = "theme-adapp-1230-2040-26"
SCHEMA_VERSION = 1
REL_TOL = 1.0e-12


def _tensor(value: Any, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.tensor(value, dtype=dtype)


# ``None`` in the ratio slot means "use the configured ratio" and is therefore
# deliberately not an invalid case.  Zero-dimensional integer tensors are real
# scalars and are also deliberately accepted; bool/complex/non-scalar tensors
# are not.
INVALID_CASES: list[tuple[str, Any, Any, dict[str, Any]]] = [
    ("fx_nan", float("nan"), 0.0583, {}),
    ("fx_pos_inf", float("inf"), 0.0583, {}),
    ("fx_neg_inf", -float("inf"), 0.0583, {}),
    ("fx_bool", True, 0.0583, {}),
    ("fx_string", "1.0", 0.0583, {}),
    ("fx_complex", 1.0 + 0.0j, 0.0583, {}),
    ("fx_none", None, 0.0583, {}),
    ("fx_tensor_nan", _tensor(float("nan")), 0.0583, {}),
    ("fx_tensor_inf", _tensor(float("inf")), 0.0583, {}),
    ("fx_tensor_bool", _tensor(True, torch.bool), 0.0583, {}),
    ("fx_tensor_complex", _tensor(1.0 + 0.0j, torch.complex128), 0.0583, {}),
    ("fx_tensor_vector", _tensor([1.0, 2.0]), 0.0583, {}),
    ("r_nan", 2.0, float("nan"), {}),
    ("r_pos_inf", 2.0, float("inf"), {}),
    ("r_neg_inf", 2.0, -float("inf"), {}),
    ("r_zero", 2.0, 0.0, {}),
    ("r_negative", 2.0, -0.0583, {}),
    ("r_bool", 2.0, True, {}),
    ("r_string", 2.0, "0.0583", {}),
    ("r_complex", 2.0, 0.0583 + 0.0j, {}),
    ("r_tensor_nan", 2.0, _tensor(float("nan")), {}),
    ("r_tensor_inf", 2.0, _tensor(float("inf")), {}),
    ("r_tensor_zero", 2.0, _tensor(0.0), {}),
    ("r_tensor_negative", 2.0, _tensor(-0.0583), {}),
    ("r_tensor_bool", 2.0, _tensor(True, torch.bool), {}),
    ("r_tensor_complex", 2.0, _tensor(0.0583 + 0.0j, torch.complex128), {}),
    ("r_tensor_vector", 2.0, _tensor([0.0583, 0.06]), {}),
    ("L_zero", 2.0, 0.0583, {"L": 0.0}),
    ("L_negative", 2.0, 0.0583, {"L": -12.0}),
    ("L_nan", 2.0, 0.0583, {"L": float("nan")}),
    ("L_pos_inf", 2.0, 0.0583, {"L": float("inf")}),
    ("L_bool", 2.0, 0.0583, {"L": True}),
    ("u_zero", 2.0, 0.0583, {"u_in": 0.0}),
    ("u_negative", 2.0, 0.0583, {"u_in": -0.06}),
    ("u_nan", 2.0, 0.0583, {"u_in": float("nan")}),
    ("u_pos_inf", 2.0, 0.0583, {"u_in": float("inf")}),
    ("u_bool", 2.0, 0.0583, {"u_in": True}),
    ("rho_zero", 2.0, 0.0583, {"rho0": 0.0}),
    ("rho_negative", 2.0, 0.0583, {"rho0": -1.0}),
    ("rho_nan", 2.0, 0.0583, {"rho0": float("nan")}),
    ("rho_pos_inf", 2.0, 0.0583, {"rho0": float("inf")}),
    ("rho_bool", 2.0, 0.0583, {"rho0": True}),
]

INVALID_NAMES = [case[0] for case in INVALID_CASES]


def _config(**overrides: Any) -> SuboffAdConfig:
    values: dict[str, Any] = {
        "L": 12.0,
        "n_steps": 1,
        "device": "cpu",
        "dtype": "float64",
        "solver": "gemm",
        "checkpoint": False,
    }
    values.update(overrides)
    return SuboffAdConfig(**values)


def legacy_drag_coefficient(
    cfg: SuboffAdConfig, fx: Any, *, r_over_l: Any = None
) -> Any:
    """Verbatim pre-fix formula, retained only as an independent reference."""
    r = cfg.r_over_l if r_over_l is None else r_over_l
    return fx / (0.5 * cfg.rho0 * cfg.u_in**2 * math.pi * 2.0 * r * cfg.L * cfg.L)


def _make_config(mutations: dict[str, Any]) -> SuboffAdConfig:
    cfg = _config()
    for name, value in mutations.items():
        setattr(cfg, name, value)
    return cfg


def _classify_legacy(cfg: SuboffAdConfig, fx: Any, r: Any) -> dict[str, Any]:
    try:
        value = legacy_drag_coefficient(cfg, fx, r_over_l=r)
    except Exception as exc:  # noqa: BLE001 - classification is the evidence
        return {
            "status": "raised",
            "exception": type(exc).__name__,
            "result_type": None,
            "finite": None,
            "repr": None,
        }
    if isinstance(value, torch.Tensor):
        detached = value.detach()
        finite = None if detached.is_complex() else bool(torch.isfinite(detached).all())
        result_type = f"torch.{detached.dtype}"
        rendered = repr(detached)
    else:
        finite = None
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            finite = math.isfinite(float(value))
        elif isinstance(value, numbers.Complex) and not isinstance(value, bool):
            finite = math.isfinite(complex(value).real) and math.isfinite(complex(value).imag)
        result_type = type(value).__name__
        rendered = repr(value)
    return {
        "status": "returned",
        "exception": None,
        "result_type": result_type,
        "finite": finite,
        "repr": rendered,
    }


def _bitwise_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            return False
        if left.dtype != right.dtype or left.shape != right.shape:
            return False
        a = left.detach().contiguous().reshape(-1).view(torch.uint8)
        b = right.detach().contiguous().reshape(-1).view(torch.uint8)
        return bool(torch.equal(a, b))
    if isinstance(left, float) and isinstance(right, float):
        return struct.pack(">d", left) == struct.pack(">d", right)
    return type(left) is type(right) and left == right


def _relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(actual), abs(expected), 1.0e-300)


def _valid_cases() -> list[dict[str, Any]]:
    return [
        {"name": "float_positive", "fx": 2.0, "r": 0.0583, "cfg": {}},
        {"name": "float_negative", "fx": -2.0, "r": 0.0583, "cfg": {}},
        {"name": "python_int", "fx": 2, "r": 0.0583, "cfg": {}},
        {
            "name": "fp32_tensors",
            "fx": _tensor(2.0, torch.float32),
            "r": _tensor(0.0583, torch.float32),
            "cfg": {},
        },
        {
            "name": "fp64_negative_tensors",
            "fx": _tensor(-2.0, torch.float64),
            "r": _tensor(0.0583, torch.float64),
            "cfg": {},
        },
        {
            "name": "fp16_tensors",
            "fx": _tensor(2.0, torch.float16),
            "r": _tensor(0.0583, torch.float16),
            "cfg": {},
        },
        {
            "name": "bf16_tensors",
            "fx": _tensor(2.0, torch.bfloat16),
            "r": _tensor(0.0583, torch.bfloat16),
            "cfg": {},
        },
        {"name": "tensor_fx_float_r", "fx": _tensor(2.0), "r": 0.0583, "cfg": {}},
        {"name": "float_fx_tensor_r", "fx": 2.0, "r": _tensor(0.0583), "cfg": {}},
        {"name": "default_ratio", "fx": 2.0, "r": None, "cfg": {}},
        {
            "name": "tensor_physical_parameters",
            "fx": _tensor(2.0),
            "r": _tensor(0.0583),
            "cfg": {"u_in": _tensor(0.06), "rho0": _tensor(1.0)},
        },
        {
            "name": "configured_ratio",
            "fx": 2.0,
            "r": None,
            "cfg": {"mults": {"r_over_l": 0.061}},
        },
    ]


VALID_NAMES = [case["name"] for case in _valid_cases()]


def _probe_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _gradient_probe() -> dict[str, Any]:
    fx = _tensor(2.0).requires_grad_(True)
    r = _tensor(0.0583).requires_grad_(True)
    u = _tensor(0.06).requires_grad_(True)
    rho = _tensor(1.0).requires_grad_(True)
    cfg = _config(u_in=u, rho0=rho)
    cd = cfg.drag_coefficient(fx, r_over_l=r)
    gradients = torch.autograd.grad(cd, (fx, r, u, rho))
    denominator = 0.5 * rho * u**2 * math.pi * 2.0 * r * cfg.L * cfg.L
    references = (
        1.0 / denominator,
        -cd.detach() / r.detach(),
        -2.0 * cd.detach() / u.detach(),
        -cd.detach() / rho.detach(),
    )
    rows = []
    for name, gradient, reference in zip(("fx", "r_over_l", "u_in", "rho0"), gradients, references):
        actual = float(gradient.detach())
        expected = float(reference.detach())
        rows.append(
            {
                "parameter": name,
                "ad": actual,
                "analytic": expected,
                "relative_error": _relative_error(actual, expected),
                "passed": _relative_error(actual, expected) <= REL_TOL,
            }
        )
    return {"loss": float(cd.detach()), "rows": rows}


def _micro_rollout_probe() -> dict[str, Any]:
    cfg = _config(L=4.0, n_steps=1, dtype="float64", checkpoint=False)
    geom = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=1)
    loss = suboff_drag_loss(run, cfg)
    fx = torch.stack([obstacle_force(p, 1.0 - run.weight)[0] for p in run.probes]).mean()
    legacy = legacy_drag_coefficient(cfg, fx, r_over_l=run.r_over_l)
    grad_fixed = torch.autograd.grad(loss, run.r_over_l, retain_graph=True)[0]
    grad_legacy = torch.autograd.grad(legacy, run.r_over_l)[0]
    grad_error = _relative_error(float(grad_fixed.detach()), float(grad_legacy.detach()))
    return {
        "L": cfg.L,
        "steps": 1,
        "dtype": "float64",
        "loss": float(loss.detach()),
        "legacy_loss": float(legacy.detach()),
        "loss_bitwise_equal": _bitwise_equal(loss.detach(), legacy.detach()),
        "gradient": float(grad_fixed.detach()),
        "legacy_gradient": float(grad_legacy.detach()),
        "gradient_relative_error": grad_error,
        "passed": _bitwise_equal(loss.detach(), legacy.detach()) and grad_error <= REL_TOL,
    }


def run_probe() -> dict[str, Any]:
    invalid_rows = []
    for name, fx, r, mutations in INVALID_CASES:
        cfg = _make_config(mutations)
        legacy = _classify_legacy(cfg, fx, r)
        try:
            cfg.drag_coefficient(fx, r_over_l=r)
        except ValueError as exc:
            fixed = {"status": "rejected", "exception": type(exc).__name__, "message": str(exc)}
        except Exception as exc:  # noqa: BLE001 - wrong exception is a failure
            fixed = {
                "status": "wrong_exception",
                "exception": type(exc).__name__,
                "message": str(exc),
            }
        else:
            fixed = {"status": "accepted", "exception": None, "message": None}
        invalid_rows.append({"name": name, "legacy": legacy, "fixed": fixed})

    valid_rows = []
    for case in _valid_cases():
        cfg = _config(**case["cfg"])
        current = cfg.drag_coefficient(case["fx"], r_over_l=case["r"])
        legacy = legacy_drag_coefficient(cfg, case["fx"], r_over_l=case["r"])
        r = cfg.r_over_l if case["r"] is None else case["r"]
        formula = case["fx"] / (
            0.5 * cfg.rho0 * cfg.u_in**2 * math.pi * 2.0 * r * cfg.L * cfg.L
        )
        valid_rows.append(
            {
                "name": case["name"],
                "bitwise_equal_to_legacy": _bitwise_equal(current, legacy),
                "bitwise_equal_to_formula": _bitwise_equal(current, formula),
                "result_type": (
                    f"torch.{current.dtype}"
                    if isinstance(current, torch.Tensor)
                    else type(current).__name__
                ),
                "value": repr(current.detach() if isinstance(current, torch.Tensor) else current),
            }
        )

    gradients = _gradient_probe()
    micro = _micro_rollout_probe()
    legacy_returned = sum(row["legacy"]["status"] == "returned" for row in invalid_rows)
    legacy_raised = sum(row["legacy"]["status"] == "raised" for row in invalid_rows)
    fixed_rejected = sum(row["fixed"]["status"] == "rejected" for row in invalid_rows)
    payload = {
        "task_key": TASK_KEY,
        "schema_version": SCHEMA_VERSION,
        "probe_sha256": _probe_hash(),
        "contract": {
            "invalid_total": len(INVALID_CASES),
            "legacy_returned": legacy_returned,
            "legacy_raised": legacy_raised,
            "fixed_value_error_rejected": fixed_rejected,
            "valid_total": len(valid_rows),
            "valid_bitwise_passed": sum(
                row["bitwise_equal_to_legacy"] and row["bitwise_equal_to_formula"]
                for row in valid_rows
            ),
            "gradient_total": len(gradients["rows"]),
            "gradient_passed": sum(row["passed"] for row in gradients["rows"]),
            "micro_rollout_passed": micro["passed"],
            "relative_tolerance": REL_TOL,
        },
        "invalid_cases": invalid_rows,
        "valid_controls": valid_rows,
        "gradients": gradients,
        "micro_rollout": micro,
    }
    verify(payload)
    return payload


def verify(payload: dict[str, Any]) -> None:
    if payload.get("task_key") != TASK_KEY or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("wrong task key or schema version")
    if payload.get("probe_sha256") != _probe_hash():
        raise ValueError("probe hash mismatch")
    invalid = payload.get("invalid_cases")
    if not isinstance(invalid, list) or [row.get("name") for row in invalid] != INVALID_NAMES:
        raise ValueError("invalid case inventory mismatch")
    if any(
        row["fixed"].get("status") != "rejected"
        or row["fixed"].get("exception") != "ValueError"
        for row in invalid
    ):
        raise ValueError("invalid case was not rejected with ValueError")
    valid = payload.get("valid_controls")
    if not isinstance(valid, list) or [row.get("name") for row in valid] != VALID_NAMES:
        raise ValueError("valid control inventory mismatch")
    if any(
        not row.get("bitwise_equal_to_legacy") or not row.get("bitwise_equal_to_formula")
        for row in valid
    ):
        raise ValueError("valid control changed bits")
    gradients = payload.get("gradients", {}).get("rows", [])
    if [row.get("parameter") for row in gradients] != ["fx", "r_over_l", "u_in", "rho0"]:
        raise ValueError("gradient inventory mismatch")
    if any(
        not row.get("passed") or row.get("relative_error", math.inf) > REL_TOL
        for row in gradients
    ):
        raise ValueError("gradient gate failed")
    micro = payload.get("micro_rollout", {})
    if not micro.get("passed") or not micro.get("loss_bitwise_equal"):
        raise ValueError("micro rollout gate failed")
    if micro.get("gradient_relative_error", math.inf) > REL_TOL:
        raise ValueError("micro rollout gradient gate failed")
    expected = {
        "invalid_total": 42,
        "legacy_returned": 35,
        "legacy_raised": 7,
        "fixed_value_error_rejected": 42,
        "valid_total": 12,
        "valid_bitwise_passed": 12,
        "gradient_total": 4,
        "gradient_passed": 4,
        "micro_rollout_passed": True,
        "relative_tolerance": REL_TOL,
    }
    if payload.get("contract") != expected:
        raise ValueError("summary mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="write fresh evidence JSON")
    group.add_argument("--check", type=Path, help="verify committed evidence JSON")
    args = parser.parse_args(argv)
    if args.out:
        payload = run_probe()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(payload["contract"], sort_keys=True))
        return 0
    payload = json.loads(args.check.read_text(encoding="utf-8"))
    verify(payload)
    print(json.dumps(payload["contract"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
