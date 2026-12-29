"""Reproducible contract probe for :class:`tensorlbm.suboff_ad.SuboffAdConfig`.

The probe records which predeclared invalid configurations are accepted at construction
time.  A valid FP64 micro-case provides a numerical fingerprint, and a tensor inlet speed
provides an AD/finite-difference gradient check.  No solver result is fabricated: every
number in the JSON and Markdown outputs is computed by this process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

SCHEMA = "tensorlbm.suboff_ad_config_contract/v1"
TASK_KEY = "theme-adapp-1229-2051-88"


def _tensor(value: float, *, requires_grad: bool = False) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64, requires_grad=requires_grad)


# The list is intentionally explicit: the acceptance contract is declared before the
# repaired constructor is exercised.  Tensor cases exercise shape/type failures that
# Python scalar checks cannot see.
INVALID_CASES: list[tuple[str, dict[str, Any]]] = [
    ("L_zero", {"L": 0.0}),
    ("L_negative", {"L": -1.0}),
    ("L_nan", {"L": float("nan")}),
    ("L_pos_inf", {"L": float("inf")}),
    ("L_neg_inf", {"L": float("-inf")}),
    ("L_bool", {"L": True}),
    ("L_string", {"L": "12"}),
    ("L_tensor", {"L": _tensor(12.0)}),
    ("re_zero", {"L": 4.0, "re": 0.0}),
    ("re_negative", {"L": 4.0, "re": -1.0}),
    ("re_nan", {"L": 4.0, "re": float("nan")}),
    ("re_pos_inf", {"L": 4.0, "re": float("inf")}),
    ("re_neg_inf", {"L": 4.0, "re": float("-inf")}),
    ("re_bool", {"L": 4.0, "re": True}),
    ("re_string", {"L": 4.0, "re": "1000"}),
    ("u_in_zero", {"L": 4.0, "u_in": 0.0}),
    ("u_in_negative", {"L": 4.0, "u_in": -0.1}),
    ("u_in_nan", {"L": 4.0, "u_in": float("nan")}),
    ("u_in_pos_inf", {"L": 4.0, "u_in": float("inf")}),
    ("u_in_neg_inf", {"L": 4.0, "u_in": float("-inf")}),
    ("u_in_bool", {"L": 4.0, "u_in": True}),
    ("u_in_string", {"L": 4.0, "u_in": "0.06"}),
    ("u_in_complex", {"L": 4.0, "u_in": 0.06 + 0.0j}),
    ("u_in_vector_tensor", {"L": 4.0, "u_in": torch.tensor([0.06], dtype=torch.float64)}),
    ("rho0_zero", {"L": 4.0, "rho0": 0.0}),
    ("rho0_negative", {"L": 4.0, "rho0": -1.0}),
    ("rho0_nan", {"L": 4.0, "rho0": float("nan")}),
    ("rho0_pos_inf", {"L": 4.0, "rho0": float("inf")}),
    ("rho0_neg_inf", {"L": 4.0, "rho0": float("-inf")}),
    ("rho0_bool", {"L": 4.0, "rho0": True}),
    ("epsilon_zero", {"L": 4.0, "epsilon": 0.0}),
    ("epsilon_negative", {"L": 4.0, "epsilon": -1.0}),
    ("epsilon_nan", {"L": 4.0, "epsilon": float("nan")}),
    ("epsilon_pos_inf", {"L": 4.0, "epsilon": float("inf")}),
    ("epsilon_neg_inf", {"L": 4.0, "epsilon": float("-inf")}),
    ("epsilon_bool", {"L": 4.0, "epsilon": True}),
    ("n_steps_zero", {"L": 4.0, "n_steps": 0}),
    ("n_steps_negative", {"L": 4.0, "n_steps": -1}),
    ("n_steps_fractional", {"L": 4.0, "n_steps": 1.5}),
    ("n_steps_bool", {"L": 4.0, "n_steps": True}),
    ("probe_start_negative", {"L": 4.0, "n_steps": 2, "probe_start": -1}),
    ("probe_start_fractional", {"L": 4.0, "n_steps": 2, "probe_start": 0.5}),
    ("probe_start_bool", {"L": 4.0, "n_steps": 2, "probe_start": True}),
    ("probe_start_at_end", {"L": 4.0, "n_steps": 2, "probe_start": 2}),
    ("dtype_unknown", {"L": 4.0, "dtype": "not_a_dtype"}),
    ("dtype_integer", {"L": 4.0, "dtype": "int64"}),
    ("wall_method_unknown", {"L": 4.0, "wall_method": "not_a_wall"}),
    ("device_unknown", {"L": 4.0, "device": "not-a-device"}),
    ("checkpoint_non_bool", {"L": 4.0, "checkpoint": "yes"}),
    ("mults_non_mapping", {"L": 4.0, "mults": []}),
]


def _describe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "requires_grad": bool(value.requires_grad),
        }
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return repr(value)


def _base_config(**overrides: Any) -> SuboffAdConfig:
    values: dict[str, Any] = {
        "L": 4.0,
        "n_steps": 2,
        "re": 100.0,
        "u_in": 0.06,
        "rho0": 1.0,
        "epsilon": 0.5,
        "probe_start": 0,
        "init": "rest",
        "solver": "gemm",
        "form": "split",
        "weight_mode": "sdf",
        "checkpoint": False,
        "wall_method": "free-slip",
        "device": "cpu",
        "dtype": "float64",
        "mults": {},
        "backward_precision": "float64",
    }
    values.update(overrides)
    return SuboffAdConfig(**values)


def _loss_at(u_in: float | torch.Tensor) -> torch.Tensor:
    cfg = _base_config(u_in=u_in)
    geom = SuboffAdGeometry(
        cfg.grid, {}, epsilon=cfg.epsilon, device=cfg.device, dtype=cfg.dt
    )
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=cfg.n_steps)
    return suboff_drag_loss(run, cfg)


def _valid_float_case() -> dict[str, Any]:
    cfg = _base_config()
    geom = SuboffAdGeometry(
        cfg.grid, {}, epsilon=cfg.epsilon, device=cfg.device, dtype=cfg.dt
    )
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=cfg.n_steps)
    loss = suboff_drag_loss(run, cfg)
    digest = hashlib.sha256()
    digest.update(run.f.detach().contiguous().numpy().tobytes())
    for probe in run.probes:
        digest.update(probe.detach().contiguous().numpy().tobytes())
    return {
        "L": cfg.L,
        "grid": [cfg.grid.nx, cfg.grid.ny, cfg.grid.nz],
        "steps": cfg.n_steps,
        "dtype": cfg.dtype,
        "loss": float(loss.detach()),
        "state_probe_sha256": digest.hexdigest(),
        "all_finite": bool(torch.isfinite(run.f).all()),
    }


def _tensor_gradient_case() -> dict[str, Any]:
    u_in = _tensor(0.06, requires_grad=True)
    loss = _loss_at(u_in)
    loss.backward()
    g_ad = float(u_in.grad.detach())
    h = 1e-5
    with torch.no_grad():
        plus = float(_loss_at(0.06 + h))
        minus = float(_loss_at(0.06 - h))
    g_fd = (plus - minus) / (2.0 * h)
    rel = abs(g_ad - g_fd) / max(abs(g_ad), abs(g_fd), 1e-300)
    return {
        "parameter": "u_in",
        "value": 0.06,
        "fd_step": h,
        "loss_plus": plus,
        "loss_minus": minus,
        "g_ad": g_ad,
        "g_fd": g_fd,
        "relative_error": rel,
        "tolerance": 1e-6,
        "passed": bool(rel <= 1e-6),
    }


def run_probe() -> dict[str, Any]:
    invalid: list[dict[str, Any]] = []
    for name, kwargs in INVALID_CASES:
        record: dict[str, Any] = {
            "name": name,
            "kwargs": {key: _describe(value) for key, value in kwargs.items()},
        }
        try:
            _base_config(**kwargs)
        except Exception as exc:  # the probe records the observed contract, including crashes
            record.update({"accepted": False, "error_type": type(exc).__name__, "error": str(exc)})
        else:
            record.update({"accepted": True, "error_type": None, "error": None})
        invalid.append(record)
    accepted = [record["name"] for record in invalid if record["accepted"]]
    value_errors = [record for record in invalid if record["error_type"] == "ValueError"]
    summary = {
        "total": len(invalid),
        "accepted": len(accepted),
        "accepted_names": accepted,
        "value_error_rejected": len(value_errors),
        "other_error_rejected": len(invalid) - len(value_errors) - len(accepted),
    }
    valid_float = _valid_float_case()
    gradient = _tensor_gradient_case()
    invalid_ok = summary["accepted"] == 0 and summary["value_error_rejected"] == summary["total"]
    contract_passed = bool(invalid_ok and gradient["passed"] and valid_float["all_finite"])
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "invalid_summary": summary,
        "invalid_cases": invalid,
        "valid_float": valid_float,
        "tensor_u_in_gradient": gradient,
        "contract": {
            "all_invalid_rejected_with_value_error": bool(invalid_ok),
            "gradient_passed": bool(gradient["passed"]),
            "valid_case_finite": bool(valid_float["all_finite"]),
            "passed": contract_passed,
        },
    }


def _markdown(data: dict[str, Any]) -> str:
    summary = data["invalid_summary"]
    valid = data["valid_float"]
    grad = data["tensor_u_in_gradient"]
    lines = [
        f"# {TASK_KEY} — SUBOFF AD physical-config contract",
        "",
        "## Predeclared invalid configurations",
        "",
        f"- total: {summary['total']}",
        f"- accepted at construction: {summary['accepted']}",
        f"- rejected with ValueError: {summary['value_error_rejected']}",
        f"- rejected with another exception: {summary['other_error_rejected']}",
        "",
        "| case | accepted | error type | error |",
        "|---|---:|---|---|",
    ]
    for record in data["invalid_cases"]:
        error = (record["error"] or "").replace("|", "\\|")
        lines.append(
            f"| {record['name']} | {str(record['accepted']).lower()} | "
            f"{record['error_type'] or '-'} | {error} |"
        )
    contract = data["contract"]
    lines += [
        "",
        f"- overall contract passed: `{str(contract['passed']).lower()}`",
        "",
        "## Valid FP64 numerical fingerprint",
        "",
        f"- grid: `{valid['grid'][0]} x {valid['grid'][1]} x {valid['grid'][2]}`",
        f"- steps: {valid['steps']}",
        f"- loss: `{valid['loss']:.17g}`",
        f"- state/probe SHA-256: `{valid['state_probe_sha256']}`",
        f"- all finite: `{str(valid['all_finite']).lower()}`",
        "",
        "## Tensor inlet-speed gradient",
        "",
        f"- AD: `{grad['g_ad']:.17g}`",
        f"- central difference: `{grad['g_fd']:.17g}`",
        f"- relative error: `{grad['relative_error']:.6e}`",
        f"- tolerance: `{grad['tolerance']:.1e}`",
        f"- passed: `{str(grad['passed']).lower()}`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    parser.add_argument(
        "--check", action="store_true", help="exit non-zero unless the contract passes"
    )
    args = parser.parse_args()
    data = run_probe()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown_out.write_text(_markdown(data), encoding="utf-8")
    print(json.dumps(data["invalid_summary"], sort_keys=True))
    print(json.dumps(data["tensor_u_in_gradient"], sort_keys=True))
    print(json.dumps(data["contract"], sort_keys=True))
    if args.check and not data["contract"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
