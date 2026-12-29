"""Fail-closed fluid-weight contract probe for the differentiable GEMM step.

The probe runs the real :func:`tensorlbm.gemm_step.differentiable_step_gemm` on
small deterministic FP64 fields.  It compares the current implementation with a
local legacy emulation that bypasses only fluid-weight validation, then checks a
smooth differentiable weight against a centered finite difference.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import torch

import tensorlbm.gemm_step as gemm_step
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

TASK_KEY = "theme_adapp_1229_2015_66"
SCHEMA = "tensorlbm.fluid-weight-contract/v1"
SHAPE = (4, 5, 6)
TAU = 0.8
SEED = 201566
FD_STEP = 1.0e-6
FD_LIMIT = 1.0e-6
INVALID_VALUES = ("nan", "+inf", "-inf", "-0.2", "1.2")
VALID_VALUES = (0.0, 0.2, 0.5, 1.0)


def _state() -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED)
    rho = torch.ones(SHAPE, dtype=torch.float64)
    ux = torch.full(SHAPE, 0.02, dtype=torch.float64)
    zero = torch.zeros(SHAPE, dtype=torch.float64)
    noise = 1.0e-4 * torch.randn((19,) + SHAPE, generator=generator, dtype=torch.float64)
    return equilibrium3d(rho, ux, zero, zero) + noise


def _probe() -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED + 1)
    return torch.randn((19,) + SHAPE, generator=generator, dtype=torch.float64)


def _value(token: str) -> float:
    return {
        "nan": float("nan"),
        "+inf": float("inf"),
        "-inf": float("-inf"),
        "-0.2": -0.2,
        "1.2": 1.2,
    }[token]


def _weight(token: str, placement: str) -> torch.Tensor:
    w = torch.ones(SHAPE, dtype=torch.float64)
    value = _value(token)
    if placement == "full":
        w.fill_(value)
    elif placement == "single":
        w[1, 2, 3] = value
    else:  # pragma: no cover - defensive contract for this fixed probe
        raise ValueError(f"unknown placement {placement!r}")
    return w


def _hash_tensor(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _finite_sum(value: torch.Tensor) -> float | None:
    if not bool(torch.isfinite(value).all()):
        return None
    return float(value.detach().sum())


@contextlib.contextmanager
def _legacy_weight_validation() -> Iterator[None]:
    """Bypass only the new validation, reproducing the pre-fix execution path."""
    helper = getattr(gemm_step, "_validate_fluid_weight", None)
    if helper is None:
        yield
        return
    original = gemm_step._validate_fluid_weight
    gemm_step._validate_fluid_weight = lambda _w: None
    try:
        yield
    finally:
        gemm_step._validate_fluid_weight = original


def _attempt(weight: torch.Tensor, *, legacy: bool) -> dict[str, Any]:
    manager = _legacy_weight_validation() if legacy else contextlib.nullcontext()
    try:
        with manager:
            out = differentiable_step_gemm(_state(), tau=TAU, weight=weight)
    except Exception as exc:  # the probe records the public failure mode
        return {
            "raised": type(exc).__name__,
            "message": str(exc),
            "output_finite": None,
            "output_sum": None,
            "output_sha256": None,
        }
    return {
        "raised": None,
        "message": None,
        "output_finite": bool(torch.isfinite(out).all()),
        "output_sum": _finite_sum(out),
        "output_sha256": _hash_tensor(out),
    }


def _invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for token in INVALID_VALUES:
        for placement in ("full", "single"):
            rows.append(
                {
                    "name": f"{placement}_{token}",
                    "value": token,
                    "placement": placement,
                    "current": _attempt(_weight(token, placement), legacy=False),
                    "legacy_emulated": _attempt(_weight(token, placement), legacy=True),
                }
            )
    return rows


def _valid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value in VALID_VALUES:
        weight = torch.full(SHAPE, value, dtype=torch.float64)
        current = differentiable_step_gemm(_state(), tau=TAU, weight=weight)
        with _legacy_weight_validation():
            legacy = differentiable_step_gemm(_state(), tau=TAU, weight=weight)
        rows.append(
            {
                "name": f"constant_{value:g}",
                "value": value,
                "current_sha256": _hash_tensor(current),
                "legacy_emulated_sha256": _hash_tensor(legacy),
                "forward_bitwise_equal": bool(torch.equal(current, legacy)),
                "current_sum": float(current.detach().sum()),
                "current_finite": bool(torch.isfinite(current).all()),
            }
        )
    return rows


def _smooth_weight() -> torch.Tensor:
    z, y, x = torch.meshgrid(
        torch.arange(SHAPE[0], dtype=torch.float64),
        torch.arange(SHAPE[1], dtype=torch.float64),
        torch.arange(SHAPE[2], dtype=torch.float64),
        indexing="ij",
    )
    return 0.2 + 0.1 * torch.sin(0.3 * x + 0.2 * y + 0.1 * z)


def _loss(weight: torch.Tensor) -> torch.Tensor:
    out = differentiable_step_gemm(_state(), tau=TAU, weight=weight)
    return (out * _probe()).sum()


def _gradient_cases() -> list[dict[str, Any]]:
    base = _smooth_weight()
    generator = torch.Generator().manual_seed(SEED + 2)
    rows: list[dict[str, Any]] = []
    for index in range(3):
        direction = torch.randn(SHAPE, generator=generator, dtype=torch.float64)
        direction /= direction.abs().max()
        leaf = base.clone().requires_grad_(True)
        loss = _loss(leaf)
        (gradient,) = torch.autograd.grad(loss, leaf)
        ad = float((gradient * direction).sum().detach())
        with torch.no_grad():
            plus = _loss(base + FD_STEP * direction)
            minus = _loss(base - FD_STEP * direction)
        fd = float((plus - minus) / (2.0 * FD_STEP))
        relative = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30)
        with _legacy_weight_validation():
            legacy_leaf = base.clone().requires_grad_(True)
            legacy_loss = _loss(legacy_leaf)
            (legacy_gradient,) = torch.autograd.grad(legacy_loss, legacy_leaf)
        rows.append(
            {
                "name": f"direction_{index}",
                "ad_directional": ad,
                "fd_directional": fd,
                "relative_error": relative,
                "pass": bool(relative <= FD_LIMIT),
                "gradient_sha256": _hash_tensor(gradient),
                "legacy_emulated_gradient_sha256": _hash_tensor(legacy_gradient),
                "gradient_bitwise_equal": bool(torch.equal(gradient, legacy_gradient)),
                "gradient_finite": bool(torch.isfinite(gradient).all()),
            }
        )
    return rows


def run_probe() -> dict[str, Any]:
    invalid = _invalid_cases()
    valid = _valid_cases()
    gradients = _gradient_cases()
    current_rejected = sum(row["current"]["raised"] is not None for row in invalid)
    legacy_accepted = sum(row["legacy_emulated"]["raised"] is None for row in invalid)
    summary = {
        "invalid_cases": len(invalid),
        "current_rejected": current_rejected,
        "legacy_emulated_accepted": legacy_accepted,
        "valid_cases": len(valid),
        "valid_forward_bitwise_equal": sum(row["forward_bitwise_equal"] for row in valid),
        "gradient_cases": len(gradients),
        "gradient_fd_pass": sum(row["pass"] for row in gradients),
        "gradient_bitwise_equal": sum(row["gradient_bitwise_equal"] for row in gradients),
        "max_gradient_fd_relative_error": max(row["relative_error"] for row in gradients),
        "torch_version": torch.__version__,
    }
    summary["pass"] = bool(
        current_rejected == len(invalid)
        and legacy_accepted == len(invalid)
        and summary["valid_forward_bitwise_equal"] == len(valid)
        and summary["gradient_fd_pass"] == len(gradients)
        and summary["gradient_bitwise_equal"] == len(gradients)
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "shape": list(SHAPE),
            "dtype": "float64",
            "tau": TAU,
            "seed": SEED,
            "fd_step": FD_STEP,
            "fd_relative_error_limit": FD_LIMIT,
            "fluid_weight_range_tolerance": gemm_step._FLUID_WEIGHT_RANGE_TOLERANCE,
            "device_type": "cpu",
        },
        "invalid": invalid,
        "valid": valid,
        "gradients": gradients,
        "summary": summary,
        "verdict": {"pass": summary["pass"], "review_status": "pending_independent_review"},
    }


def verify_payload(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if payload.get("schema") != SCHEMA:
        problems.append("unexpected schema")
    if payload.get("task_key") != TASK_KEY:
        problems.append("unexpected task key")
    invalid = payload.get("invalid", [])
    valid = payload.get("valid", [])
    gradients = payload.get("gradients", [])
    if len(invalid) != 10 or len(valid) != 4 or len(gradients) != 3:
        problems.append("row coverage mismatch")
        return problems
    if any(row["current"]["raised"] is None for row in invalid):
        problems.append("current implementation accepted an invalid fluid weight")
    if any(row["legacy_emulated"]["raised"] is not None for row in invalid):
        problems.append("legacy emulation did not accept an invalid fluid weight")
    if any(not row["forward_bitwise_equal"] for row in valid):
        problems.append("valid forward changed relative to legacy emulation")
    if any(not row["pass"] or row["relative_error"] > FD_LIMIT for row in gradients):
        problems.append("gradient finite-difference gate failed")
    if any(not row["gradient_bitwise_equal"] for row in gradients):
        problems.append("valid gradient changed relative to legacy emulation")
    summary = payload.get("summary", {})
    expected = {
        "invalid_cases": 10,
        "current_rejected": 10,
        "legacy_emulated_accepted": 10,
        "valid_cases": 4,
        "valid_forward_bitwise_equal": 4,
        "gradient_cases": 3,
        "gradient_fd_pass": 3,
        "gradient_bitwise_equal": 3,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            problems.append(f"summary {key} does not match")
    if payload.get("verdict", {}).get("pass") is not True:
        problems.append("verdict is not PASS")
    return problems


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Fluid-weight contract evidence",
        "",
        f"Verdict: **{'PASS' if summary['pass'] else 'FAIL'}**; independent review pending.",
        "",
        "## Invalid weights",
        "",
        f"Current rejected: {summary['current_rejected']}/{summary['invalid_cases']}; "
        f"legacy emulation accepted: {summary['legacy_emulated_accepted']}/{summary['invalid_cases']}.",
        "",
        "| case | current | legacy emulation | current output finite |",
        "|---|---|---|---:|",
    ]
    for row in payload["invalid"]:
        current = row["current"]["raised"] or "accepted"
        legacy = row["legacy_emulated"]["raised"] or "accepted"
        lines.append(
            f"| {row['name']} | {current} | {legacy} | {row['current']['output_finite']} |"
        )
    lines.extend(
        [
            "",
            "## Valid forward and gradient gates",
            "",
            f"- Valid forward bitwise equal: {summary['valid_forward_bitwise_equal']}/4.",
            f"- Gradient bitwise equal: {summary['gradient_bitwise_equal']}/3.",
            f"- Gradient AD/FD pass: {summary['gradient_fd_pass']}/3.",
            f"- Maximum gradient relative error: {summary['max_gradient_fd_relative_error']:.9e}.",
            "",
            "This is a scalar API-contract probe, not a physical flow validation; no field map is applicable.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify is None and args.output is None:
        parser.error("--output is required unless --verify is used")
    if args.verify is not None:
        payload = json.loads(args.verify.read_text(encoding="utf-8"))
        problems = verify_payload(payload)
        print(json.dumps({"problems": problems, "pass": not problems}, indent=2))
        raise SystemExit(1 if problems else 0)
    payload = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "pass": payload["summary"]["pass"],
                "current_rejected": payload["summary"]["current_rejected"],
                "legacy_emulated_accepted": payload["summary"]["legacy_emulated_accepted"],
                "valid_forward_bitwise_equal": payload["summary"]["valid_forward_bitwise_equal"],
                "gradient_fd_pass": payload["summary"]["gradient_fd_pass"],
                "max_gradient_fd_relative_error": payload["summary"]["max_gradient_fd_relative_error"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if payload["summary"]["pass"] else 2)


if __name__ == "__main__":
    main()
