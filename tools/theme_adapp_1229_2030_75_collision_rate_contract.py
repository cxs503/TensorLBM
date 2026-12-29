#!/usr/bin/env python3
"""Reproduce and verify the differentiable-step collision-rate contract.

The ``record`` mode is intended to run before the validator is hardened.  It
stores the observed behaviour of invalid rates and bitwise hashes for legal
FP64 rates.  ``verify`` replays the same cases after the fix and fails closed
unless every invalid rate raises ``ValueError`` and every legal forward/gradient
hash is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import warnings

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SCHEMA = "theme-adapp-collision-rate-contract-v1"
TASK_KEY = "theme-adapp-1229-2030-75"
SHAPE = (3, 3, 3)
TAU = 0.8
FD_EPS = 1.0e-5
AD_RTOL = 1.0e-6
SEED = 203075


@dataclass(frozen=True)
class InvalidCase:
    name: str
    collision: str
    key: str
    kind: str


INVALID_CASES = tuple(
    InvalidCase(f"{collision}_{kind}", collision, key, kind)
    for collision, key in (("mrt", "s_e"), ("cumulant", "omega_b"))
    for kind in ("bool_tensor", "complex_tensor", "zero", "negative", "two", "above_two")
)

ACTIVE_KEYS = {
    "mrt": ("s_e", "s_eps", "s_q", "s_pi"),
    "cumulant": ("omega_b", "omega_even"),
}
VALID_VALUES = (0.2, 1.0, 1.8)


def _invalid_value(kind: str):
    if kind == "bool_tensor":
        return torch.tensor(True)
    if kind == "complex_tensor":
        return torch.tensor(1.0 + 0.0j, dtype=torch.complex128)
    if kind == "zero":
        return 0.0
    if kind == "negative":
        return -0.1
    if kind == "two":
        return 2.0
    if kind == "above_two":
        return 2.1
    raise ValueError(f"unknown invalid-rate kind: {kind}")


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    rho = 1.0 + 0.01 * torch.randn(SHAPE, generator=generator, dtype=torch.float64)
    velocity = 0.02 * torch.randn((3, *SHAPE), generator=generator, dtype=torch.float64)
    f = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    f = f + 0.005 * torch.randn((19, *SHAPE), generator=generator, dtype=torch.float64)
    probe = torch.randn((19, *SHAPE), generator=generator, dtype=torch.float64)
    return f, probe


def _sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def evaluate_invalid(case: InvalidCase) -> dict:
    f, _ = _inputs()
    value = _invalid_value(case.kind)
    row: dict = {
        "name": case.name,
        "collision": case.collision,
        "key": case.key,
        "kind": case.kind,
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = differentiable_step_gemm(
                f,
                tau=TAU,
                collision=case.collision,
                collision_rates={case.key: value},
            )
    except Exception as exc:  # noqa: BLE001 - the exception is the measured behaviour
        row.update(
            raised=True,
            exception_type=type(exc).__name__,
            message=str(exc),
            accepted=False,
        )
    else:
        row.update(
            raised=False,
            exception_type=None,
            message=None,
            accepted=True,
            finite=bool(torch.isfinite(out).all()),
            max_abs=float(out.detach().abs().max()),
            output_sha256=_sha256(out),
        )
    return row


def evaluate_valid(collision: str, key: str, value: float) -> dict:
    f, probe = _inputs()
    rate = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(
        f,
        tau=TAU,
        collision=collision,
        collision_rates={key: rate},
    )
    (grad,) = torch.autograd.grad((out * probe).sum(), rate)
    float_out = differentiable_step_gemm(
        f,
        tau=TAU,
        collision=collision,
        collision_rates={key: value},
    )
    plus = differentiable_step_gemm(
        f,
        tau=TAU,
        collision=collision,
        collision_rates={key: value + FD_EPS},
    )
    minus = differentiable_step_gemm(
        f,
        tau=TAU,
        collision=collision,
        collision_rates={key: value - FD_EPS},
    )
    fd = float(((plus * probe).sum() - (minus * probe).sum()).detach()) / (2.0 * FD_EPS)
    ad = float(grad.detach())
    relative_error = abs(ad - fd) / max(abs(fd), 1.0e-30)
    return {
        "name": f"{collision}_{key}_{value:g}",
        "collision": collision,
        "key": key,
        "value": value,
        "finite": bool(torch.isfinite(out).all() and torch.isfinite(grad).all()),
        "forward_bitwise_tensor_vs_float": torch.equal(out, float_out),
        "output_sha256": _sha256(out),
        "gradient_sha256": _sha256(grad),
        "ad_gradient": ad,
        "fd_gradient": fd,
        "relative_error": relative_error,
        "pass": bool(
            torch.isfinite(out).all()
            and torch.isfinite(grad).all()
            and torch.equal(out, float_out)
            and relative_error <= AD_RTOL
        ),
    }


def _valid_rows() -> list[dict]:
    return [
        evaluate_valid(collision, key, value)
        for collision, keys in ACTIVE_KEYS.items()
        for key in keys
        for value in VALID_VALUES
    ]


def _config() -> dict:
    return {
        "shape": list(SHAPE),
        "tau": TAU,
        "fd_eps": FD_EPS,
        "ad_rtol": AD_RTOL,
        "seed": SEED,
        "valid_values": list(VALID_VALUES),
        "active_keys": {key: list(value) for key, value in ACTIVE_KEYS.items()},
    }


def record() -> dict:
    invalid = [evaluate_invalid(case) for case in INVALID_CASES]
    valid = _valid_rows()
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "phase": "before",
        "config": _config(),
        "invalid": invalid,
        "valid": valid,
        "summary": {
            "invalid_cases": len(invalid),
            "invalid_accepted": sum(row["accepted"] for row in invalid),
            "invalid_raised": sum(row["raised"] for row in invalid),
            "valid_cases": len(valid),
            "valid_pass": sum(row["pass"] for row in valid),
            "valid_max_relative_error": max(row["relative_error"] for row in valid),
        },
    }


def verify(baseline: dict) -> dict:
    if baseline.get("schema") != SCHEMA or baseline.get("task_key") != TASK_KEY:
        raise ValueError("unexpected baseline schema or task key")
    if baseline.get("config") != _config():
        raise ValueError("baseline configuration does not match")
    invalid = [evaluate_invalid(case) for case in INVALID_CASES]
    valid = _valid_rows()
    baseline_valid = {row["name"]: row for row in baseline["valid"]}
    for row in valid:
        reference = baseline_valid[row["name"]]
        row["baseline_output_match"] = row["output_sha256"] == reference["output_sha256"]
        row["baseline_gradient_match"] = row["gradient_sha256"] == reference["gradient_sha256"]
        row["pass"] = bool(
            row["pass"]
            and row["baseline_output_match"]
            and row["baseline_gradient_match"]
        )
    invalid_pass = sum(
        row["raised"] and row["exception_type"] == "ValueError" and not row["accepted"]
        for row in invalid
    )
    valid_pass = sum(row["pass"] for row in valid)
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "phase": "after",
        "config": _config(),
        "invalid": invalid,
        "valid": valid,
        "summary": {
            "invalid_cases": len(invalid),
            "invalid_value_error_rejections": invalid_pass,
            "valid_cases": len(valid),
            "valid_pass": valid_pass,
            "valid_baseline_output_matches": sum(
                row["baseline_output_match"] for row in valid
            ),
            "valid_baseline_gradient_matches": sum(
                row["baseline_gradient_match"] for row in valid
            ),
            "valid_max_relative_error": max(row["relative_error"] for row in valid),
            "pass": bool(invalid_pass == len(invalid) and valid_pass == len(valid)),
        },
    }


def render_markdown(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        f"# {TASK_KEY}: collision-rate contract",
        "",
        f"Phase: `{payload['phase']}`",
        "",
        "## Invalid-rate behaviour",
        "",
        "| case | accepted | exception | finite |",
        "|---|---:|---|---:|",
    ]
    for row in payload["invalid"]:
        lines.append(
            f"| {row['name']} | {str(row['accepted']).lower()} | "
            f"{row.get('exception_type') or '-'} | {str(row.get('finite', '-')).lower()} |"
        )
    lines.extend(
        [
            "",
            "## Legal FP64 rates",
            "",
            "| case | AD | central FD | relative error | forward bitwise | pass |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for row in payload["valid"]:
        lines.append(
            f"| {row['name']} | {row['ad_gradient']:.17g} | {row['fd_gradient']:.17g} | "
            f"{row['relative_error']:.3e} | {str(row['forward_bitwise_tensor_vs_float']).lower()} | "
            f"{str(row['pass']).lower()} |"
        )
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- invalid cases: {summary['invalid_cases']}",
            f"- invalid accepted: {summary.get('invalid_accepted', 0)}",
            f"- invalid ValueError rejections: {summary.get('invalid_value_error_rejections', 0)}",
            f"- valid cases: {summary['valid_cases']}",
            f"- valid pass: {summary['valid_pass']}",
            f"- maximum AD/FD relative error: {summary['valid_max_relative_error']:.3e}",
        ]
    )
    if payload["phase"] == "after":
        lines.append(f"- overall pass: {str(summary['pass']).lower()}")
    return "\n".join(lines) + "\n"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    record_parser = subparsers.add_parser("record")
    record_parser.add_argument("--output", type=Path, required=True)
    record_parser.add_argument("--markdown", type=Path)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--baseline", type=Path, required=True)
    verify_parser.add_argument("--output", type=Path, required=True)
    verify_parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    if args.command == "record":
        payload = record()
        _write_json(args.output, payload)
        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(render_markdown(payload), encoding="utf-8")
        print(
            f"recorded invalid={payload['summary']['invalid_cases']} "
            f"accepted={payload['summary']['invalid_accepted']} "
            f"valid={payload['summary']['valid_pass']}/{payload['summary']['valid_cases']}"
        )
        return 0
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    payload = verify(baseline)
    _write_json(args.output, payload)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        f"verified invalid_rejections={payload['summary']['invalid_value_error_rejections']}/"
        f"{payload['summary']['invalid_cases']} "
        f"valid={payload['summary']['valid_pass']}/{payload['summary']['valid_cases']} "
        f"max_rel={payload['summary']['valid_max_relative_error']:.3e} "
        f"pass={payload['summary']['pass']}"
    )
    return 0 if payload["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
