#!/usr/bin/env python3
"""Machine-readable evidence for cumulant SGS coefficients in the GEMM AD step."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm, stream_

TASK_KEY = "theme-adapp-1230-1950-17"
SCHEMA_VERSION = 1
DTYPE = torch.float64
SHAPE = (3, 3, 4)
TAU = 0.8
FD_STEP = 3.0e-5
AD_FD_RTOL = 1.0e-6
CLOSURES = (("C_s", 0.1), ("C_w", 0.5), ("C_v", 0.025))
ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1950)
    rho = torch.ones(SHAPE, dtype=DTYPE)
    velocity = 0.01 * torch.randn((3, *SHAPE), generator=generator, dtype=DTYPE)
    equilibrium = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    perturbation = 1.0e-3 * torch.randn(
        (19, *SHAPE), generator=generator, dtype=DTYPE
    )
    return equilibrium + perturbation


def _probe() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1951)
    return torch.randn((19, *SHAPE), generator=generator, dtype=DTYPE)


def _loss(out: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (out * probe).sum()


def _relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def _centered_five_point(function: Callable[[float], float], step: float) -> float:
    return (
        -function(2.0 * step)
        + 8.0 * function(step)
        - 8.0 * function(-step)
        + function(-2.0 * step)
    ) / (12.0 * step)


def _forward_row(name: str, value: float) -> dict:
    f = _state()
    scalar = differentiable_step_gemm(
        f, TAU, collision="cumulant", **{name: value}
    )
    tensor = differentiable_step_gemm(
        f,
        TAU,
        collision="cumulant",
        **{name: torch.tensor(value, dtype=DTYPE)},
    )
    reference = stream_(collide_cumulant_d3q19(f, TAU, **{name: value}))
    return {
        "closure": name,
        "scalar_reference_bitwise_equal": bool(torch.equal(scalar, reference)),
        "tensor_reference_bitwise_equal": bool(torch.equal(tensor, reference)),
        "scalar_tensor_bitwise_equal": bool(torch.equal(scalar, tensor)),
        "max_abs_diff": float((scalar - reference).abs().max()),
    }


def _ad_fd_row(name: str, value: float) -> dict:
    f = _state().requires_grad_()
    tau = torch.tensor(TAU, dtype=DTYPE, requires_grad=True)
    coefficient = torch.tensor(value, dtype=DTYPE, requires_grad=True)
    probe = _probe()
    out = differentiable_step_gemm(
        f, tau, collision="cumulant", **{name: coefficient}
    )
    grad_f, grad_tau, grad_coefficient = torch.autograd.grad(
        _loss(out, probe), (f, tau, coefficient)
    )

    def value_at(
        f_value: torch.Tensor, tau_value: float, coefficient_value: float
    ) -> float:
        with torch.no_grad():
            return float(
                _loss(
                    differentiable_step_gemm(
                        f_value,
                        tau_value,
                        collision="cumulant",
                        **{name: coefficient_value},
                    ),
                    probe,
                )
            )

    fd_tau = _centered_five_point(
        lambda delta: value_at(f.detach(), TAU + delta, value), FD_STEP
    )
    fd_coefficient = _centered_five_point(
        lambda delta: value_at(f.detach(), TAU, value + delta), FD_STEP
    )
    generator = torch.Generator().manual_seed(1952)
    direction = torch.randn(f.shape, generator=generator, dtype=DTYPE)
    directional_ad = float((grad_f * direction).sum())
    directional_fd = _centered_five_point(
        lambda delta: value_at(f.detach() + delta * direction, TAU, value),
        FD_STEP,
    )

    def row(ad: float, fd: float) -> dict:
        return {
            "ad": ad,
            "fd": fd,
            "relative_error": _relative_error(ad, fd),
        }

    return {
        "closure": name,
        "tau": row(float(grad_tau), fd_tau),
        "coefficient": row(float(grad_coefficient), fd_coefficient),
        "directional_f": row(directional_ad, directional_fd),
        "gradients_finite": bool(
            torch.isfinite(grad_f).all()
            and torch.isfinite(grad_tau)
            and torch.isfinite(grad_coefficient)
        ),
    }


def _invalid_rows() -> list[dict]:
    f = _state()
    cases = [
        ("negative", "cumulant", "C_s", -0.1),
        ("nan", "cumulant", "C_w", float("nan")),
        ("inf", "cumulant", "C_v", float("inf")),
        ("bool", "cumulant", "C_s", True),
        ("complex", "cumulant", "C_w", 1.0 + 2.0j),
        ("list", "cumulant", "C_v", [0.1]),
        ("string", "cumulant", "C_s", "0.1"),
        (
            "vector-tensor",
            "cumulant",
            "C_w",
            torch.tensor([0.1], dtype=DTYPE),
        ),
        (
            "sparse-tensor",
            "cumulant",
            "C_v",
            torch.tensor(0.1, dtype=DTYPE).to_sparse(),
        ),
        (
            "meta-tensor",
            "cumulant",
            "C_s",
            torch.tensor(0.1, dtype=DTYPE, device="meta"),
        ),
        (
            "learnable-zero",
            "cumulant",
            "C_s",
            torch.tensor(0.0, dtype=DTYPE, requires_grad=True),
        ),
        ("bgk-active", "bgk", "C_s", 0.1),
        ("mrt-active", "mrt", "C_w", 0.5),
        (
            "bgk-vector",
            "bgk",
            "C_s",
            torch.tensor([0.1], dtype=DTYPE),
        ),
        ("mrt-nan", "mrt", "C_v", float("nan")),
    ]
    rows = []
    for label, collision, name, value in cases:
        try:
            differentiable_step_gemm(
                f, TAU, collision=collision, **{name: value}
            )
        except ValueError as exc:
            rows.append(
                {
                    "case": label,
                    "rejected": True,
                    "exception": "ValueError",
                    "message": str(exc),
                }
            )
        except Exception as exc:  # pragma: no cover - evidence must fail closed
            rows.append(
                {
                    "case": label,
                    "rejected": False,
                    "exception": type(exc).__name__,
                    "message": str(exc),
                }
            )
        else:  # pragma: no cover - evidence must fail closed
            rows.append(
                {
                    "case": label,
                    "rejected": False,
                    "exception": None,
                    "message": "accepted",
                }
            )
    try:
        differentiable_step_gemm(
            f, TAU, collision="cumulant", C_s=0.1, C_w=0.5
        )
    except ValueError as exc:
        rows.append(
            {
                "case": "multiple-active",
                "rejected": True,
                "exception": "ValueError",
                "message": str(exc),
            }
        )
    else:  # pragma: no cover - evidence must fail closed
        rows.append(
            {
                "case": "multiple-active",
                "rejected": False,
                "exception": None,
                "message": "accepted",
            }
        )
    return rows


def run_probe() -> dict:
    forward = [_forward_row(name, value) for name, value in CLOSURES]
    ad_fd = [_ad_fd_row(name, value) for name, value in CLOSURES]
    invalid = _invalid_rows()
    max_ad_fd_relative_error = max(
        row[quantity]["relative_error"]
        for row in ad_fd
        for quantity in ("tau", "coefficient", "directional_f")
    )
    checks = {
        "forward_bitwise_3_of_3": all(
            row["scalar_reference_bitwise_equal"]
            and row["tensor_reference_bitwise_equal"]
            and row["scalar_tensor_bitwise_equal"]
            for row in forward
        ),
        "gradients_finite_3_of_3": all(row["gradients_finite"] for row in ad_fd),
        "ad_fd_within_tolerance": max_ad_fd_relative_error <= AD_FD_RTOL,
        "invalid_cases_rejected": all(row["rejected"] for row in invalid),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "source_sha256": {
            "src/tensorlbm/gemm_step.py": _sha256(ROOT / "src/tensorlbm/gemm_step.py"),
            "src/tensorlbm/turbulence/turbulence.py": _sha256(
                ROOT / "src/tensorlbm/turbulence/turbulence.py"
            ),
        },
        "config": {
            "dtype": str(DTYPE),
            "device_type": "cpu",
            "grid": list(SHAPE),
            "tau": TAU,
            "fd_step": FD_STEP,
            "fd_stencil": "centered five-point",
            "ad_fd_rtol": AD_FD_RTOL,
            "loss": "sum(fixed_probe * post_step_populations)",
            "closures": dict(CLOSURES),
        },
        "forward": forward,
        "ad_fd": ad_fd,
        "invalid": invalid,
        "summary": {
            "checks": len(checks),
            "passed": sum(bool(value) for value in checks.values()),
            "pass": all(bool(value) for value in checks.values()),
            "max_ad_fd_relative_error": max_ad_fd_relative_error,
            "forward_bitwise_equal": sum(
                row["scalar_reference_bitwise_equal"]
                and row["tensor_reference_bitwise_equal"]
                and row["scalar_tensor_bitwise_equal"]
                for row in forward
            ),
            "invalid_rejected": sum(row["rejected"] for row in invalid),
            "invalid_total": len(invalid),
        },
    }


def _markdown(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        "# Cumulant SGS coefficients in the differentiable GEMM step",
        "",
        f"- Overall checks: {summary['passed']}/{summary['checks']}",
        f"- Forward bitwise equivalence: {summary['forward_bitwise_equal']}/3",
        f"- Invalid inputs rejected: {summary['invalid_rejected']}/{summary['invalid_total']}",
        f"- Maximum AD/FD relative error: {summary['max_ad_fd_relative_error']:.3e}",
        "",
        "| Closure | tau rel. err | coefficient rel. err | directional f rel. err |",
        "|---|---:|---:|---:|",
    ]
    for row in payload["ad_fd"]:
        lines.append(
            "| {closure} | {tau:.3e} | {coefficient:.3e} | {directional_f:.3e} |".format(
                closure=row["closure"],
                tau=row["tau"]["relative_error"],
                coefficient=row["coefficient"]["relative_error"],
                directional_f=row["directional_f"]["relative_error"],
            )
        )
    lines.extend(
        [
            "",
            "Independent engineering review remains pending.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    args.markdown.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], allow_nan=False))
    return 0 if payload["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
