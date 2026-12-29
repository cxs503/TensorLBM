"""Minimal differentiable GEMM example with an AD/finite-difference gate.

Run from the repository root:

    PYTHONPATH=src python examples/theme_adapp_1229_1625_81_gemm_gradient.py

The example uses a small periodic D3Q19 field, four solver steps, and a
learnable scalar relaxation time.  It writes one JSON record to stdout and
optionally to ``--output``.  A zero exit code means every predeclared
numerical gate passed; a nonzero exit code means the evidence is retained but
the example failed its contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.gemm_step import differentiable_step_gemm

SCHEMA = "tensorlbm.adapp.gemm-gradient/v1"
SHAPE = (8, 10, 12)  # (nz, ny, nx)
STEPS = 4
TAU = 0.85
TARGET_UX = 0.04
FD_EPSILON = 1.0e-5
FORWARD_RTOL = 1.0e-12
GRADIENT_RTOL = 1.0e-6
FORM_GRADIENT_RTOL = 1.0e-12
NEGATIVE_CONTROL_MIN_DELTA = 1.0e-12
FORMS = ("split", "packed")


def initial_field() -> torch.Tensor:
    """Return a deterministic non-uniform equilibrium field in float64."""
    nz, ny, nx = SHAPE
    z, y, x = torch.meshgrid(
        torch.arange(nz, dtype=torch.float64),
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64),
        indexing="ij",
    )
    two_pi = 2.0 * math.pi
    rho = 1.0 + 0.02 * torch.sin(two_pi * x / nx) * torch.cos(two_pi * y / ny)
    ux = 0.05 + 0.01 * torch.sin(two_pi * z / nz) * torch.cos(two_pi * x / nx)
    uy = 0.005 * torch.cos(two_pi * y / ny) * torch.sin(two_pi * x / nx)
    uz = 0.003 * torch.sin(two_pi * z / nz) * torch.cos(two_pi * y / ny)
    return equilibrium3d(rho, ux, uy, uz)


def _validate_tau(tau: float | torch.Tensor) -> None:
    if isinstance(tau, torch.Tensor):
        if tau.ndim != 0:
            raise ValueError("tau must be a scalar or a 0-dim tensor")
        finite = bool(torch.isfinite(tau).all())
        physical = bool((tau > 0.5).all())
    else:
        finite = math.isfinite(float(tau))
        physical = float(tau) > 0.5
    if not finite:
        raise ValueError("tau must be finite")
    if not physical:
        raise ValueError("tau must be greater than 0.5")


def rollout(tau: float | torch.Tensor, form: str = "split") -> torch.Tensor:
    """Apply four differentiable GEMM steps to the deterministic initial field."""
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, got {form!r}")
    _validate_tau(tau)
    f = initial_field()
    for _ in range(STEPS):
        f = differentiable_step_gemm(f, tau, form=form)
    return f


def objective(tau: float | torch.Tensor, form: str = "split") -> torch.Tensor:
    """Discrete objective whose tau derivative is checked against central differences."""
    ux = macroscopic3d(rollout(tau, form))[1]
    return ((ux - TARGET_UX) ** 2).mean()


def _relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1.0e-30)


def _field_relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a - b).abs().max() / b.abs().max().clamp_min(1.0e-30)).item())


def _sha256_tensor(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def run_example() -> dict[str, Any]:
    """Run both GEMM forms and return the complete machine-readable evidence record."""
    input_field_sha256 = _sha256_tensor(initial_field())
    fields: dict[str, torch.Tensor] = {}
    rows: list[dict[str, Any]] = []
    for form in FORMS:
        tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
        loss = objective(tau, form)
        gradient_ad = torch.autograd.grad(loss, tau)[0]
        with torch.no_grad():
            loss_plus = objective(torch.tensor(TAU + FD_EPSILON, dtype=torch.float64), form)
            loss_minus = objective(torch.tensor(TAU - FD_EPSILON, dtype=torch.float64), form)
            gradient_fd = (loss_plus - loss_minus) / (2.0 * FD_EPSILON)
            final_field = rollout(tau.detach(), form)
        gradient_ad_value = float(gradient_ad.item())
        gradient_fd_value = float(gradient_fd.item())
        gradient_error = _relative_error(gradient_ad_value, gradient_fd_value)
        fields[form] = final_field
        rows.append(
            {
                "form": form,
                "loss": float(loss.detach().item()),
                "gradient_ad": gradient_ad_value,
                "gradient_fd": gradient_fd_value,
                "gradient_relative_error": gradient_error,
                "gradient_pass": gradient_error <= GRADIENT_RTOL,
                "gradient_nonzero": abs(gradient_ad_value) > NEGATIVE_CONTROL_MIN_DELTA,
                "final_field_sha256": _sha256_tensor(final_field),
            }
        )

    forward_max_abs = float((fields["split"] - fields["packed"]).abs().max().item())
    forward_relative = _field_relative_error(fields["split"], fields["packed"])
    form_gradient_relative = _relative_error(rows[0]["gradient_ad"], rows[1]["gradient_ad"])
    with torch.no_grad():
        base_loss = float(objective(torch.tensor(TAU, dtype=torch.float64), "split").item())
        perturbed_loss = float(
            objective(torch.tensor(TAU * 1.01, dtype=torch.float64), "split").item()
        )
    negative_control_delta = abs(perturbed_loss - base_loss)
    forward_pass = forward_relative <= FORWARD_RTOL
    form_gradient_pass = form_gradient_relative <= FORM_GRADIENT_RTOL
    negative_control_pass = negative_control_delta > NEGATIVE_CONTROL_MIN_DELTA
    all_passed = (
        forward_pass
        and form_gradient_pass
        and negative_control_pass
        and all(row["gradient_pass"] and row["gradient_nonzero"] for row in rows)
    )
    return {
        "schema": SCHEMA,
        "provenance": {
            "input_field_sha256": input_field_sha256,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": "cpu",
            "gemm_mm_backend": os.environ.get("TENSORLBM_GEMM_MM", "torch"),
        },
        "config": {
            "shape_nzyx": list(SHAPE),
            "steps": STEPS,
            "dtype": "float64",
            "tau": TAU,
            "target_ux": TARGET_UX,
            "fd_epsilon": FD_EPSILON,
            "forms": list(FORMS),
        },
        "thresholds": {
            "forward_relative_error": FORWARD_RTOL,
            "gradient_relative_error": GRADIENT_RTOL,
            "form_gradient_relative_error": FORM_GRADIENT_RTOL,
            "negative_control_min_loss_delta": NEGATIVE_CONTROL_MIN_DELTA,
        },
        "forms": rows,
        "forward_comparison": {
            "max_abs_difference": forward_max_abs,
            "max_relative_difference": forward_relative,
            "pass": forward_pass,
        },
        "form_gradient_comparison": {
            "relative_error": form_gradient_relative,
            "pass": form_gradient_pass,
        },
        "negative_control": {
            "perturbed_tau": TAU * 1.01,
            "base_loss": base_loss,
            "perturbed_loss": perturbed_loss,
            "absolute_loss_delta": negative_control_delta,
            "pass": negative_control_pass,
        },
        "summary": {
            "all_passed": all_passed,
            "exit_code": 0 if all_passed else 1,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="also write the JSON evidence to this path")
    args = parser.parse_args(argv)
    result = run_example()
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return int(result["summary"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
