"""Second-order AD cross-check for the default BGK differentiable GEMM step.

The script evaluates a two-step scalar loss on three small scopes:

* ``periodic``: the parameter is the relaxation time ``tau``;
* ``soft-band``: the parameter is the radius of a soft sphere;
* ``boundaries``: the parameter is the equilibrium-inlet velocity.

For each GEMM form it compares the loss, first derivative and Hessian-vector
product (HVP) with the eager differentiable step.  The HVP is also compared
with a Richardson-extrapolated central difference of the eager first
derivative.  A supplemental full-band weight case exercises the custom
adjoint's ``w_full`` branch.

Run from the repository root with ``PYTHONPATH=src``.  The JSON printed on
stdout is the complete evidence record; ``--output`` writes the same record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
)
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import band_plan, differentiable_step_gemm
from tensorlbm.soft_geometry import SoftGeometry

SCHEMA = "tensorlbm.adapp.bgk-gemm-second-order/v1"
DTYPE = torch.float64
SHAPE = (6, 8, 10)
STEPS = 2
SEED = 46
PROBE_MIX = 0.17
FD_EPSILON = 1.0e-4
FORMS = ("split", "packed")
SCOPES = ("periodic", "soft-band", "boundaries")
PARAMETER_VALUES = {"periodic": 0.85, "soft-band": 1.2, "boundaries": 0.03}
THRESHOLDS = {
    "forward_relative_error": 1.0e-10,
    "gradient_relative_error": 1.0e-10,
    "hvp_eager_relative_error": 1.0e-10,
    "hvp_fd_relative_error": 1.0e-6,
    "form_hvp_relative_error": 1.0e-12,
}


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _initial_state() -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic non-equilibrium state and a non-symmetric loss weight."""
    generator = torch.Generator().manual_seed(SEED)
    base = equilibrium3d(
        torch.tensor(1.0, dtype=DTYPE),
        torch.tensor(0.03, dtype=DTYPE),
        torch.tensor(0.0, dtype=DTYPE),
        torch.tensor(0.0, dtype=DTYPE),
    ).expand(19, *SHAPE)
    f0 = base + 1.0e-3 * torch.randn(base.shape, generator=generator, dtype=DTYPE)
    loss_weight = torch.linspace(-1.0, 1.0, f0.numel(), dtype=DTYPE).reshape(f0.shape)
    return f0, loss_weight


def _scope_kwargs(scope: str, theta: torch.Tensor) -> dict[str, Any]:
    if scope == "periodic":
        return {}
    if scope == "soft-band":
        return {
            "soft": SoftGeometry(
                kind="sphere",
                center=(2.5, 3.5, 4.5),
                size=(theta,),
                epsilon=0.6,
            )
        }
    if scope == "boundaries":
        return {
            "inlet": InletSpec(ux=theta),
            "outlet": OutletSpec(method="copy"),
            "walls": WallSpec(method="free-slip"),
        }
    raise ValueError(f"unknown scope {scope!r}")


def _loss(theta: torch.Tensor, scope: str, form: str, f0: torch.Tensor, loss_weight: torch.Tensor) -> torch.Tensor:
    """Two-step loss; ``form='eager'`` selects the reference implementation."""
    if form not in ("eager", *FORMS):
        raise ValueError(f"form must be 'eager', 'split' or 'packed', got {form!r}")
    x = f0
    tau = theta if scope == "periodic" else 0.85
    kwargs = _scope_kwargs(scope, theta)
    for _ in range(STEPS):
        if form == "eager":
            x, probe = differentiable_step(x, tau, return_probe=True, **kwargs)
        else:
            x, probe = differentiable_step_gemm(
                x, tau, form=form, return_probe=True, **kwargs
            )
        # Exercise both outputs of the custom adjoint, including g_probe.
        x = x + PROBE_MIX * probe
    return (x * loss_weight).sum()


def _derivatives(
    theta: torch.Tensor, scope: str, form: str, f0: torch.Tensor, loss_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    loss = _loss(theta, scope, form, f0, loss_weight)
    gradient = torch.autograd.grad(loss, theta, create_graph=True)[0]
    hvp = torch.autograd.grad(gradient, theta)[0]
    return loss.detach(), gradient.detach(), hvp.detach()


def _relative_l2(got: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(reference)
    if float(denominator) == 0.0:
        return float(torch.linalg.vector_norm(got - reference))
    return float(torch.linalg.vector_norm(got - reference) / denominator)


def _fd_hvp(
    theta_value: float, scope: str, f0: torch.Tensor, loss_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Central differences of the eager gradient at h and h/2, then Richardson."""

    def gradient_at(value: float) -> torch.Tensor:
        theta = torch.tensor(value, dtype=DTYPE, requires_grad=True)
        loss = _loss(theta, scope, "eager", f0, loss_weight)
        return torch.autograd.grad(loss, theta)[0].detach()

    center = torch.tensor(theta_value, dtype=DTYPE)
    plus = gradient_at(theta_value + FD_EPSILON)
    minus = gradient_at(theta_value - FD_EPSILON)
    half_plus = gradient_at(theta_value + FD_EPSILON / 2.0)
    half_minus = gradient_at(theta_value - FD_EPSILON / 2.0)
    fd_h = (plus - minus) / (2.0 * FD_EPSILON)
    fd_half = (half_plus - half_minus) / FD_EPSILON
    richardson = (4.0 * fd_half - fd_h) / 3.0
    return center, fd_h, richardson


def _full_band_weight_loss(
    theta: torch.Tensor, form: str, f0: torch.Tensor, loss_weight: torch.Tensor
) -> torch.Tensor:
    weight = torch.sigmoid(theta).expand(SHAPE)
    x = f0
    for _ in range(STEPS):
        x, probe = differentiable_step_gemm(
            x, 0.85, weight=weight, form=form, return_probe=True
        )
        x = x + PROBE_MIX * probe
    return (x * loss_weight).sum()


def _full_band_weight_row(
    form: str, f0: torch.Tensor, loss_weight: torch.Tensor
) -> dict[str, Any]:
    theta = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
    loss = _full_band_weight_loss(theta, form, f0, loss_weight)
    gradient = torch.autograd.grad(loss, theta, create_graph=True)[0]
    hvp = torch.autograd.grad(gradient, theta)[0].detach()
    weight = torch.sigmoid(theta.detach()).expand(SHAPE)
    plan = band_plan(1.0 - weight)

    def gradient_at(value: float) -> torch.Tensor:
        point = torch.tensor(value, dtype=DTYPE, requires_grad=True)
        return torch.autograd.grad(
            _full_band_weight_loss(point, "split", f0, loss_weight), point
        )[0].detach()

    plus = gradient_at(FD_EPSILON)
    minus = gradient_at(-FD_EPSILON)
    half_plus = gradient_at(FD_EPSILON / 2.0)
    half_minus = gradient_at(-FD_EPSILON / 2.0)
    fd_h = (plus - minus) / (2.0 * FD_EPSILON)
    fd_half = (half_plus - half_minus) / FD_EPSILON
    fd_richardson = (4.0 * fd_half - fd_h) / 3.0
    error = _relative_l2(hvp, fd_richardson)
    return {
        "form": form,
        "parameter": "logit(fluid_weight)",
        "parameter_value": 0.0,
        "band_full": plan.full,
        "loss": float(loss.detach()),
        "gradient": float(gradient.detach()),
        "hvp": float(hvp),
        "hvp_fd": float(fd_richardson),
        "hvp_fd_relative_error": error,
        "finite": bool(
            torch.isfinite(loss.detach())
            and torch.isfinite(gradient.detach())
            and torch.isfinite(hvp)
            and torch.isfinite(fd_richardson)
        ),
        "pass": bool(plan.full and error <= THRESHOLDS["hvp_fd_relative_error"]),
    }


def run_example() -> dict[str, Any]:
    """Run all predeclared comparisons and return a JSON-serialisable record."""
    f0, loss_weight = _initial_state()
    rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        theta_value = PARAMETER_VALUES[scope]
        eager_theta = torch.tensor(theta_value, dtype=DTYPE, requires_grad=True)
        eager_loss, eager_gradient, eager_hvp = _derivatives(
            eager_theta, scope, "eager", f0, loss_weight
        )
        _, fd_h, fd_richardson = _fd_hvp(theta_value, scope, f0, loss_weight)
        scope_rows: list[dict[str, Any]] = []
        for form in FORMS:
            theta = torch.tensor(theta_value, dtype=DTYPE, requires_grad=True)
            loss, gradient, hvp = _derivatives(theta, scope, form, f0, loss_weight)
            forward_error = _relative_l2(loss, eager_loss)
            gradient_error = _relative_l2(gradient, eager_gradient)
            hvp_error = _relative_l2(hvp, eager_hvp)
            fd_error = _relative_l2(hvp, fd_richardson)
            finite = bool(
                torch.isfinite(loss)
                and torch.isfinite(gradient)
                and torch.isfinite(hvp)
                and torch.isfinite(fd_h)
                and torch.isfinite(fd_richardson)
            )
            passed = bool(
                finite
                and forward_error <= THRESHOLDS["forward_relative_error"]
                and gradient_error <= THRESHOLDS["gradient_relative_error"]
                and hvp_error <= THRESHOLDS["hvp_eager_relative_error"]
                and fd_error <= THRESHOLDS["hvp_fd_relative_error"]
            )
            row = {
                "scope": scope,
                "form": form,
                "parameter": {
                    "periodic": "tau",
                    "soft-band": "sphere_radius",
                    "boundaries": "inlet_ux",
                }[scope],
                "parameter_value": theta_value,
                "loss": float(loss),
                "gradient": float(gradient),
                "hvp": float(hvp),
                "eager_loss": float(eager_loss),
                "eager_gradient": float(eager_gradient),
                "eager_hvp": float(eager_hvp),
                "fd_h": float(fd_h),
                "fd_richardson": float(fd_richardson),
                "forward_relative_error": forward_error,
                "gradient_relative_error": gradient_error,
                "hvp_eager_relative_error": hvp_error,
                "hvp_fd_relative_error": fd_error,
                "finite": finite,
                "pass": passed,
            }
            rows.append(row)
            scope_rows.append(row)
        split_hvp = torch.tensor(scope_rows[0]["hvp"], dtype=DTYPE)
        packed_hvp = torch.tensor(scope_rows[1]["hvp"], dtype=DTYPE)
        for row in scope_rows:
            row["form_hvp_relative_error"] = _relative_l2(packed_hvp, split_hvp)
            row["pass"] = bool(
                row["pass"]
                and row["form_hvp_relative_error"] <= THRESHOLDS["form_hvp_relative_error"]
            )

    supplemental = [_full_band_weight_row(form, f0, loss_weight) for form in FORMS]
    split_supp = torch.tensor(supplemental[0]["hvp"], dtype=DTYPE)
    packed_supp = torch.tensor(supplemental[1]["hvp"], dtype=DTYPE)
    supplemental_form_error = _relative_l2(packed_supp, split_supp)
    for row in supplemental:
        row["form_hvp_relative_error"] = supplemental_form_error
        row["pass"] = bool(
            row["pass"] and supplemental_form_error <= THRESHOLDS["form_hvp_relative_error"]
        )

    source_paths = (
        _root() / "src" / "tensorlbm" / "autograd_path.py",
        _root() / "src" / "tensorlbm" / "gemm_step.py",
        _root() / "src" / "tensorlbm" / "soft_geometry.py",
    )
    all_passed = all(row["pass"] for row in rows) and all(
        row["pass"] for row in supplemental
    )
    return {
        "schema": SCHEMA,
        "provenance": {
            "harness_sha256": _sha256(Path(__file__)),
            "device": "cpu",
            "dtype": "float64",
            "torch_version": torch.__version__,
            "source_sha256": {path.name: _sha256(path) for path in source_paths},
        },
        "config": {
            "shape_nzyx": list(SHAPE),
            "steps": STEPS,
            "seed": SEED,
            "probe_mix": PROBE_MIX,
            "fd_epsilon": FD_EPSILON,
            "fd_method": "central-gradient-h, central-gradient-h/2, Richardson",
            "scopes": list(SCOPES),
            "forms": list(FORMS),
        },
        "thresholds": THRESHOLDS,
        "rows": rows,
        "supplemental_full_band": supplemental,
        "summary": {
            "main_combinations": len(rows),
            "main_passed": sum(row["pass"] for row in rows),
            "supplemental_passed": sum(row["pass"] for row in supplemental),
            "max_hvp_eager_relative_error": max(
                row["hvp_eager_relative_error"] for row in rows
            ),
            "max_hvp_fd_relative_error": max(
                row["hvp_fd_relative_error"] for row in rows
            ),
            "all_passed": all_passed,
            "exit_code": 0 if all_passed else 1,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_example()
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return int(result["summary"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
