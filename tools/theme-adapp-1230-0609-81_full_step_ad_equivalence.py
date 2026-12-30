"""Full-step AD equivalence experiment for the MRT and cumulant collisions.

The experiment compares the eager differentiable step with the GEMM step on
identical FP64 states.  It covers a periodic chain, a soft-solid chain, and a
bounded soft-solid chain with inlet/outlet/wall closures.  All reported
numbers are computed by this file; no reference values are transcribed.
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
)
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.soft_geometry import SoftGeometry
from tensorlbm.solver3d import collide_mrt3d

DTYPE = torch.float64
SHAPE = (19, 4, 6, 8)
STEPS = 3
SEED = 123
TAU0 = 0.83
FD_EPS = 1.0e-5
GRAD_RTOL = 1.0e-10
LOSS_RTOL = 1.0e-12
FD_RTOL = 1.0e-7
HVP_RTOL = 1.0e-10
CASES = ("periodic", "soft", "bounded")
COLLISIONS = ("mrt", "cumulant")
MRT_RATES = {"s_e": 1.19, "s_eps": 1.4, "s_q": 1.2}
CUMULANT_RATES = {"omega_b": 0.9, "omega_odd": 1.1, "omega_even": 1.2}


@dataclass
class CaseData:
    f0: torch.Tensor
    tau: torch.Tensor
    rates: dict[str, torch.Tensor]
    radius: torch.Tensor | None
    geometry: SoftGeometry | None
    boundaries: dict[str, Any]


def _relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return float(
        ((actual - reference).abs().max() / reference.abs().max().clamp_min(1.0e-30)).item()
    )


def _scalar_relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(reference), 1.0e-30)


def make_case(case_name: str, collision: str) -> CaseData:
    if case_name not in CASES:
        raise ValueError(f"unknown case {case_name!r}")
    generator = torch.Generator().manual_seed(SEED)
    ones = torch.ones(SHAPE[1:], dtype=DTYPE)
    zeros = torch.zeros_like(ones)
    equilibrium = equilibrium3d(ones, 0.05 * ones, 0.01 * ones, zeros)
    noise = torch.rand(SHAPE, generator=generator, dtype=DTYPE) - 0.5
    f0 = (equilibrium + 0.02 * noise).requires_grad_()
    tau = torch.tensor(TAU0, dtype=DTYPE, requires_grad=True)
    values = MRT_RATES if collision == "mrt" else CUMULANT_RATES
    rates = {name: torch.tensor(value, dtype=DTYPE, requires_grad=True) for name, value in values.items()}

    radius = None
    geometry = None
    boundaries: dict[str, Any] = {}
    if case_name != "periodic":
        radius = torch.tensor(1.1, dtype=DTYPE, requires_grad=True)
        geometry = SoftGeometry(
            kind="sphere",
            center=(2.0, 2.5, 3.5),
            size=(radius,),
            epsilon=0.45,
        )
    if case_name == "bounded":
        boundaries = {
            "inlet": InletSpec(ux=0.05, rho0=1.0, method="equilibrium"),
            "outlet": OutletSpec(method="copy"),
            "walls": WallSpec(method="free-slip"),
        }
    return CaseData(f0, tau, rates, radius, geometry, boundaries)


def rollout_loss(
    case: CaseData,
    collision: str,
    implementation: str,
    *,
    tau: torch.Tensor | None = None,
    rates: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    tau_value = case.tau if tau is None else tau
    rate_values = case.rates if rates is None else rates
    state = case.f0
    probes: list[torch.Tensor] = []
    for _ in range(STEPS):
        if implementation == "eager":
            if collision == "mrt":
                collide = functools.partial(collide_mrt3d, **rate_values)
            elif collision == "cumulant":
                collide = functools.partial(collide_cumulant_d3q19, **rate_values)
            else:
                raise ValueError(f"unknown collision {collision!r}")
            state, probe = differentiable_step(
                state,
                tau_value,
                None,
                collide=collide,
                soft=case.geometry,
                return_probe=True,
                **case.boundaries,
            )
        elif implementation == "gemm":
            state, probe = differentiable_step_gemm(
                state,
                tau_value,
                None,
                soft=case.geometry,
                return_probe=True,
                collision=collision,
                collision_rates=rate_values,
                **case.boundaries,
            )
        else:
            raise ValueError(f"unknown implementation {implementation!r}")
        probes.append(probe)
    return sum(probe.square().mean() for probe in probes) + state.square().mean()


def _parameter_spec(case: CaseData) -> list[tuple[str, torch.Tensor]]:
    parameters = [("f0", case.f0), ("tau", case.tau)]
    if case.radius is not None:
        parameters.append(("radius", case.radius))
    parameters.extend(case.rates.items())
    return parameters


def _gradient_record(
    name: str,
    eager: torch.Tensor | None,
    gemm: torch.Tensor | None,
) -> dict[str, Any]:
    if eager is None or gemm is None:
        return {
            "name": name,
            "eager": None,
            "gemm": None,
            "relative_error": None,
            "status": "unused_parameter",
        }
    return {
        "name": name,
        "eager": eager.detach().cpu().tolist(),
        "gemm": gemm.detach().cpu().tolist(),
        "eager_max_abs": float(eager.detach().abs().max().item()),
        "gemm_max_abs": float(gemm.detach().abs().max().item()),
        "relative_error": _relative_error(gemm.detach(), eager.detach()),
        "status": "compared",
    }


def evaluate_case(collision: str, case_name: str) -> dict[str, Any]:
    case = make_case(case_name, collision)
    eager_loss = rollout_loss(case, collision, "eager")
    gemm_loss = rollout_loss(case, collision, "gemm")
    parameters = _parameter_spec(case)
    eager_grads = torch.autograd.grad(
        eager_loss,
        [value for _, value in parameters],
        retain_graph=True,
        create_graph=True,
        allow_unused=True,
    )
    gemm_grads = torch.autograd.grad(
        gemm_loss,
        [value for _, value in parameters],
        retain_graph=True,
        create_graph=True,
        allow_unused=True,
    )
    gradients = [
        _gradient_record(name, eager_grad, gemm_grad)
        for (name, _), eager_grad, gemm_grad in zip(parameters, eager_grads, gemm_grads, strict=True)
    ]

    tau_index = next(index for index, (name, _) in enumerate(parameters) if name == "tau")
    cotangent = torch.tensor(0.7, dtype=DTYPE)
    eager_hvp = torch.autograd.grad(
        eager_grads[tau_index],
        case.tau,
        grad_outputs=cotangent,
        retain_graph=True,
        allow_unused=True,
    )[0]
    gemm_hvp = torch.autograd.grad(
        gemm_grads[tau_index],
        case.tau,
        grad_outputs=cotangent,
        retain_graph=True,
        allow_unused=True,
    )[0]

    with torch.no_grad():
        tau_detached = case.tau.detach()
        loss_plus = rollout_loss(
            case, collision, "eager", tau=tau_detached + FD_EPS
        ).item()
        loss_minus = rollout_loss(
            case, collision, "eager", tau=tau_detached - FD_EPS
        ).item()
    finite_difference = (loss_plus - loss_minus) / (2.0 * FD_EPS)
    eager_tau = float(eager_grads[tau_index].detach().item())
    gemm_tau = float(gemm_grads[tau_index].detach().item())

    compared = [record for record in gradients if record["status"] == "compared"]
    max_gradient_relative_error = max(record["relative_error"] for record in compared)
    active_rate_records = [
        record for record in compared if record["name"] in case.rates and record["name"] != "omega_odd"
    ]
    max_rate_relative_error = max(
        (record["relative_error"] for record in active_rate_records), default=0.0
    )
    loss_relative_error = _scalar_relative_error(gemm_loss.item(), eager_loss.item())
    hvp_relative_error = _scalar_relative_error(gemm_hvp.item(), eager_hvp.item())
    fd_eager_relative_error = _scalar_relative_error(eager_tau, finite_difference)
    fd_gemm_relative_error = _scalar_relative_error(gemm_tau, finite_difference)
    within_tolerance = (
        loss_relative_error <= LOSS_RTOL
        and max_gradient_relative_error <= GRAD_RTOL
        and hvp_relative_error <= HVP_RTOL
        and fd_eager_relative_error <= FD_RTOL
        and fd_gemm_relative_error <= FD_RTOL
    )
    return {
        "collision": collision,
        "case": case_name,
        "loss": {
            "eager": eager_loss.item(),
            "gemm": gemm_loss.item(),
            "relative_error": loss_relative_error,
        },
        "gradients": gradients,
        "max_gradient_relative_error": max_gradient_relative_error,
        "max_active_rate_relative_error": max_rate_relative_error,
        "tau_hvp": {
            "cotangent": cotangent.item(),
            "eager": eager_hvp.item(),
            "gemm": gemm_hvp.item(),
            "relative_error": hvp_relative_error,
        },
        "tau_finite_difference": {
            "epsilon": FD_EPS,
            "finite_difference": finite_difference,
            "eager_ad": eager_tau,
            "gemm_ad": gemm_tau,
            "eager_relative_error": fd_eager_relative_error,
            "gemm_relative_error": fd_gemm_relative_error,
        },
        "within_preregistered_tolerance": within_tolerance,
    }


def evaluate_unused_cumulant_rate() -> dict[str, Any]:
    case = make_case("periodic", "cumulant")
    rate_a = torch.tensor(0.7, dtype=DTYPE)
    rate_b = torch.tensor(1.3, dtype=DTYPE)
    with torch.no_grad():
        loss_a = rollout_loss(case, "cumulant", "gemm", rates={**case.rates, "omega_odd": rate_a})
        loss_b = rollout_loss(case, "cumulant", "gemm", rates={**case.rates, "omega_odd": rate_b})
    learnable = torch.tensor(1.1, dtype=DTYPE, requires_grad=True)
    loss = rollout_loss(case, "cumulant", "gemm", rates={**case.rates, "omega_odd": learnable})
    gradient = torch.autograd.grad(loss, learnable, allow_unused=True)[0]
    return {
        "parameter": "cumulant.omega_odd",
        "loss_at_0.7": loss_a.item(),
        "loss_at_1.3": loss_b.item(),
        "output_bitwise_equal": torch.equal(loss_a, loss_b),
        "gradient_is_none": gradient is None,
        "evidence_grade": "WITHHELD",
        "interpretation": "accepted by the API but absent from the collision arithmetic",
    }


def run_experiment() -> dict[str, Any]:
    torch.set_num_threads(1)
    results = [evaluate_case(collision, case_name) for collision in COLLISIONS for case_name in CASES]
    unused_rate = evaluate_unused_cumulant_rate()
    summary = {
        "cases_total": len(results),
        "cases_within_preregistered_tolerance": sum(
            result["within_preregistered_tolerance"] for result in results
        ),
        "max_loss_relative_error": max(result["loss"]["relative_error"] for result in results),
        "max_gradient_relative_error": max(
            result["max_gradient_relative_error"] for result in results
        ),
        "max_f0_gradient_relative_error": max(
            next(
                record["relative_error"]
                for record in result["gradients"]
                if record["name"] == "f0"
            )
            for result in results
        ),
        "max_tau_gradient_relative_error": max(
            next(
                record["relative_error"]
                for record in result["gradients"]
                if record["name"] == "tau"
            )
            for result in results
        ),
        "max_radius_gradient_relative_error": max(
            (
                next(
                    record["relative_error"]
                    for record in result["gradients"]
                    if record["name"] == "radius"
                )
                for result in results
                if result["case"] != "periodic"
            ),
            default=0.0,
        ),
        "max_active_rate_relative_error": max(
            result["max_active_rate_relative_error"] for result in results
        ),
        "max_tau_hvp_relative_error": max(
            result["tau_hvp"]["relative_error"] for result in results
        ),
        "max_finite_difference_relative_error": max(
            max(
                result["tau_finite_difference"]["eager_relative_error"],
                result["tau_finite_difference"]["gemm_relative_error"],
            )
            for result in results
        ),
        "all_checks_within_preregistered_tolerance": all(
            result["within_preregistered_tolerance"] for result in results
        ),
        "unused_parameter_count": int(
            unused_rate["output_bitwise_equal"] and unused_rate["gradient_is_none"]
        ),
    }
    return {
        "schema_version": 1,
        "experiment": "full-step MRT/cumulant AD equivalence",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device_type": "cpu",
            "dtype": str(DTYPE),
            "shape": list(SHAPE),
            "steps": STEPS,
            "seed": SEED,
            "threads": 1,
        },
        "preregistered_tolerances": {
            "loss_relative_error": LOSS_RTOL,
            "gradient_relative_error": GRAD_RTOL,
            "tau_hvp_relative_error": HVP_RTOL,
            "finite_difference_relative_error": FD_RTOL,
        },
        "results": results,
        "findings": [unused_rate],
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    default_output = Path("docs/theme-adapp-1230-0609-81/results.json")
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--check", action="store_true", help="return nonzero if a tolerance fails")
    args = parser.parse_args()
    payload = run_experiment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    if args.check and not payload["summary"]["all_checks_within_preregistered_tolerance"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
