#!/usr/bin/env python3
"""Full-step eager/GEMM consistency witness for drag and kinetic energy.

The case uses the production SUBOFF closure order on a small periodic-lateral
soft-sphere domain.  It compares the eager differentiable step with both GEMM
collision forms over the same 50 steps.  The reference is the in-repo eager
implementation, not an experiment; the resulting bounds are numerical
consistency bounds only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.soft_geometry import SoftGeometry

TASK_KEY = "theme-siteadapt-1230-2053-65"
GRID = (8, 10, 20)  # (nz, ny, nx)
STEPS = 50
TAU = 0.5036
U_IN = 0.08
RADIUS = 2.3
EPSILON = 0.02
SEED = 23
REL_TOL = 1.0e-10
NEGATIVE_CONTROL_TOL = 1.0e-6
DEFAULT_OUTPUT = Path("docs/theme-siteadapt-1230-2053-65/full_step_results.json")
SOURCE_FILES = (
    "src/tensorlbm/autograd_path.py",
    "src/tensorlbm/gemm_step.py",
    "src/tensorlbm/soft_geometry.py",
    "src/tensorlbm/d3q19.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    """Symmetric max relative difference; two exact zeros have zero difference."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} != {tuple(b.shape)}")
    if a.numel() == 0:
        raise ValueError("empty observable")
    diff = (a - b).abs()
    scale = torch.maximum(a.abs(), b.abs()).clamp_min(1.0e-30)
    return float((diff / scale).max().item())


def _mean_relative_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    """Symmetric relative difference of the window means."""
    return _relative_difference(a.mean().reshape(1), b.mean().reshape(1))


def build_case() -> dict:
    """Build the deterministic soft-sphere case and production-style closures."""
    nz, ny, nx = GRID
    dtype = torch.float64
    ones = torch.ones((nz, ny, nx), dtype=dtype)
    zeros = torch.zeros_like(ones)
    generator = torch.Generator().manual_seed(SEED)
    noise = torch.rand((19, nz, ny, nx), generator=generator, dtype=dtype) - 0.5
    f0 = equilibrium3d(ones, U_IN * ones, zeros, zeros) + 0.005 * noise
    geometry = SoftGeometry(
        kind="sphere",
        center=(6.0, 5.0, 4.0),
        size=(RADIUS,),
        epsilon=EPSILON,
    )
    weight = geometry.fluid_weight(nz, ny, nx, dtype=dtype, device="cpu")
    solid = 1.0 - weight
    specs = {
        "inlet": InletSpec(ux=U_IN, rho0=1.0, method="equilibrium"),
        "outlet": OutletSpec(method="copy"),
        "walls": WallSpec(method="free-slip"),
    }
    return {
        "f0": f0,
        "geometry": geometry,
        "weight": weight,
        "solid": solid,
        "specs": specs,
    }


def _kinetic_energy(f: torch.Tensor, fluid_weight: torch.Tensor) -> torch.Tensor:
    """Fluid-weighted lattice kinetic energy, sum over cells."""
    rho, ux, uy, uz = macroscopic3d(f)
    speed2 = ux * ux + uy * uy + uz * uz
    return 0.5 * (fluid_weight * rho * speed2).sum().reshape(1)


def run_chain(
    step_fn: Callable,
    case: dict,
    *,
    tau: float,
    form: str | None = None,
) -> dict:
    """Run one full-step chain and return state, force, C_D and energy histories."""
    f = case["f0"].clone()
    weight = case["weight"]
    solid = case["solid"]
    specs = case["specs"]
    forces: list[torch.Tensor] = []
    energies: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(STEPS):
            kwargs = dict(specs)
            if form is None:
                kwargs["soft"] = case["geometry"]
            else:
                kwargs["weight"] = weight
                kwargs["form"] = form
            f, probe = step_fn(f, tau, return_probe=True, **kwargs)
            forces.append(obstacle_force(probe, solid))
            energies.append(_kinetic_energy(f, weight))
    force_history = torch.stack(forces)
    energy_history = torch.stack(energies)
    dynamic_pressure_area = 0.5 * U_IN * U_IN * math.pi * RADIUS * RADIUS
    cd_history = force_history[:, 0] / dynamic_pressure_area
    return {
        "final_population": f,
        "force_history": force_history,
        "cd_history": cd_history,
        "energy_history": energy_history,
        "mean_cd": cd_history.mean().reshape(1),
        "mean_energy": energy_history.mean().reshape(1),
    }


def _comparison(reference: dict, candidate: dict) -> dict:
    return {
        "final_population_max_rel": _relative_difference(
            candidate["final_population"], reference["final_population"]
        ),
        "force_history_max_rel": _relative_difference(
            candidate["force_history"], reference["force_history"]
        ),
        "cd_history_max_rel": _relative_difference(
            candidate["cd_history"], reference["cd_history"]
        ),
        "energy_history_max_rel": _relative_difference(
            candidate["energy_history"], reference["energy_history"]
        ),
        "mean_cd_rel": _mean_relative_difference(candidate["mean_cd"], reference["mean_cd"]),
        "mean_energy_rel": _mean_relative_difference(
            candidate["mean_energy"], reference["mean_energy"]
        ),
    }


def collect_evidence() -> dict:
    """Run the predeclared comparison and return JSON-serializable evidence."""
    case = build_case()
    eager = run_chain(differentiable_step, case, tau=TAU)
    split = run_chain(differentiable_step_gemm, case, tau=TAU, form="split")
    packed = run_chain(differentiable_step_gemm, case, tau=TAU, form="packed")
    negative = run_chain(
        differentiable_step_gemm,
        case,
        tau=TAU * 1.01,
        form="split",
    )
    comparisons = {
        "eager_vs_gemm_split": _comparison(eager, split),
        "eager_vs_gemm_packed": _comparison(eager, packed),
        "negative_control_tau_plus_1pct": _comparison(eager, negative),
    }
    for name in ("eager_vs_gemm_split", "eager_vs_gemm_packed"):
        metrics = comparisons[name]
        metrics["within_predeclared_bound"] = bool(
            metrics["cd_history_max_rel"] <= REL_TOL
            and metrics["energy_history_max_rel"] <= REL_TOL
            and metrics["final_population_max_rel"] <= REL_TOL
        )
    negative_metrics = comparisons["negative_control_tau_plus_1pct"]
    negative_metrics["exceeds_sensitivity_floor"] = bool(
        max(negative_metrics["cd_history_max_rel"], negative_metrics["energy_history_max_rel"])
        > NEGATIVE_CONTROL_TOL
    )
    root = Path(__file__).resolve().parents[1]
    sources = {rel: _sha256(root / rel) for rel in SOURCE_FILES}
    sources[Path(__file__).name] = _sha256(Path(__file__).resolve())
    all_consistent = all(
        comparisons[name]["within_predeclared_bound"]
        for name in ("eager_vs_gemm_split", "eager_vs_gemm_packed")
    )
    evidence = {
        "task_key": TASK_KEY,
        "schema": "full-step-drag-energy-consistency/1",
        "case": {
            "grid_nz_ny_nx": list(GRID),
            "steps": STEPS,
            "dtype": "float64",
            "device": "cpu",
            "tau": TAU,
            "u_in": U_IN,
            "sphere_radius_lu": RADIUS,
            "soft_epsilon_lu": EPSILON,
            "seed": SEED,
            "initial_noise_amplitude": 0.005,
            "cd_definition": "Fx / (0.5 * rho0 * U_in^2 * pi * radius^2)",
            "energy_definition": "0.5 * sum_cells w_fluid * rho * |u|^2",
            "closures": ["equilibrium inlet", "copy outlet", "free-slip lateral walls"],
        },
        "thresholds": {
            "cd_and_energy_max_rel": REL_TOL,
            "final_population_max_rel": REL_TOL,
            "negative_control_sensitivity_floor": NEGATIVE_CONTROL_TOL,
        },
        "reference": {
            "path": "tensorlbm.autograd_path.differentiable_step",
            "qualification": "in-repo eager implementation; internal numerical reference, not experimental data",
            "engineering_accuracy_claim": False,
        },
        "candidates": {
            "gemm_split": "tensorlbm.gemm_step.differentiable_step_gemm(form='split')",
            "gemm_packed": "tensorlbm.gemm_step.differentiable_step_gemm(form='packed')",
        },
        "observables": {
            "eager_mean_cd": float(eager["mean_cd"].item()),
            "eager_mean_energy": float(eager["mean_energy"].item()),
            "gemm_split_mean_cd": float(split["mean_cd"].item()),
            "gemm_split_mean_energy": float(split["mean_energy"].item()),
            "gemm_packed_mean_cd": float(packed["mean_cd"].item()),
            "gemm_packed_mean_energy": float(packed["mean_energy"].item()),
        },
        "comparisons": comparisons,
        "source_sha256": sources,
        "torch_version": torch.__version__,
        "all_candidates_within_bound": all_consistent,
        "negative_control_sensitive": negative_metrics["exceeds_sensitivity_floor"],
    }
    return evidence


def check_evidence(evidence: dict) -> list[str]:
    """Return contract violations; an empty list means the predeclared checks hold."""
    errors: list[str] = []
    for name in ("eager_vs_gemm_split", "eager_vs_gemm_packed"):
        metrics = evidence["comparisons"][name]
        if metrics["cd_history_max_rel"] > REL_TOL:
            errors.append(f"{name}: C_D history relative difference exceeds {REL_TOL:g}")
        if metrics["energy_history_max_rel"] > REL_TOL:
            errors.append(f"{name}: energy history relative difference exceeds {REL_TOL:g}")
        if metrics["final_population_max_rel"] > REL_TOL:
            errors.append(f"{name}: final population relative difference exceeds {REL_TOL:g}")
    negative = evidence["comparisons"]["negative_control_tau_plus_1pct"]
    if max(negative["cd_history_max_rel"], negative["energy_history_max_rel"]) <= NEGATIVE_CONTROL_TOL:
        errors.append(
            "negative control: tau perturbation did not exceed "
            f"{NEGATIVE_CONTROL_TOL:g} on C_D or energy"
        )
    if not evidence["all_candidates_within_bound"]:
        errors.append("all_candidates_within_bound is false")
    if not evidence["negative_control_sensitive"]:
        errors.append("negative_control_sensitive is false")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="write evidence and fail on any violation")
    args = parser.parse_args(argv)
    evidence = collect_evidence()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    if args.check:
        errors = check_evidence(evidence)
        if errors:
            for error in errors:
                print(error)
            return 1
        print(
            "measured: split C_D max_rel={:.3e}, energy max_rel={:.3e}; "
            "packed C_D max_rel={:.3e}, energy max_rel={:.3e}; "
            "negative-control max_rel={:.3e}".format(
                evidence["comparisons"]["eager_vs_gemm_split"]["cd_history_max_rel"],
                evidence["comparisons"]["eager_vs_gemm_split"]["energy_history_max_rel"],
                evidence["comparisons"]["eager_vs_gemm_packed"]["cd_history_max_rel"],
                evidence["comparisons"]["eager_vs_gemm_packed"]["energy_history_max_rel"],
                max(
                    evidence["comparisons"]["negative_control_tau_plus_1pct"]["cd_history_max_rel"],
                    evidence["comparisons"]["negative_control_tau_plus_1pct"]["energy_history_max_rel"],
                ),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
