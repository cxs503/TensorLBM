"""FP64 multi-step equivalence of eager and GEMM D3Q19 BGK paths.

The case is deliberately microscopic: a periodic soft sphere is stepped with the
same deterministic initial distribution by the eager production path and by the
split/packed GEMM paths.  Two observables are compared at every step:

* ``C_D`` -- signed streamwise momentum-exchange force divided by
  ``0.5 * rho0 * U**2 * pi * radius**2`` in lattice units;
* kinetic energy -- ``0.5 * sum(w * rho * |u|**2)`` over fluid weights.

This is a numerical-equivalence experiment, not a physically calibrated drag
validation.  Run with ``PYTHONPATH=src python benchmarks/<this-file> --out results.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm.autograd_path import obstacle_force, rollout  # noqa: E402
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d  # noqa: E402
from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402
from tensorlbm.soft_geometry import SoftGeometry  # noqa: E402

THRESHOLD = 1.0e-10
CASE = {
    "lattice": "D3Q19",
    "grid_nz_ny_nx": [8, 10, 20],
    "steps": 20,
    "tau": 0.8,
    "rho0": 1.0,
    "inlet_ux": 0.08,
    "sphere_center_xyz": [6.0, 5.0, 4.0],
    "sphere_radius": 2.3,
    "soft_epsilon": 0.02,
    "seed": 23,
    "dtype": "float64",
}


def _initial_state(case: dict) -> tuple[torch.Tensor, SoftGeometry, torch.Tensor]:
    nz, ny, nx = case["grid_nz_ny_nx"]
    dtype = getattr(torch, case["dtype"])
    rho = torch.full((nz, ny, nx), case["rho0"], dtype=dtype)
    zeros = torch.zeros_like(rho)
    ux = torch.full_like(rho, case["inlet_ux"])
    f0 = equilibrium3d(rho, ux, zeros, zeros)
    generator = torch.Generator().manual_seed(case["seed"])
    noise = torch.rand(f0.shape, generator=generator, dtype=dtype) - 0.5
    f0 = f0 + 0.02 * noise
    cx, cy, cz = case["sphere_center_xyz"]
    geometry = SoftGeometry(
        kind="sphere",
        center=(cx, cy, cz),
        size=(case["sphere_radius"],),
        epsilon=case["soft_epsilon"],
    )
    fluid_weight = geometry.fluid_weight(nz, ny, nx, dtype=dtype, device=f0.device)
    return f0, geometry, fluid_weight


def _observables(probe: torch.Tensor, solid_weight: torch.Tensor, case: dict) -> tuple[float, float]:
    force_x = obstacle_force(probe, solid_weight)[0]
    reference_area = math.pi * case["sphere_radius"] ** 2
    dynamic_pressure = 0.5 * case["rho0"] * case["inlet_ux"] ** 2
    cd = force_x / (dynamic_pressure * reference_area)
    rho, ux, uy, uz = macroscopic3d(probe)
    fluid_weight = 1.0 - solid_weight
    energy = 0.5 * (fluid_weight * rho * (ux * ux + uy * uy + uz * uz)).sum()
    return float(cd), float(energy)


def _run_path(f0: torch.Tensor, geometry: SoftGeometry, fluid_weight: torch.Tensor, case: dict, form: str):
    kwargs = {}
    if form != "eager":
        kwargs = {
            "step_fn": differentiable_step_gemm,
            "step_kwargs": {"form": form},
        }
    with torch.no_grad():
        final, probes = rollout(
            f0,
            case["steps"],
            case["tau"],
            None,
            soft=geometry,
            return_probes=True,
            **kwargs,
        )
    solid_weight = 1.0 - fluid_weight
    observables = [_observables(probe, solid_weight, case) for probe in probes]
    return {
        "cd": [row[0] for row in observables],
        "kinetic_energy": [row[1] for row in observables],
        "final_state_sha256": hashlib.sha256(final.detach().cpu().numpy().tobytes()).hexdigest(),
        "final_state": final.detach().cpu(),
    }


def _difference(reference: list[float], candidate: list[float]) -> dict:
    ref = torch.tensor(reference, dtype=torch.float64)
    got = torch.tensor(candidate, dtype=torch.float64)
    if ref.shape != got.shape or ref.numel() == 0:
        raise ValueError("observable histories must be non-empty and have equal shape")
    delta = (got - ref).abs()
    relative = delta / ref.abs().clamp_min(1.0e-300)
    return {
        "max_abs": float(delta.max()),
        "max_rel": float(relative.max()),
        "argmax_rel_step_1based": int(relative.argmax()) + 1,
    }


def compare_metrics(reference: dict, candidate: dict, threshold: float = THRESHOLD) -> dict:
    """Compare observable histories and final states against the eager reference."""
    cd = _difference(reference["cd"], candidate["cd"])
    energy = _difference(reference["kinetic_energy"], candidate["kinetic_energy"])
    ref_state = reference["final_state"]
    got_state = candidate["final_state"]
    if ref_state.shape != got_state.shape:
        raise ValueError("final states must have equal shape")
    state_abs = (got_state - ref_state).abs()
    state_rel = state_abs / ref_state.abs().clamp_min(1.0e-300)
    state = {
        "max_abs": float(state_abs.max()),
        "max_rel": float(state_rel.max()),
    }
    checks = {
        "cd": cd["max_rel"] <= threshold,
        "kinetic_energy": energy["max_rel"] <= threshold,
        "final_state": state["max_rel"] <= threshold,
    }
    return {
        "cd": cd,
        "kinetic_energy": energy,
        "final_state": state,
        "checks": checks,
        "pass": all(checks.values()),
    }


def run_case(case: dict | None = None, *, threads: int = 1) -> dict:
    """Run all three paths and return a JSON-serializable evidence dictionary."""
    case = dict(CASE if case is None else case)
    if case["dtype"] != "float64":
        raise ValueError("this equivalence contract is FP64-only")
    if case["steps"] < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(threads)
    f0, geometry, fluid_weight = _initial_state(case)
    raw = {
        form: _run_path(f0, geometry, fluid_weight, case, form)
        for form in ("eager", "split", "packed")
    }
    comparisons = {
        form: compare_metrics(raw["eager"], raw[form])
        for form in ("split", "packed")
    }
    paths = {}
    for form, row in raw.items():
        paths[form] = {
            "cd": row["cd"],
            "kinetic_energy": row["kinetic_energy"],
            "final_state_sha256": row["final_state_sha256"],
        }
    return {
        "schema_version": 1,
        "case": case,
        "threads": threads,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "threshold_max_rel": THRESHOLD,
        "metric_definitions": {
            "cd": "signed Fx / (0.5*rho0*U^2*pi*radius^2), lattice units",
            "kinetic_energy": "0.5*sum(fluid_weight*rho*|u|^2), lattice units",
            "final_state": "max elementwise relative difference of final populations",
        },
        "physical_validation": False,
        "paths": paths,
        "comparisons_vs_eager": comparisons,
        "all_pass": all(row["pass"] for row in comparisons.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    result = run_case(threads=args.threads)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"all_pass": result["all_pass"], "out": str(output)}, sort_keys=True))
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
