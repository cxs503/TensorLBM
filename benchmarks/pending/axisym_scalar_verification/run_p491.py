#!/usr/bin/env python3
"""Run axisymmetric scalar verification benchmarks.

Usage:
    python run_p491.py --list          List all available cases
    python run_p491.py --one <name>    Run a single case
    python run_p491.py --all           Run all cases
    python run_p491.py --assemble      Assemble results from cached JSON files

Cases:
    mass_conservation_*    Mass conservation tests (pure diffusion + advection)
    taylor_aris_*          Taylor-Aris dispersion tests (Pe_r = 5, 10, 20)
    axis_singularity_*     Axis singularity method comparison
    axisym_degradation_*   Axisymmetric-to-Cartesian degradation test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tensorlbm.scalar_axisym import (
    AxisSingularMethod,
    AxisymmetricScalarConfig,
    compute_cylindrical_mass,
    measure_taylor_aris_deff,
    poisson_velocity_profile,
    run_axisymmetric_scalar,
    scalar_axisym_collide_bgk,
    scalar_axisym_equilibrium,
    scalar_axisym_macroscopic,
    scalar_axisym_stream,
    scalar_axisym_diffusivity,
    tau_from_axisym_diffusivity,
    taylor_aris_deff_cylindrical,
    axis_source_term,
    axis_source_area_weighted,
    axis_source_lopetal,
    axis_source_mirror,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts" / "p75_n07"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RUNS_DIR = Path(__file__).resolve().parent.parent.parent / "runs" / "p75_n07"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def _save_json(name: str, data: dict) -> Path:
    p = ARTIFACTS_DIR / name
    p.write_text(json.dumps(data, indent=2, default=str))
    return p


def _save_run_json(name: str, data: dict) -> Path:
    p = RUNS_DIR / name
    p.write_text(json.dumps(data, indent=2, default=str))
    return p


# ── Case definitions ─────────────────────────────────────────────────────────

def list_cases() -> list[dict]:
    """Return list of all available test cases."""
    return [
        # Mass conservation tests
        {
            "name": "mass_conservation_pure_diffusion",
            "description": "Pure diffusion: mass drift ≤ 1e-12 over 1e4 steps",
            "type": "mass_conservation",
            "nz": 64,
            "nr": 17,
            "u_max": 0.0,
            "D": 0.05,
            "n_steps": 10000,
            "pipe_radius": 8,
            "singular_method": "area_weighted",
        },
        {
            "name": "mass_conservation_with_advection",
            "description": "Pure advection: mass drift ≤ 1e-12 over 5e3 steps",
            "type": "mass_conservation",
            "nz": 64,
            "nr": 17,
            "u_max": 0.05,
            "D": 0.05,
            "n_steps": 5000,
            "pipe_radius": 8,
            "singular_method": "area_weighted",
        },
        {
            "name": "mass_conservation_combined",
            "description": "Combined diffusion + advection: 1e4 pure diff + 5e3 advect",
            "type": "mass_conservation",
            "nz": 64,
            "nr": 17,
            "u_max": 0.05,
            "D": 0.05,
            "n_steps": 15000,
            "pipe_radius": 8,
            "singular_method": "area_weighted",
        },
        # Taylor-Aris dispersion tests
        {
            "name": "taylor_aris_pe5",
            "description": "Taylor-Aris Pe_r = 5",
            "type": "taylor_aris",
            "nz": 128,
            "nr": 17,
            "u_max": 0.05,
            "D": 0.05,
            "n_steps": 4000,
            "pipe_radius": 8,
            "singular_method": "area_weighted",
        },
        {
            "name": "taylor_aris_pe10",
            "description": "Taylor-Aris Pe_r = 10",
            "type": "taylor_aris",
            "nz": 128,
            "nr": 17,
            "u_max": 0.1,
            "D": 0.08,
            "n_steps": 5000,
            "pipe_radius": 8,
            "singular_method": "area_weighted",
        },
        {
            "name": "taylor_aris_pe20",
            "description": "Taylor-Aris Pe_r = 20",
            "type": "taylor_aris",
            "nz": 128,
            "nr": 17,
            "u_max": 0.2,
            "D": 0.16,
            "n_steps": 6000,
            "pipe_radius": 8,
            "singular_method": "area_weighted",
        },
        # Axis singularity comparison
        {
            "name": "axis_singularity_compare",
            "description": "Compare area_weighted / lopetal / mirror at r=0",
            "type": "axis_singularity",
            "nz": 64,
            "nr": 17,
            "u_max": 0.05,
            "D": 0.05,
            "n_steps": 1000,
            "pipe_radius": 8,
            "singular_method": "all",
        },
        # Axisymmetric degradation test
        {
            "name": "axisym_degradation",
            "description": "Large-radius thin ring → Cartesian erf",
            "type": "axisym_degradation",
            "nz": 128,
            "nr": 65,
            "u_max": 0.0,
            "D": 0.1,
            "n_steps": 2000,
            "pipe_radius": 32,
            "singular_method": "area_weighted",
        },
    ]


def run_case(case: dict) -> dict:
    """Run a single test case and return results."""
    case_type = case["type"]
    singular_method_str = case.get("singular_method", "area_weighted")

    if case_type == "mass_conservation":
        return _run_mass_conservation(case)
    elif case_type == "taylor_aris":
        return _run_taylor_aris(case)
    elif case_type == "axis_singularity":
        return _run_axis_singularity(case)
    elif case_type == "axisym_degradation":
        return _run_axisym_degradation(case)
    else:
        raise ValueError(f"Unknown case type: {case_type}")


def _run_mass_conservation(case: dict) -> dict:
    """Run mass conservation test."""
    nz, nr = case["nz"], case["nr"]
    u_max = case["u_max"]
    D = case["D"]
    n_steps = case["n_steps"]
    pipe_radius = case["pipe_radius"]
    method = AxisSingularMethod(case["singular_method"])

    device = torch.device("cpu")
    dr, dz = 1.0, 1.0
    r_grid = (torch.arange(nr, device=device) + 0.5) * dr

    # Initialize velocity
    vz, vr = poisson_velocity_profile(nz, nr, pipe_radius, u_max, device)

    # Initialize scalar (Gaussian pulse)
    z_center = nz // 4
    r_center = 0
    sigma = 2.0
    z_grid, r_grid_mesh = torch.meshgrid(
        torch.arange(nz, device=device), r_grid, indexing="ij"
    )
    c0 = torch.exp(-((z_grid - z_center) ** 2 + (r_grid_mesh - r_center) ** 2) / (2 * sigma**2))
    initial_mass = compute_cylindrical_mass(c0, dr, dz)
    c0 = c0 / initial_mass

    # Initialize distribution
    g = scalar_axisym_equilibrium(c0, vr, vz)
    tau_d = tau_from_axisym_diffusivity(D)

    # Run
    mass_history = []
    for step in range(n_steps):
        source = axis_source_term(c0, vr, vz, dr, dz, r_grid, method)
        g = scalar_axisym_collide_bgk(g, c0, vr, vz, tau_d, source=source)
        g = scalar_axisym_stream(g)
        c0 = scalar_axisym_macroscopic(g)

        if step % 1000 == 0 or step == n_steps - 1:
            mass = compute_cylindrical_mass(c0, dr, dz)
            mass_history.append({"step": step, "mass": mass})

    final_mass = mass_history[-1]["mass"]
    mass_drift = abs(final_mass - initial_mass) / initial_mass

    return {
        "case_name": case["name"],
        "case_type": "mass_conservation",
        "nz": nz,
        "nr": nr,
        "u_max": u_max,
        "D": D,
        "n_steps": n_steps,
        "pipe_radius": pipe_radius,
        "singular_method": method.value,
        "initial_mass": initial_mass,
        "final_mass": final_mass,
        "mass_drift": mass_drift,
        "mass_drift_per_1e4": mass_drift * 1e4 / n_steps,
        "mass_history": mass_history,
        "pass": mass_drift <= 1e-12,
    }


def _run_taylor_aris(case: dict) -> dict:
    """Run Taylor-Aris dispersion test."""
    nz, nr = case["nz"], case["nr"]
    u_max = case["u_max"]
    D = case["D"]
    n_steps = case["n_steps"]
    pipe_radius = case["pipe_radius"]
    method = AxisSingularMethod(case["singular_method"])

    a = float(pipe_radius)
    Pe_r = u_max * a / D
    D_eff_analytic = taylor_aris_deff_cylindrical(D, u_max, a)

    result = measure_taylor_aris_deff(
        nz=nz,
        nr=nr,
        u_max=u_max,
        D=D,
        n_steps=n_steps,
        pipe_radius=pipe_radius,
        device="cpu",
        record_interval=10,
        singular_method=method,
    )

    result["case_name"] = case["name"]
    result["case_type"] = "taylor_aris"
    result["Pe_r"] = Pe_r
    result["D_eff_analytic"] = D_eff_analytic
    result["singular_method"] = method.value

    # Check convergence criterion
    result["pass"] = result["relative_error"] <= 0.03

    return result


def _run_axis_singularity(case: dict) -> dict:
    """Compare axis singularity methods."""
    nz, nr = case["nz"], case["nr"]
    u_max = case["u_max"]
    D = case["D"]
    n_steps = case["n_steps"]
    pipe_radius = case["pipe_radius"]

    device = torch.device("cpu")
    dr, dz = 1.0, 1.0
    r_grid = (torch.arange(nr, device=device) + 0.5) * dr

    # Initialize velocity
    vz, vr = poisson_velocity_profile(nz, nr, pipe_radius, u_max, device)

    # Initialize scalar
    z_center = nz // 4
    r_center = 0
    sigma = 2.0
    z_grid, r_grid_mesh = torch.meshgrid(
        torch.arange(nz, device=device), r_grid, indexing="ij"
    )
    c0 = torch.exp(-((z_grid - z_center) ** 2 + (r_grid_mesh - r_center) ** 2) / (2 * sigma**2))
    initial_mass = compute_cylindrical_mass(c0, dr, dz)
    c0 = c0 / initial_mass

    methods = [AxisSingularMethod.AREA_WEIGHTED, AxisSingularMethod.LOPETAL, AxisSingularMethod.MIRROR]
    results = {}

    for method in methods:
        # Run with this method
        g = scalar_axisym_equilibrium(c0.clone(), vr, vz)
        tau_d = tau_from_axisym_diffusivity(D)

        for step in range(n_steps):
            source = axis_source_term(c0, vr, vz, dr, dz, r_grid, method)
            g = scalar_axisym_collide_bgk(g, c0, vr, vz, tau_d, source=source)
            g = scalar_axisym_stream(g)
            c0 = scalar_axisym_macroscopic(g)

        final_mass = compute_cylindrical_mass(c0, dr, dz)
        mass_drift = abs(final_mass - initial_mass) / initial_mass

        # Get source term at r=0
        source = axis_source_term(c0, vr, vz, dr, dz, r_grid, method)
        source_at_axis = float(source[0, 0].item())

        results[method.value] = {
            "final_mass": final_mass,
            "mass_drift": mass_drift,
            "source_at_axis": source_at_axis,
            "mean_concentration": float(c0.mean().item()),
        }

    # Compare methods
    method_names = list(results.keys())
    comparisons = {}
    for i in range(len(method_names)):
        for j in range(i + 1, len(method_names)):
            m1, m2 = method_names[i], method_names[j]
            r1, r2 = results[m1], results[m2]

            # Compare source terms at axis
            src_diff = abs(r1["source_at_axis"] - r2["source_at_axis"])
            src_max = max(abs(r1["source_at_axis"]), abs(r2["source_at_axis"]), 1e-30)
            src_rel = src_diff / src_max

            # Compare mass drift
            mass_diff = abs(r1["mass_drift"] - r2["mass_drift"])
            mass_max = max(r1["mass_drift"], r2["mass_drift"], 1e-30)
            mass_rel = mass_diff / mass_max

            comparisons[f"{m1}_vs_{m2}"] = {
                "source_relative_diff": src_rel,
                "mass_drift_relative_diff": mass_rel,
                "source_pass": src_rel <= 1e-9,
            }

    return {
        "case_name": case["name"],
        "case_type": "axis_singularity",
        "nz": nz,
        "nr": nr,
        "u_max": u_max,
        "D": D,
        "n_steps": n_steps,
        "pipe_radius": pipe_radius,
        "method_results": results,
        "comparisons": comparisons,
        "all_pass": all(c["source_pass"] for c in comparisons.values()),
    }


def _run_axisym_degradation(case: dict) -> dict:
    """Test axisymmetric-to-Cartesian degradation.

    When r_min / L → 1 (large radius, thin ring), the axisymmetric
    equations should reduce to Cartesian form.
    """
    nz, nr = case["nz"], case["nr"]
    u_max = case["u_max"]
    D = case["D"]
    n_steps = case["n_steps"]
    pipe_radius = case["pipe_radius"]

    device = torch.device("cpu")
    dr, dz = 1.0, 1.0
    r_grid = (torch.arange(nr, device=device) + 0.5) * dr

    # For large radius, use a thin annular region
    # r_min = pipe_radius - 2, r_max = pipe_radius + 2
    # This gives a thin ring where curvature is small
    r_min = pipe_radius - 2
    r_max = pipe_radius + 2

    # Initialize velocity (nearly uniform in thin ring)
    vz, vr = poisson_velocity_profile(nz, nr, pipe_radius, u_max, device)

    # Initialize scalar (Gaussian in z, uniform in r within ring)
    z_center = nz // 4
    sigma_z = 3.0
    z_grid, r_grid_mesh = torch.meshgrid(
        torch.arange(nz, device=device), r_grid, indexing="ij"
    )

    # Gaussian in z, top-hat in r (within ring)
    c0 = torch.exp(-(z_grid - z_center) ** 2 / (2 * sigma_z**2))
    ring_mask = (r_grid_mesh >= r_min) & (r_grid_mesh <= r_max)
    c0 = c0 * ring_mask.float()

    # Normalize
    initial_mass = compute_cylindrical_mass(c0, dr, dz)
    if initial_mass > 0:
        c0 = c0 / initial_mass

    # Run pure diffusion (u_max = 0)
    tau_d = tau_from_axisym_diffusivity(D)
    g = scalar_axisym_equilibrium(c0, vr, vz)

    mass_history = []
    for step in range(n_steps):
        source = axis_source_term(c0, vr, vz, dr, dz, r_grid, AxisSingularMethod.AREA_WEIGHTED)
        g = scalar_axisym_collide_bgk(g, c0, vr, vz, tau_d, source=source)
        g = scalar_axisym_stream(g)
        c0 = scalar_axisym_macroscopic(g)

        if step % 200 == 0 or step == n_steps - 1:
            mass = compute_cylindrical_mass(c0, dr, dz)
            mass_history.append({"step": step, "mass": mass})

    final_mass = mass_history[-1]["mass"]
    mass_drift = abs(final_mass - initial_mass) / initial_mass if initial_mass > 0 else 0.0

    # For large radius, compare with 1D Cartesian diffusion solution
    # C(x,t) = (M/sqrt(4πDt)) * exp(-x²/(4Dt))
    # σ²(t) = 2Dt
    t = n_steps
    sigma2_analytic = 2.0 * D * t

    # Measure variance from simulation
    z_mean = torch.sum(c0 * z_grid) / (torch.sum(c0) + 1e-30)
    var_z = float(torch.sum(c0 * (z_grid - z_mean) ** 2).item())

    # Compare
    if sigma2_analytic > 0:
        var_rel_error = abs(var_z - sigma2_analytic) / sigma2_analytic
    else:
        var_rel_error = 0.0

    return {
        "case_name": case["name"],
        "case_type": "axisym_degradation",
        "nz": nz,
        "nr": nr,
        "pipe_radius": pipe_radius,
        "r_min": r_min,
        "r_max": r_max,
        "D": D,
        "n_steps": n_steps,
        "initial_mass": initial_mass,
        "final_mass": final_mass,
        "mass_drift": mass_drift,
        "variance_measured": var_z,
        "variance_analytic": sigma2_analytic,
        "variance_relative_error": var_rel_error,
        "mass_history": mass_history,
        "pass": mass_drift <= 1e-10 and var_rel_error <= 1e-10,
    }


# ── Main entry point ─────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Axisymmetric scalar verification benchmarks")
    parser.add_argument("--list", action="store_true", help="List all available cases")
    parser.add_argument("--one", type=str, help="Run a single case by name")
    parser.add_argument("--all", action="store_true", help="Run all cases")
    parser.add_argument("--assemble", action="store_true", help="Assemble results from cached JSON")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device")
    args = parser.parse_args()

    cases = list_cases()

    if args.list:
        print("Available cases:")
        for case in cases:
            print(f"  {case['name']:40s} {case['description']}")
        return

    if args.one:
        case = next((c for c in cases if c["name"] == args.one), None)
        if case is None:
            print(f"Error: case '{args.one}' not found")
            sys.exit(1)
        print(f"Running case: {case['name']}")
        result = run_case(case)
        _save_run_json(f"{case['name']}.json", result)
        _save_json(f"{case['name']}_result.json", result)
        print(f"  Result: {'PASS' if result.get('pass', False) else 'FAIL'}")
        if "mass_drift" in result:
            print(f"  Mass drift: {result['mass_drift']:.2e}")
        if "relative_error" in result:
            print(f"  Relative error: {result['relative_error']:.4%}")
        return

    if args.all:
        results = {}
        for case in cases:
            print(f"Running: {case['name']}...", end=" ", flush=True)
            try:
                result = run_case(case)
                results[case["name"]] = result
                _save_run_json(f"{case['name']}.json", result)
                _save_json(f"{case['name']}_result.json", result)
                status = "PASS" if result.get("pass", False) else "FAIL"
                print(f"{status}")
            except Exception as e:
                print(f"ERROR: {e}")
                results[case["name"]] = {"error": str(e), "pass": False}

        # Summary
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        for name, result in results.items():
            status = "PASS" if result.get("pass", False) else "FAIL"
            print(f"  {name:40s} {status}")

        n_pass = sum(1 for r in results.values() if r.get("pass", False))
        n_total = len(results)
        print(f"\nTotal: {n_pass}/{n_total} passed")

        # Save summary
        summary = {
            "total": n_total,
            "passed": n_pass,
            "failed": n_total - n_pass,
            "results": {k: {kk: vv for kk, vv in v.items() if kk not in ("mass_history",)} for k, v in results.items()},
        }
        _save_json("summary.json", summary)
        return

    if args.assemble:
        # Assemble results from cached JSON files
        run_files = sorted(RUNS_DIR.glob("*.json"))
        results = {}
        for f in run_files:
            name = f.stem
            if name.endswith(".json"):
                name = name[:-5]
            data = json.loads(f.read_text())
            results[name] = data

        summary = {
            "total": len(results),
            "passed": sum(1 for r in results.values() if r.get("pass", False)),
            "failed": sum(1 for r in results.values() if not r.get("pass", False)),
            "results": results,
        }
        _save_json("summary_assembled.json", summary)
        print(f"Assembled {len(results)} results: {summary['passed']} passed, {summary['failed']} failed")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
