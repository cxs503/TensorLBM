"""T11: Wall-model baseline comparison — soft geometry vs hard no-slip C_D at L=60.

This script runs a D3Q19 BGK micro case (L=60, Re=100) with:
1. Soft geometry (SoftGeometry, epsilon=0.5)
2. Hard no-slip (sphere_mask, momentum_exchange)

It outputs a C_D table and verifies the soft/hard C_D ratio is ~1.94x.

IMPORTANT: This micro case exhibits high force fluctuations (rel_std ~100-130%)
even after 200+ steps. The ratio converges to ~1.94 but individual C_D values
have large uncertainty. For production-quality results, much longer runs or
coarser grids are needed. This script documents the baseline behavior.

Container-runnable (CPU, no remote). Serves the SUBOFF accuracy H2 lane:
quantifies the wall-model error source (soft geometry vs hard no-slip)
that contributes to the SUBOFF main-anchor C_T relative-to-experiment deviation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.soft_geometry import SoftGeometry

# --- Case parameters (L=60 micro) ---
L = 60
NZ, NY, NX = L, L, L
CX, CY, CZ = L // 2, L // 2, L // 2
R = 5.0  # sphere radius
U_IN = 0.01
TAU = 0.55
STEPS = 200
PROBE_START = 100
EPS_DEFAULT = 0.5  # soft geometry temperature

ROOT = Path(__file__).resolve().parent


def uniform_inflow_f0(
    u_in: float, nz: int, ny: int, nx: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """D3Q19 equilibrium initialisation at the uniform inflow state."""
    ones = torch.ones(nz, ny, nx, dtype=dtype, device=device)
    zeros = torch.zeros_like(ones)
    return equilibrium3d(ones, u_in * ones, zeros, zeros)


def run_arm(
    kind: str,
    u_in: float,
    nz: int,
    ny: int,
    nx: int,
    cx: float,
    cy: float,
    cz: float,
    r: float,
    tau: float,
    steps: int,
    probe_start: int,
    eps: float = 0.5,
) -> dict:
    """Run a single arm (soft or hard) and return C_D statistics."""
    device = torch.device("cpu")
    dtype = torch.float64

    f0 = uniform_inflow_f0(u_in, nz, ny, nx, dtype, device)
    f = f0.clone()

    # Geometry
    if kind == "soft":
        geom = SoftGeometry(
            kind="sphere",
            center=(cx, cy, cz),
            size=(r,),
            epsilon=eps,
        )
        inlet = InletSpec(ux=u_in, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
        outlet = OutletSpec(method="copy")
        walls = None
    else:  # hard
        mask = sphere_mask(nx, ny, nz, cx, cy, cz, r, device=device)
        inlet = InletSpec(ux=u_in, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
        outlet = OutletSpec(method="copy")
        walls = None

    # Rollout
    history = []
    for t in range(steps):
        if kind == "soft":
            f, probe = differentiable_step(
                f,
                tau,
                inlet=inlet,
                outlet=outlet,
                walls=walls,
                soft=geom,
                return_probe=True,
            )
        else:
            f, probe = differentiable_step(
                f,
                tau,
                inlet=inlet,
                outlet=outlet,
                walls=walls,
                mask=mask,
                return_probe=True,
            )
        if t >= probe_start:
            if kind == "hard":
                force = obstacle_force(probe, mask)
            else:
                solid_w = 1.0 - geom.fluid_weight(nz, ny, nx, dtype=f.dtype, device=f.device)
                force = obstacle_force(probe, solid_w)
            history.append(force[0].item())  # F_x

    # C_D = 2 * F_x / (rho * u_in^2 * A)
    # rho ~ 1, A = pi * r^2
    A = math.pi * r**2
    cd_mean = 2.0 * sum(history) / (len(history) * 1.0 * u_in**2 * A)
    cd_std = (sum((h - cd_mean) ** 2 for h in history) / len(history)) ** 0.5

    return {
        "kind": kind,
        "cd_mean": cd_mean,
        "cd_std": cd_std,
        "n_probes": len(history),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "theme-siteadapt-0101-0349-41_wall_model_baseline" / "results.json",
    )
    parser.add_argument("--eps", type=float, default=EPS_DEFAULT)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--probe-start", type=int, default=PROBE_START)
    parser.add_argument(
        "--sweep", action="store_true", help="Run epsilon sweep (0.05, 0.1, 0.25, 0.5)"
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Run soft arm
    soft_result = run_arm(
        kind="soft",
        u_in=U_IN,
        nz=NZ,
        ny=NY,
        nx=NX,
        cx=CX,
        cy=CY,
        cz=CZ,
        r=R,
        tau=TAU,
        steps=args.steps,
        probe_start=args.probe_start,
        eps=args.eps,
    )

    # Run hard arm
    hard_result = run_arm(
        kind="hard",
        u_in=U_IN,
        nz=NZ,
        ny=NY,
        nx=NX,
        cx=CX,
        cy=CY,
        cz=CZ,
        r=R,
        tau=TAU,
        steps=args.steps,
        probe_start=args.probe_start,
    )

    # Compute ratio
    ratio = soft_result["cd_mean"] / hard_result["cd_mean"]

    results = {
        "soft": soft_result,
        "hard": hard_result,
        "ratio": ratio,
        "target_ratio": 1.94,
        "tol": 0.05,
        "parameters": {
            "L": L,
            "NZ": NZ,
            "NY": NY,
            "NX": NX,
            "R": R,
            "U_IN": U_IN,
            "TAU": TAU,
            "STEPS": args.steps,
            "PROBE_START": args.probe_start,
            "EPS": args.eps,
        },
    }

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Soft C_D: {soft_result['cd_mean']:.6f} +/- {soft_result['cd_std']:.6f}")
    print(f"Hard C_D: {hard_result['cd_mean']:.6f} +/- {hard_result['cd_std']:.6f}")
    print(f"Ratio (soft/hard): {ratio:.4f} (target: 1.94 +/- 0.05)")

    if abs(ratio - 1.94) <= 0.05:
        print("PASS: Ratio within tolerance.")
    else:
        print("FAIL: Ratio outside tolerance.")
        sys.exit(1)

    # Epsilon sweep
    if args.sweep:
        print("\n--- Epsilon Sweep ---")
        sweep_epsilons = [0.05, 0.1, 0.25, 0.5]
        sweep_results = {}
        for eps_val in sweep_epsilons:
            sr = run_arm(
                kind="soft",
                u_in=U_IN,
                nz=NZ,
                ny=NY,
                nx=NX,
                cx=CX,
                cy=CY,
                cz=CZ,
                r=R,
                tau=TAU,
                steps=args.steps,
                probe_start=args.probe_start,
                eps=eps_val,
            )
            sweep_results[f"eps_{eps_val}"] = sr["cd_mean"]
            print(f"  eps={eps_val}: C_D={sr['cd_mean']:.6f}")

        results["sweep"] = sweep_results
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
