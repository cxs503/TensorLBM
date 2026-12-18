#!/usr/bin/env python3
"""LBM-SPHERE-SETTLING-STOKES — Stokes settling sphere, U_term vs Stokes law.

Benchmark spec: ``case.json`` in this directory (anchor
BENCH-LBM-SPHERE-SETTLING-STOKES).  Solver chain: the repository's unified
engine ``tensorlbm.general_sim`` (GeneralSimEngine) — D3Q19 + BGK, force by
momentum exchange.

Physics
-------
A sphere of diameter D and density rho_s settles under gravity g in a fluid
of density rho_f and kinematic viscosity nu.  In the Stokes regime (Re<1)
the terminal velocity is

    U_term = drho * g * D^2 / (18 * mu),   drho = rho_s - rho_f,  mu = rho_f * nu

and the drag coefficient is Cd = 24/Re.

IMPORTANT — spec consistency findings (see case.json):
  * The spec reference value U_term = 0.001389 is an ARITHMETIC ERROR.
    The correct Stokes value for the given params is
    U_term = (1.2-1.0)*0.0005*20^2/(18*0.02) = 0.111111  (factor 80 = drho*D^2
    was omitted in the spec).
  * The spec claims Re = 0.5, but at U_term = 0.111111 the Reynolds number is
    Re = rho*U*D/nu = 111.11.  The spec's g = 0.0005 is 222x too large for
    Re = 0.5 (would need g = 2.25e-6).
  * Consequence: the flow at the spec parameters is NOT in the Stokes regime
    (Re ~ 111, transition regime).  A settling simulation at these parameters
    cannot match Stokes law within the 5% tolerance.  The benchmark as
    specified is internally inconsistent and cannot PASS.

This runner performs a "sphere-frame" drag measurement: a uniform flow past a
fixed sphere at the Stokes-predicted velocity U_stokes, measuring the drag
force and comparing it to the net gravity (drho * V * g).  If drag == net
gravity, then U_term == U_stokes (Stokes law holds).  Otherwise U_term !=
U_stokes.

One-click reproduction::

    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-SETTLING-STOKES/run.py \
        --D 20 --steps 5000 --out runs/LBM-SPHERE-SETTLING-STOKES

Writes ``<out>/results.json`` (zero-hand-copy source for the verdict).
``--smoke`` runs a tiny 300-step case for pipeline verification only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.general_sim import (  # noqa: E402
    CollisionModel,
    ForceMethod,
    GeneralSimConfig,
    GeneralSimEngine,
    GeometryConfig,
    GeometrySource,
    LatticeModel,
    PhysicsConfig,
    SolverConfig,
)


def stokes_u_term(drho: float, g: float, D: float, mu: float) -> float:
    """Stokes terminal velocity U = drho*g*D^2/(18*mu)."""
    return drho * g * D * D / (18.0 * mu)


def build_config(
    D_cells: int,
    steps: int,
    out_dir: Path,
    nu_lb: float = 0.02,
    u_lb: float | None = None,
    rho_f: float = 1.0,
    rho_s: float = 1.2,
    g_lb: float = 0.0005,
    pad: float = 3.5,
) -> GeneralSimConfig:
    """Physical setup mapped to the spec's lattice units.

    Lattice targets (spec): D = D_cells, nu_lb = 0.02, u_lb = U_stokes.
    The unit converter gives nu_lb = u_lb * nx / re, so to hit nu_lb = 0.02
    with u_lb = U_stokes and nx = D_cells we need re = u_lb * D_cells / nu_lb.
    Physical params are chosen so the converter reproduces the lattice units:
      - reference_length = 1 m (= D), resolution = D_cells
      - inlet_velocity = U_stokes (physical), viscosity = inlet_velocity/re
      - u_lb overridden to U_stokes
      - gravity: g_lb = g_phys * dt^2 / dx with dt = u_lb*dx/u_phys, dx = 1/nx
        -> g_lb = g_phys * u_lb / nx  ->  g_phys = g_lb * nx / u_lb
    """
    drho = rho_s - rho_f
    mu = rho_f * nu_lb
    U_stokes = stokes_u_term(drho, g_lb, D_cells, mu)
    if u_lb is None:
        u_lb = U_stokes

    re_target = u_lb * D_cells / nu_lb  # = 111.11 for the spec params
    l_phys = 1.0
    u_phys = U_stokes
    nu_phys = u_phys / re_target
    # g_lb = g_phys * dt^2 / dx;  dt = u_lb * dx / u_phys;  dx = l_phys / nx
    # => g_lb = g_phys * (u_lb * dx / u_phys)^2 / dx = g_phys * u_lb^2 * dx / u_phys^2
    # with u_phys = u_lb (lattice) ... use the converter's own dt/dx at runtime;
    # here set g_phys so that g_phys * dt^2 / dx = g_lb with dt = u_lb*dx/u_phys:
    dx = l_phys / D_cells
    dt = u_lb * dx / u_phys
    g_phys = g_lb * dx / (dt * dt)

    return GeneralSimConfig(
        name=f"lbm_sphere_settling_stokes_d{D_cells}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,  # m -> D = 1.0 m = D_cells
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=rho_f,
            viscosity=nu_phys,
            inlet_velocity=u_phys,
            reference_length=l_phys,
            gravity=(0.0, 0.0, g_phys),
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.BGK,
            resolution=D_cells,
            domain_padding=(int(pad * D_cells),) * 6,
            max_steps=steps,
            warmup_steps=None,
            snapshot_interval=10**9,  # no field snapshots (memory)
            force_sample_interval=100,
            force_method=ForceMethod.BOTH,
            mem_variant="wet_node",
            u_lb=u_lb,
        ),
    )


def run_case(
    D_cells: int,
    steps: int,
    out_dir: Path,
    nu_lb: float = 0.02,
    u_lb: float | None = None,
    rho_f: float = 1.0,
    rho_s: float = 1.2,
    g_lb: float = 0.0005,
    pad: float = 3.5,
    save_field: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_config(
        D_cells,
        steps,
        out_dir,
        nu_lb=nu_lb,
        u_lb=u_lb,
        rho_f=rho_f,
        rho_s=rho_s,
        g_lb=g_lb,
        pad=pad,
    )
    drho = rho_s - rho_f
    mu = rho_f * nu_lb
    U_stokes = stokes_u_term(drho, g_lb, D_cells, mu)
    Re_at_stokes = rho_f * U_stokes * D_cells / nu_lb

    # Net gravity (buoyancy-corrected) in lattice units: F_g = drho * V * g
    R = D_cells / 2.0
    V_sphere = (4.0 / 3.0) * math.pi * R**3
    F_g = drho * V_sphere * g_lb

    engine = GeneralSimEngine(cfg)
    t0 = time.time()
    setup_info = engine.setup()
    t_setup = time.time() - t0
    t0 = time.time()
    run_info = engine.run(steps=steps)
    t_run = time.time() - t0
    res = engine.results()

    if save_field:
        from tensorlbm.d3q19 import macroscopic3d

        rho, ux, uy, uz = macroscopic3d(engine.f)
        np.savez_compressed(
            str(out_dir / "final_field.npz"),
            rho=rho.cpu().numpy(),
            ux=ux.cpu().numpy(),
            uy=uy.cpu().numpy(),
            uz=uz.cpu().numpy(),
        )

    # Drag from the force log (momentum exchange)
    log = engine.forces_log

    def _col(key):
        return np.array([e.get(key, float("nan")) for e in log], dtype=float)

    cd_tot = _col("cd_total")
    cd_mem = _col("cd_mem")  # wet_node variant (mem_variant="wet_node")
    # prefer MEM wet-node if finite, else pressure+friction total
    n = cd_tot.size
    tail_tot = cd_tot[-max(10, n // 3) :] if n else np.array([float("nan")])
    tail_mem = cd_mem[-max(10, n // 3) :] if cd_mem.size else np.array([float("nan")])
    Cd_mem = (
        float(np.nanmean(tail_mem))
        if np.isfinite(np.nanmean(tail_mem))
        else float(np.nanmean(tail_tot))
    )
    Cd_src = "mem_wet_node" if np.isfinite(np.nanmean(tail_mem)) else "cd_total"

    # Drag force from Cd: F_d = 0.5 * rho * Cd * U^2 * A, A = pi R^2
    A = math.pi * R * R
    u_used = setup_info.get("u_lb", u_lb)
    F_d = 0.5 * rho_f * Cd_mem * u_used**2 * A

    # Effective terminal velocity: where F_d(U) = F_g.
    # Stokes (linear) scaling: U_term = F_g / (3*pi*mu*D).
    # Inertial (quadratic) scaling: U_term = sqrt(2*F_g/(rho*Cd*A)).
    U_term_stokes_scaling = F_g / (3.0 * math.pi * mu * D_cells)
    U_term_quad_scaling = (
        math.sqrt(2.0 * F_g / (rho_f * Cd_mem * A)) if Cd_mem > 0 else float("nan")
    )

    got = {
        "U_stokes_prediction": U_stokes,
        "Re_at_stokes": Re_at_stokes,
        "Cd_mem_last30pct": Cd_mem,
        "Cd_source": Cd_src,
        "F_g_net_gravity": F_g,
        "F_d_measured": F_d,
        "F_d_over_F_g": F_d / F_g if F_g else float("nan"),
        "U_term_stokes_scaling": U_term_stokes_scaling,
        "U_term_quad_scaling": U_term_quad_scaling,
        "n_samples": int(n),
        "last_sample_step": int(log[-1]["step"]) if n else None,
    }

    return {
        "case": f"D{D_cells}",
        "D_cells": D_cells,
        "lattice": "D3Q19",
        "collision": "BGK",
        "nu_lb": setup_info.get("nu_lb", nu_lb),
        "u_lb": u_used,
        "tau": setup_info.get("tau"),
        "Ma": setup_info.get("Ma"),
        "domain_lu": list(setup_info.get("domain_lu", [])),
        "total_cells": setup_info.get("total_cells"),
        "steps_requested": steps,
        "steps_done": run_info["steps"],
        "diverged": run_info["diverged"],
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
        "ref": {
            "U_term_stokes_corrected": U_stokes,
            "U_term_spec_value": 0.001389,
            "Cd_stokes_at_Re0.5": 48.0,
        },
        "got": got,
        "output_dir": str(out_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--D", type=int, default=20, help="cells across diameter")
    ap.add_argument("--Re", type=float, default=0.5, help="spec Re (diagnostic only)")
    ap.add_argument("--steps", type=int, default=5000, help="time steps")
    ap.add_argument("--nu", type=float, default=0.02, help="nu_lb")
    ap.add_argument("--u_lb", type=float, default=None, help="override u_lb (default = U_stokes)")
    ap.add_argument("--g", type=float, default=0.0005, help="g_lb")
    ap.add_argument("--rho-f", type=float, default=1.0)
    ap.add_argument("--rho-s", type=float, default=1.2)
    ap.add_argument("--pad", type=float, default=3.0, help="domain padding in units of D")
    ap.add_argument("--out", default="/tmp/LBM-SPHERE-SETTLING-STOKES")
    ap.add_argument("--smoke", action="store_true", help="tiny 300-step pipeline check")
    ap.add_argument("--save-field", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out)
    if args.smoke:
        D, steps, pad = 20, 120, 1.0
    else:
        D, steps = args.D, args.steps
        pad = args.pad

    print(f"=== LBM-SPHERE-SETTLING-STOKES D={D} steps={steps} ===", flush=True)
    rec = run_case(
        D,
        steps,
        out_root / f"d{D}",
        nu_lb=args.nu,
        u_lb=args.u_lb,
        rho_f=args.rho_f,
        rho_s=args.rho_s,
        g_lb=args.g,
        pad=pad,
        save_field=args.save_field,
    )
    g = rec["got"]
    print(
        f"  domain={rec['domain_lu']} cells={rec['total_cells']:,} "
        f"tau={rec['tau']:.4f} u_lb={rec['u_lb']:.5f} "
        f"steps={rec['steps_done']} diverged={rec['diverged']} "
        f"({rec['ms_per_step']:.2f} ms/step, {rec['run_s']:.0f} s)",
        flush=True,
    )
    print(
        f"  U_stokes={g['U_stokes_prediction']:.6f} Re_at_stokes={g['Re_at_stokes']:.2f}",
        flush=True,
    )
    print(
        f"  Cd_mem={g['Cd_mem_last30pct']:.5f}  F_d/F_g={g['F_d_over_F_g']:.4f} "
        f"(1.0 = Stokes law holds)",
        flush=True,
    )
    print(
        f"  U_term (Stokes scaling)={g['U_term_stokes_scaling']:.6f}  "
        f"U_term (quad scaling)={g['U_term_quad_scaling']:.6f}",
        flush=True,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / "results.json"
    payload = {
        "benchmark": "LBM-SPHERE-SETTLING-STOKES",
        "anchor": "BENCH-LBM-SPHERE-SETTLING-STOKES",
        "smoke": bool(args.smoke),
        "cases": [rec],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
