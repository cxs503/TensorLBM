#!/usr/bin/env python3
"""LADDER2 Re=50 diagnostic — check the pressure+friction arm's reproducibility.

The Re=50 arm (case.json params.Re_arms["50"]) uses the RE50 m30917 config:
D=40, u_lb=0.02, tau=0.548, pressure+friction, 5D box (200^3), 20000 steps.
The m30963 independent reverifier found this config NOT reproducible
(diverged at step 2736 on 16 threads; last finite Cd=0.828, -46% vs ref).

This diagnostic runs the same config with PINNED threads for a reduced number
of steps, to check (a) whether it converges and (b) what Cd it gives.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/diag_re50.py \
        --steps 3000 --threads 128 --out runs/diag_re50.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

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
    OutputConfig,
    OutputFormat,
    PhysicsConfig,
    SolverConfig,
    WallTreatment,
)


def cd_ref(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--pad", type=float, default=2.0)
    ap.add_argument("--out", type=str, default="runs/diag_re50.json")
    args = ap.parse_args()

    torch.set_num_threads(int(args.threads))
    dev = torch.device("cpu")
    D = args.D
    steps = args.steps
    pad = args.pad
    tau = 0.548
    ulb = 0.02

    nu_phys = 1.0e-6
    l_phys = 1.0
    u_phys = 50.0 * nu_phys / l_phys

    cfg = GeneralSimConfig(
        name=f"lbm_sphere_re50_diag_D{D}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=1000.0,
            viscosity=nu_phys,
            inlet_velocity=u_phys,
            reference_length=l_phys,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.BGK,
            resolution=D,
            domain_padding=(pad,) * 6,
            max_steps=steps,
            snapshot_interval=10**9,
            force_sample_interval=10,
            device=dev,
            wall_treatment=WallTreatment.BOUNCE_BACK,
            mass_correction=True,
            mass_correction_interval=200,
            force_method=ForceMethod.PRESSURE_FRICTION,
            u_lb=ulb,
        ),
        output=OutputConfig(
            directory=str(Path(args.out).parent),
            formats=[OutputFormat.NPY],
            save_macroscopic=False,
            save_forces=True,
        ),
    )

    engine = GeneralSimEngine(cfg)
    t0 = time.time()
    setup_info = engine.setup()
    t_setup = time.time() - t0
    t0 = time.time()
    run_info = (
        engine.run_steps(steps=steps) if hasattr(engine, "run_steps") else engine.run(steps=steps)
    )
    t_run = time.time() - t0
    log = engine.forces_log

    nu_lb = (tau - 0.5) / 3.0
    re_eff = ulb * D / nu_lb
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * ulb**2 * math.pi * R_lb**2
    nz, ny, nx = setup_info["domain_lu"]
    blockage = math.pi * R_lb**2 / (ny * nz)

    cd_series = [e.get("cd_total", float("nan")) for e in log]
    n = len(cd_series)
    n_win = max(1, int(n * 0.2))
    win = cd_series[-n_win:]
    cd_window = sum(e for e in win if not math.isnan(e)) / max(
        1, sum(1 for e in win if not math.isnan(e))
    )
    cd_ref_val = cd_ref(re_eff)
    rel_err = (cd_window - cd_ref_val) / cd_ref_val

    result = {
        "case": "LBM-SPHERE-DRAG-SN-LADDER2",
        "arm": "Re50",
        "role": "diagnostic",
        "D": D,
        "pad": pad,
        "tau": tau,
        "u_lb": ulb,
        "re_eff": re_eff,
        "steps_requested": steps,
        "steps_done": run_info["steps"],
        "diverged": run_info["diverged"],
        "domain_lu": list(setup_info["domain_lu"]),
        "blockage_pct": blockage * 100.0,
        "n_samples": n,
        "n_window": n_win,
        "Cd_window": cd_window,
        "Cd_ref": cd_ref_val,
        "rel_error": rel_err,
        "within_8pct": bool(abs(rel_err) <= 0.08) if rel_err == rel_err else False,
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
        "threads": args.threads,
    }
    result["history"] = log

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"\n[Re50 diag] D={D} steps={run_info['steps']} diverged={run_info['diverged']} "
        f"Cd_window={cd_window:.4f} ref={cd_ref_val:.4f} rel_err={rel_err * 100:+.2f}% "
        f"within_8pct={abs(rel_err) <= 0.08}",
        flush=True,
    )


if __name__ == "__main__":
    main()
