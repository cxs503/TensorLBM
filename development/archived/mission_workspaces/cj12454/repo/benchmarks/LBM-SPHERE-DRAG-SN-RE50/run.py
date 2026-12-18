#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE50 — 球绕流 Re=50 阻力系数（Schiller-Naumann 对标）一键复现 runner.

Uses GeneralSimEngine with PRESSURE_FRICTION (robust baseline).
This avoids the known wet-node MEM bug in GeneralSimEngine where post-collision
populations are incorrectly used for momentum exchange at the wall.

Physical target: uniform flow past a sphere, Re = U·D/ν = 50 (sub-critical,
steady axisymmetric wake).  Observable = total drag coefficient
    Cd = Fx / (½ρU²·πR²)
measured by pressure + friction integration.

Reference:
    Cd_ref(Re=50) = 24/50·(1 + 0.15·50^0.687) = 1.538096
    (Schiller–Naumann 1933; cross: Clift, Grace & Weber 1978 Fig.2.4)

Usage:
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-RE50/run.py --out runs/sphere_re50.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-RE50/run.py --out runs/sphere_re50.json --big
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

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

_DEV = os.environ.get("W8A_DEV", "cpu")
if not torch.cuda.is_available() and _DEV.startswith("cuda"):
    _DEV = "cpu"
os.environ["W8A_DEV"] = _DEV


def cd_ref(re: float) -> float:
    """Schiller–Naumann drag correlation."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def run_case(
    out_path: str,
    *,
    D: int,
    steps: int,
    lat: float,
    up: float,
    down: float,
    tau: float,
    ulb: float,
    sample: int = 10,
    window_frac: float = 0.20,
) -> dict:
    """Run the Re=50 sphere case using GeneralSimEngine + PRESSURE_FRICTION."""
    pad = (up, down, lat, lat, lat, lat)
    cfg = GeneralSimConfig(
        name=f"lbm_sphere_re50_D{D}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=1000.0,
            viscosity=1.0e-6,
            inlet_velocity=1.0e-4,
            reference_length=1.0,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.BGK,
            resolution=D,
            domain_padding=pad,
            max_steps=steps,
            snapshot_interval=10**9,
            force_sample_interval=sample,
            device=torch.device(_DEV),
            wall_treatment=WallTreatment.BOUNCE_BACK,
            mass_correction=True,
            mass_correction_interval=200,
            force_method=ForceMethod.PRESSURE_FRICTION,
        ),
        output=OutputConfig(
            directory=os.path.dirname(os.path.abspath(out_path)),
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
    run_info = engine.run(steps=steps)
    t_run = time.time() - t0

    res = engine.results()
    log = engine.forces_log

    nu_lb = (tau - 0.5) / 3.0
    re_eff = ulb * D / nu_lb
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * ulb**2 * math.pi * R_lb**2
    nz, ny, nx = setup_info["domain_lu"]
    blockage = math.pi * R_lb**2 / (ny * nz)

    # Force history: cd_total per sample
    cd_total = [e.get("cd_total", float("nan")) for e in log]
    cl_total = [e.get("cl", float("nan")) for e in log]
    n = len(cd_total)

    # Window-mean Cd over last window_frac of samples
    n_win = max(1, int(n * window_frac))
    win = cd_total[-n_win:]
    cd_window = sum(e for e in win if not math.isnan(e)) / max(
        1, sum(1 for e in win if not math.isnan(e))
    )
    cd_prev = (
        sum(e for e in cd_total[-2 * n_win : -n_win] if not math.isnan(e))
        / max(1, sum(1 for e in cd_total[-2 * n_win : -n_win] if not math.isnan(e)))
        if n >= 2 * n_win
        else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev and cd_prev != 0 else None

    cd_ref_val = cd_ref(re_eff)
    err_pct = (cd_window - cd_ref_val) / cd_ref_val * 100.0

    meta = {
        "case": "LBM-SPHERE-DRAG-SN-RE50",
        "D": D,
        "lat": lat,
        "up": up,
        "down": down,
        "tau": tau,
        "u_lb": ulb,
        "nu_lb": nu_lb,
        "re_eff": re_eff,
        "steps": run_info["steps"],
        "diverged": run_info["diverged"],
        "domain_lu": list(setup_info["domain_lu"]),
        "dpS": dpS,
        "R_lb": R_lb,
        "blockage": blockage,
        "cd_ref": cd_ref_val,
        "cd_window": cd_window,
        "cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "n_samples": n,
        "n_window": n_win,
        "err_pct": err_pct,
        "within_tol": abs(err_pct) <= 8.0,
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": log}, fh, indent=2)
    print(f"written {out_path}")
    print(
        f"D={D}  re_eff={re_eff:.3f}  Cd_window={cd_window:.6f}  "
        f"Cd_ref={cd_ref_val:.6f}  err={err_pct:+.3f}%  "
        f"within_8pct={abs(err_pct) <= 8.0}  "
        f"steps={run_info['steps']}  {t_run:.0f}s  {meta['ms_per_step']:.1f}ms/step"
    )
    return meta


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--tau", type=float, default=0.548)
    ap.add_argument("--ulb", type=float, default=0.02)
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--window_frac", type=float, default=0.20)
    ap.add_argument("--big", action="store_true", help="use 3D/3D/4D padding (low blockage)")
    args = ap.parse_args()

    if args.big:
        lat, up, down = 3.0, 3.0, 4.0
        tag = "big"
    else:
        lat, up, down = 2.0, 2.0, 2.0
        tag = "spec"

    out_path = args.out.replace(".json", f"_D{args.D}_{tag}.json")
    meta = run_case(
        out_path,
        D=args.D,
        steps=args.steps,
        lat=lat,
        up=up,
        down=down,
        tau=args.tau,
        ulb=args.ulb,
        sample=args.sample,
        window_frac=args.window_frac,
    )

    # Also write a combined results file
    results_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(results_path)), exist_ok=True)
    results = {
        "benchmark": "LBM-SPHERE-DRAG-SN-RE50",
        "anchor": "BENCH-LBM-SPHERE-DRAG-SN-RE50",
        "cases": [meta],
    }
    with open(results_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"combined results -> {results_path}")


if __name__ == "__main__":
    main()
