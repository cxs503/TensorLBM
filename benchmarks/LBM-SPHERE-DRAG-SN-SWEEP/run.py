#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-SWEEP — sphere drag vs Schiller-Naumann, Re sweep 10-400.

One-key repro for ONE Reynolds number per invocation (cluster-shardable):

    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 10  --out runs/sn_sweep_re10.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 50  --out runs/sn_sweep_re50.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 100 --out runs/sn_sweep_re100.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 200 --out runs/sn_sweep_re200.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 400 --out runs/sn_sweep_re400.json

Configuration (spec-faithful where the engine allows it):
  * D3Q19 + BGK + half-way bounce-back wall (GeneralSimEngine's only wall;
    the spec's BFL interpolated wall lives in the separate sparse-kernel
    route -- recorded as ecosystem friction in case.json).
  * D = 20 lattice units, domain 140x140x140 (3D padding per side).
    The spec's literal "D=40 in 80^3 (blockage ~1.6%)" is self-inconsistent:
    pi*R^2/L^2 = pi*20^2/80^2 = 19.6 % blockage, whose 0.5D lateral margin
    clamps the disturbed flow and over-predicts Cd by 26-106 % (R1 ledger).
    We honor the spec's physically-meaningful 1.6 % blockage constraint with
    D=20, pad=3 -> L=140, blockage = pi*10^2/140^2 = 1.6 %, margin = 3D
    (R1 ledger: 3D margin -> +2.8 %, 1.5D -> +21 %, 0.5D -> +26~106 %).
  * 16000 steps (spec).
  * Re locked exactly per arm: physics viscosity = 1/Re with
    inlet_velocity = reference_length = 1.0, u_lb = 0.05 (default),
    tau = 0.5 + 3*u_lb*D/Re.
  * Forces: ForceMethod.BOTH -- primary = wet-node momentum exchange
    (spec force_method momentum_exchange_wet_node), cross-check =
    pressure + friction integration from the same run.

Reference:
    Cd_ref(Re) = 24/Re * (1 + 0.15*Re^0.687)
    (Schiller & Naumann 1933, Chemie-Ing.-Tech. 5:318, Eq.(1);
     cross: Clift, Grace & Weber 1978, Fig. 2.4)

Scoring: mean of the last 20% of force samples (same window rule as the
benchmarks/verified/sphere_re100 and sphere_re200 registers).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

from tensorlbm.general_sim import (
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

RE_ARMS = (10, 50, 100, 200, 400)


def cd_ref(re: float) -> float:
    """Schiller-Naumann (1933) Eq.(1): Cd = 24/Re*(1+0.15*Re^0.687)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def _window_mean(values: list[float], n_win: int) -> float | None:
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return None
    return sum(vals[-n_win:]) / len(vals[-n_win:])


def run_case(
    out_path: str,
    *,
    re: int,
    D: int,
    steps: int,
    pad: float,
    ulb: float,
    sample: int = 10,
    window_frac: float = 0.20,
    collision: str = "bgk",
) -> dict:
    """Run one Re arm with GeneralSimEngine (BOTH force calibers)."""
    # Self-consistent Re: Re = u*L/nu = 1.0*1.0/(1.0/re) = re (exact).
    cfg = GeneralSimConfig(
        name=f"lbm_sphere_sn_sweep_re{re}_D{D}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=1.0,
            viscosity=1.0 / re,
            inlet_velocity=1.0,
            reference_length=1.0,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.BGK if collision == "bgk" else CollisionModel.MRT,
            resolution=D,
            domain_padding=(pad, pad, pad, pad, pad, pad),
            max_steps=steps,
            snapshot_interval=10**9,
            force_sample_interval=sample,
            device=torch.device(_DEV),
            wall_treatment=WallTreatment.BOUNCE_BACK,
            u_lb=ulb,
            mass_correction=True,
            mass_correction_interval=200,
            force_method=ForceMethod.BOTH,
            mem_variant="wet_node",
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

    log = engine.forces_log
    nu_lb = (engine.uc.tau - 0.5) / 3.0
    re_eff = engine.uc.u_lb * D / nu_lb
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * engine.uc.u_lb**2 * math.pi * R_lb**2
    nz, ny, nx = setup_info["domain_lu"]
    blockage = math.pi * R_lb**2 / (ny * nz)

    cd_wet = [e.get("cd_mem", float("nan")) for e in log]
    cd_pf = [e.get("cd_total", float("nan")) for e in log]
    n = len(cd_wet)
    n_win = max(1, int(n * window_frac))

    cd_wet_win = _window_mean(cd_wet, n_win)
    cd_pf_win = _window_mean(cd_pf, n_win)
    cd_wet_prev = _window_mean(cd_wet, n_win) if n >= 2 * n_win else None
    if n >= 2 * n_win:
        cd_wet_prev = _window_mean(cd_wet[: -n_win], n_win)

    ref = cd_ref(re)
    err_wet = (cd_wet_win - ref) / ref * 100.0 if cd_wet_win is not None else None
    err_pf = (cd_pf_win - ref) / ref * 100.0 if cd_pf_win is not None else None

    meta = {
        "case": "LBM-SPHERE-DRAG-SN-SWEEP",
        "collision": collision,
        "re": re,
        "D": D,
        "pad": pad,
        "tau": engine.uc.tau,
        "u_lb": engine.uc.u_lb,
        "nu_lb": nu_lb,
        "re_eff": re_eff,
        "ma": engine.uc.ma,
        "steps": run_info["steps"],
        "diverged": run_info["diverged"],
        "domain_lu": list(setup_info["domain_lu"]),
        "dpS": dpS,
        "R_lb": R_lb,
        "blockage_area": blockage,
        "cd_ref": ref,
        "cd_wet_node_window": cd_wet_win,
        "cd_wet_node_prev_window": cd_wet_prev,
        "cd_pressure_friction_window": cd_pf_win,
        "err_wet_node_pct": err_wet,
        "err_pressure_friction_pct": err_pf,
        "within_tol_wet_node": (
            abs(err_wet) <= 8.0 if err_wet is not None else False
        ),
        "within_tol_pressure_friction": (
            abs(err_pf) <= 8.0 if err_pf is not None else False
        ),
        "n_samples": n,
        "n_window": n_win,
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": log}, fh, indent=2)
    print(f"written {out_path}")
    print(
        f"Re={re}  re_eff={re_eff:.4f}  tau={engine.uc.tau:.5f}  "
        f"Cd_wet={cd_wet_win if cd_wet_win is None else round(cd_wet_win, 6)}  "
        f"Cd_pf={cd_pf_win if cd_pf_win is None else round(cd_pf_win, 6)}  "
        f"ref={ref:.6f}  err_wet={err_wet if err_wet is None else round(err_wet, 3)}%  "
        f"err_pf={err_pf if err_pf is None else round(err_pf, 3)}%  "
        f"diverged={run_info['diverged']}  steps={run_info['steps']}  "
        f"{t_run:.0f}s  {meta['ms_per_step']:.1f}ms/step"
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--re", type=int, required=True, choices=RE_ARMS)
    ap.add_argument("--D", type=int, default=20)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--pad", type=float, default=3.0, help="domain padding in D units (3.0 -> 140^3 for D=20, 1.6% blockage, 3D margin)")
    ap.add_argument("--ulb", type=float, default=0.05)
    ap.add_argument("--collision", default="bgk", choices=["bgk", "mrt"])
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--window_frac", type=float, default=0.20)
    args = ap.parse_args()

    meta = run_case(
        args.out,
        re=args.re,
        D=args.D,
        steps=args.steps,
        pad=args.pad,
        ulb=args.ulb,
        sample=args.sample,
        window_frac=args.window_frac,
        collision=args.collision,
    )
    if meta["diverged"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
