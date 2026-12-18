#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-RE10 — uniform flow past a 3D sphere at Re=10, Cd vs Schiller-Naumann.

Benchmark spec: ``case.json`` in this directory (anchor BENCH-LBM-SPHERE-DRAG-RE10).
Solver chain: the repository's unified engine ``tensorlbm.general_sim``
(GeneralSimEngine) — D3Q19 + BGK + half-way bounce-back + far-field BC,
force by Ladd (1994) standard momentum exchange (``momentum_exchange_standard``),
exactly the spec's ``force_method = momentum_exchange``.

One-click reproduction::

    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-RE10/run.py \
        --Re 10 --D 40 --method mem \
        --out runs/LBM-SPHERE-DRAG-RE10

Writes ``<out>/results.json`` (zero-hand-copy source for the verdict) and
per-case ``forces.csv``.  ``--smoke`` runs a tiny 200-step Re=10 case for
pipeline verification only (no verdict meaning).
"""

from __future__ import annotations

import argparse
import json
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
    OutputConfig,
    OutputFormat,
    PhysicsConfig,
    SolverConfig,
    WallTreatment,
)


# Schiller-Naumann (1933), as given in Clift, Grace & Weber (1978),
# Bubbles, Drops and Particles, 2nd ed., Ch. 2:
#     Cd = 24/Re * (1 + 0.15 Re^0.687)
def schiller_naumann_cd(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_config(
    re: float,
    d_cells: int,
    steps: int,
    out_dir: Path,
    pad: float | None = 1.5,
    u_lb: float | None = None,
    nu_lb: float | None = None,
) -> GeneralSimConfig:
    """Physical setup: water-like fluid, sphere of diameter 1 m = d_cells cells.

    Re = u_phys * L / nu  ->  u_phys = Re * nu / L.
    Lattice: u_lb = 0.05 (engine default, Ma ~ 0.087),
    nu_lb = u_lb * D / Re, tau = 0.5 + 3 nu_lb.
    """
    nu_phys = 1.0e-6  # m^2/s
    l_phys = 1.0  # m (sphere diameter = reference length)
    u_phys = re * nu_phys / l_phys

    if u_lb is None:
        u_lb = 0.05  # engine default
    if nu_lb is None:
        nu_lb = u_lb * d_cells / re

    tau = 0.5 + 3.0 * nu_lb

    return GeneralSimConfig(
        name=f"lbm_sphere_drag_re{re:g}_d{d_cells}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,  # m -> D = 1.0 m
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
            collision=CollisionModel.BGK,  # spec: BGK
            resolution=d_cells,  # D cells across the diameter
            domain_padding=(pad,) * 6
            if pad is not None
            else None,  # None = auto: bbox x3 (streamwise x3.5)
            max_steps=steps,
            warmup_steps=None,
            snapshot_interval=10**9,  # no field snapshots (memory); forces only
            force_sample_interval=10,
            device="cpu",
            wall_treatment=WallTreatment.BOUNCE_BACK,  # half-way bounce-back (spec)
            force_method=ForceMethod.MOMENTUM_EXCHANGE,  # spec
            mem_variant="standard",  # Ladd (1994) standard MEM — verified bias-free at Re=10 (m30460 diagnostic)
            divergence_check_interval=50,
            u_lb=u_lb,
        ),
        output=OutputConfig(
            directory=str(out_dir),
            formats=[OutputFormat.NPY],
            save_macroscopic=False,
            save_forces=True,
        ),
    )


def run_case(
    re: float,
    d_cells: int,
    steps: int,
    out_dir: Path,
    save_field: bool = False,
    pad: float | None = 1.5,
    u_lb: float | None = None,
    nu_lb: float | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_config(re, d_cells, steps, out_dir, pad=pad, u_lb=u_lb, nu_lb=nu_lb)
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

    # Force history: cd_mem per sample (sampled every 10 steps)
    log = engine.forces_log
    cd_mem = np.array([e.get("cd_mem", float("nan")) for e in log], dtype=float)
    cl = np.array([e.get("cl", float("nan")) for e in log], dtype=float)
    n = cd_mem.size
    tail100 = cd_mem[-100:] if n >= 100 else cd_mem
    tail30 = cd_mem[-max(10, n // 3) :]
    got = {
        "Cd_MEM_last100": float(np.nanmean(tail100)),
        "Cd_MEM_last30pct": float(np.nanmean(tail30)),
        "Cl_last100": float(np.nanmean(cl[-100:])) if n >= 100 else float(np.nanmean(cl)),
        "n_samples": int(n),
        "first_sample_step": int(log[0]["step"]) if n else None,
        "last_sample_step": int(log[-1]["step"]) if n else None,
    }
    return {
        "case": f"Re{re:g}_D{d_cells}",
        "Re": re,
        "D_cells": d_cells,
        "lattice": "D3Q19",
        "collision": "BGK",
        "force_method": "momentum_exchange",
        "mem_variant": cfg.solver.mem_variant,
        "u_lb": setup_info["u_lb"],
        "nu_lb": setup_info["nu_lb"],
        "tau": setup_info["tau"],
        "Ma": setup_info["Ma"],
        "domain_lu": list(setup_info["domain_lu"]),
        "total_cells": setup_info["total_cells"],
        "blockage_transverse": re and 1.0 / (setup_info["domain_lu"][1] / d_cells),
        "pad_D": pad,
        "steps_requested": steps,
        "steps_done": run_info["steps"],
        "diverged": run_info["diverged"],
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
        "ref": {"Cd_SchillerNaumann": schiller_naumann_cd(re)},
        "got": got,
        "output_dir": str(out_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Re", default="10", help="Reynolds number (single value for this case)")
    ap.add_argument("--D", default="40", help="cells across diameter")
    ap.add_argument(
        "--method", default="mem", choices=["mem"], help="force method (spec: momentum_exchange)"
    )
    ap.add_argument("--steps", default=None, help="override steps (int)")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "LBM-SPHERE-DRAG-RE10"))
    ap.add_argument("--smoke", action="store_true", help="tiny 200-step Re=10 D=40 pipeline check")
    ap.add_argument(
        "--save-field", action="store_true", help="save final macroscopic field (report figure)"
    )
    ap.add_argument("--pad", default="1.5", help="domain padding in units of D (all 6 faces)")
    ap.add_argument("--u_lb", type=float, default=None, help="override lattice velocity u_lb")
    ap.add_argument(
        "--u_in", type=float, default=None, help="alias for --u_lb (lattice inlet velocity)"
    )
    ap.add_argument("--nu", type=float, default=None, help="override lattice viscosity nu_lb")
    args = ap.parse_args()
    if args.u_in is not None:
        args.u_lb = args.u_in

    out_root = Path(args.out)
    pad_val = float(args.pad)
    if args.smoke:
        cases = [(10.0, 40, 200)]
    else:
        res = [float(x) for x in args.Re.split(",") if x.strip()]
        ds = [int(x) for x in args.D.split(",") if x.strip()]
        if len(res) != len(ds):
            ap.error("--Re and --D must have the same length")
        default_steps = {40: 3500}
        cases = [
            (re, d, int(args.steps) if args.steps else default_steps.get(d, 1.25 * 70 * d))
            for re, d in zip(res, ds)
        ]

    results = []
    for re, d, steps in cases:
        tag = f"re{re:g}_d{d}"
        print(f"=== LBM-SPHERE-DRAG-RE10 {tag} steps={steps} ===", flush=True)
        rec = run_case(
            re,
            d,
            steps,
            out_root / tag,
            save_field=args.save_field,
            pad=pad_val,
            u_lb=args.u_lb,
            nu_lb=args.nu,
        )
        results.append(rec)
        print(
            f"  domain={rec['domain_lu']} cells={rec['total_cells']:,} "
            f"tau={rec['tau']:.4f} u_lb={rec['u_lb']:.4f} "
            f"steps={rec['steps_done']} diverged={rec['diverged']} "
            f"({rec['ms_per_step']:.2f} ms/step, {rec['run_s']:.0f} s)",
            flush=True,
        )
        print(
            f"  Cd_MEM last100={rec['got']['Cd_MEM_last100']:.5f} "
            f"last30%={rec['got']['Cd_MEM_last30pct']:.5f} "
            f"ref_SN={rec['ref']['Cd_SchillerNaumann']:.5f} "
            f"err={(rec['got']['Cd_MEM_last100'] - rec['ref']['Cd_SchillerNaumann']) / rec['ref']['Cd_SchillerNaumann'] * 100:+.2f}%",
            flush=True,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / "results.json"
    payload = {
        "benchmark": "LBM-SPHERE-DRAG-RE10",
        "anchor": "BENCH-LBM-SPHERE-DRAG-RE10",
        "smoke": bool(args.smoke),
        "force_method": "momentum_exchange",
        "mem_variant": results[0]["mem_variant"] if results else "standard",
        "cases": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
