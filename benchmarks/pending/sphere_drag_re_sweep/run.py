#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-RE-SWEEP — Systematic accuracy裁决 for sphere drag C_D(Re).

Covers Re ∈ {0.1, 1, 10, 50, 100, 200, 500, 1000} with grid convergence study.
Force methods: Momentum Exchange (MEM) vs Pressure-Friction (Stress Integration).

One-click reproduction::

    PYTHONPATH=src python3 benchmarks/pending/sphere_drag_re_sweep/run.py \\
        --sweep --out runs/sphere_drag_re_sweep

Writes ``<out>/results.json`` (zero-hand-copy source for the verdict).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Resolve repo root correctly regardless of cwd
REPO_ROOT = Path(__file__).resolve().parents[3]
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

# ── Reference Correlations ─────────────────────────────────────────────────


def stokes_cd(re: float) -> float:
    """Stokes law: Cd = 24/Re."""
    return 24.0 / re


def schiller_naumann_cd(re: float) -> float:
    """Schiller-Naumann (1933): Cd = 24/Re * (1 + 0.15*Re^0.687)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def clift_gauvin_cd(re: float) -> float:
    """Clift-Gauvin (1978) / Haider-Leith correlation.
    Valid for Re ∈ [0.2, 2e5].
    Cd = 24/Re * (1 + 0.15*Re^0.687) + 0.42 / (1 + 42500*Re^-1.165)
    """
    term1 = 24.0 / re * (1.0 + 0.15 * re**0.687)
    term2 = 0.42 / (1.0 + 42500.0 * re**-1.165)
    return term1 + term2


def get_reference(re: float) -> dict:
    """Return reference values for a given Re."""
    return {
        "Stokes": stokes_cd(re),
        "SchillerNaumann": schiller_naumann_cd(re),
        "CliftGauvin": clift_gauvin_cd(re),
    }


# ── Config Builder ─────────────────────────────────────────────────────────


def build_config(
    re: float,
    d_cells: int,
    steps: int,
    out_dir: Path,
    pad: float = 2.0,
    u_lb: float = 0.05,
) -> GeneralSimConfig:
    """Build LBM config for sphere drag at given Re and resolution.

    Re = u_phys * D / nu  ->  nu_lb = u_lb * D / Re.
    tau = 0.5 + 3 * nu_lb.
    """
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
            viscosity=1.0e-6,  # m^2/s (water)
            inlet_velocity=re * 1.0e-6,  # u = Re * nu / D
            reference_length=1.0,  # m (Diameter)
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.BGK,
            resolution=d_cells,
            domain_padding=(pad,) * 6,
            max_steps=steps,
            warmup_steps=None,
            snapshot_interval=10**9,  # no field snapshots
            force_sample_interval=10,
            device="cpu",
            wall_treatment=WallTreatment.BOUNCE_BACK,
            force_method=ForceMethod.BOTH,  # MEM + Pressure-Friction
            mem_variant="standard",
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


# ── Case Runner ────────────────────────────────────────────────────────────


def run_case(
    re: float,
    d_cells: int,
    steps: int,
    out_dir: Path,
    pad: float = 2.0,
    u_lb: float = 0.05,
) -> dict:
    """Run a single sphere drag case and return results."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_config(re, d_cells, steps, out_dir, pad=pad, u_lb=u_lb)
    engine = GeneralSimEngine(cfg)

    t0 = time.time()
    setup_info = engine.setup()
    t_setup = time.time() - t0

    t0 = time.time()
    run_info = engine.run(steps=steps)
    t_run = time.time() - t0

    # Extract forces
    log = engine.forces_log
    cd_mem = np.array([e.get("cd_mem", float("nan")) for e in log], dtype=float)
    cd_pf = np.array(
        [e.get("cd_total", float("nan")) for e in log], dtype=float
    )  # cd_total = cd_pressure + cd_friction

    n = cd_mem.size
    # Use last 20% of samples for averaging (steady state)
    tail_start = int(n * 0.8)
    tail_mem = cd_mem[tail_start:] if n > tail_start else cd_mem
    tail_pf = cd_pf[tail_start:] if n > tail_start else cd_pf

    # MEM vs PF comparison
    mem_mean = float(np.nanmean(tail_mem))
    pf_mean = float(np.nanmean(tail_pf))
    diff = abs(mem_mean - pf_mean) / mem_mean if mem_mean != 0 else 0.0

    ref = get_reference(re)

    return {
        "case": f"Re{re:g}_D{d_cells}",
        "Re": re,
        "D_cells": d_cells,
        "lattice": "D3Q19",
        "collision": "BGK",
        "force_method": "both",
        "u_lb": setup_info["u_lb"],
        "nu_lb": setup_info["nu_lb"],
        "tau": setup_info["tau"],
        "Ma": setup_info["Ma"],
        "domain_lu": list(setup_info["domain_lu"]),
        "total_cells": setup_info["total_cells"],
        "blockage_transverse": 1.0 / (setup_info["domain_lu"][1] / d_cells),
        "pad_D": pad,
        "steps_requested": steps,
        "steps_done": run_info["steps"],
        "diverged": run_info["diverged"],
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
        "ref": ref,
        "got": {
            "Cd_MEM": mem_mean,
            "Cd_PressureFriction": pf_mean,
            "Cd_MEM_vs_PF_diff_pct": diff * 100,
            "n_samples": int(n),
            "tail_start": tail_start,
        },
        "output_dir": str(out_dir),
    }


# ── Main ───────────────────────────────────────────────────────────────────


def build_run_plan(args: argparse.Namespace) -> list[tuple[float, int, int]]:
    """Resolve the declared sweep and grid study without starting the solver."""
    default_steps = {
        0.1: 10000,
        1: 8000,
        10: 5000,
        50: 4000,
        100: 3500,
        200: 3000,
        500: 2500,
        1000: 2000,
    }
    cases = {}
    if args.sweep:
        res = [float(value) for value in args.Re.split(",") if value.strip()]
        ds = [int(value) for value in args.D.split(",") if value.strip()]
        if len(ds) == 1:
            ds *= len(res)
        if len(res) != len(ds):
            raise ValueError("--D must have one value or the same number of values as --Re")
        for re, d in zip(res, ds, strict=True):
            cases[re, d] = (
                int(args.steps) if args.steps is not None else default_steps.get(re, 5000)
            )

    if args.grid_study:
        for re in (10, 100, 1000):
            for d in (10, 20, 40):
                cases.setdefault((re, d), int(default_steps[re] * (40 / d)))
    return [(re, d, steps) for (re, d), steps in cases.items()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", action="store_true", help="Run full Re sweep (D=40)")
    ap.add_argument("--grid-study", action="store_true", help="Run grid convergence study")
    ap.add_argument("--Re", default="0.1,1,10,50,100,200,500,1000", help="comma list")
    ap.add_argument("--D", default="40", help="comma list (cells across diameter)")
    ap.add_argument("--steps", default=None, help="override steps for all cases")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "sphere_drag_re_sweep"))
    ap.add_argument("--pad", type=float, default=2.0, help="domain padding in D")
    ap.add_argument("--u_lb", type=float, default=0.05, help="lattice velocity")
    args = ap.parse_args()

    try:
        cases = build_run_plan(args)
    except ValueError as exc:
        ap.error(str(exc))

    if not cases:
        print("No cases specified. Use --sweep or --grid-study.")
        return 1

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    for i, (re, d, steps) in enumerate(cases):
        tag = f"re{re:g}_d{d}"
        print(f"[{i + 1}/{len(cases)}] LBM-SPHERE-DRAG {tag} steps={steps}", flush=True)
        rec = run_case(re, d, steps, out_root / tag, pad=args.pad, u_lb=args.u_lb)
        results.append(rec)

        # Print summary
        print(
            f"  Cd_MEM={rec['got']['Cd_MEM']:.5f} "
            f"Cd_PF={rec['got']['Cd_PressureFriction']:.5f} "
            f"diff={rec['got']['Cd_MEM_vs_PF_diff_pct']:.2f}% "
            f"ref_CG={rec['ref']['CliftGauvin']:.5f} "
            f"err={(rec['got']['Cd_MEM'] - rec['ref']['CliftGauvin']) / rec['ref']['CliftGauvin'] * 100:+.2f}%"
        )

    # Save results
    out_path = out_root / "results.json"
    payload = {
        "benchmark": "LBM-SPHERE-DRAG-RE-SWEEP",
        "anchor": "BENCH-LBM-SPHERE-DRAG-RE-SWEEP",
        "force_method": "both",
        "cases": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
