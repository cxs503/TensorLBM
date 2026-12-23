#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE50-D32 — free-stream sphere drag at Re=50, D=32 grid.

Benchmark spec: ``case.json`` in this directory (anchor
BENCH-LBM-SPHERE-DRAG-SN-RE50-D32).  Solver chain: the repository's unified
engine ``tensorlbm.general_sim`` (GeneralSimEngine) — D3Q19 + BGK + half-way
bounce-back on the sphere surface + far-field BC, force by Ladd (1994)
standard momentum exchange (``momentum_exchange_standard``), exactly the
spec's ``force_method = momentum_exchange``.

One-click reproduction::

    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE50-D32/run.py \
        --Re 50 --D 32 --steps 6000 --method mem \
        --out runs/LBM-SPHERE-DRAG-SN-RE50-D32

Writes ``<out>/results.json`` (zero-hand-copy source for the verdict),
``<out>/forces.csv`` (written INCREMENTALLY, flushed per sample — survives a
cluster 2h hard-cap kill) and ``<out>/progress.json`` (running analysis,
refreshed every 50 samples).

Predeclared convergence criterion (spec): >=200 force samples after wake
development; time-average C_D over the last 50% of samples.  Wake
development is estimated as the time for the free stream to cross the
downstream half-domain (nx/2 cells at u_lb).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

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
    pad: float = 1.5,
    u_lb: float = 0.05,
    force_method: ForceMethod = ForceMethod.MOMENTUM_EXCHANGE,
    mem_variant: str = "pair",
) -> GeneralSimConfig:
    """Physical setup: water-like fluid, sphere of diameter 1 m = d_cells cells.

    Re = u_phys * L / nu  ->  u_phys = Re * nu / L.
    Lattice: u_lb = 0.05 (spec), nu_lb = u_lb * D / Re, tau = 0.5 + 3 nu_lb.
    Domain: explicit pad=1.5 on all six faces -> 4D box (spec: transverse
    linear blockage D/4D = 25%).
    """
    nu_phys = 1.0e-6  # m^2/s
    l_phys = 1.0  # m (sphere diameter = reference length)
    u_phys = re * nu_phys / l_phys
    nu_lb = u_lb * d_cells / re

    return GeneralSimConfig(
        name=f"lbm_sphere_drag_sn_re{re:g}_d{d_cells}",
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
            domain_padding=(pad,) * 6,  # spec: explicit pad=1.5 -> 4D box
            max_steps=steps,
            warmup_steps=None,
            snapshot_interval=10**9,  # no field snapshots (memory); forces only
            force_sample_interval=10,
            device="cpu",
            wall_treatment=WallTreatment.BOUNCE_BACK,  # spec: half-way BB
            force_method=force_method,  # spec: MOMENTUM_EXCHANGE
            mem_variant=mem_variant,  # R2 fix: wet_node (standard Ladd sum form -> +164.7% at Re=50/D=32)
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


def analyze(cd: np.ndarray, n_samples: int, nx: int, u_lb: float,
            sample_interval: int, re: float) -> dict:
    """Predeclared analysis: last-50% time-average, >=200 samples after wake dev."""
    cd_ref = schiller_naumann_cd(re)
    # Wake development: free stream crosses the downstream half-domain.
    wake_dev_steps = (nx / 2.0) / u_lb
    wake_dev_samples = int(math.ceil(wake_dev_steps / sample_interval))
    samples_after_wake = n_samples - wake_dev_samples
    enough_samples = samples_after_wake >= 200

    # Analysis window: last 50% of samples (spec).
    n_win = max(1, n_samples // 2)
    win = cd[-n_win:]
    cd_got = float(np.nanmean(win))

    # Steady-state drift: last 25% vs preceding 25%.
    n_q = max(1, n_samples // 4)
    last_q = float(np.nanmean(cd[-n_q:]))
    prev_q = float(np.nanmean(cd[-2 * n_q:-n_q]))
    drift_pct = (last_q - prev_q) / prev_q * 100.0 if prev_q else None

    rel_err = (cd_got - cd_ref) / cd_ref
    return {
        "cd_ref": cd_ref,
        "cd_got": cd_got,
        "rel_error": rel_err,
        "rel_error_pct": rel_err * 100.0,
        "within_tol": abs(rel_err) <= 0.08,
        "n_samples": int(n_samples),
        "n_window": int(n_win),
        "wake_dev_steps": wake_dev_steps,
        "wake_dev_samples": wake_dev_samples,
        "samples_after_wake": samples_after_wake,
        "enough_samples": bool(enough_samples),
        "drift_pct": drift_pct,
        "cd_last_quarter": last_q,
        "cd_prev_quarter": prev_q,
    }


def run_case(
    re: float,
    d_cells: int,
    steps: int,
    out_dir: Path,
    pad: float = 1.5,
    u_lb: float = 0.05,
    threads: int = 128,
    method: str = "mem",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fm = (ForceMethod.MOMENTUM_EXCHANGE if method == "mem"
          else ForceMethod.PRESSURE_FRICTION)
    mv = "wet_node" if method == "mem" else "standard"
    cfg = build_config(re, d_cells, steps, out_dir, pad=pad, u_lb=u_lb,
                       force_method=fm, mem_variant=mv)
    engine = GeneralSimEngine(cfg)

    t0 = time.time()
    setup_info = engine.setup()
    t_setup = time.time() - t0

    # ── Incremental force logging (2h cluster-cap robustness) ──────────
    # The engine only writes forces.csv inside results() at the very end.
    # Wrap _sample_forces so every sample is appended+flushed to forces.csv
    # and a running analysis snapshot is kept in progress.json.  If the
    # process is killed by the cluster hard cap, both files still hold the
    # full history up to the kill.
    csv_path = out_dir / "forces.csv"
    prog_path = out_dir / "progress.json"
    state: dict = {"fh": None, "keys": None, "count": 0}

    def _write_progress() -> None:
        log = engine.forces_log
        if not log:
            return
        cd_arr = np.array(
            [e.get("cd_total", float("nan")) for e in log], dtype=float
        )
        nx = setup_info["domain_lu"][2]
        snap = analyze(
            cd_arr, len(log), nx, u_lb,
            cfg.solver.force_sample_interval, re,
        )
        snap["steps_done"] = int(engine.step_count)
        snap["diverged"] = bool(not torch.isfinite(engine.f).all().item())
        prog_path.write_text(json.dumps(snap, indent=2) + "\n")

    def _sample_with_csv(dpS: float, nu_lb_: float) -> None:
        _orig_sample(dpS, nu_lb_)
        log = engine.forces_log
        if not log:
            return
        entry = log[-1]
        if state["keys"] is None:
            state["keys"] = list(entry.keys())
            state["fh"] = open(csv_path, "w")
            state["fh"].write(",".join(state["keys"]) + "\n")
            state["fh"].flush()
        state["fh"].write(
            ",".join(str(entry[k]) for k in state["keys"]) + "\n"
        )
        state["fh"].flush()
        state["count"] += 1
        if state["count"] == 1 or state["count"] % 50 == 0:
            _write_progress()

    _orig_sample = engine._sample_forces
    engine._sample_forces = _sample_with_csv  # instance attr shadows the method

    t0 = time.time()
    run_info = engine.run(steps=steps)
    t_run = time.time() - t0
    if state["fh"] is not None:
        state["fh"].close()

    # Final macroscopic field (report contour figure); single snapshot at the
    # last step.  Cheap: 4 arrays x 2.1M cells.
    try:
        from tensorlbm.d3q19 import macroscopic3d

        rho, ux, uy, uz = macroscopic3d(engine.f)
        np.savez_compressed(
            str(out_dir / "final_field.npz"),
            rho=rho.cpu().numpy(),
            ux=ux.cpu().numpy(),
            uy=uy.cpu().numpy(),
            uz=uz.cpu().numpy(),
        )
        print(f"final field -> {out_dir / 'final_field.npz'}", flush=True)
    except Exception as exc:  # pragma: no cover - field save is best-effort
        print(f"WARNING: final field save failed: {exc}", flush=True)

    log = engine.forces_log
    cd = np.array([e.get("cd_total", float("nan")) for e in log], dtype=float)
    cl = np.array([e.get("cl", float("nan")) for e in log], dtype=float)
    n = cd.size
    nx = setup_info["domain_lu"][2]
    ana = analyze(cd, n, nx, u_lb, cfg.solver.force_sample_interval, re)

    rec = {
        "case": f"Re{re:g}_D{d_cells}",
        "benchmark": "LBM-SPHERE-DRAG-SN-RE50-D32",
        "anchor": "BENCH-LBM-SPHERE-DRAG-SN-RE50-D32",
        "Re": re,
        "D_cells": d_cells,
        "lattice": "D3Q19",
        "collision": "BGK",
        "wall": "half-way bounce-back",
        "force_method": ("momentum_exchange" if method == "mem"
                          else "pressure_friction"),
        "mem_variant": cfg.solver.mem_variant,
        "u_lb": setup_info["u_lb"],
        "nu_lb": setup_info["nu_lb"],
        "tau": setup_info["tau"],
        "Ma": setup_info["Ma"],
        "domain_lu": list(setup_info["domain_lu"]),
        "total_cells": setup_info["total_cells"],
        "pad_D": pad,
        "blockage_transverse_linear": d_cells / setup_info["domain_lu"][1],
        "blockage_area": math.pi * (d_cells / 2.0) ** 2
        / (setup_info["domain_lu"][1] * setup_info["domain_lu"][0]),
        "steps_requested": steps,
        "steps_done": run_info["steps"],
        "diverged": run_info["diverged"],
        "threads": threads,
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
        "ref": {"Cd_SchillerNaumann": ana["cd_ref"]},
        "got": {
            "Cd_MEM_last50pct": ana["cd_got"],
            "Cd_MEM_last_quarter": ana["cd_last_quarter"],
            "Cl_last50pct": float(np.nanmean(cl[-max(1, n // 2):])) if n else None,
            "n_samples": ana["n_samples"],
            "n_window": ana["n_window"],
            "first_sample_step": int(log[0]["step"]) if n else None,
            "last_sample_step": int(log[-1]["step"]) if n else None,
        },
        "analysis": ana,
        "output_dir": str(out_dir),
    }
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"results -> {out_path}", flush=True)
    print(
        f"D={d_cells} Re={re:g} tau={rec['tau']:.4f} domain={rec['domain_lu']} "
        f"cells={rec['total_cells']:,} steps={rec['steps_done']}/{steps} "
        f"diverged={rec['diverged']} ({rec['ms_per_step']:.2f} ms/step, "
        f"{rec['run_s']:.0f} s, {threads} threads)",
        flush=True,
    )
    print(
        f"Cd_got(last50%)={ana['cd_got']:.6f}  Cd_ref={ana['cd_ref']:.6f}  "
        f"rel_err={ana['rel_error_pct']:+.3f}%  within_8pct={ana['within_tol']}  "
        f"samples_after_wake={ana['samples_after_wake']} "
        f"(enough={ana['enough_samples']})  drift={ana['drift_pct']}",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Re", type=float, default=50.0)
    ap.add_argument("--D", type=int, default=32)
    ap.add_argument("--method", default="mem", choices=["mem", "pf"],
                    help="force method: mem=momentum_exchange (spec), "
                         "pf=pressure+friction (diagnostic cross-check)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--pad", type=float, default=1.5,
                    help="domain padding in units of D (spec: 1.5 -> 4D box)")
    ap.add_argument("--u_lb", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=128,
                    help="pinned CPU thread count (reproducibility)")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "LBM-SPHERE-DRAG-SN-RE50-D32"))
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    out_root = Path(args.out)
    rec = run_case(
        args.Re, args.D, args.steps, out_root,
        pad=args.pad, u_lb=args.u_lb, threads=args.threads,
        method=args.method,
    )
    return 0 if (rec["steps_done"] >= rec["steps_requested"]
                 and not rec["diverged"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
