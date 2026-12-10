#!/usr/bin/env python3
"""LBM-SPHERE-CREEP-OSEEN — creeping-flow sphere drag: Stokes limit + Oseen correction.

Benchmark spec: ``case.json`` in this directory (anchor BENCH-LBM-SPHERE-CREEP-OSEEN).
Solver chain: the repository's unified engine ``tensorlbm.general_sim``
(GeneralSimEngine) — D3Q19 + BGK + half-way bounce-back + far-field BC,
force by Ladd (1994) standard momentum exchange (``momentum_exchange_standard``),
exactly the spec's ``force_method = momentum_exchange`` / ``mem_variant = standard``
(same caliber as the existing LBM-SPHERE-DRAG sphere case; only the regime changes).

Physics: in the creeping-flow regime the sphere drag must approach the exact
Stokes value ``Cd = 24/Re``; Oseen's first-order inertial correction gives
``Cd = (24/Re)(1 + 3 Re/8)``.  Scoring against the closed form checks the drag
estimator where the Schiller-Naumann correlation is used well outside its
validated range.

One-click reproduction::

    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py \
        --Re 0.1,0.5 --D 20 --method mem --steps 6000 \
        --out runs/LBM-SPHERE-CREEP-OSEEN

Writes ``<out>/results.json`` (zero-hand-copy source for the verdict) and
per-case ``forces.csv``.  ``--smoke`` runs a tiny 200-step Re=0.1 case for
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


# ── Closed-form references ────────────────────────────────────────────────
# Oseen (1913) Z. Math. Phys. 54, 571-609: first-order inertial correction of
# the Stokes sphere drag; standard form in Clift, Grace & Weber (1978),
# Bubbles, Drops and Particles, 2nd ed., Ch. 6 and Batchelor (1967) Ch. 4.
def oseen_cd(re: float) -> float:
    """Oseen first-order series: Cd = (24/Re)(1 + 3 Re/8)."""
    return 24.0 / re * (1.0 + 3.0 * re / 8.0)


def stokes_cd(re: float) -> float:
    """Exact Stokes limit: Cd = 24/Re (F = 6 pi mu a U)."""
    return 24.0 / re


def schiller_naumann_cd(re: float) -> float:
    """Schiller-Naumann (1933) correlation (diagnostic only, not scored)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_config(
    re: float,
    d_cells: int,
    steps: int,
    out_dir: Path,
    pad: float = 1.5,
    mem_variant: str = "wet_node",
    u_lb: float = 0.01,
) -> GeneralSimConfig:
    """Physical setup: water-like fluid, sphere of diameter 1 m = d_cells cells.

    Re = u_phys * L / nu  ->  u_phys = Re * nu / L.
    Lattice: nu_lb = u_lb * D / Re, tau = 0.5 + 3 nu_lb  (the runner's own
    convention, kept from the spec).  ``u_lb`` is the per-arm lattice velocity
    (see ``case.json`` -> ``fix_R3``: the R1 uniform value 0.01 keeps the
    Re=0.1 arm's density anomaly at 1.2 % but puts the Re=0.5 arm at
    tau = 1.7, where the low-tau lattice error inflates the drag by 53 %;
    the R3 per-arm value 0.025 raises the Re=0.5 arm to tau = 3.5 with a
    1.5 % density anomaly875).
    """
    nu_phys = 1.0e-6  # m^2/s
    l_phys = 1.0  # m (sphere diameter = reference length)
    u_phys = re * nu_phys / l_phys
    return GeneralSimConfig(
        name=f"lbm_sphere_creep_oseen_re{re:g}_d{d_cells}",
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
            domain_padding=(pad,) * 6,  # spec: pad = 1.5 -> domain 4D
            max_steps=steps,
            warmup_steps=None,
            snapshot_interval=10**9,  # no field snapshots (memory); forces only
            force_sample_interval=100,  # spec: sample every 100 steps
            device="cpu",
            wall_treatment=WallTreatment.BOUNCE_BACK,
            force_method=ForceMethod.MOMENTUM_EXCHANGE,  # spec: Ladd MEM
            mem_variant=mem_variant,  # wet_node = exact half-way-BB momentum transfer
            u_lb=u_lb,  # per-arm lattice velocity (see case.json "fix")
            divergence_check_interval=50,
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
    pad: float = 1.5,
    mem_variant: str = "wet_node",
    u_lb: float = 0.01,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_config(re, d_cells, steps, out_dir, pad=pad, mem_variant=mem_variant, u_lb=u_lb)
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

    # Force history: cd_mem per sample (sampled every 100 steps)
    log = engine.forces_log
    cd_mem = np.array([e.get("cd_mem", float("nan")) for e in log], dtype=float)
    cl = np.array([e.get("cl", float("nan")) for e in log], dtype=float)
    n = cd_mem.size

    # Spec sampling: average the drag over the last 4000 steps (last 40 samples
    # at 100-step cadence); require the window mean to be stable to < 1 %.
    window = cd_mem[-40:] if n >= 40 else cd_mem
    w_mean = float(np.nanmean(window))
    w_std = float(np.nanstd(window)) if window.size > 1 else 0.0
    w_stability = (w_std / w_mean) if w_mean != 0 else float("nan")
    # first-half vs second-half of the window (drift check)
    if window.size >= 4:
        half = window.size // 2
        fh = float(np.nanmean(window[:half]))
        sh = float(np.nanmean(window[half:]))
        w_drift = abs(sh - fh) / abs(fh) if fh != 0 else float("nan")
    else:
        fh = sh = w_mean
        w_drift = float("nan")

    # Alternative estimators (only populated with --mem-variant all):
    # same final state, different momentum-exchange closure.
    alt = {}
    for key in (
        "cd_mem_standard",
        "cd_mem_galilean",
        "cd_mem_bgsub",
        "cd_mem_wet_node",
        "cd_mem_pair",
    ):
        series = np.array([e.get(key, float("nan")) for e in log], dtype=float)
        if np.isfinite(series).any():
            alt[key] = {
                "window_mean": float(np.nanmean(series[-40:]))
                if series.size >= 40
                else float(np.nanmean(series)),
                "last": float(series[-1]),
            }

    got = {
        "Cd_MEM_window_mean": w_mean,
        "Cd_MEM_alt_estimators": alt,
        "Cd_MEM_window_std": w_std,
        "Cd_MEM_window_stability_pct": w_stability * 100.0,
        "Cd_MEM_window_drift_pct": w_drift * 100.0,
        "Cd_MEM_last100": float(np.nanmean(cd_mem[-100:])) if n >= 100 else w_mean,
        "Cl_window_mean": float(np.nanmean(cl[-40:])) if cl.size >= 40 else float(np.nanmean(cl)),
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
        "u_lb_requested": u_lb,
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
        "ref": {
            "Cd_Oseen": oseen_cd(re),
            "Cd_Stokes": stokes_cd(re),
            "Cd_SchillerNaumann": schiller_naumann_cd(re),
        },
        "got": got,
        "output_dir": str(out_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Re", default="0.1,0.5", help="comma list (scored arms; 1.0 = diagnostic)")
    ap.add_argument("--D", default="20", help="comma list (cells across diameter)")
    ap.add_argument(
        "--method", default="mem", choices=["mem"], help="force method (spec: momentum_exchange)"
    )
    ap.add_argument("--steps", default=6000, type=int, help="steps for all cases")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "LBM-SPHERE-CREEP-OSEEN"))
    ap.add_argument("--smoke", action="store_true", help="tiny 200-step Re=0.1 D=20 pipeline check")
    ap.add_argument(
        "--save-field", action="store_true", help="save final macroscopic field (report figure)"
    )
    ap.add_argument("--pad", default="1.5", help="domain padding in units of D (all 6 faces)")
    ap.add_argument(
        "--mem-variant",
        default="wet_node",
        help="momentum-exchange variant: wet_node (default; exact half-way-BB momentum "
        "transfer over the complete fluid->solid link set) | standard (Ladd sum form, "
        "pre-fix baseline) | all (diagnostic: record every estimator on the same state) "
        "| bg_sub | pair | galilean",
    )
    ap.add_argument(
        "--u-lb",
        default="0.01,0.025",
        help="lattice velocity in lattice units (comma list, one per --Re arm; a single "
        "value is broadcast to every arm).  Default 0.01 for Re=0.1 (the R1 value, "
        "density anomaly 1.2 %) and 0.025 for Re=0.5 (the R3 value: raises "
        "tau = 0.5 + 3 u_lb D / Re from 1.7 to 3.5 and cuts the low-tau lattice error "
        "that kept the Re=0.5 arm 53 % above the exact Stokes value; density anomaly "
        "1.5 %, within the weakly-compressible budget).",
    )
    args = ap.parse_args()

    out_root = Path(args.out)
    pad_val = float(args.pad)
    if args.smoke:
        cases = [(0.1, 20, 200, 0.01)]
    else:
        res = [float(x) for x in args.Re.split(",") if x.strip()]
        ds = [int(x) for x in args.D.split(",") if x.strip()]
        uls = [float(x) for x in args.u_lb.split(",") if x.strip()]
        # A single --D / --u-lb is broadcast to every Reynolds arm, so that the
        # spec's suggested command "--Re 0.1,0.5 --D 20" is accepted (before this
        # fix the runner aborted with "--Re and --D must have the same length").
        if len(ds) == 1 and len(res) > 1:
            ds = ds * len(res)
        if len(uls) == 1 and len(res) > 1:
            uls = uls * len(res)
        if len(ds) != len(res) or len(uls) != len(res):
            ap.error(
                "--Re, --D and --u-lb must have the same length (or --D/--u-lb may be a single value)"
            )
        cases = [(re, d, args.steps, ul) for re, d, ul in zip(res, ds, uls)]

    results = []
    for re, d, steps, ul in cases:
        tag = f"re{re:g}_d{d}"
        print(f"=== LBM-SPHERE-CREEP-OSEEN {tag} steps={steps} u_lb={ul} ===", flush=True)
        rec = run_case(
            re,
            d,
            steps,
            out_root / tag,
            save_field=args.save_field,
            pad=pad_val,
            mem_variant=args.mem_variant,
            u_lb=ul,
        )
        results.append(rec)
        print(
            f"  domain={rec['domain_lu']} cells={rec['total_cells']:,} "
            f"tau={rec['tau']:.4f} u_lb={rec['u_lb']:.4f} nu_lb={rec['nu_lb']:.4f} "
            f"steps={rec['steps_done']} diverged={rec['diverged']} "
            f"({rec['ms_per_step']:.2f} ms/step, {rec['run_s']:.0f} s)",
            flush=True,
        )
        print(
            f"  Cd_window={rec['got']['Cd_MEM_window_mean']:.5f} "
            f"stability={rec['got']['Cd_MEM_window_stability_pct']:.3f}% "
            f"drift={rec['got']['Cd_MEM_window_drift_pct']:.3f}% "
            f"ref_Oseen={rec['ref']['Cd_Oseen']:.5f} "
            f"ref_Stokes={rec['ref']['Cd_Stokes']:.5f} "
            f"err_Oseen={(rec['got']['Cd_MEM_window_mean'] - rec['ref']['Cd_Oseen']) / rec['ref']['Cd_Oseen'] * 100:+.2f}%",
            flush=True,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / "results.json"
    payload = {
        "benchmark": "LBM-SPHERE-CREEP-OSEEN",
        "anchor": "BENCH-LBM-SPHERE-CREEP-OSEEN",
        "smoke": bool(args.smoke),
        "force_method": "momentum_exchange",
        "mem_variant": results[0]["mem_variant"] if results else "wet_node",
        "u_lb": [r["u_lb_requested"] for r in results] if results else None,
        "cases": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
