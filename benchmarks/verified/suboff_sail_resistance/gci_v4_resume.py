#!/usr/bin/env python3
"""gci_v4 resumable tier runner — checkpointed execution of the FROZEN protocol.

Why this file exists
--------------------
The frozen gci_v4 protocol (``gci_v4_prereg.md``) needs 150*L steps per tier
(L=96/112/128, DTRC anchor Re = 1.16474e7).  On the 702 cluster each job is
capped at 7200 s wall, so one tier is executed as a chain of resumable jobs:
each job runs until its wall budget is exhausted, checkpoints the full
distribution function + step counter + force log, and the next job resumes
bitwise from that checkpoint.  The step loop below is a verbatim replica of
``run.py::run_engine_routed`` (eager route, no compile), so the trajectory is
identical to the frozen driver; only the outer wall-clock envelope differs.

Frozen protocol (identical to gci_v4_run.py — do not tune per tier)
--------------------------------------------------------------------
* geometry    : DARPA SUBOFF parametric bare hull (hull_type="bare_hull")
* Re matching : u_lb = 0.05, nu_lb = u_lb*L/Re_anchor (Re exact by construction)
* domain      : padding (1,4,1,1,1,1); D3Q19 + MRT, no sub-grid model
* steps       : 150*L; forces every 10 steps; friction estimator ``standard``;
                p0 = near_wall; mass correction every 200 steps
* reference   : bare-hull analytic wetted area 0.31576*L_lb^2

Checkpoint layout (``--ckpt-dir``, default artifacts/gci_v4_resume/L{L})
------------------------------------------------------------------------
* ckpt.pt        : {f (cpu), step_count, forces_log, L, steps_total, seed}
* forces.jsonl   : append-only mirror of force samples (recovery aid)
* status.json    : last job's exit state (completed | checkpointed | diverged)

The final per-tier record (same schema as gci_v4_run.py) is written to
``--out`` ONLY when all steps are completed.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(_HERE))

import torch  # noqa: E402

from run import SUBOFF_LENGTH_M, SUBOFF_RADIUS_M, SuboffAppendageEngine  # noqa: E402
from tensorlbm.boundaries3d import far_field_bc_3d  # noqa: E402
from tensorlbm.general_sim import (  # noqa: E402
    CollisionModel,
    ForceMethod,
    GeneralSimConfig,
    GeometryConfig,
    GeometrySource,
    LatticeModel,
    OutputConfig,
    PhysicsConfig,
    SolverConfig,
    WallTreatment,
)
from tensorlbm.lbm_step_correct import lbm_step_correct  # noqa: E402
from tensorlbm.suboff_cad import suboff_analytic_wetted_area  # noqa: E402

# Frozen anchor block — byte-identical values to gci_v4_run.py::ANCHOR
ANCHOR = {
    "case": "DARPA SUBOFF AFF-1 bare hull, tow-tank resistance",
    "source": (
        "H.-L. Liu and T. T. Huang, Summary of DARPA Suboff Experimental Program Data, "
        "CRDKNSWC/HD-1298-11, ADA359226, Table 14, report p.23, DOI 10.21236/ADA359226"
    ),
    "verbatim_row": "| AFF-1 裸艇 | 5.92 / 10.00 / 11.84 / 13.92 / 16.00 / 17.99 | "
                    "87.40 / 242.2 / 332.9 / 451.5 / 576.9 / 697.0 |",
    "V_knots": 5.92,
    "RT_N": 87.40,
    "rho": 1000.0,
    "nu": 1.139e-6,
    "L_max_m": SUBOFF_LENGTH_M,
    "R_max_m": SUBOFF_RADIUS_M,
    "S_wetted_m2": 5.998,
    "kn_to_ms": 0.514444,
}


def anchor_numbers() -> dict:
    V = ANCHOR["V_knots"] * ANCHOR["kn_to_ms"]
    S = ANCHOR["S_wetted_m2"]
    CT = ANCHOR["RT_N"] / (0.5 * ANCHOR["rho"] * V**2 * S)
    Re = V * ANCHOR["L_max_m"] / ANCHOR["nu"]
    return {"V_ms": V, "S_m2": S, "CT": CT, "Re": Re,
            "formula": "CT = RT / (0.5*rho*V^2*S); Re = V*L_max/nu"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def build_engine(L: int, steps: int, device: str, scratch: Path):
    a = anchor_numbers()
    config = GeneralSimConfig(
        name=f"gci_v4_suboff_bare_anchorRe_L{L}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SUBOFF,
            suboff_length=SUBOFF_LENGTH_M,
            suboff_radius=SUBOFF_RADIUS_M,
        ),
        physics=PhysicsConfig(
            density=ANCHOR["rho"],
            viscosity=ANCHOR["nu"],
            inlet_velocity=a["V_ms"],
            reference_length=SUBOFF_LENGTH_M,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.MRT,
            resolution=L,
            domain_padding=(1.0, 4.0, 1.0, 1.0, 1.0, 1.0),
            max_steps=steps,
            warmup_steps=None,
            snapshot_interval=10_000_000,
            force_sample_interval=10,
            device=device,
            wall_treatment=WallTreatment.AUTO,
            force_method=ForceMethod.PRESSURE_FRICTION,
            pressure_extrap="none",
            p0_method="near_wall",
            friction_formula="standard",
            mass_correction=True,
            mass_correction_interval=200,
            smagorinsky_cs=0.05,
        ),
        output=OutputConfig(
            directory=str(scratch),
            formats=[],
            save_macroscopic=False,
            save_forces=True,
        ),
    )
    return SuboffAppendageEngine(config, hull_type="bare_hull")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None, help="default 150*L (frozen)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--wall-budget-s", type=float, default=6600.0,
                    help="stop-and-checkpoint after this many seconds (job cap 7200)")
    ap.add_argument("--out", default=None, help="final record path (written on completion)")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(0)

    L = int(args.resolution)
    steps = int(args.steps) if args.steps else 150 * L
    a = anchor_numbers()

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else _REPO_ROOT / "artifacts" / "gci_v4_resume" / f"L{L}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scratch = ckpt_dir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else _REPO_ROOT / "artifacts" / f"gci_v4_L{L}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_setup = time.time()
    engine = build_engine(L, steps, args.device, scratch)
    setup = engine.setup()
    setup_s = time.time() - t_setup

    u_lb = float(engine.uc.u_lb)
    nu_lb = float(engine.uc.nu_lb)
    tau = float(engine.uc.tau)
    L_lb = float(L)
    R_lb = SUBOFF_RADIUS_M / (SUBOFF_LENGTH_M / L)

    s_analytic = float(suboff_analytic_wetted_area(L_lb))
    s_cyl_proxy = math.pi * (2.0 * R_lb) * L_lb
    dpS_front = 0.5 * u_lb**2 * math.pi * R_lb**2
    rescale = dpS_front / (0.5 * u_lb**2 * s_analytic)
    re_lb = u_lb * L_lb / nu_lb

    print(json.dumps({
        "L": L, "steps": steps, "domain": setup["domain_lu"],
        "cells": setup["total_cells"], "tau": tau, "nu_lb": nu_lb, "u_lb": u_lb,
        "Re_config": setup["Re"], "Re_from_lattice": re_lb,
        "S_analytic_lb2": s_analytic, "S_cyl_proxy_lb2": s_cyl_proxy,
        "obstacle_cells": setup.get("obstacle_cells"),
        "near_wall_cells": setup.get("near_wall_cells"),
        "setup_s": round(setup_s, 2), "threads": torch.get_num_threads(),
    }, indent=1), flush=True)

    # ---- step machinery: verbatim replica of run.py::run_engine_routed (eager)
    sol = engine.config.solver
    collide_fn, collide_kwargs = engine._get_collide_fn()
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=engine._build_bc_config())
    solid = engine.solid if engine.solid is not None else torch.zeros_like(engine.f[0], dtype=torch.bool)

    correct_mass_fn = None
    target_mass = None
    if sol.mass_correction:
        try:
            from tensorlbm.solver3d import correct_mass3d
            correct_mass_fn = correct_mass3d
            target_mass = engine._initial_mass
        except ImportError:
            pass

    dpS = engine._compute_dpS()
    div_check = max(1, int(os.environ.get("TL_ISFINITE_INTERVAL", sol.divergence_check_interval)))
    u_in = u_lb

    def _step(f: torch.Tensor) -> torch.Tensor:
        return lbm_step_correct(f, collide_fn, tau, solid, u_in, far_field_fn, **collide_kwargs)

    # ---- resume
    ckpt_path = ckpt_dir / "ckpt.pt"
    forces_jsonl = ckpt_dir / "forces.jsonl"
    resumed_from = 0
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        engine.f = state["f"].to(args.device)
        engine.step_count = int(state["step_count"])
        engine.forces_log = state["forces_log"]
        resumed_from = engine.step_count
        print(f"[resume] from step {resumed_from} (forces_log n={len(engine.forces_log)})", flush=True)
    else:
        engine.forces_log = []

    def _checkpoint(tag: str) -> None:
        torch.save({
            "f": engine.f.detach().cpu(),
            "step_count": engine.step_count,
            "forces_log": engine.forces_log,
            "L": L, "steps_total": steps, "seed": 0,
        }, ckpt_path)
        with open(ckpt_dir / "status.json", "w") as fh:
            json.dump({"tag": tag, "step_count": engine.step_count,
                       "steps_total": steps, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                      fh, indent=1)
        print(f"[checkpoint] {tag} step={engine.step_count}/{steps}", flush=True)

    t0 = time.time()
    diverged = False
    while engine.step_count < steps:
        step = engine.step_count + 1
        engine.f = _step(engine.f)
        engine.step_count += 1
        if correct_mass_fn is not None and target_mass is not None and step % sol.mass_correction_interval == 0:
            engine.f = correct_mass_fn(engine.f, target_mass)
        if sol.force_sample_interval and step % sol.force_sample_interval == 0:
            engine._sample_forces(dpS, nu_lb)
            if engine.forces_log:
                with open(forces_jsonl, "a") as fh:
                    fh.write(json.dumps(engine.forces_log[-1]) + "\n")
        if step % div_check == 0 and not torch.isfinite(engine.f).all():
            diverged = True
            break
        if time.time() - t0 >= args.wall_budget_s:
            _checkpoint("wall_budget")
            return

    elapsed = time.time() - t0
    if diverged:
        _checkpoint("diverged")
        print(f"DIVERGED at step {engine.step_count}", flush=True)
        return

    # ---- completed: final record (same schema as gci_v4_run.py)
    log = engine.forces_log
    series = [
        {"step": int(e["step"]),
         "ct_p": float(e["cd_pressure"]) * rescale,
         "ct_f": float(e["cd_friction"]) * rescale,
         "ct": float(e["cd_total"]) * rescale}
        for e in log
    ]
    n = len(series)
    if n == 0:
        raise SystemExit("no force samples collected")

    def _win(frac_end: float, width: int) -> list[float]:
        k = int(n * frac_end)
        seg = series[max(0, k - width):k]
        return [s["ct"] for s in seg]

    w_main = _win(1.0, min(1000, n))
    mean_ct = sum(w_main) / len(w_main)
    mean_ct_p = sum(s["ct_p"] for s in series[-len(w_main):]) / len(w_main)
    mean_ct_f = sum(s["ct_f"] for s in series[-len(w_main):]) / len(w_main)
    std_ct = (sum((x - mean_ct) ** 2 for x in w_main) / max(len(w_main) - 1, 1)) ** 0.5

    q3 = [s["ct"] for s in series[-max(2, n // 4):]]
    q2 = ([s["ct"] for s in series[-2 * max(2, n // 4):-max(2, n // 4)]]
          if n >= 3 * max(2, n // 4) else [])
    drift = None
    if q2:
        m3 = sum(q3) / len(q3)
        m2 = sum(q2) / len(q2)
        drift = abs(m3 - m2) / abs(m2) * 100.0 if m2 else None

    err_pct = (mean_ct - a["CT"]) / a["CT"] * 100.0

    record = {
        "tier": L,
        "artifact_kind": "gci_v4_tier_raw",
        "protocol_reference": "gci_v4_prereg.md (frozen before any tier was run)",
        "hull_type": "bare_hull",
        "anchor": {**ANCHOR, **a},
        "setup": {
            "domain_lu": setup["domain_lu"],
            "total_cells": setup["total_cells"],
            "obstacle_cells": setup.get("obstacle_cells"),
            "near_wall_cells": setup.get("near_wall_cells"),
            "domain_padding": [1.0, 4.0, 1.0, 1.0, 1.0, 1.0],
            "lattice": "D3Q19",
            "collision": "mrt",
            "subgrid_model": "none",
            "friction_formula": "standard",
            "p0_method": "near_wall",
            "pressure_extrap": "none",
            "mass_correction_interval": 200,
            "force_sample_interval": 10,
            "steps": engine.step_count,
            "steps_requested": steps,
            "u_lb": u_lb,
            "nu_lb": nu_lb,
            "tau": tau,
            "Re_config": setup["Re"],
            "Re_from_lattice_pair": re_lb,
            "Re_anchor": a["Re"],
            "Re_rel_dev_pct": (re_lb - a["Re"]) / a["Re"] * 100.0,
            "L_cells": L_lb,
            "R_lb": R_lb,
            "L_over_D": SUBOFF_LENGTH_M / (2.0 * SUBOFF_RADIUS_M),
            "S_analytic_lb2": s_analytic,
            "S_cyl_proxy_lb2": s_cyl_proxy,
            "S_analytic_over_proxy": s_analytic / s_cyl_proxy,
            "cells_per_diameter": 2.0 * R_lb,
        },
        "result": {
            "ct": mean_ct,
            "ct_pressure": mean_ct_p,
            "ct_friction": mean_ct_f,
            "ct_std_window": std_ct,
            "ct_err_vs_anchor_pct": err_pct,
            "window_samples": len(w_main),
            "window_drift_pct_q3_vs_q2": drift,
            "last_quarter_mean_ct": sum(q3) / len(q3),
            "prev_quarter_mean_ct": (sum(q2) / len(q2)) if q2 else None,
        },
        "run": {
            "device": args.device,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "elapsed_s_this_job": elapsed,
            "resumed_from_step": resumed_from,
            "compile_mode": "eager",
            "diverged": False,
            "status": "completed",
            "host": platform.node(),
            "python": platform.python_version(),
        },
        "provenance": {
            "script": "benchmarks/verified/suboff_sail_resistance/gci_v4_resume.py",
            "script_sha256": _sha256(Path(__file__)),
            "invocation": f"python3 gci_v4_resume.py --resolution {L} --steps {steps} "
                          f"--device {args.device} --threads {args.threads} "
                          f"--ckpt-dir {ckpt_dir} --wall-budget-s {args.wall_budget_s}",
            "engine": "src/tensorlbm/general_sim.py::GeneralSimEngine (via "
                      "benchmarks/verified/suboff_sail_resistance/run.py::SuboffAppendageEngine)",
            "raw_series": series,
        },
    }
    out_path.write_text(json.dumps(record, indent=1))
    _checkpoint("completed")
    print(f"wrote {out_path}  ct={mean_ct:.6e}  err={err_pct:+.3f}%  drift={drift}", flush=True)


if __name__ == "__main__":
    main()
