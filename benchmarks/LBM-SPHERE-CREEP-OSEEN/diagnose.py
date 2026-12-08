#!/usr/bin/env python3
"""LBM-SPHERE-CREEP-OSEEN — diagnosis of the creeping-flow drag collapse (R1).

Two modes:

``--mode single`` (default)
    Run one case and compare every momentum-exchange (MEM) estimator
    implemented in :mod:`tensorlbm.momentum_exchange` against an independent
    **control-volume / ledger** force computed from the macroscopic field and
    against the analytic Stokes drag ``F = 6 pi mu R U``.  The ledger force is
    independent of the MEM family, so it separates "the flow field is wrong"
    from "the force estimator is wrong".

``--mode matrix``
    The controlled study that identifies the root cause (D = 8, 1200 steps,
    everything else at the spec values):

    A. ``u_lb`` sweep at fixed Re -- the creep-flow drag needs a density
       anomaly ``d(rho)/rho = 12 u_lb^2 / Re`` (from ``-grad p = nu laplacian u``
       with ``p = rho cs^2`` and ``nu = u_lb D / Re``).  At the spec's
       ``u_lb = 0.05`` that anomaly is 30 % at Re = 0.1 -- 40x the
       weakly-compressible scale ``Ma^2`` -- and the drag collapses.
    B. ``pad`` (domain size) sweep at fixed Re -- separates the confinement
       effect from the compressibility effect.
    C. estimator comparison at every point.

All numbers are written to a JSON file (zero hand-copy source for the report).

Usage::

    PYTHONPATH=src python benchmarks/LBM-SPHERE-CREEP-OSEEN/diagnose.py \
        --mode matrix --D 8 --steps 1200 --out benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorlbm.d3q19 import macroscopic3d  # noqa: E402
from tensorlbm.drag_pressure import get_near_wall_3d  # noqa: E402
from tensorlbm.momentum_exchange import (  # noqa: E402
    momentum_exchange_background_subtracted,
    momentum_exchange_galilean,
    momentum_exchange_pair,
    momentum_exchange_standard,
    momentum_exchange_wet_node,
)

from run import build_config  # noqa: E402

FACE_LINKS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def momentum_flux_tensor(f):
    """Full LBM momentum-flux (second-order moment) tensor ``Pi_ab``.

    ``Pi = sum_q c_q c_q f_q`` -- the *complete* stress tensor (equilibrium +
    non-equilibrium).  In the creeping-flow regime the non-equilibrium part is
    the same order as the pressure anomaly, so a ledger built from
    ``p = rho cs^2`` alone is systematically wrong; the full moment is the
    quantity that carries the momentum through a control surface.
    """
    from tensorlbm.d3q19 import C

    c = C.to(f.device).float()
    q = f.shape[0]
    pi = [[torch.zeros_like(f[0]) for _ in range(3)] for _ in range(3)]
    for i in range(q):
        ci = c[i]
        for a in range(3):
            for b in range(3):
                pi[a][b] += float(ci[a].item()) * float(ci[b].item()) * f[i]
    return pi


def control_volume_force(rho, ux, uy, uz, solid, margin, pi=None):
    """Net momentum flux through a box control surface around the sphere.

    ``F_x = SUM_faces INT [ (Pi . n)_x + rho u_x (u.n) ] dA`` with the full
    momentum-flux tensor ``Pi``.  Independent of the MEM family.
    """
    nz, ny, nx = solid.shape
    idx = solid.nonzero()
    if idx.numel() == 0:
        return 0.0, 0.0, 0.0
    z0, z1 = int(idx[:, 0].min()), int(idx[:, 0].max())
    y0, y1 = int(idx[:, 1].min()), int(idx[:, 1].max())
    x0, x1 = int(idx[:, 2].min()), int(idx[:, 2].max())
    z0, z1 = max(z0 - margin, 0), min(z1 + margin + 1, nz)
    y0, y1 = max(y0 - margin, 0), min(y1 + margin + 1, ny)
    x0, x1 = max(x0 - margin, 0), min(x1 + margin + 1, nx)

    fx = fy = fz = 0.0
    for axis, (lo, hi) in enumerate(((z0, z1), (y0, y1), (x0, x1))):
        for k in (lo, hi):
            sl = [slice(None), slice(None), slice(None)]
            sl[axis] = slice(k, k + 1)
            sl = tuple(sl)
            r = rho[sl]
            u = [ux[sl], uy[sl], uz[sl]]
            s = -1.0 if k == lo else 1.0
            n = [0.0, 0.0, 0.0]
            n[axis] = s
            un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2]
            conv = float((r * u[0] * un).sum().item())
            # (Pi . n)_x with the full momentum-flux tensor
            pres = 0.0
            for a in range(3):
                if n[a] == 0.0:
                    continue
                pres += n[a] * float(pi[0][a][sl].sum().item())
            if axis == 0:
                fz += s * conv + pres
            elif axis == 1:
                fy += s * conv + pres
            else:
                fx += s * conv + pres
    return fx, fy, fz


def _run_engine(re, d_cells, steps, pad, u_lb, mem_variant, out_dir):
    """Build + run the engine with an explicit lattice velocity."""
    import tensorlbm.general_sim as gs

    cfg = build_config(re, d_cells, steps, Path(out_dir), pad=pad, mem_variant=mem_variant, u_lb=u_lb)
    engine = gs.GeneralSimEngine(cfg)
    info = engine.setup()
    t0 = time.time()
    engine.run(steps=steps)
    return engine, info, time.time() - t0


def measure(engine, info, re, d_cells, u_lb, cv_margin=4):
    """All estimators + the control-volume force at the final state."""
    f = engine.f
    solid = engine.solid
    near = get_near_wall_3d(solid)
    dpS = 0.5 * u_lb**2 * math.pi * (d_cells / 2.0) ** 2
    tau = info["tau"]
    est = {
        "standard": momentum_exchange_standard(f, solid, near),
        "wet_node": momentum_exchange_wet_node(f, solid, near),
        "bg_sub": momentum_exchange_background_subtracted(
            f, solid, near, rho0=1.0, u0=(info["u_lb"], 0.0, 0.0)
        ),
        "pair": momentum_exchange_pair(f, solid, near),
        "galilean": momentum_exchange_galilean(f, solid, near, tau),
    }
    rho, ux, uy, uz = macroscopic3d(f)
    pi = momentum_flux_tensor(f)
    cv = control_volume_force(rho, ux, uy, uz, solid, cv_margin, pi=pi)
    out = {
        "Re": re,
        "D": d_cells,
        "u_lb": u_lb,
        "nu_lb": info["nu_lb"],
        "tau": info["tau"],
        "Ma": info["Ma"],
        "domain_lu": list(info["domain_lu"]),
        "pad_D": info["domain_lu"][1] / d_cells - 1.0,
        "dpS": dpS,
        "Cd_Stokes": 24.0 / re,
        "Cd_Oseen": 24.0 / re * (1.0 + 3.0 * re / 8.0),
        "drho": float(rho.max() - rho.min()),
        "drho_required": 12.0 * u_lb**2 / re,
        "F_control_volume": cv[0],
        "Cd_control_volume": cv[0] / dpS,
    }
    for name, (fx, _fy, _fz) in est.items():
        out[f"Cd_{name}"] = fx / dpS
        out[f"F_{name}"] = fx
    cd_log = [e.get("cd_mem") for e in engine.forces_log]
    out["cd_history"] = cd_log
    out["n_samples"] = len(cd_log)
    return out


def mode_single(args):
    engine, info, _dt = _run_engine(
        args.Re, args.D, args.steps, args.pad, args.u_lb, args.mem_variant, args.tmp
    )
    rec = measure(engine, info, args.Re, args.D, args.u_lb)
    print(json.dumps({k: v for k, v in rec.items() if k != "cd_history"}, indent=2))
    if args.out:
        p = Path(args.out) / "diagnose_single.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=2) + "\n")
        print(f"-> {p}")
    return 0


def mode_matrix(args):
    rows = []
    plan = []
    # A. u_lb sweep at fixed Re (D = 8, pad = 1.5) -- the compressibility law
    for u_lb in (0.05, 0.02, 0.01, 0.005, 0.0025):
        plan.append(("A_u_lb_sweep", dict(re=0.1, pad=1.5, u_lb=u_lb)))
    # B. pad (domain) sweep at fixed Re -- the confinement effect
    for pad in (1.5, 2.0, 3.0):
        plan.append(("B_pad_sweep", dict(re=0.1, pad=pad, u_lb=0.01)))
        plan.append(("B_pad_sweep", dict(re=0.5, pad=pad, u_lb=0.01)))
    # C. the scored arms (pre-fix and fixed lattice velocity)
    for re in (0.1, 0.5):
        for u_lb in (0.05, 0.01):
            plan.append(("C_scored_arms", dict(re=re, pad=1.5, u_lb=u_lb)))
    for group, kw in plan:
        engine, info, dt = _run_engine(
            kw["re"], args.D, args.steps, kw["pad"], kw["u_lb"], "all", args.tmp
        )
        rec = measure(engine, info, kw["re"], args.D, kw["u_lb"])
        rec["group"] = group
        rec["wall_s"] = round(dt, 1)
        rows.append(rec)
        print(
            f"{group:16s} Re={kw['re']:<4} u_lb={kw['u_lb']:<7} pad={kw['pad']:<4} "
            f"domain={rec['domain_lu']} tau={rec['tau']:6.2f} drho={rec['drho']:.4f} "
            f"(req {rec['drho_required']:.4f}) "
            f"std={rec['Cd_standard']:8.2f} wet={rec['Cd_wet_node']:8.2f} "
            f"pair={rec['Cd_pair']:8.2f} cv={rec['Cd_control_volume']:8.2f} "
            f"| Stokes={rec['Cd_Stokes']:7.1f} Oseen={rec['Cd_Oseen']:7.1f}",
            flush=True,
        )
    if args.out:
        p = Path(args.out) / "diagnose_matrix.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"-> {p}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="single", choices=["single", "matrix"])
    ap.add_argument("--Re", default=0.1, type=float)
    ap.add_argument("--D", default=8, type=int)
    ap.add_argument("--steps", default=1200, type=int)
    ap.add_argument("--pad", default=1.5, type=float)
    ap.add_argument("--u-lb", default=0.01, type=float)
    ap.add_argument("--mem-variant", default="wet_node")
    ap.add_argument("--tmp", default="/tmp/lbm_creep_diag")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.mode == "single":
        return mode_single(args)
    return mode_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
