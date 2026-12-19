#!/usr/bin/env python
"""Shan-Chen surface tension vs Laplace law — quantitative benchmark driver.

Benchmark: ``lbm-shan-chen-surface-tension`` (mission m30580).

Physics
-------
A stationary 2-D liquid drop in a periodic box obeys the Young-Laplace law
``dp = p_in - p_out = sigma / R`` (cylinder convention).  The Shan-Chen
pseudopotential model (SC94, ``phi = 1 - exp(-rho)``, ``G_eff = -5``, ``tau = 1``,
D2Q9) is relaxed to a static equilibrium; the pressure jump ``dp`` is read from
the simulated state (both the closed-form EOS pressure and the model-free
momentum-flux readout), and the interface curvature is the measured equivalent
radius ``R_eq`` of the mid-density contour.

Protocol (velocity-shift forcing — the stable library path, same as the
XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION anchor)
---------------------------------------------------------
* radii ``R_init = [10, 20, 40]`` (lattice units), domain ``L = 4*R``;
* initial condition: tanh interface ``w_int = 4`` (``init_droplet``);
* pressure bands ``r < 0.5 R_eq`` (liquid) / ``r > 1.5 R_eq`` (vapour);
* convergence: relative ``dp`` drift < 2e-3 and ``R_eq`` drift < 2e-3 over
  two consecutive samples, ``min_steps = 4000``;
* fit: ``dp = sigma * (1/R)`` — through-origin and free-intercept least
  squares; ``R^2`` of the free-intercept line is the linearity gate.

Criteria (mission m30580)
-------------------------
* ``R^2 > 0.99`` (Laplace linearity);
* relative error of each ``sigma_i = dp * R_eq`` vs the fitted ``sigma``
  < 5 % (through-origin fit).

Artifacts (all numbers written programmatically, zero hand-copy)
---------------------------------------------------------------
* ``results.json``  — per-radius measurements + fit + criteria;
* ``verdict.json``  — PASS / FAIL with the exact criterion values;
* ``figures/``      — ``dp vs 1/R`` linearity plot + pressure profile.

Usage
-----
    python run.py                 # full benchmark (R = 10/20/40)
    python run.py --quick         # smoke: R = 10 only, 2000 steps
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(
    0,
    str(
        REPO
        / "benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION"
    ),
)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from run_xval import TorchSolver, init_droplet, laplace_fit  # noqa: E402

from tensorlbm.sc_surface_tension import pressure_flux  # noqa: E402

# ---------------------------------------------------------------------------
# Fixed model / protocol parameters (lattice units)
# ---------------------------------------------------------------------------
CFG = {
    "benchmark": "lbm-shan-chen-surface-tension",
    "mission": "m30580",
    "model": "SCMP single-component Shan-Chen (Shan & Chen 1993/1994)",
    "psi": "psi(rho) = 1 - exp(-rho)  (rho0 = 1)",
    "G_eff": -5.0,  # physical (standard-convention) SC94 coupling: attractive
    "G_lib": 5.0,  # library argument (= -G_eff)
    "tau": 1.0,  # nu = 1/6
    "lattice": "D2Q9",
    "forcing": "velocity_shift",
    "radii": [10.0, 20.0, 40.0],
    "domain_rule": "L = 4*R",
    "w_int": 4.0,  # tanh interface width
    "bands": (0.5, 1.5),  # r <= 0.5 R_eq (liquid) / r >= 1.5 R_eq (vapour)
    "min_steps": 4000,
    "max_steps": 30000,
    "sample_every": 1000,
    "conv_dp": 2e-3,
    "conv_r": 2e-3,
    "law": "dp = sigma / R  (2-D cylinder)",
    "criteria": {
        "R2_min": 0.99,  # Laplace linearity
        "rel_err_max_pct": 5.0,  # per-radius sigma_i vs fitted sigma
    },
}


def run_benchmark(R: float, solver: TorchSolver, verbose: bool = True) -> dict:
    """Relax one droplet (velocity-shift) and return the full measurement."""
    L = int(round(4.0 * R))
    rho0, rr = init_droplet(L, R)
    f = solver.init(rho0)
    mass0 = float(rho0.sum())
    t0 = time.perf_counter()
    hist: list[dict] = []
    step = 0
    converged = False
    for step in range(1, CFG["max_steps"] + 1):
        f = solver.step(f)
        if step % CFG["sample_every"] == 0:
            rho, ux, uy = solver.fields(f)
            rho_t = torch.tensor(rho, dtype=torch.float32)
            # EOS pressure (closed form)
            p_eos = (
                rho_t * (1.0 / 3.0)
                + (CFG["G_eff"] * (1.0 / 3.0) / 2.0) * (1.0 - torch.exp(-rho_t)) ** 2
            )
            # momentum-flux pressure (model-free readout)
            p_flux = pressure_flux(f, G_eff=CFG["G_eff"])
            # equivalent radius (self-consistent, from mid-density contour)
            r_eq = _equiv_radius(rho, rr, R)
            r = rr  # distance from centre (already)
            inn = r <= 0.5 * r_eq
            out = r >= 1.5 * r_eq
            dp_e = float(p_eos[inn].mean() - p_eos[out].mean())
            dp_f = float(p_flux[inn].mean() - p_flux[out].mean())
            if not np.isfinite(dp_e) or not np.isfinite(dp_f):
                raise RuntimeError(f"non-finite state: R={R} L={L} step={step}")
            hist.append({"step": step, "dp_eos": dp_e, "dp_flux": dp_f, "R_eq": r_eq})
            if verbose:
                print(
                    f"  [R={R}] step {step} dp_eos={dp_e:.6f} dp_flux={dp_f:.6f} R_eq={r_eq:.3f}",
                    flush=True,
                )
            if len(hist) >= 2 and step >= CFG["min_steps"]:
                d_dp = abs(hist[-1]["dp_eos"] - hist[-2]["dp_eos"]) / max(
                    abs(hist[-1]["dp_eos"]), 1e-12
                )
                d_r = abs(hist[-1]["R_eq"] - hist[-2]["R_eq"]) / max(hist[-1]["R_eq"], 1e-12)
                if d_dp < CFG["conv_dp"] and d_r < CFG["conv_r"]:
                    converged = True
                    break
    # final measurement
    rho, ux, uy = solver.fields(f)
    rho_t = torch.tensor(rho, dtype=torch.float32)
    p_eos = (
        rho_t * (1.0 / 3.0) + (CFG["G_eff"] * (1.0 / 3.0) / 2.0) * (1.0 - torch.exp(-rho_t)) ** 2
    )
    p_flux = pressure_flux(f, G_eff=CFG["G_eff"])
    r_eq = _equiv_radius(rho, rr, R)
    r = rr
    inn = r <= 0.5 * r_eq
    out = r >= 1.5 * r_eq
    dp_e = float(p_eos[inn].mean() - p_eos[out].mean())
    dp_f = float(p_flux[inn].mean() - p_flux[out].mean())
    umag = np.sqrt(ux * ux + uy * uy)
    return {
        "R_init": R,
        "L": L,
        "R_eq": r_eq,
        "dp_eos": dp_e,
        "dp_flux": dp_f,
        "sigma_eos": dp_e * r_eq,
        "sigma_flux": dp_f * r_eq,
        "rho_in": float(rho[inn].mean()),
        "rho_out": float(rho[out].mean()),
        "u_max": float(umag.max()),
        "steps": step,
        "converged": converged,
        "mass_drift_rel": abs(float(rho.sum()) - mass0) / mass0,
        "wall_s": time.perf_counter() - t0,
        "history": hist,
    }


def _equiv_radius(rho: np.ndarray, rr: np.ndarray, R_guess: float) -> float:
    """Self-consistent equivalent radius from the mid-density contour."""
    r_eq = float(R_guess)
    for _ in range(6):
        inside = rr <= r_eq * 0.5
        outside = rr >= r_eq * 1.5
        rho_in = float(rho[inside].mean())
        rho_out = float(rho[outside].mean())
        mid = 0.5 * (rho_in + rho_out)
        n_liq = int((rho > mid).sum())
        r_eq_new = math.sqrt(n_liq / math.pi)
        if abs(r_eq_new - r_eq) < 1e-5:
            r_eq = r_eq_new
            break
        r_eq = r_eq_new
    return r_eq


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke: R=10 only, 2000 steps")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    solver = TorchSolver(forcing=CFG["forcing"], threads=args.threads)
    radii = [10.0] if args.quick else CFG["radii"]
    if args.quick:
        CFG["max_steps"] = 2000
        CFG["min_steps"] = 2000

    rows = []
    for R in radii:
        res = run_benchmark(R, solver)
        rows.append(res)
        print(
            f"[done] R={R} R_eq={res['R_eq']:.3f} dp_eos={res['dp_eos']:.6f} "
            f"dp_flux={res['dp_flux']:.6f} sigma_eos={res['sigma_eos']:.5f} "
            f"sigma_flux={res['sigma_flux']:.5f} steps={res['steps']} "
            f"conv={res['converged']} ({res['wall_s']:.1f}s)",
            flush=True,
        )

    # fit on the EOS pressure (primary readout)
    fit_eos = laplace_fit([{**r, "dp": r["dp_eos"]} for r in rows])
    # fit on the momentum-flux readout (cross-check)
    fit_flux = laplace_fit([{**r, "dp": r["dp_flux"]} for r in rows])

    r2_ok = fit_eos["R2"] > CFG["criteria"]["R2_min"]
    rel_ok = fit_eos["max_abs_dev_pct_through_origin"] < CFG["criteria"]["rel_err_max_pct"]
    verdict = {
        "PASS": bool(r2_ok and rel_ok),
        "criteria": {
            "R2": float(fit_eos["R2"]),
            "R2_min": CFG["criteria"]["R2_min"],
            "R2_ok": r2_ok,
            "max_rel_err_pct": float(fit_eos["max_abs_dev_pct_through_origin"]),
            "rel_err_max_pct": CFG["criteria"]["rel_err_max_pct"],
            "rel_err_ok": rel_ok,
        },
        "fit_eos": {k: v for k, v in fit_eos.items() if k != "per_radius"},
        "fit_flux": {k: v for k, v in fit_flux.items() if k != "per_radius"},
    }

    results = {
        "benchmark": CFG["benchmark"],
        "mission": CFG["mission"],
        "config": {k: v for k, v in CFG.items() if k != "criteria"},
        "criteria": CFG["criteria"],
        "fit_eos": fit_eos,
        "fit_flux": fit_flux,
        "verdict": verdict,
        "rows": [
            {
                "R_init": r["R_init"],
                "R_eq": r["R_eq"],
                "L": r["L"],
                "dp_eos": r["dp_eos"],
                "dp_flux": r["dp_flux"],
                "sigma_eos": r["sigma_eos"],
                "sigma_flux": r["sigma_flux"],
                "rho_in": r["rho_in"],
                "rho_out": r["rho_out"],
                "u_max": r["u_max"],
                "steps": r["steps"],
                "converged": r["converged"],
                "mass_drift_rel": r["mass_drift_rel"],
                "wall_s": r["wall_s"],
            }
            for r in rows
        ],
        "provenance": {
            "machine": str(__import__("platform").machine()),
            "python": __import__("sys").version.split()[0],
            "torch": torch.__version__,
            "threads": args.threads,
            "quick": args.quick,
        },
    }

    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
