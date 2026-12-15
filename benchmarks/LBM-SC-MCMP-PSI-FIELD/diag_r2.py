#!/usr/bin/env python3
"""R2 diagnostic runner for benchmark LBM-SC-MCMP-PSI-FIELD (m32306).

Round-1 (m32290) established an honest FAIL with three root causes:
  (1) the spec reference ``psi_profile_L2_err = 0.0`` ("Palabos reference
      psi_exp profiles", m18359 audit) is a *placeholder* -- the Palabos side
      was never executed, the values are hand-typed (m18359 D1);
  (2) the two-component Shan-Chen (MCMP) model separates by **composition**
      (rho1 vs rho2), not by **total density** -- so the benchmark's
      ``psi = rho_tot`` can never form the 5.0/1.0 step the reference demands;
  (3) the spec case (interface_width=16) relaxes to a nearly-uniform total
      density at G_12=-1.2.

This round (R2) re-runs the *full* spec case (100000 steps, the R1 only ran
10000) and adds a compositional-field diagnostic + a G sweep, to give the
verdict a complete evidence base:

  * spec case   : G_12=-1.2, w=16, 128x128, 100000 steps  (the spec config)
  * narrow case : G_12=-1.2, w=2,  128x128, 100000 steps  (compositional sep)
  * G sweep     : G_12=-1.2/-1.5/-2.0/-2.5/-3.0, w=2, 96x96, 8000 steps

All numbers are written to ``diag_r2_results.json`` (zero hand-typing).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

torch.set_grad_enabled(False)

from tensorlbm.mcmp_verification import simulate_static_droplet  # noqa: E402

CS2 = 1.0 / 3.0
RHO_L_REF = 5.0
RHO_V_REF = 1.0
RATIO_REF = RHO_L_REF / RHO_V_REF


def make_ic(rhoL: float, rhoV: float, eps: float = 0.1) -> dict:
    """Broken-symmetry IC (droplet=comp1-rich, bath=comp2-rich)."""
    return {
        "rho1_in": rhoL - eps,
        "rho2_in": eps,
        "rho1_out": eps,
        "rho2_out": rhoV - eps,
    }


def box_means(rho1, rho2, n, box=4):
    """Centre-box and corner-box means (liquid/gas proxies)."""
    c = n // 2
    r1_in = float(rho1[c - box : c + box, c - box : c + box].mean())
    r1_out = float(rho1[0:box, 0:box].mean())
    r2_in = float(rho2[c - box : c + box, c - box : c + box].mean())
    r2_out = float(rho2[0:box, 0:box].mean())
    return r1_in, r1_out, r2_in, r2_out


def run_one(
    G_12: float,
    n: int,
    radius_init: float,
    ic: dict,
    steps: int,
    w: float,
    device: torch.device,
    tag: str,
) -> dict:
    """Run one MCMP droplet and return the full metric set."""
    t0 = time.perf_counter()
    r = simulate_static_droplet(
        G_12=G_12, n=n, radius_init=radius_init,
        rho1_in=ic["rho1_in"], rho2_in=ic["rho2_in"],
        rho1_out=ic["rho1_out"], rho2_out=ic["rho2_out"],
        steps=steps, tau1=1.0, tau2=1.0,
        u_eq="mixture", interface_width=w,
        stop_tol=1e-2, check_every=500, device=device,
    )
    dt = time.perf_counter() - t0
    rho1, rho2 = r["rho1"], r["rho2"]
    rho_tot = rho1 + rho2
    ux, uy = r["ux"], r["uy"]

    r1_in, r1_out, r2_in, r2_out = box_means(rho1, rho2, n)
    rt_in = r1_in + r2_in
    rt_out = r1_out + r2_out

    # psi = rho_tot (the benchmark's round-1 quantity) vs the spec's 5.0/1.0 step
    yy, xx = torch.meshgrid(
        torch.arange(n, dtype=torch.float32, device=device),
        torch.arange(n, dtype=torch.float32, device=device), indexing="ij")
    centre = (n - 1) / 2.0
    rr = torch.sqrt((xx - centre) ** 2 + (yy - centre) ** 2)
    psi_analytic = torch.where(
        rr <= radius_init,
        torch.tensor(RHO_L_REF, device=device),
        torch.tensor(RHO_V_REF, device=device),
    )
    psi_l2 = float(torch.sqrt(torch.mean((rho_tot - psi_analytic) ** 2)).item())
    psi_rel = psi_l2 / RHO_L_REF

    # psi = rho1 (compositional) vs the *measured* coexistence step
    r1_analytic = torch.where(
        rr <= radius_init,
        torch.tensor(r1_in, device=device),
        torch.tensor(r1_out, device=device),
    )
    r1_l2 = float(torch.sqrt(torch.mean((rho1 - r1_analytic) ** 2)).item())
    r1_rel = r1_l2 / max(r1_in, 1e-12)

    return {
        "tag": tag,
        "G_12": G_12,
        "n": n,
        "w": w,
        "steps": r.get("step", steps),
        "converged": bool(r.get("converged", False)),
        "dt_s": dt,
        "rho1_in": r1_in, "rho1_out": r1_out,
        "rho2_in": r2_in, "rho2_out": r2_out,
        "rho_tot_in": rt_in, "rho_tot_out": rt_out,
        "rho_tot_ratio": rt_in / rt_out if rt_out > 0 else float("nan"),
        "comp_contrast": r1_in - r1_out,
        "comp_ratio": r1_in / max(r1_out, 1e-12),
        "psi_tot_L2": psi_l2, "psi_tot_rel": psi_rel,
        "psi_r1_L2": r1_l2, "psi_r1_rel": r1_rel,
        "max_u": float(torch.sqrt(ux**2 + uy**2).max().item()),
        "rho_tot_std": float(rho_tot.std().item()),
        "rho1_std": float(rho1.std().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--mode", default="all", choices=["all", "spec", "narrow", "sweep"])
    ap.add_argument("--steps", type=int, default=None, help="override max steps")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ic = make_ic(RHO_L_REF, RHO_V_REF)
    runs = []

    if args.mode in ("all", "spec"):
        st = args.steps or 100000
        print(f"  [spec] G_12=-1.2 w=16 128x128 {st} ...", flush=True)
        runs.append(run_one(-1.2, 128, 20.0, ic, st, 16.0, device, "spec_w16"))

    if args.mode in ("all", "narrow"):
        st = args.steps or 100000
        print(f"  [narrow] G_12=-1.2 w=2 128x128 {st} ...", flush=True)
        runs.append(run_one(-1.2, 128, 20.0, ic, st, 2.0, device, "narrow_w2"))

    if args.mode in ("all", "sweep"):
        for G in (-1.2, -1.5, -2.0, -2.5, -3.0):
            print(f"  [sweep] G_12={G} w=2 96x96 8000 ...", flush=True)
            runs.append(run_one(G, 96, 20.0, ic, 8000, 2.0, device, f"sweep_G{G}"))

    results = {
        "benchmark": "LBM-SC-MCMP-PSI-FIELD",
        "round": 2,
        "mission_id": 32306,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "device": args.device, "threads": args.threads,
            "ic": ic, "u_eq": "mixture", "tau": 1.0,
        },
        "reference": {
            "spec_psi_tot_L2": 0.0,
            "spec_rhoL": RHO_L_REF, "spec_rhoV": RHO_V_REF,
            "spec_ratio": RATIO_REF,
            "source": "spec (G=1.2, rhoL=5.0, rhoV=1.0); m18359 D1 = placeholder (Palabos never run)",
        },
        "runs": runs,
    }
    (out / "diag_r2_results.json").write_text(json.dumps(results, indent=2))
    print(f"  wrote {out / 'diag_r2_results.json'}")
    for r in runs:
        print(
            f"  {r['tag']:12s} G={r['G_12']:5.2f} rho1 {r['rho1_in']:.4f}/{r['rho1_out']:.4f} "
            f"rho_tot {r['rho_tot_in']:.4f}/{r['rho_tot_out']:.4f} ratio={r['rho_tot_ratio']:.3f} "
            f"psi_tot_rel={r['psi_tot_rel']:.4f} psi_r1_rel={r['psi_r1_rel']:.4f} "
            f"steps={r['steps']} conv={r['converged']}"
        )


if __name__ == "__main__":
    main()
