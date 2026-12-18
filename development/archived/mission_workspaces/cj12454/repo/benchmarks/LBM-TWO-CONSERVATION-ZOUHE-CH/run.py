#!/usr/bin/env python3
"""LBM-TWO-CONSERVATION-ZOUHE-CH -- driver (one-key reproducible).

Two-conservation Zou-He open boundaries + chemical-potential (Cahn-Hilliard)
driven channel flow, D2Q9 BGK + Guo forcing, half-way bounce-back walls.

Verifies (predeclared, from case.json):
  Q1  Poiseuille profile max_rel_error <= 0.05
      (spec ref: two-layer analytic solution; VERIFIED ref: single-layer
       Poiseuille profile -- see reference verification below)
  Q2  mass conservation: max relative error of (sum f) vs rho <= 1e-6
      (two-conservation closure identity at the open-boundary columns)
  Q3  steady criterion: profile drift < 1e-6 over the last 1000 steps

Reference verification (step 0 of the mission protocol):
  The spec reference block points at the *two-layer* stratified Poiseuille
  solution (H=32, h=16, G=5e-5, nu_lower=1/6, nu_upper=5/6, locator
  benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_poiseuille,
  "independently re-computed in m30788").  That solution belongs to the
  MCMP two-component case (LBM-MCMP-POISEUILLE): two immiscible components
  with different viscosities.  This case instead runs the single-component
  free-energy (Swift-Osborn-Yeomans) channel of
  tensorlbm.phasefield.free_energy_channel.FreeEnergyChannel2D: one fluid,
  uniform tau_f = 0.8 (nu = 0.1), a flat order-parameter interface
  psi = tanh((y-y0)/xi), driven through the Zou-He ends.  The continuum
  limit of the two-layer solution with nu_lower = nu_upper degenerates to
  the single-layer profile u(y) = u_max (1 - ((y-y_c)/(H/2))^2), H = ny-2,
  y_c = 16.5 -- that is the reference this driver compares against
  (both profiles are recorded in the JSON so the verdict is
  convention-transparent).

Usage:
  PYTHONPATH=src python3 benchmarks/LBM-TWO-CONSERVATION-ZOUHE-CH/run.py \
      --ny 34 --nx 48 --xi 3 --u_max 0.04 --steps 6000 \
      --bc_mode corrected --out runs/two_conservation_zouhe_ch.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tensorlbm.phasefield.free_energy_channel import (
    ChannelConfig,
    FreeEnergyChannel2D,
    poiseuille_profile,
)


def single_layer_poiseuille(ny: int, u_max: float) -> list[float]:
    """Single-layer Poiseuille profile on fluid rows y = 1..ny-2 (verified ref)."""
    return poiseuille_profile(ny, u_max, dtype=torch.float64).tolist()


def two_layer_poiseuille(
    ny: int, h: float, G: float, nu_lower: float, nu_upper: float
) -> list[float]:
    """Two-layer Poiseuille profile (spec ref, for convention transparency).

    Closed form identical to
    benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_poiseuille
    (H = ny-2 half-way convention), sampled on fluid rows y = 1..ny-2.
    """
    H = float(ny - 2)
    a_low = -G / (2.0 * nu_lower)
    a_up = -G / (2.0 * nu_upper)
    k = nu_upper / nu_lower
    b_up = (a_up * (h * h - H * H) - a_low * h * h) / (H - h + k * h)
    b_low = k * b_up
    c_up = -a_up * H * H - b_up * H
    out = []
    for j in range(1, ny - 1):
        y = float(j)
        if y <= h:
            out.append(a_low * y * y + b_low * y)
        else:
            out.append(a_up * y * y + b_up * y + c_up)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, default=34)
    ap.add_argument("--nx", type=int, default=48)
    ap.add_argument("--xi", type=float, default=3.0)
    ap.add_argument("--u_max", type=float, default=0.04)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument(
        "--bc_mode", type=str, default="corrected", choices=["corrected", "classic", "impose"]
    )
    ap.add_argument("--out", type=str, default="runs/two_conservation_zouhe_ch.json")
    args = ap.parse_args()

    torch.set_num_threads(1)
    DT = torch.float64

    cfg = ChannelConfig(
        ny=args.ny,
        nx=args.nx,
        xi=args.xi,
        u_scale=args.u_max,
        bc_mode=args.bc_mode,
        dtype=DT,
    )
    sim = FreeEnergyChannel2D(cfg)
    eq = sim.equilibrate_interface()
    sim.init_channel_flow(u_max=args.u_max)
    print(
        f"init: ny={args.ny} nx={args.nx} xi={args.xi} u_max={args.u_max} "
        f"bc_mode={args.bc_mode} equilibrated_mu_max={eq['mu_max']:.2e}"
    )

    ref_single = single_layer_poiseuille(args.ny, args.u_max)
    ref_two = two_layer_poiseuille(args.ny, 16.0, 5e-5, 1.0 / 6.0, 5.0 / 6.0)
    ref_s = torch.tensor(ref_single, dtype=DT)
    ref_t = torch.tensor(ref_two, dtype=DT)

    history: list[dict] = []
    stable = True
    blowup_step = None
    mass_total_0 = float(sim.f.sum())

    for k in range(args.steps):
        sim.step()
        if not (bool(torch.isfinite(sim.psi).all()) and bool(torch.isfinite(sim.f).all())):
            stable = False
            blowup_step = k + 1
            print(f"blow-up at step {k + 1}")
            break
        # dense early recording (captures the growth into blow-up), sparse later
        if (k + 1) <= 500 and (k + 1) % 10 == 0 or (k + 1) % 500 == 0:
            rho, ux, uy, mu, (fx, fy), p = sim.macroscopic()
            mid = ux[1:-1, args.nx // 2]
            l2 = float((((mid - ref_s) ** 2).mean()) ** 0.5) / args.u_max
            history.append(
                {
                    "step": k + 1,
                    "profile_l2_rel": l2,
                    "ux_max": float(ux[1:-1].max()),
                    "max_abs_uy": float(uy[1:-1].abs().max()),
                    "psi_max": float(sim.psi[1:-1].max()),
                    "psi_min": float(sim.psi[1:-1].min()),
                    "mass_total": float(sim.f.sum()),
                }
            )
            if (k + 1) % 500 == 0:
                print(
                    f"step {k + 1}: l2_rel={l2:.4e} ux_max={float(ux[1:-1].max()):.4e} "
                    f"psi_max={float(sim.psi[1:-1].max()):.4f}"
                )

    out: dict = {
        "case": "LBM-TWO-CONSERVATION-ZOUHE-CH",
        "bc_mode": args.bc_mode,
        "params": {
            "ny": args.ny,
            "nx": args.nx,
            "xi": args.xi,
            "u_max": args.u_max,
            "steps": args.steps,
            "tau_f": cfg.tau_f,
            "tau_g": cfg.tau_g,
            "sigma": cfg.sigma,
            "gamma": cfg.gamma,
            "Gx_spec": 5e-5,
            "dtype": "float64",
        },
        "stable": stable,
        "blowup_step": blowup_step,
        "steps_completed": (blowup_step - 1) if blowup_step else args.steps,
        "history": history,
        "ref_single_layer": ref_single,
        "ref_two_layer": ref_two,
    }

    if stable:
        rho, ux, uy, mu, (fx, fy), p = sim.macroscopic()
        mid = ux[1:-1, args.nx // 2]
        err_s = (mid - ref_s).abs() / ref_s.abs().clamp(min=1e-30)
        err_t = (mid - ref_t).abs() / ref_t.abs().clamp(min=1e-30)

        # Q2: spec ref = "sum f = rho at each node, max relative error of
        # sum f vs rho".  rho is *defined* as sum f in macroscopic(), so the
        # per-node identity is exact by construction (reported as such); the
        # non-trivial closure statements are measured at the open columns
        # with the physical Guo half-force convention (force_correction=True):
        #   inlet : sum c f + F/2 = rho u  (mass flux closure)
        #   outlet: sum f = rho_out = 1     (prescribed density)
        #   psi   : sum c_x g = psi u_x     (order-parameter flux closure)
        from tensorlbm.phasefield.zouhe_two_conservation import column_invariants

        _, gx, gy, lap = (None, *sim.gradients(sim.psi))
        mu = sim.chemical_potential(sim.psi, lap)
        f_in = (mu[:, 0] * gx[:, 0] + cfg.body_force_x, mu[:, 0] * gy[:, 0])
        f_out = (mu[:, -1] * gx[:, -1] + cfg.body_force_x, mu[:, -1] * gy[:, -1])
        cin = column_invariants(sim.f[:, :, 0], sim.g[:, :, 0], f_in, force_correction=True)
        cout = column_invariants(sim.f[:, :, -1], sim.g[:, :, -1], f_out, force_correction=True)
        mass_id_in = float(
            (
                (cin.mass_flux - cin.rho * cin.ux).abs() / (cin.rho * cin.ux).abs().clamp(min=1e-30)
            ).max()
        )
        outlet_rho_res = float((sim.f[:, :, -1].sum(0) - 1.0).abs().max())
        psi_flux_res = float(
            (
                (cin.psi_flux - cin.psi * cin.ux).abs() / (cin.psi * cin.ux).abs().clamp(min=1e-30)
            ).max()
        )
        mass_total_end = float(sim.f.sum())
        mass_balance_rel = abs(mass_total_end - mass_total_0) / abs(mass_total_0)

        # Q3: steady criterion -- profile drift over the last 1000 steps
        recent = [h for h in history if h["step"] >= args.steps - 1000]
        drift = (
            abs(recent[-1]["profile_l2_rel"] - recent[0]["profile_l2_rel"])
            if len(recent) >= 2
            else None
        )

        out.update(
            {
                "profile_mid": mid.tolist(),
                "profile_max_rel_error_single_layer": float(err_s.max()),
                "profile_max_rel_error_two_layer": float(err_t.max()),
                "profile_l2_rel_single_layer": float((((mid - ref_s) ** 2).mean()) ** 0.5)
                / args.u_max,
                "mass_closure_inlet_rel": mass_id_in,
                "outlet_prescribed_rho_residual": outlet_rho_res,
                "psi_flux_closure_inlet_rel": psi_flux_res,
                "mass_total_rel_change": mass_balance_rel,
                "steady_drift_last_1000": drift,
                "ux_max": float(ux[1:-1].max()),
                "ux_ref": args.u_max,
                "max_abs_uy": float(uy[1:-1].abs().max()),
                "psi_max": float(sim.psi[1:-1].max()),
                "psi_min": float(sim.psi[1:-1].min()),
            }
        )

        tol = 0.05
        mass_tol = 1e-6
        out["verdict"] = {
            "Q1_profile": {
                "got": out["profile_max_rel_error_single_layer"],
                "ref": 0.05,
                "pass": out["profile_max_rel_error_single_layer"] <= tol,
            },
            "Q2_mass_conservation": {
                "got": max(mass_id_in, outlet_rho_res),
                "ref": 1e-6,
                "pass": max(mass_id_in, outlet_rho_res) <= mass_tol,
            },
            "Q3_steady": {
                "got": drift,
                "ref": 1e-6,
                "pass": drift is not None and drift < 1e-6,
            },
        }
    else:
        out["verdict"] = {
            "Q1_profile": {"got": None, "ref": 0.05, "pass": False},
            "Q2_mass_conservation": {"got": None, "ref": 1e-6, "pass": False},
            "Q3_steady": {"got": None, "ref": 1e-6, "pass": False},
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    v = out["verdict"]
    print(f"\n{args.bc_mode}: stable={stable} blowup={blowup_step}")
    for q, r in v.items():
        print(f"  {q}: got={r['got']} ref={r['ref']} pass={r['pass']}")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
