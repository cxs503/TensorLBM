#!/usr/bin/env python3
"""Capillary rise benchmark: Jurin's law equilibrium height.

Verifies that the CAC free-energy LBM reproduces Jurin's law:
    h_eq = 2 * sigma * cos(theta) / (drho * g * r)
with theta=0 -> h_eq = 2*sigma/(drho*g*r).

Solver: D2Q9 conservative Allen-Cahn (CAC) phase-field LBM
(:mod:`tensorlbm.cac_lbm2d`), the D2Q9 cross-section explicitly allowed by
the case spec ("lattice": "D3Q19 (or D2Q9 cross-section)").

Geometry: a vertical channel (the tube) of width ``d = r`` standing in a
liquid pool (the reservoir).  The channel walls do NOT reach the top plate,
so the gas displaced by the rising column escapes over the wall tops into
the headspace (the "open top" of the case spec).  The rise is measured as
    h = y_meniscus(channel) - y_meniscus(reservoir).

Wetting: ``wall_phi_policy="contact"`` with ``contact_angle_deg=theta`` and
the mass-conserving ``wall_contact_closure="no_flux"`` (the geometric
Young-condition ghost enters the chemical-potential stencil only; the
populations reflect at each fluid-solid link).  This replaces the 3D
``wall_phi_policy="freeze"`` route, which pins the ghost phase field to the
initial interface and acts as a standing mass source once gravity moves the
interface (divergence measured in round 1, m33275).

Usage:
    python benchmarks/LBM-CAPILLARY-RISE-JURIN/run.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import torch

# Ensure the worktree src is on sys.path
WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE / "src"))

from tensorlbm import cac_lbm2d as cac  # noqa: E402
from tensorlbm.wetting import metrics as M  # noqa: E402


def build_geometry(shape, gap, baffle, pool, headspace, immersion, thickness=2):
    """Baffle-in-pool geometry: channel of width ``gap`` between two vertical
    baffles of thickness ``baffle``, standing in a pool of depth ``pool``.
    The baffles start ``immersion`` rows below the pool surface and end
    ``headspace`` rows below the top plate, so the displaced gas escapes over
    the baffle tops (open-top equivalent)."""
    ny, nx = shape
    x_c = nx // 2
    x_left = x_c - gap // 2 - baffle
    x_right = x_c + (gap - gap // 2)
    baffle_bottom = pool - immersion
    baffle_top = ny - thickness - headspace
    mask = cac.solid_plate(shape, thickness, "bottom") | cac.solid_plate(shape, thickness, "top")
    mask[baffle_bottom:baffle_top, x_left : x_left + baffle] = True
    mask[baffle_bottom:baffle_top, x_right : x_right + baffle] = True
    return mask, x_left, x_right, baffle_top


def run_capillary_rise(
    r: float = 8.0,
    sigma: float = 0.02,
    g: float = 1e-4,
    rho_l: float = 1.05,
    rho_g: float = 0.05,
    mu_l: float = 0.01,
    mu_g: float = 0.005,
    width: float = 4.0,
    mobility: float = 0.05,
    theta_deg: float = 0.0,
    ny: int = 128,
    nx: int = 64,
    baffle: int = 2,
    pool: int = 20,
    headspace: int = 8,
    immersion: int = 8,
    n_steps: int = 20000,
    sample_every: int = 200,
    device: str = "cpu",
    dtype: str = "float64",
    out_dir: str | None = None,
) -> dict:
    """Run the 2D CAC capillary-rise simulation and return the equilibrium
    rise height (channel meniscus minus reservoir meniscus)."""
    shape = (ny, nx)
    dt = torch.float64 if dtype == "float64" else torch.float32
    dev = torch.device(device)
    gap = int(round(r))  # 2D plate spacing = the case radius r

    mask, x_left, x_right, baffle_top = build_geometry(
        shape, gap, baffle, pool, headspace, immersion
    )
    ch_lo, ch_hi = x_left + baffle + 1, x_right - 1
    res_lo, res_hi = 4, x_left - 2

    sim = cac.CAC2D(
        shape,
        rho_l=rho_l,
        rho_g=rho_g,
        mu_l=mu_l,
        mu_g=mu_g,
        sigma=sigma,
        width=width,
        mobility=mobility,
        gravity=(0.0, -g),
        gravity_mode="rho",
        axes="wp",
        wall_mask=mask,
        wall_phi_policy="contact",
        contact_angle_deg=theta_deg,
        wall_contact_closure="no_flux",
        device=dev,
        dtype=dt,
    )
    sim.initialize(cac.init_phi_layers(shape, width, y0=float(pool), dtype=dt))
    mass0 = float(sim.f.sum(dim=0)[sim.fluid_mask].sum())

    h_history, t_history = [], []
    t0 = time.time()
    for k in range(0, n_steps, sample_every):
        cac.run(sim, min(sample_every, n_steps - k), sample_every=0)
        phi = sim.f.sum(dim=0).numpy()
        h_ch, _ = M.meniscus_height(phi, ch_lo, ch_hi)
        h_res, _ = M.meniscus_height(phi, res_lo, res_hi)
        h = h_ch - h_res
        h_history.append(h)
        t_history.append(sim.step_count)
        if sim.step_count % (sample_every * 10) == 0:
            print(
                f"Step {sim.step_count}/{n_steps}: h_ch={h_ch:.3f} h_res={h_res:.3f} h={h:.3f}",
                flush=True,
            )

    phi_final = sim.f.sum(dim=0)
    mass_end = float(phi_final[sim.fluid_mask].sum())
    h_ch, h_ch_std = M.meniscus_height(phi_final.numpy(), ch_lo, ch_hi)
    h_res, h_res_std = M.meniscus_height(phi_final.numpy(), res_lo, res_hi)
    h_eq = h_ch - h_res

    drho = rho_l - rho_g
    h_jurin = 2.0 * sigma * math.cos(math.radians(theta_deg)) / (drho * g * gap)

    result = {
        "h_eq": h_eq,
        "h_ch": h_ch,
        "h_ch_std": h_ch_std,
        "h_res": h_res,
        "h_res_std": h_res_std,
        "h_jurin": h_jurin,
        "rel_error": abs(h_eq - h_jurin) / h_jurin,
        "h_history": h_history,
        "t_history": t_history,
        "n_steps": n_steps,
        "shape": shape,
        "gap": gap,
        "baffle": baffle,
        "pool": pool,
        "headspace": headspace,
        "immersion": immersion,
        "sigma": sigma,
        "g": g,
        "r": r,
        "rho_l": rho_l,
        "rho_g": rho_g,
        "drho": drho,
        "mu_l": mu_l,
        "mu_g": mu_g,
        "width": width,
        "mobility": mobility,
        "theta_deg": theta_deg,
        "mass_initial_fluid": mass0,
        "mass_final_fluid": mass_end,
        "mass_drift_rel": (mass_end - mass0) / mass0,
        "wall_time_s": time.time() - t0,
        "solver": "tensorlbm.cac_lbm2d.CAC2D (D2Q9 CAC/HCH)",
        "wall_phi_policy": "contact",
        "wall_contact_closure": "no_flux",
        "gravity_mode": "rho",
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(phi_final, os.path.join(out_dir, "phi_final.pt"))
        with open(os.path.join(out_dir, "history.json"), "w") as f:
            json.dump({"h": h_history, "t": t_history}, f)
        print(f"Results saved to {out_dir}")

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--r", type=float, default=8.0)
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument("--g", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--out", type=str, default="runs/capillary_rise_jurin")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--dtype", type=str, default="float64")
    args = parser.parse_args()

    res = run_capillary_rise(
        r=args.r,
        sigma=args.sigma,
        g=args.g,
        n_steps=args.steps,
        device=args.device,
        out_dir=args.out,
        ny=args.ny,
        nx=args.nx,
        dtype=args.dtype,
    )

    print("\n=== VERDICT ===")
    print(f"Jurin reference h_eq = {res['h_jurin']:.4f}")
    print(f"Measured h_eq        = {res['h_eq']:.4f}")
    print(f"Relative error       = {res['rel_error']:.6f} ({res['rel_error'] * 100:.2f}%)")
    print(f"Mass drift rel       = {res['mass_drift_rel']:.3e}")
    print("Tolerance (5%)       = 0.05")
    print("PASS" if res["rel_error"] <= 0.05 else "FAIL")
