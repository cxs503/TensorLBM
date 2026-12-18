#!/usr/bin/env python3
"""LBM-DHC-RA1E5-PR071-NUMEAN — de Vahl Davis 1983 side-heated square-cavity
natural convection benchmark at Ra=1e5, Pr=0.71 (Nu_mean primary, u_max/v_max
secondary).

Reuses the verified TensorLBM thermal-cavity infrastructure
(benchmarks/verified/thermal_cavity/driver.py — pure glue; all physics lives in
tensorlbm.thermal: D2Q9 BGK + Guo buoyancy, D2Q5 thermal advection-diffusion,
half-way no-slip walls, isothermal vertical / adiabatic horizontal walls).

Reference (de Vahl Davis 1983, Table 1 p.257, Ra=1e5, Pr=0.71):
  Nu_mean = 4.519 ; u_max = 34.72 ; v_max = 68.60  (diffusion-scaled)

Usage:
  PYTHONPATH=src python benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/run.py \
      --N 64 --steps 300000 --out benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/out/dhc_ra1e5_N64.json
  PYTHONPATH=src python benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/run.py \
      --N 128 --steps 600000 --out benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/out/dhc_ra1e5_N128.json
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

# repo root = two levels up from this file
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "verified" / "thermal_cavity"))

import driver  # noqa: E402
from tensorlbm.solver import correct_mass  # noqa: E402

# de Vahl Davis 1983, Table 1, page 257: Ra=10^5, Pr=0.71
REF = {
    "nu": 4.519,
    "u_max": 34.72,
    "v_max": 68.60,
    "u_max_y": 0.813,
    "v_max_x": 0.066,
}

RA = 1e5
PR = 0.71
TAU = 0.6  # verified value (existing thermal_cavity benchmark / m15466 script)
DTYPE = torch.float64  # per design: fp64


def run_case(
    nx: int,
    max_steps: int,
    device: torch.device,
    out_path: str,
    correct_mass_flag: bool = True,
    log_every: int = 1000,
    drift_tol: float = 1e-4,
    quiet_windows: int = 3,
) -> dict:
    """Run one grid resolution to (near) steady state and return observables.

    Steady-state criterion (reuses verified thermal_cavity run.py): Nu drift
    < drift_tol per log_every steps (max over nu/nu_left/nu_right), quiet_windows
    consecutive windows; then a verification segment of max(10000, 10%*t_stop).
    """
    tag = f"ra1e5_n{nx}"
    out_dir = Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)  # create output dir up-front

    f, g, wall, p = driver.make_fields(nx, RA, PR, TAU, device, dtype=DTYPE)
    tau_T, g_beta = p["tau_T"], p["g_beta"]
    m0 = float(f.sum().item())  # initial total mass (for correct_mass)

    t0 = time.time()
    prev = None
    quiet = 0
    t_stop = None
    target = max_steps
    hist = []
    step = 0
    while step < target:
        step += 1
        f, g = driver.advance(f, g, wall, TAU, tau_T, g_beta)
        if correct_mass_flag:
            f = correct_mass(f, m0)
        if step % log_every == 0:
            obs = driver.observables(f, g, p)
            drift = (
                0.0
                if prev is None
                else max(abs(obs[k] - prev[k]) for k in ("nu", "nu_left", "nu_right"))
            )
            hist.append({"step": step, "nu": obs["nu"], "drift": drift, "obs": obs})
            prev = obs
            if t_stop is None:
                if step > log_every and drift < drift_tol:
                    quiet += 1
                else:
                    quiet = 0
                if quiet >= quiet_windows:
                    t_stop = step
                    target = min(step + max(10_000, step // 10), max_steps)
    elapsed = time.time() - t0

    obs = driver.observables(f, g, p)
    nu_at_stop = (
        next((h["obs"]["nu"] for h in reversed(hist) if h["step"] <= t_stop), None)
        if t_stop
        else None
    )

    # dump final fields (T, ux, uy) for report figures
    rho, ux, uy = driver.macroscopic(f) if hasattr(driver, "macroscopic") else _macroscopic(f)
    T = g.sum(dim=0)
    field_path = str(Path(out_path).with_suffix(".npz"))
    np.savez(
        field_path,
        T=T.detach().cpu().numpy(),
        ux=ux.detach().cpu().numpy(),
        uy=uy.detach().cpu().numpy(),
        rho=rho.detach().cpu().numpy(),
        H=p["H"],
        alpha=p["alpha"],
        nx=nx,
    )

    result = {
        "tag": tag,
        "code": "LBM-DHC-RA1E5-PR071-NUMEAN",
        "ra": RA,
        "pr": PR,
        "nx": nx,
        "ny": nx,
        "tau": TAU,
        "tau_T": tau_T,
        "params": p,
        "dtype": str(DTYPE).replace("torch.", ""),
        "device": str(device),
        "correct_mass": correct_mass_flag,
        "steps_run": step,
        "max_steps": max_steps,
        "steady_triggered": t_stop is not None,
        "t_stop": t_stop,
        "verification_steps": step - (t_stop or step),
        "post_trigger_nu_move": None if nu_at_stop is None else obs["nu"] - nu_at_stop,
        "last_drift": hist[-1]["drift"] if hist else None,
        "elapsed_s": round(elapsed, 1),
        "obs": obs,
        "history": hist,
        "field_path": field_path,
    }
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"[run] {tag}: steps={step} steady={t_stop} nu={obs['nu']:.6f} "
        f"u_max={obs['u_max_nd']:.4f} v_max={obs['v_max_nd']:.4f} "
        f"({elapsed:.0f}s)",
        flush=True,
    )
    return result


def _macroscopic(f: torch.Tensor):
    """Fallback macroscopic (rho, ux, uy) — same as tensorlbm.d2q9.macroscopic."""
    from tensorlbm.d2q9 import macroscopic

    return macroscopic(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--out", default="runs/dhc_ra1e5.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-correct-mass", action="store_true", help="disable correct_mass per step")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0=auto)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    print(
        f"[main] Ra={RA:.0e} Pr={PR} N={args.N} steps={args.steps} "
        f"device={device} dtype={DTYPE} threads={torch.get_num_threads()}",
        flush=True,
    )
    run_case(
        args.N,
        args.steps,
        device,
        args.out,
        correct_mass_flag=not args.no_correct_mass,
    )


if __name__ == "__main__":
    main()
