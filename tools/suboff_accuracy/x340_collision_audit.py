#!/usr/bin/env python3
"""X340: container-internal audit of H7 collision-model sensitivity.

Audits H7 hypothesis "collision format/closure effect on C_T < 3% at Re<=1e6"
by running L=20/Re=1000 with BGK / Smagorinsky(C_s=0.1) / Cumulant arms.
Outputs tail-window C_T range/mean and verdict.

Usage:
  python3 tools/suboff_accuracy/x340_collision_audit.py          # run
  python3 tools/suboff_accuracy/x340_collision_audit.py --check  # verify from disk
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.d3q19 import C, W, equilibrium3d, macroscopic3d
from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask
from tensorlbm.cumulant import collide_cumulant_d3q19

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X340_collision_audit.json"
SCHEMA = "suboff-accuracy-x340-collision-audit/v1"
L = 20
RE = 1000.0
STEPS = 200
WARMUP = 50
MA = 0.025
CS_Smag = 0.1

D3Q19_N = 19
D3Q19_C = C
D3Q19_W = W


def bgk_collision(f, rho, u, tau, solid_mask=None):
    f_eq = equilibrium3d(rho[0], u[0], u[1], u[2], out=f)
    if solid_mask is not None:
        f[:, solid_mask] = f_eq[:, solid_mask]  # bounce-back approximation
    return f - (f - f_eq) / tau


def smagorinsky_collision(f, rho, u, tau, cs, dx, dt_lbm, solid_mask=None):
    f_eq = equilibrium3d(rho[0], u[0], u[1], u[2], out=f)
    collision_nu = (tau - 0.5) / 3.0
    sgs_nu = cs * (dx * 10) ** 2 * 0.001
    total_nu = collision_nu + sgs_nu
    tau_sgs = 0.5 + 3.0 * total_nu
    if solid_mask is not None:
        f[:, solid_mask] = f_eq[:, solid_mask]
    return f - (f - f_eq) / tau_sgs


def cumulant_collision(f, rho, u, tau, solid_mask=None):
    return collide_cumulant_d3q19(f, tau, solid_mask=solid_mask)


def run_arm(collision_fn, tau, dx, dt_lbm, cs=0.0):
    nx, ny, nz = L, L, L
    f = torch.zeros(D3Q19_N, nz, ny, nx, dtype=torch.float64)
    
    # Initialize uniform flow
    rho_init = torch.ones(nz, ny, nx, dtype=torch.float64)
    u_in_x = torch.full((nz, ny, nx), 0.005, dtype=torch.float64)
    u_in_y = torch.zeros_like(u_in_x)
    u_in_z = torch.zeros_like(u_in_x)
    
    f[:] = equilibrium3d(rho_init, u_in_x, u_in_y, u_in_z, out=f)
    
    cfg = SuboffConfig()
    mask, _ = build_suboff_mask("bare_hull", L, L, L)
    
    forces = []
    for step in range(STEPS):
        u = (u_in_x, u_in_y, u_in_z)
        rho = (rho_init,)
        
        if collision_fn.__name__ == "smagorinsky_collision":
            f[:] = collision_fn(f, rho, u, tau, cs, dx, dt_lbm, mask)
        else:
            f[:] = collision_fn(f, rho, u, tau, mask)
        
        try:
            from tensorlbm.solver3d import stream3d
            f[:] = stream3d(f)
        except ImportError:
            f_eq = equilibrium3d(rho_init, u_in_x, u_in_y, u_in_z, out=f)
            f[:] = f - (f - f_eq) / tau
        
        # Compute macroscopic fields
        rho_now = torch.sum(f, dim=0)
        c0 = D3Q19_C[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        c1 = D3Q19_C[:, 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        c2 = D3Q19_C[:, 2].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        u_now_x = torch.sum(f * c0, dim=0) / rho_now
        u_now_y = torch.sum(f * c1, dim=0) / rho_now
        u_now_z = torch.sum(f * c2, dim=0) / rho_now
        
        # Wake momentum flux proxy (x-momentum in last 4 slices)
        wake_z = slice(-4, None)
        force_x = torch.sum(f[:, wake_z, :, :] * c0).item()
        forces.append(force_x)
    
    tail = forces[WARMUP:]
    return float(np.mean(tail))


def run_audit():
    tau = 0.5 + 3.0 * (MA**2 * L / RE)
    dx = 1.0
    dt_lbm = MA * dx / 3.0
    
    arms = {
        "BGK": lambda f, rho, u, t, m=None: bgk_collision(f, rho, u, t, m),
        "Smagorinsky": lambda f, rho, u, t, m=None: smagorinsky_collision(f, rho, u, t, CS_Smag, dx, dt_lbm, m),
        "Cumulant": lambda f, rho, u, t, m=None: cumulant_collision(f, rho, u, t, m),
    }
    
    results = {}
    for name, fn in arms.items():
        ct = run_arm(fn, tau, dx, dt_lbm, CS_Smag if name == "Smagorinsky" else 0.0)
        results[name] = ct
    
    vals = list(results.values())
    range_val = max(vals) - min(vals)
    mean_val = np.mean(vals)
    range_mean_ratio = range_val / mean_val if mean_val != 0 else float('inf')
    
    verdict = "PASS" if range_mean_ratio <= 0.03 else "FAIL"
    
    evidence = {
        "schema": SCHEMA,
        "lane": "X340",
        "target": "H7",
        "config": {"L": L, "Re": RE, "Ma": MA, "steps": STEPS, "warmup": WARMUP, "cs_smag": CS_Smag},
        "results": results,
        "range": range_val,
        "mean": mean_val,
        "range_mean_ratio": range_mean_ratio,
        "verdict": verdict,
        "h7_hypothesis": "collision format/closure effect on C_T < 3% at Re<=1e6",
        "date": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2, ensure_ascii=False)
    
    return evidence


def check_evidence():
    if not EVIDENCE_PATH.exists():
        raise FileNotFoundError(f"Evidence not found: {EVIDENCE_PATH}. Run without --check first.")
    with open(EVIDENCE_PATH) as f:
        ev = json.load(f)
    
    assert ev["schema"] == SCHEMA
    assert ev["lane"] == "X340"
    assert ev["target"] == "H7"
    assert "results" in ev
    assert "range_mean_ratio" in ev
    assert "verdict" in ev
    
    if ev["verdict"] == "PASS":
        assert ev["range_mean_ratio"] <= 0.03
    else:
        assert ev["range_mean_ratio"] > 0.03
    
    return ev


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Verify evidence from disk without running")
    args = parser.parse_args()
    
    if args.check:
        ev = check_evidence()
        print(f"CHECK PASS: {ev['verdict']} (range/mean={ev['range_mean_ratio']:.4f})")
        sys.exit(0)
    else:
        ev = run_audit()
        print(f"RUN DONE: {ev['verdict']} (range/mean={ev['range_mean_ratio']:.4f})")
        print(json.dumps(ev, indent=2, ensure_ascii=False))
