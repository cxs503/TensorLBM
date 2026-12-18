#!/usr/bin/env python3
"""Quick check: free-energy model with uniform vs contrast viscosity (m31536)."""

import math
import sys
import time

sys.path.insert(0, "src")
import torch

from tensorlbm.phasefield.free_energy_closed_channel import (
    ClosedChannelConfig,
    FreeEnergyClosedChannel,
)

ny, nx = 33, 4
H = float(ny - 2)
half = 0.5 * H + 0.5
Gx = 5e-5
tanh_10_90 = 2.0 * math.atanh(0.8)
xi_target = 4.645 / tanh_10_90
kappa = 0.5 * 0.1 * xi_target**2

for tag, ttop, tbot in [("uniform", 0.875, 0.875), ("contrast", 0.75, 1.0)]:
    t0 = time.time()
    cfg = ClosedChannelConfig(
        ny=ny,
        nx=nx,
        A=0.1,
        kappa=kappa,
        Gamma=0.05,
        tau_f=0.875,
        tau_f_top=ttop,
        tau_f_bottom=tbot,
        tau_phi=2.0,
        G_x=Gx,
        dtype=torch.float64,
    )
    ch = FreeEnergyClosedChannel(cfg)
    ch.init_stratified(y0=float(half))
    for step in range(1, 30001):
        ch.step()
        if step % 1000 and step != 30000:
            continue
        rho, ux, uy, phi = ch.macroscopic()
        if not (torch.isfinite(ch.f).all() and torch.isfinite(ch.g).all()):
            print(f"{tag}: DIVERGED at step {step}")
            break
    else:
        rho, ux, uy, phi = ch.macroscopic()
        print(f"{tag}: finite, step={ch.step_count}")
        alpha = 0.5 * (phi + 1.0)
        alpha_row = alpha.mean(dim=1).tolist()
        best_j, best_g = None, -1.0
        for j in range(1, len(alpha_row) - 2):
            if (alpha_row[j] - 0.5) * (alpha_row[j + 1] - 0.5) <= 0 and alpha_row[j] != alpha_row[
                j + 1
            ]:
                g = abs(alpha_row[j + 1] - alpha_row[j])
                if g > best_g:
                    best_g, best_j = g, j
        if best_j is None:
            print(f"{tag}: no interface crossing found")
            continue
        y_int = best_j + (0.5 - alpha_row[best_j]) / (alpha_row[best_j + 1] - alpha_row[best_j])
        f_final = (y_int - 0.5) / H
        umax = float(ux[1:-1].abs().max())
        uy_max = float(uy[1:-1].abs().max())
        ratio = uy_max / umax if umax > 1e-30 else float("inf")
        Q = float(ux.mean(dim=1)[1:-1].sum())
        print(
            f"{tag}: iface={f_final:.6f}  spurious_ratio={ratio:.3e}  "
            f"u_max={umax:.3e}  Q={Q:.4f}  ({time.time() - t0:.1f}s)"
        )
