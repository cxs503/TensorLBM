"""Turbulent channel flow driver with three-component KBC collision.

This module implements a turbulent channel flow simulation using the
three-component KBC collision operator (KBC3) with:
- Guo forcing for pressure gradient
- Half-way bounce-back boundary conditions
- Statistics collection (u+, Cf, etc.)
- DNS comparison (Kim-Moser 1999, Lee-Moser 2015)

References
----------
Kim, Moin, Moser (1987), Phys. Fluids 30, 1911
Lee, Moser (2015), J. Fluid Mech. 756, 395
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .d3q19 import C as C19
from .d3q19 import W_EXACT64 as W19
from .d3q19 import equilibrium3d, macroscopic3d
from .entropic_kbc_three_component import (
    collide_kbc3_d3q19,
    discrete_entropy,
    kbc_decompose_d3q19,
)

# DNS reference data
DNS_DATA_PATH = Path(__file__).parent.parent / "data" / "dns_channel_reference.json"


def load_dns_data() -> dict:
    """Load DNS reference data from JSON file."""
    with open(DNS_DATA_PATH, "r") as f:
        return json.load(f)


def interpolate_dns(y_ref, u_ref, y_query):
    """Interpolate DNS data at query points."""
    return np.interp(y_query, y_ref, u_ref)


def guo_forcing(f, rho, ux, uy, uz, Fx, Fy, Fz, tau=0.8, dt=1.0):
    """Guo forcing scheme for pressure gradient."""
    Q = f.shape[0]
    c = C19.to(f.device)
    w = W19.to(f.device)
    cs2 = 1.0 / 3.0

    ux_half = ux + Fx * dt / (2.0 * rho)
    uy_half = uy + Fy * dt / (2.0 * rho)
    uz_half = uz + Fz * dt / (2.0 * rho)

    feq_half = equilibrium3d(rho, ux_half, uy_half, uz_half)

    c_x = c[:, 0].unsqueeze(1).unsqueeze(2).unsqueeze(3)
    c_y = c[:, 1].unsqueeze(1).unsqueeze(2).unsqueeze(3)
    c_z = c[:, 2].unsqueeze(1).unsqueeze(2).unsqueeze(3)
    cu = c_x * ux_half.unsqueeze(0) + c_y * uy_half.unsqueeze(0) + c_z * uz_half.unsqueeze(0)
    source = (1.0 - 1.0 / (2.0 * tau)) * (
        Fx * c_x + Fy * c_y + Fz * c_z - cu
    ) / cs2

    f_forced = feq_half + source * w.unsqueeze(1).unsqueeze(2).unsqueeze(3)
    return f_forced


def half_way_bounce_back(f, ny, nx, nz, Fy=0.0, tau=0.8):
    """Half-way bounce-back boundary condition with forcing correction."""
    Q = f.shape[0]
    c = C19.to(f.device)
    w = W19.to(f.device)
    cs2 = 1.0 / 3.0

    opp = torch.zeros(Q, dtype=torch.long, device=f.device)
    for i in range(Q):
        for j in range(Q):
            if c[i, 0] == -c[j, 0] and c[i, 1] == -c[j, 1] and c[i, 2] == -c[j, 2]:
                opp[i] = j
                break

    f_bbc = f.clone()

    c_y = c[:, 1].unsqueeze(1).unsqueeze(2).unsqueeze(3)
    Fy_tensor = torch.full((1, 1, 1, 1), Fy, dtype=f.dtype, device=f.device)
    w_expanded = w.unsqueeze(1).unsqueeze(2).unsqueeze(3)
    
    # Forcing correction shape: (Q, 1, 1, 1)
    forcing_correction = 2.0 * w_expanded * Fy_tensor * c_y / cs2
    
    # Expand to (Q, ny, 1, nz) and sum over nx (dim 2) to get (Q, ny, nz)
    forcing_correction_expanded = forcing_correction.expand(Q, ny, 1, nz)
    forcing_correction_squeezed = forcing_correction_expanded.sum(dim=2)
    
    # f[opp, :, 1, :] shape: (Q, ny, nz)
    f_bbc[:, :, 0, :] = f[opp, :, 1, :] + forcing_correction_squeezed
    f_bbc[:, :, ny - 1, :] = f[opp, :, ny - 2, :] + forcing_correction_squeezed

    return f_bbc


def run_channel_simulation(
    nx: int,
    ny: int,
    nz: int,
    re_tau: float,
    tau: float = 0.8,
    omega_b: float = 1.0,
    num_steps: int = 100000,
    warmup_steps: int = 10000,
    stat_interval: int = 100,
    device: str = "cpu",
    alpha_fixed: float | None = None,
) -> dict:
    """Run turbulent channel flow simulation."""
    H = ny - 2
    cs2 = 1.0 / 3.0
    nu = cs2 * (tau - 0.5)

    u_tau = re_tau * nu / H
    g = u_tau**2 / H

    print(f"Channel simulation: nx={nx}, ny={ny}, nz={nz}")
    print(f"Re_tau={re_tau}, H={H}, nu={nu:.6f}, u_tau={u_tau:.6f}, g={g:.6e}")

    torch.manual_seed(42)
    rho = torch.ones(ny, nx, nz, dtype=torch.float64, device=device)
    ux = torch.zeros(ny, nx, nz, dtype=torch.float64, device=device)
    uy = torch.zeros(ny, nx, nz, dtype=torch.float64, device=device)
    uz = torch.zeros(ny, nx, nz, dtype=torch.float64, device=device)

    feq = equilibrium3d(rho, ux, uy, uz)
    f = feq + 1e-6 * torch.randn_like(feq)

    Fx = torch.full((ny, nx, nz), g, dtype=torch.float64, device=device)
    Fy = torch.zeros_like(Fx)
    Fz = torch.zeros_like(Fx)

    u_profile = torch.zeros(ny, device=device)
    u_profile_sq = torch.zeros(ny, device=device)
    count = 0
    entropy_history = []

    for step in range(num_steps):
        rho, ux, uy, uz = macroscopic3d(f)
        f_collided = collide_kbc3_d3q19(f, tau, omega_b=omega_b, alpha_fixed=alpha_fixed)

        c = C19.to(device)
        f_new = torch.zeros_like(f)
        for i in range(19):
            dx, dy, dz = c[i, 0].item(), c[i, 1].item(), c[i, 2].item()
            f_new[i, :, :, :] = f_collided[i, :, :, :].roll((-dz,), dims=2).roll((-dy,), dims=0).roll((-dx,), dims=1)

        f_new = half_way_bounce_back(f_new, ny, nx, nz, Fy=0.0, tau=tau)

        rho, ux, uy, uz = macroscopic3d(f_new)
        f_new = guo_forcing(f_new, rho, ux, uy, uz, Fx, Fy, Fz, tau=tau)

        f = f_new

        if step >= warmup_steps and step % stat_interval == 0:
            rho, ux, uy, uz = macroscopic3d(f)
            u_y = ux.mean(dim=(1, 2))
            u_profile += u_y
            u_profile_sq += u_y**2
            count += 1

            if step % 1000 == 0:
                feq = equilibrium3d(rho, ux, uy, uz)
                H_ent = discrete_entropy(f, W19.to(device).view(19, 1, 1, 1))
                entropy_history.append(H_ent.mean().item())

    if count == 0:
        raise ValueError("No statistics collected. Check warmup_steps and stat_interval.")

    u_mean = u_profile / count
    u_mean_sq = u_profile_sq / count
    u_fluct = u_mean_sq - u_mean**2

    u_tau_computed = torch.sqrt(g * H).item()
    U_bulk = u_mean.mean().item()
    Cf = 2.0 * (u_tau_computed / U_bulk)**2

    y_plus = torch.arange(ny) * (u_tau_computed * H / nu) / (ny - 2)
    u_plus = u_mean.cpu().numpy() * H / (u_tau_computed * nu)

    results = {
        "y_plus": y_plus.cpu().numpy(),
        "u_plus": u_plus,
        "u_fluct": u_fluct.cpu().numpy(),
        "u_tau": u_tau_computed,
        "U_bulk": U_bulk,
        "Cf": Cf,
        "entropy_history": entropy_history,
        "params": {
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "re_tau": re_tau,
            "tau": tau,
            "omega_b": omega_b,
            "num_steps": num_steps,
            "warmup_steps": warmup_steps,
            "alpha_fixed": alpha_fixed,
        },
    }

    return results


def validate_against_dns(results: dict, re_tau: int) -> dict:
    """Validate simulation results against DNS data."""
    dns_data = load_dns_data()
    dns_key = f"re_tau_{re_tau}"

    if dns_key not in dns_data["dns_data"]:
        raise ValueError(f"DNS data not available for Re_tau={re_tau}")

    y_dns = np.array(dns_data["dns_data"][dns_key]["y_plus"])
    u_dns = np.array(dns_data["dns_data"][dns_key]["u_plus"])

    y_sim = results["y_plus"]
    u_sim = results["u_plus"]

    u_dns_interp = interpolate_dns(y_dns, u_dns, y_sim)

    Cf_dns = 0.00594 if re_tau == 180 else (0.00355 if re_tau == 395 else 0.00285)
    Cf_sim = results["Cf"]
    Cf_error = abs(Cf_sim - Cf_dns) / Cf_dns * 100.0

    mask = y_sim <= 100
    u_plus_error = np.abs(u_sim[mask] - u_dns_interp[mask]).mean() / np.abs(u_dns_interp[mask]).mean() * 100.0
    u_plus_max_error = np.abs(u_sim[mask] - u_dns_interp[mask]).max() / np.abs(u_dns_interp[mask]).max() * 100.0

    validation = {
        "Cf_dns": Cf_dns,
        "Cf_sim": Cf_sim,
        "Cf_error_pct": Cf_error,
        "u_plus_mean_error_pct": u_plus_error,
        "u_plus_max_error_pct": u_plus_max_error,
        "pass_Cf": Cf_error < (5.0 if re_tau == 180 else 3.0),
        "pass_u_plus": u_plus_error < 5.0,
    }

    return validation
