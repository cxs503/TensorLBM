#!/usr/bin/env python3
"""
Test different u_eq coupling strategies for MCMP Poiseuille M=5.

Tests: self, mixture, viscous, and a new "co_motion" strategy.
"""

import os
import sys

import torch

# Setup paths
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorlbm.boundary.boundaries import bounce_back_cells
from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.multiphase import guo_force_term, sc_two_component_force
from tensorlbm.solver import stream


def _init_fields(ny, nx, half, rho_heavy, rho_light, width, single_phase=False):
    ys = torch.arange(ny, dtype=torch.float32).view(ny, 1).expand(ny, nx)
    if single_phase:
        rho1 = torch.full((ny, nx), 0.5 * (rho_heavy + rho_light))
        rho2 = torch.full((ny, nx), 0.5 * (rho_heavy + rho_light))
    else:
        alpha = 0.5 * (1.0 - torch.tanh((ys - float(half)) / width))
        rho1 = rho_heavy * alpha + rho_light * (1.0 - alpha)
        rho2 = rho_light * alpha + rho_heavy * (1.0 - alpha)
    z = torch.zeros((ny, nx))
    return equilibrium(rho1, z, z), equilibrium(rho2, z, z), rho1, rho2


def _profile(x, nx):
    return x.mean(dim=1)


def run_case_custom(
    ny=33,
    nx=4,
    half=16,
    tau_lower=1.0,
    tau_upper=3.0,
    G_x=5e-5,
    steps=30000,
    G_12=-2.5,
    u_eq="viscous",
    force_scheme="guo",
    rho_heavy=0.7,
    rho_light=0.3,
    interface_width=3.0,
):
    """Run MCMP Poiseuille with custom u_eq coupling."""
    g12 = G_12
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True

    f1, f2, rho1_0, rho2_0 = _init_fields(ny, nx, half, rho_heavy, rho_light, interface_width)
    mass0 = (float(rho1_0.sum()), float(rho2_0.sum()))

    sample_every = max(1, min(steps // 20, 2000))
    hist = []
    t0 = __import__("time").time()

    for step in range(1, steps + 1):
        rho1, ux1, uy1 = macroscopic(f1)
        rho2, ux2, uy2 = macroscopic(f2)

        Fx1, Fy1, Fx2, Fy2 = sc_two_component_force(
            rho1,
            rho2,
            G_12,
            G_x,
            0.0,
            wall,
            wall_mode="dry",
            sc_form="standard",
            psi=None,
        )

        rho1_s = torch.clamp(rho1, min=1e-12)
        rho2_s = torch.clamp(rho2, min=1e-12)

        if force_scheme == "guo":
            ux1 = ux1 + 0.5 * Fx1 / rho1_s
            uy1 = uy1 + 0.5 * Fy1 / rho1_s
            ux2 = ux2 + 0.5 * Fx2 / rho2_s
            uy2 = uy2 + 0.5 * Fy2 / rho2_s
            _shift1 = 0.0
            _shift2 = 0.0
        else:
            _shift1 = tau_lower
            _shift2 = tau_upper

        if u_eq == "self":
            feq1 = equilibrium(rho1, ux1 + _shift1 * Fx1 / rho1_s, uy1 + _shift1 * Fy1 / rho1_s)
            feq2 = equilibrium(rho2, ux2 + _shift2 * Fx2 / rho2_s, uy2 + _shift2 * Fy2 / rho2_s)
        elif u_eq == "mixture":
            rho_tot = rho1_s + rho2_s
            u_mix_x = (rho1_s * ux1 + rho2_s * ux2) / rho_tot
            u_mix_y = (rho1_s * uy1 + rho2_s * uy2) / rho_tot
            feq1 = equilibrium(
                rho1, u_mix_x + _shift1 * Fx1 / rho1_s, u_mix_y + _shift1 * Fy1 / rho1_s
            )
            feq2 = equilibrium(
                rho2, u_mix_x + _shift2 * Fx2 / rho2_s, u_mix_y + _shift2 * Fy2 / rho2_s
            )
        elif u_eq == "viscous":
            w1 = rho1_s / tau_lower
            w2 = rho2_s / tau_upper
            w_tot = w1 + w2
            u_visc_x = (w1 * ux1 + w2 * ux2) / w_tot
            u_visc_y = (w1 * uy1 + w2 * uy2) / w_tot
            feq1 = equilibrium(
                rho1, u_visc_x + _shift1 * Fx1 / rho1_s, u_visc_y + _shift1 * Fy1 / rho1_s
            )
            feq2 = equilibrium(
                rho2, u_visc_x + _shift2 * Fx2 / rho2_s, u_visc_y + _shift2 * Fy2 / rho2_s
            )
        elif u_eq == "co_motion":
            # Co-motion coupling: both components relax toward mixture velocity
            # with momentum-exchange correction
            rho_tot = rho1_s + rho2_s
            u_mix_x = (rho1_s * ux1 + rho2_s * ux2) / rho_tot
            u_mix_y = (rho1_s * uy1 + rho2_s * uy2) / rho_tot

            # Momentum exchange: cancel the imbalance from using u_mix
            # delta_p1 = rho1*(u1 - u_mix)/tau1, delta_p2 = rho2*(u2 - u_mix)/tau2
            # Total: delta_p = rho1*(u1-u_mix)/tau1 + rho2*(u2-u_mix)/tau2
            # Correction: add -delta_p to the force (distributed proportionally)
            delta_u_x = (rho1_s / tau_lower) * (ux1 - u_mix_x) + (rho2_s / tau_lower) * (
                ux2 - u_mix_x
            )
            delta_u_y = (rho1_s / tau_lower) * (uy1 - u_mix_y) + (rho2_s / tau_lower) * (
                uy2 - u_mix_y
            )

            # Apply correction as additional force
            feq1 = equilibrium(
                rho1,
                u_mix_x + _shift1 * (Fx1 - delta_u_x) / rho1_s,
                u_mix_y + _shift1 * (Fy1 - delta_u_y) / rho1_s,
            )
            feq2 = equilibrium(
                rho2,
                u_mix_x + _shift2 * (Fx2 + delta_u_x * rho1_s / rho2_s) / rho2_s,
                u_mix_y + _shift2 * (Fy2 + delta_u_y * rho1_s / rho2_s) / rho2_s,
            )
        else:
            raise ValueError(f"Unknown u_eq: {u_eq}")

        f1 = f1 - (f1 - feq1) / tau_lower
        f2 = f2 - (f2 - feq2) / tau_upper

        if force_scheme == "guo":
            f1 = f1 + guo_force_term(rho1, ux1, uy1, Fx1, Fy1, tau_lower)
            f2 = f2 + guo_force_term(rho2, ux2, uy2, Fx2, Fy2, tau_upper)

        f1, f2 = stream(f1), stream(f2)
        f1, f2 = bounce_back_cells(f1, wall), bounce_back_cells(f2, wall)

        if step % sample_every == 0 or step == steps:
            r1, ux1, uy1 = macroscopic(f1)
            r2, ux2, uy2 = macroscopic(f2)
            Q1 = float(_profile(ux1, nx).sum())
            Q2 = float(_profile(ux2, nx).sum())
            hist.append(
                dict(
                    step=step,
                    Q1=Q1,
                    Q2=Q2,
                    u_max=max(float(ux1[1:-1].abs().max()), float(ux2[1:-1].abs().max())),
                    spurious=max(float(uy1[1:-1].abs().max()), float(uy2[1:-1].abs().max())),
                    finite=True,
                )
            )

    wall_time = __import__("time").time() - t0
    r1, ux1, uy1 = macroscopic(f1)
    r2, ux2, uy2 = macroscopic(f2)
    prof1 = _profile(ux1, nx)
    prof2 = _profile(ux2, nx)
    Q1 = float(prof1.sum())
    Q2 = float(prof2.sum())
    rho_tot = torch.clamp(r1 + r2, min=1e-12)
    u_mix = (r1 * ux1 + r2 * ux2) / rho_tot
    uy_mix = (r1 * uy1 + r2 * uy2) / rho_tot
    u_mix_prof = _profile(u_mix, nx)
    Q_mix = float(u_mix_prof.sum())

    return dict(
        Q1=Q1,
        Q2=Q2,
        Q_total=Q1 + Q2,
        Q_mix=Q_mix,
        u_max_mix=float(u_mix[1:-1].abs().max()),
        spurious_mix=float(uy_mix[1:-1].abs().max()),
        u_profile_mix=u_mix_prof.tolist(),
        history=hist,
        runtime=dict(wall_seconds=wall_time),
    )


def main():
    ny, nx, half = 33, 4, 16
    tau_lower, tau_upper = 1.0, 3.0
    G_x, G_12 = 5e-5, -2.5
    rho_heavy, rho_light = 0.7, 0.3
    steps = 30000

    # Verified reference
    nu_L_mix = rho_heavy * (1.0 / 3.0) * (tau_lower - 0.5) + rho_light * (1.0 / 3.0) * (
        tau_upper - 0.5
    )
    nu_U_mix = rho_light * (1.0 / 3.0) * (tau_lower - 0.5) + rho_heavy * (1.0 / 3.0) * (
        tau_upper - 0.5
    )
    H = 31.0
    h = 15.5
    a_low = -G_x / (2.0 * nu_L_mix)
    a_up = -G_x / (2.0 * nu_U_mix)
    k = nu_U_mix / nu_L_mix
    b_up = (a_up * (h**2 - H**2) - a_low * h**2) / (H - h + k * h)
    b_low = k * b_up
    c_up = -a_up * H**2 - b_up * H
    Q_ref = (
        a_low * h**3 / 3.0
        + b_low * h**2 / 2.0
        + a_up * (H**3 - h**3) / 3.0
        + b_up * (H**2 - h**2) / 2.0
        + c_up * (H - h)
    )
    u_ifc_ref = a_low * h**2 + b_low * h

    print(f"Verified reference: Q={Q_ref:.6f}, u_ifc={u_ifc_ref:.6f}")
    print()

    for u_eq in ["self", "mixture", "viscous", "co_motion"]:
        print(f"Testing u_eq={u_eq}...")
        rec = run_case_custom(
            ny=ny,
            nx=nx,
            half=half,
            tau_lower=tau_lower,
            tau_upper=tau_upper,
            G_x=G_x,
            steps=steps,
            G_12=G_12,
            u_eq=u_eq,
            force_scheme="guo",
            rho_heavy=rho_heavy,
            rho_light=rho_light,
            interface_width=3.0,
        )
        Q = rec["Q_mix"]
        u_ifc = rec["u_profile_mix"][int(h)]
        relerr_Q = (Q - Q_ref) / Q_ref
        relerr_uifc = (u_ifc - u_ifc_ref) / u_ifc_ref
        print(f"  Q_mix={Q:.6f} (relerr={relerr_Q * 100:.2f}%)")
        print(f"  u_ifc={u_ifc:.6f} (relerr={relerr_uifc * 100:.2f}%)")
        print(f"  spurious={rec['spurious_mix']:.6f}")
        print(f"  time={rec['runtime']['wall_seconds']:.1f}s")
        print()


if __name__ == "__main__":
    main()
