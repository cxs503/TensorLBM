#!/usr/bin/env python3
"""
Test co-motion coupling by monkey-patching collide_sc_two_component.
"""

import sys

import torch

sys.path.insert(0, "src")

from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.multiphase import collide_sc_two_component, guo_force_term, sc_two_component_force

# Save original
_orig_collide = collide_sc_two_component


def collide_sc_two_component_patched(
    f1,
    f2,
    G_12=-2.5,
    tau1=1.0,
    tau2=3.0,
    gx=5e-5,
    gy=0.0,
    solid_mask=None,
    u_eq="viscous",
    force_scheme="guo",
    wall_mode="dry",
    sc_form="standard",
    psi=None,
):
    """Patched collision with co_motion mode."""
    if force_scheme not in ("shift", "guo"):
        raise ValueError("force_scheme must be 'shift' or 'guo'")
    if sc_form not in ("standard", "edm", "pressure_tensor"):
        raise ValueError("sc_form must be 'standard', 'edm', or 'pressure_tensor'")

    rho1, ux1, uy1 = macroscopic(f1)
    rho2, ux2, uy2 = macroscopic(f2)

    Fx1, Fy1, Fx2, Fy2 = sc_two_component_force(
        rho1,
        rho2,
        G_12,
        gx,
        gy,
        solid_mask,
        wall_mode=wall_mode,
        sc_form=sc_form,
        psi=psi,
    )

    rho1_s = torch.clamp(rho1, min=1e-12)
    rho2_s = torch.clamp(rho2, min=1e-12)

    if force_scheme == "guo":
        # Save uncorrected velocities for Guo force term
        ux1_unc, uy1_unc = ux1.clone(), uy1.clone()
        ux2_unc, uy2_unc = ux2.clone(), uy2.clone()
        # Apply F/(2*rho) correction
        ux1 = ux1 + 0.5 * Fx1 / rho1_s
        uy1 = uy1 + 0.5 * Fy1 / rho1_s
        ux2 = ux2 + 0.5 * Fx2 / rho2_s
        uy2 = uy2 + 0.5 * Fy2 / rho2_s
        _shift1, _shift2 = 0.0, 0.0
    else:
        ux1_unc, uy1_unc = ux1, uy1
        ux2_unc, uy2_unc = ux2, uy2
        _shift1, _shift2 = tau1, tau2

    if u_eq == "co_motion":
        # Co-motion coupling: both components relax toward mixture velocity
        # with momentum-exchange correction
        rho_tot = rho1_s + rho2_s
        u_mix_x = (rho1_s * ux1 + rho2_s * ux2) / rho_tot
        u_mix_y = (rho1_s * uy1 + rho2_s * uy2) / rho_tot

        # Momentum exchange: the imbalance from using u_mix instead of u1/u2
        # delta_p1 = rho1 * (u1 - u_mix) / tau1
        # delta_p2 = rho2 * (u2 - u_mix) / tau2
        # Total imbalance: delta_p = rho1*(u1-u_mix)/tau1 + rho2*(u2-u_mix)/tau2
        # We add -delta_p to the Guo force to cancel it
        delta_u_x = (rho1_s / tau1) * (ux1 - u_mix_x) + (rho2_s / tau1) * (ux2 - u_mix_x)
        delta_u_y = (rho1_s / tau1) * (uy1 - u_mix_y) + (rho2_s / tau1) * (uy2 - u_mix_y)

        # Apply correction to the uncorrected velocities for Guo force
        Fx1_corr = Fx1 - delta_u_x
        Fy1_corr = Fy1 - delta_u_y
        Fx2_corr = Fx2 + delta_u_x * rho1_s / rho2_s
        Fy2_corr = Fy2 + delta_u_y * rho1_s / rho2_s

        feq1 = equilibrium(
            rho1, u_mix_x + _shift1 * Fx1_corr / rho1_s, u_mix_y + _shift1 * Fy1_corr / rho1_s
        )
        feq2 = equilibrium(
            rho2, u_mix_x + _shift2 * Fx2_corr / rho2_s, u_mix_y + _shift2 * Fy2_corr / rho2_s
        )
    else:
        # Use original collision for other modes
        return _orig_collide(
            f1,
            f2,
            G_12,
            tau1,
            tau2,
            gx,
            gy,
            solid_mask,
            u_eq,
            force_scheme,
            wall_mode,
            sc_form,
            psi,
        )

    f1_out = f1 - (f1 - feq1) / tau1
    f2_out = f2 - (f2 - feq2) / tau2

    if force_scheme == "guo":
        f1_out = f1_out + guo_force_term(rho1, ux1_unc, uy1_unc, Fx1_corr, Fy1_corr, tau1)
        f2_out = f2_out + guo_force_term(rho2, ux2_unc, uy2_unc, Fx2_corr, Fy2_corr, tau2)

    if solid_mask is not None:
        mask_3d = solid_mask.unsqueeze(0)
        f1_out = torch.where(mask_3d, f1, f1_out)
        f2_out = torch.where(mask_3d, f2, f2_out)

    return f1_out, f2_out


# Monkey-patch
import tensorlbm.multiphase as mp

mp.collide_sc_two_component = collide_sc_two_component_patched

# Now run the test
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case

for u_eq in ["viscous", "co_motion"]:
    rec = run_case(
        ny=33,
        nx=4,
        half=16,
        tau_lower=1.0,
        tau_upper=3.0,
        G_x=5e-5,
        steps=15000,
        G_12=-2.5,
        u_eq=u_eq,
        force_scheme="guo",
        rho_heavy=0.7,
        rho_light=0.3,
        interface_width=3.0,
        mode="two_phase",
    )
    print(f"{u_eq}: Q_mix={rec['Q_mix']:.6f}, steady={rec['steady']}, finite={rec['finite']}")
    print(f"  Q1={rec['Q1']:.6f}, Q2={rec['Q2']:.6f}")
    print(f"  u_max_mix={rec['u_max_mix']:.6f}, spurious_mix={rec['spurious_mix']:.6f}")
