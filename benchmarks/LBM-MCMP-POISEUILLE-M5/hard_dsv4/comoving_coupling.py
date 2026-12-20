#!/usr/bin/env python3
"""Co-moving (stabilized-mixture) velocity coupling for the SC two-component
LBM -- the hard_dsv4 fix for LBM-MCMP-POISEUILLE-M5.

Root cause (measured, see analyze_root_cause.py / HARD-R1-dsv4.md):
the ``u_eq="viscous"`` coupling
``u_visc = (rho1/tau1 u1 + rho2/tau2 u2)/(rho1/tau1 + rho2/tau2)``
conserves total momentum but does NOT enforce co-motion: the two per-component
momentum equations ``nu_sigma u_sigma'' + G + (u_visc - u_sigma)/tau_sigma = 0``
have no co-moving solution when ``nu_1 != nu_2``, so the mixture profile's
curvature is the density-weighted *harmonic* mean ``-G (rho1/nu1 + rho2/nu2)``
instead of the stress-continuous ``-G/nu_mix``.  At M=5 this pushes Q_mix
+6.84% above the verified single-fluid reference.

Fix: a *co-moving* coupling in which both components relax towards the
barycentric (mixture) velocity ``u_mix`` with the *same* density-weighted
relaxation time
    tau_mix = (rho1*tau1 + rho2*tau2) / (rho1 + rho2)
(equivalently the same effective viscosity ``nu_mix = cs^2 (tau_mix - 1/2)``,
the established primary viscosity rule).  With a common tau the unequal-
relaxation net-momentum source
    S = rho1*rho2*(u1-u2)/(rho1+rho2) * (1/tau2 - 1/tau1)
vanishes identically, total momentum is conserved, and the two per-component
momentum equations become identical -- so a co-moving solution
``(nu_mix u')' = -G`` exists and is the steady state.

This is a *new* u_eq value (``"comoving"``); the default ``"viscous"``
behaviour is untouched.  The module monkey-patches
``tensorlbm.multiphase.collide_sc_two_component`` at import time so the
existing A-arm harness (``run_sweep.run_case``) can select it with
``u_eq="comoving"``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.multiphase import (
    guo_force_term,
    sc_two_component_force,
)

# ---------------------------------------------------------------------------
# The co-moving collision (copy of collide_sc_two_component with the
# ``u_eq="comoving"`` branch added; the other branches are unchanged).
# ---------------------------------------------------------------------------


def collide_sc_two_component_comoving(
    f1: torch.Tensor,
    f2: torch.Tensor,
    G_12: float = -0.9,
    tau1: float = 1.0,
    tau2: float = 1.0,
    gx: float = 0.0,
    gy: float = 0.0,
    solid_mask: torch.Tensor | None = None,
    u_eq: str = "self",
    force_scheme: str = "shift",
    wall_mode: str = "dry",
    sc_form: str = "standard",
    psi: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shan-Chen two-component BGK collision with the ``"comoving"`` coupling.

    Identical to :func:`tensorlbm.multiphase.collide_sc_two_component` except
    that ``u_eq="comoving"`` selects the co-moving coupling: both components
    relax towards the barycentric velocity ``u_mix`` with the common
    density-weighted relaxation time ``tau_mix`` (so the per-component
    momentum equations are identical and a co-moving solution exists).
    ``"self"`` / ``"mixture"`` / ``"viscous"`` behave exactly as in the
    original.
    """
    if force_scheme not in ("shift", "guo"):
        raise ValueError(f"force_scheme must be 'shift' or 'guo', got {force_scheme!r}")
    if sc_form not in ("standard", "edm", "pressure_tensor"):
        raise ValueError(
            f"sc_form must be 'standard', 'edm', or 'pressure_tensor', got {sc_form!r}"
        )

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
        ux1 = ux1 + 0.5 * Fx1 / rho1_s
        uy1 = uy1 + 0.5 * Fy1 / rho1_s
        ux2 = ux2 + 0.5 * Fx2 / rho2_s
        uy2 = uy2 + 0.5 * Fy2 / rho2_s
        _shift1 = 0.0
        _shift2 = 0.0
    else:
        _shift1 = tau1
        _shift2 = tau2

    if u_eq == "self":
        feq1 = equilibrium(rho1, ux1 + _shift1 * Fx1 / rho1_s, uy1 + _shift1 * Fy1 / rho1_s)
        feq2 = equilibrium(rho2, ux2 + _shift2 * Fx2 / rho2_s, uy2 + _shift2 * Fy2 / rho2_s)
    elif u_eq == "mixture":
        rho_tot = rho1_s + rho2_s
        u_mix_x = (rho1_s * ux1 + rho2_s * ux2) / rho_tot
        u_mix_y = (rho1_s * uy1 + rho2_s * uy2) / rho_tot
        feq1 = equilibrium(rho1, u_mix_x + _shift1 * Fx1 / rho1_s, u_mix_y + _shift1 * Fy1 / rho1_s)
        feq2 = equilibrium(rho2, u_mix_x + _shift2 * Fx2 / rho2_s, u_mix_y + _shift2 * Fy2 / rho2_s)
    elif u_eq == "viscous":
        w1 = rho1_s / tau1
        w2 = rho2_s / tau2
        w_tot = w1 + w2
        u_visc_x = (w1 * ux1 + w2 * ux2) / w_tot
        u_visc_y = (w1 * uy1 + w2 * uy2) / w_tot
        feq1 = equilibrium(
            rho1, u_visc_x + _shift1 * Fx1 / rho1_s, u_visc_y + _shift1 * Fy1 / rho1_s
        )
        feq2 = equilibrium(
            rho2, u_visc_x + _shift2 * Fx2 / rho2_s, u_visc_y + _shift2 * Fy2 / rho2_s
        )
    elif u_eq == "comoving":
        # Co-moving coupling: both components relax towards the barycentric
        # velocity u_mix with the *same* density-weighted relaxation time
        #   tau_mix = (rho1*tau1 + rho2*tau2) / (rho1 + rho2)
        # (i.e. the same effective viscosity nu_mix = cs^2 (tau_mix - 1/2),
        # the established primary mixture-viscosity rule).  With a common tau
        # the unequal-relaxation net-momentum source vanishes identically, so
        # total momentum is conserved and the two per-component momentum
        # equations are identical -> a co-moving solution exists.
        rho_tot = rho1_s + rho2_s
        u_mix_x = (rho1_s * ux1 + rho2_s * ux2) / rho_tot
        u_mix_y = (rho1_s * uy1 + rho2_s * uy2) / rho_tot
        tau_mix = (rho1_s * tau1 + rho2_s * tau2) / rho_tot
        feq1 = equilibrium(rho1, u_mix_x + _shift1 * Fx1 / rho1_s, u_mix_y + _shift1 * Fy1 / rho1_s)
        feq2 = equilibrium(rho2, u_mix_x + _shift2 * Fx2 / rho2_s, u_mix_y + _shift2 * Fy2 / rho2_s)
        f1_out = f1 - (f1 - feq1) / tau_mix
        f2_out = f2 - (f2 - feq2) / tau_mix
        if force_scheme == "guo":
            f1_out = f1_out + guo_force_term(rho1, ux1, uy1, Fx1, Fy1, tau_mix)
            f2_out = f2_out + guo_force_term(rho2, ux2, uy2, Fx2, Fy2, tau_mix)
        if solid_mask is not None:
            mask_3d = solid_mask.unsqueeze(0)  # (1, ny, nx)
            f1_out = torch.where(mask_3d, f1, f1_out)
            f2_out = torch.where(mask_3d, f2, f2_out)
        return f1_out, f2_out
    else:
        raise ValueError(f"u_eq must be 'self', 'mixture', 'viscous', or 'comoving', got {u_eq!r}")

    f1_out = f1 - (f1 - feq1) / tau1
    f2_out = f2 - (f2 - feq2) / tau2

    if force_scheme == "guo":
        f1_out = f1_out + guo_force_term(rho1, ux1, uy1, Fx1, Fy1, tau1)
        f2_out = f2_out + guo_force_term(rho2, ux2, uy2, Fx2, Fy2, tau2)

    if solid_mask is not None:
        mask_3d = solid_mask.unsqueeze(0)  # (1, ny, nx)
        f1_out = torch.where(mask_3d, f1, f1_out)
        f2_out = torch.where(mask_3d, f2, f2_out)

    return f1_out, f2_out


# ---------------------------------------------------------------------------
# Monkey-patch: make the A-arm harness (run_sweep.run_case) able to select the
# new coupling via ``u_eq="comoving"`` without touching any existing file.
# ---------------------------------------------------------------------------


def patch() -> None:
    """Replace ``tensorlbm.multiphase.collide_sc_two_component`` with the
    co-moving version (adds the ``"comoving"`` u_eq; all other behaviour is
    byte-identical).  Idempotent."""
    import tensorlbm.multiphase as mp

    if getattr(mp, "collide_sc_two_component", None) is not collide_sc_two_component_comoving:
        mp.collide_sc_two_component = collide_sc_two_component_comoving
        mp.__dict__["collide_sc_two_component"] = collide_sc_two_component_comoving


def _selftest() -> None:
    """Momentum-conservation check of the comoving branch (unit lattice)."""
    torch.manual_seed(0)
    ny, nx = 8, 4
    f1 = torch.rand(9, ny, nx) * 0.1 + 0.1
    f2 = torch.rand(9, ny, nx) * 0.1 + 0.1
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True
    rho1, ux1, uy1 = macroscopic(f1)
    rho2, ux2, uy2 = macroscopic(f2)
    P_before = (rho1 * ux1 + rho2 * ux2).sum()
    f1o, f2o = collide_sc_two_component_comoving(
        f1,
        f2,
        G_12=-2.5,
        tau1=1.0,
        tau2=3.0,
        gx=5e-5,
        solid_mask=wall,
        u_eq="comoving",
        force_scheme="guo",
    )
    rho1o, ux1o, uy1o = macroscopic(f1o)
    rho2o, ux2o, uy2o = macroscopic(f2o)
    P_after = (rho1o * ux1o + rho2o * ux2o).sum()
    # the comoving branch must not inject net momentum beyond the body force
    # (compare against the same step with u_eq="self", also momentum-conserving)
    f1s, f2s = collide_sc_two_component_comoving(
        f1,
        f2,
        G_12=-2.5,
        tau1=1.0,
        tau2=3.0,
        gx=5e-5,
        solid_mask=wall,
        u_eq="self",
        force_scheme="guo",
    )
    rho1s, ux1s, uy1s = macroscopic(f1s)
    rho2s, ux2s, uy2s = macroscopic(f2s)
    P_self = (rho1s * ux1s + rho2s * ux2s).sum()
    assert abs(P_after - P_self) < 1e-6 * max(abs(P_self), 1.0), (
        f"comoving injects net momentum {P_after - P_self:.3e} vs self"
    )
    print("comoving (tau_mix) coupling selftest OK (momentum conserved)")


if __name__ == "__main__":
    _selftest()
