#!/usr/bin/env python3
"""Opt-in streamwise co-moving projection for the Hard-H9-Step5 diagnosis.

The repository's ``u_eq="viscous"`` coupling conserves mixture momentum but
allows a finite streamwise slip between components when their relaxation times
differ.  For a co-moving stratified Poiseuille reference this slip is the
leading flow-rate bias.  This module supplies an isolated, default-off monkey
patch that projects the two component x-velocities onto their density-weighted
mixture value before each collision (i.e. after the previous stream/bounce-back
step).  The projection preserves each component density and total x-momentum.

It is deliberately not installed by import.  Existing benchmark behaviour is
bit-for-bit unchanged unless :func:`install_patch` is called.
"""

from __future__ import annotations

import torch

from tensorlbm.d2q9 import equilibrium, macroscopic


def project_comoving_x(
    f1: torch.Tensor,
    f2: torch.Tensor,
    solid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project component x-velocities onto the mixture x-velocity.

    Density and total x-momentum are preserved to round-off.  The y-velocity is
    left untouched so that the patch does not suppress the normal motion that
    maintains the Shan-Chen interface.
    """
    rho1, ux1, uy1 = macroscopic(f1)
    rho2, ux2, uy2 = macroscopic(f2)
    rho1s = torch.clamp(rho1, min=1e-12)
    rho2s = torch.clamp(rho2, min=1e-12)
    rho = rho1s + rho2s
    ux_mix = (rho1s * ux1 + rho2s * ux2) / rho

    # An equilibrium difference changes momentum by exactly rho*delta_u while
    # leaving density unchanged.  The density-weighted delta sums to zero.
    shift1 = equilibrium(rho1, ux_mix, uy1) - equilibrium(rho1, ux1, uy1)
    shift2 = equilibrium(rho2, ux_mix, uy2) - equilibrium(rho2, ux2, uy2)
    if solid_mask is not None:
        mask = (~solid_mask).unsqueeze(0)
        shift1 = torch.where(mask, shift1, torch.zeros_like(shift1))
        shift2 = torch.where(mask, shift2, torch.zeros_like(shift2))
    return f1 + shift1, f2 + shift2


def install_patch() -> None:
    """Install the projection in the existing benchmark runner, once."""
    import benchmarks.verified.mcmp_stratified_poiseuille.run_sweep as runner

    if getattr(runner.collide_sc_two_component, "_hard_step5_comoving_patch", False):
        return
    original = runner.collide_sc_two_component

    def wrapped(f1, f2, *args, **kwargs):
        f1, f2 = project_comoving_x(f1, f2, kwargs.get("solid_mask"))
        return original(f1, f2, *args, **kwargs)

    wrapped._hard_step5_comoving_patch = True  # type: ignore[attr-defined]
    runner.collide_sc_two_component = wrapped
