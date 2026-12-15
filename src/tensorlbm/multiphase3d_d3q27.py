"""D3Q27 Shan-Chen multiphase lattice Boltzmann model.

Extends the D3Q19 :mod:`multiphase3d` module to the D3Q27 velocity set.
The D3Q27 lattice has 27 directions covering all combinations of
``(cx, cy, cz) ∈ {−1, 0, 1}³``.  Compared to D3Q19 it includes the 8 corner
directions (|c| = √3) and therefore achieves 4th-order isotropy, which can
reduce numerical artefacts in flows with strong corner-region gradients.

This module implements the Shan-Chen single-component (SCMP) and
two-component (SCMC) multiphase collision operators for D3Q27, following
the same algorithmic pattern as the D3Q19 versions in
:mod:`tensorlbm.multiphase3d` but using the 27-direction neighbour gather.

References
----------
Shan & Chen (1993) Phys. Rev. E 47 1815
Shan & Chen (1994) Phys. Rev. E 49 2941
Qian (1992) for D3Q27 lattice weights
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

from .d3q27 import W_EXACT64, C, W, equilibrium27, macroscopic27
from .multiphase import (
    psi_carnahan_starling,
    psi_exp,
    psi_linear,
    psi_peng_robinson,
    psi_power,
)  # re-export for convenience
from .phasefield.free_energy import DoubleWellFreeEnergy, force_minus_phi_grad_mu
from .turbulence import (
    _neq_stress_norm_27,
    _nu_t_to_tau_eff,
    _smagorinsky_tau,
    _vreman_nu_t_3d,
    _wale_nu_t_3d,
)

_VALID_SGS_MODELS = ("smagorinsky", "wale", "vreman")


def _validate_sgs_model(sgs_model: str) -> None:
    """Validate the SGS model selector, raising ValueError if unknown."""
    if sgs_model not in _VALID_SGS_MODELS:
        raise ValueError(f"sgs_model must be one of {_VALID_SGS_MODELS}, got {sgs_model!r}")


def _compute_tau_eff(
    sgs_model: str,
    tau: float,
    f_neq: torch.Tensor,
    rho: torch.Tensor,
    ux: torch.Tensor,
    uy: torch.Tensor,
    uz: torch.Tensor,
    C_s: float,
) -> torch.Tensor:
    """Compute the per-cell effective relaxation time for the selected SGS model.

    Mirrors the dispatch in :func:`tensorlbm.multiphase3d.free_energy_step_3d`.
    """
    if sgs_model == "smagorinsky":
        return _smagorinsky_tau(tau, _neq_stress_norm_27(f_neq), rho, C_s)
    if sgs_model == "wale":
        return _nu_t_to_tau_eff(tau, _wale_nu_t_3d(ux, uy, uz, C_s))
    # vreman
    return _nu_t_to_tau_eff(tau, _vreman_nu_t_3d(ux, uy, uz, C_s))


_CS2 = 1.0 / 3.0

# Cache for SC neighbour-sum gather indices keyed by (nz, ny, nx, device_type, device_index)
_sc27_cache: dict[tuple[object, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _c_on_27(device: torch.device) -> torch.Tensor:
    return C.to(device)


def _w_on_27(device: torch.device) -> torch.Tensor:
    return W.to(device)


# ---------------------------------------------------------------------------
# Shan-Chen neighborhood sum for D3Q27
# ---------------------------------------------------------------------------


def _sc_neighbor_weighted_sum_27(
    psi: torch.Tensor,
    solid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Σᵢ wᵢ ψ(x+cᵢ) cᵢ for the 3D SC interaction force (D3Q27).

    Uses a vectorised gather (same strategy as
    :func:`~tensorlbm.d3q27.stream27`) instead of a Python for-loop,
    eliminating all GPU→CPU synchronisations and reducing kernel launches
    to a small constant.  Index tensors are cached per (shape, device) to
    avoid re-allocation on every call.

    Args:
        psi:         Scalar field of shape ``(nz, ny, nx)``.
        solid_mask:  Optional boolean mask ``(nz, ny, nx)``.  Solid/wall cells
                     are zeroed in ψ before the neighbour sum.

    Returns:
        ``(Fx, Fy, Fz)`` each of shape ``(nz, ny, nx)``.
    """
    if solid_mask is not None:
        psi = psi.masked_fill(solid_mask, 0.0)

    device = psi.device
    nz, ny, nx = psi.shape[-3], psi.shape[-2], psi.shape[-1]
    c = _c_on_27(device)  # (27, 3)  int64
    # Preserve quadrature precision for FP64 density fields; FP32 remains unchanged.
    w = W_EXACT64.to(device=device, dtype=psi.dtype)  # (27,)

    # Build and cache gather index tensors (one-time cost per unique shape/device)
    cache_key = (nz, ny, nx, device.type, device.index)
    if cache_key not in _sc27_cache:
        cz = c[:, 2]  # (27,)
        cy = c[:, 1]  # (27,)
        cx = c[:, 0]  # (27,)
        z_src = (torch.arange(nz, device=device).unsqueeze(0) - cz.unsqueeze(1)) % nz
        y_src = (torch.arange(ny, device=device).unsqueeze(0) - cy.unsqueeze(1)) % ny
        x_src = (torch.arange(nx, device=device).unsqueeze(0) - cx.unsqueeze(1)) % nx
        _sc27_cache[cache_key] = (
            z_src.view(27, nz, 1, 1),  # (27, nz, 1, 1)
            y_src.view(27, 1, ny, 1),  # (27, 1, ny, 1)
            x_src.view(27, 1, 1, nx),  # (27, 1, 1, nx)
        )

    z_idx, y_idx, x_idx = _sc27_cache[cache_key]
    # psi_shifts: (27, nz, ny, nx) – all shifted copies gathered in one operation
    psi_shifts = psi[z_idx, y_idx, x_idx]  # advanced-index gather, no Python loop

    # w * c components: (27, 1, 1, 1) for broadcasting over (nz, ny, nx)
    cx_float = c[:, 0].float().view(27, 1, 1, 1)
    cy_float = c[:, 1].float().view(27, 1, 1, 1)
    cz_float = c[:, 2].float().view(27, 1, 1, 1)
    w_4d = w.view(27, 1, 1, 1)

    Fx = (w_4d * cx_float * psi_shifts).sum(0)  # (nz, ny, nx)
    Fy = (w_4d * cy_float * psi_shifts).sum(0)  # (nz, ny, nx)
    Fz = (w_4d * cz_float * psi_shifts).sum(0)  # (nz, ny, nx)
    return Fx, Fy, Fz


# ---------------------------------------------------------------------------
# Shan-Chen two-component (D3Q27)
# ---------------------------------------------------------------------------


def sc_two_component_force_27(
    rho1: torch.Tensor,
    rho2: torch.Tensor,
    G_12: float,
    gx: float = 0.0,
    gy: float = 0.0,
    gz: float = 0.0,
    solid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shan-Chen interaction + body forces for two D3Q27 components.

    The neighbour sum gathers rho(x-c_i), so its first moment approximates
    -cs² grad(rho). With F=-G_12 rho Σw_i c_i rho'(x-c_i), G_12 < 0 is repulsive.

    Args:
        rho1:        Density of component 1, shape ``(nz, ny, nx)``.
        rho2:        Density of component 2, shape ``(nz, ny, nx)``.
        G_12:        Coupling constant (< 0 → repulsive → phase separation).
        gx:          x body-force acceleration.
        gy:          y body-force acceleration.
        gz:          z body-force acceleration (negative = downward if z is up).
        solid_mask:  Optional boolean mask ``(nz, ny, nx)`` of solid/wall cells.

    Returns:
        ``(Fx1, Fy1, Fz1, Fx2, Fy2, Fz2)`` each of shape ``(nz, ny, nx)``.
    """
    sx2, sy2, sz2 = _sc_neighbor_weighted_sum_27(rho2, solid_mask)
    Fx1 = -G_12 * rho1 * sx2 + rho1 * gx
    Fy1 = -G_12 * rho1 * sy2 + rho1 * gy
    Fz1 = -G_12 * rho1 * sz2 + rho1 * gz

    sx1, sy1, sz1 = _sc_neighbor_weighted_sum_27(rho1, solid_mask)
    Fx2 = -G_12 * rho2 * sx1 + rho2 * gx
    Fy2 = -G_12 * rho2 * sy1 + rho2 * gy
    Fz2 = -G_12 * rho2 * sz1 + rho2 * gz

    return Fx1, Fy1, Fz1, Fx2, Fy2, Fz2


def collide_sc_two_component_27(
    f1: torch.Tensor,
    f2: torch.Tensor,
    G_12: float = -0.9,
    tau1: float = 1.0,
    tau2: float = 1.0,
    gx: float = 0.0,
    gy: float = 0.0,
    gz: float = 0.0,
    solid_mask: torch.Tensor | None = None,
    use_guo: bool = False,
    C_s: float = 0.0,
    sgs_model: str = "smagorinsky",
    u_eq: str = "self",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shan-Chen two-component BGK collision step for D3Q27.

    Each component undergoes BGK relaxation towards an equilibrium whose
    velocity is shifted by the inter-component interaction force and the
    external body force (gravity).

    Equilibrium velocity for component σ (``u_eq="self"``, the default):

        uᵉq_σ = uσ + τ_σ Fσ / ρ_σ

    With ``u_eq="mixture"`` the equilibrium is built on the mixture
    centre-of-mass velocity (Shan & Doolen 1995) — the D3Q27 counterpart
    of :func:`tensorlbm.multiphase.collide_sc_two_component`:

        u_mix  = (ρ₁u₁ + ρ₂u₂) / (ρ₁ + ρ₂)
        uᵉq_σ  = u_mix + τ_σ Fσ / ρ_σ

    The mixture form couples the components' momentum: each component
    relaxes towards the barycentric velocity, which transmits the viscous
    stress across the diffuse interface (per-component relaxation towards
    u_mix adds exactly (ρ_σ/τ_σ)(u_mix − u_σ) of momentum exchange per
    step; for τ₁ = τ₂ the exchanges sum to zero, so total momentum is
    conserved while the *relative* component velocity decays).  The "self"
    form has no such coupling: two components may carry different
    velocities through the interface.

    Args:
        f1:          Component-1 distribution, shape ``(27, nz, ny, nx)``.
        f2:          Component-2 distribution, shape ``(27, nz, ny, nx)``.
        G_12:        SC coupling constant (< 0 for phase separation).
        tau1:        Relaxation time for component 1.
        tau2:        Relaxation time for component 2.
        gx:          x body-force acceleration.
        gy:          y body-force acceleration.
        gz:          z body-force acceleration.
        solid_mask:  Optional boolean mask ``(nz, ny, nx)`` of solid/wall cells.
        use_guo:     If True, use Guo (2002) second-order forcing instead of
                     the velocity-shift.  Guo forcing adds a correction term
                     Δfᵢ = (1 − 1/(2τ))·wᵢ·[(cᵢ−u)/cs² + (cᵢ·u)·cᵢ/cs⁴]·F
                     which improves stability at high-density gradients and
                     is the standard in waLBerla (``lbm::force_model::GuoField``).
                     Only defined for ``u_eq="self"`` (see below).
        C_s:         SGS model constant.  When > 0, an LES sub-grid model is
                     applied to both component collisions.  Interpreted as the
                     Smagorinsky constant C_s, WALE constant C_w, or Vreman
                     constant C_V depending on *sgs_model*.
        sgs_model:   Sub-grid model selector: ``'smagorinsky'`` (default),
                     ``'wale'``, or ``'vreman'``.  Only active when ``C_s > 0``.
        u_eq:        Equilibrium-velocity convention: ``"self"`` (default,
                     component-specific velocity) or ``"mixture"`` (Shan–Doolen
                     centre-of-mass coupling).  ``"mixture"`` requires the
                     velocity-shift forcing (``use_guo=False``). The Guo
                     kernel is defined for component-specific half-force
                     velocities; a mixture Guo collision is not implemented.  The
                     combination ``u_eq="mixture"`` with ``C_s > 0`` is
                     permitted (the SGS closure only replaces the relaxation
                     rate applied to the same non-equilibrium) but, like all
                     mixture×sub-grid pairings, is unvalidated.

    Returns:
        Updated ``(f1, f2)`` after BGK collision.

    Note
    ----
    With unequal relaxation times the mixture form carries a net momentum
    source (1/tau2 - 1/tau1) * rho1 * rho2 * (u1 - u2) / (rho1 + rho2)
    per collision step (zero for equal taus), which is structurally
    destabilising at strong segregation: with tau = (1.0, 0.75) the 2D
    D2Q9 reference diverges for G_12 <= -1.5 while the "self" form remains
    stable (W5-A record, NaN at step 29 for G_12 = -2.5).  The source term
    is dimension-independent algebra, so the same restriction applies here.

    References
    ----------
    Shan & Doolen (1995) J. Stat. Phys. 81:379 — multicomponent LBM with the
    barycentric (mixture) velocity in the equilibrium.
    """
    _validate_sgs_model(sgs_model)
    if u_eq not in ("self", "mixture"):
        raise ValueError(f"u_eq must be 'self' or 'mixture', got {u_eq!r}")
    if use_guo and u_eq == "mixture":
        raise ValueError(
            "u_eq='mixture' is only defined for the velocity-shift forcing "
            "(use_guo=False); a mixture Guo collision is not implemented"
        )
    device = f1.device
    rho1, ux1, uy1, uz1 = macroscopic27(f1)
    rho2, ux2, uy2, uz2 = macroscopic27(f2)

    Fx1, Fy1, Fz1, Fx2, Fy2, Fz2 = sc_two_component_force_27(
        rho1,
        rho2,
        G_12,
        gx,
        gy,
        gz,
        solid_mask,
    )

    rho1_s = torch.clamp(rho1, min=1e-12)
    rho2_s = torch.clamp(rho2, min=1e-12)

    if use_guo:
        # --- Guo forcing (second-order, waLBerla pattern) ---
        f1_out, f2_out = _bgk_collision_guo_27(
            f1,
            f2,
            rho1,
            rho2,
            ux1,
            uy1,
            uz1,
            ux2,
            uy2,
            uz2,
            Fx1,
            Fy1,
            Fz1,
            Fx2,
            Fy2,
            Fz2,
            tau1,
            tau2,
            device,
            C_s=C_s,
            sgs_model=sgs_model,
            rho1_s=rho1_s,
            rho2_s=rho2_s,
        )
    else:
        # --- Velocity-shift (first-order, original TensorLBM) ---
        if u_eq == "self":
            feq1 = equilibrium27(
                rho1,
                ux1 + tau1 * Fx1 / rho1_s,
                uy1 + tau1 * Fy1 / rho1_s,
                uz1 + tau1 * Fz1 / rho1_s,
            )
            feq2 = equilibrium27(
                rho2,
                ux2 + tau2 * Fx2 / rho2_s,
                uy2 + tau2 * Fy2 / rho2_s,
                uz2 + tau2 * Fz2 / rho2_s,
            )
        else:  # u_eq == "mixture"
            rho_tot = rho1_s + rho2_s
            u_mix_x = (rho1_s * ux1 + rho2_s * ux2) / rho_tot
            u_mix_y = (rho1_s * uy1 + rho2_s * uy2) / rho_tot
            u_mix_z = (rho1_s * uz1 + rho2_s * uz2) / rho_tot
            feq1 = equilibrium27(
                rho1,
                u_mix_x + tau1 * Fx1 / rho1_s,
                u_mix_y + tau1 * Fy1 / rho1_s,
                u_mix_z + tau1 * Fz1 / rho1_s,
            )
            feq2 = equilibrium27(
                rho2,
                u_mix_x + tau2 * Fx2 / rho2_s,
                u_mix_y + tau2 * Fy2 / rho2_s,
                u_mix_z + tau2 * Fz2 / rho2_s,
            )
        if C_s > 0.0:
            tau_eff1 = _compute_tau_eff(
                sgs_model,
                tau1,
                f1 - feq1,
                rho1_s,
                ux1,
                uy1,
                uz1,
                C_s,
            )
            tau_eff2 = _compute_tau_eff(
                sgs_model,
                tau2,
                f2 - feq2,
                rho2_s,
                ux2,
                uy2,
                uz2,
                C_s,
            )
            f1_out = f1 - (f1 - feq1) / tau_eff1.unsqueeze(0)
            f2_out = f2 - (f2 - feq2) / tau_eff2.unsqueeze(0)
        else:
            f1_out = f1 - (f1 - feq1) / tau1
            f2_out = f2 - (f2 - feq2) / tau2

    # Solid cells skip collision.
    if solid_mask is not None:
        mask_4d = solid_mask.unsqueeze(0)  # (1, nz, ny, nx)
        f1_out = torch.where(mask_4d, f1, f1_out)
        f2_out = torch.where(mask_4d, f2, f2_out)

    return f1_out, f2_out


def _bgk_collision_guo_27(
    f1: torch.Tensor,
    f2: torch.Tensor,
    rho1: torch.Tensor,
    rho2: torch.Tensor,
    ux1: torch.Tensor,
    uy1: torch.Tensor,
    uz1: torch.Tensor,
    ux2: torch.Tensor,
    uy2: torch.Tensor,
    uz2: torch.Tensor,
    Fx1: torch.Tensor,
    Fy1: torch.Tensor,
    Fz1: torch.Tensor,
    Fx2: torch.Tensor,
    Fy2: torch.Tensor,
    Fz2: torch.Tensor,
    tau1: float,
    tau2: float,
    device: torch.device,
    C_s: float = 0.0,
    sgs_model: str = "smagorinsky",
    rho1_s: torch.Tensor | None = None,
    rho2_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BGK collision with Guo (2002) second-order forcing for SC two-component (D3Q27).

    The Guo forcing formula:
        Δfᵢ = (1 − 1/(2τ)) · wᵢ · [(cᵢ − u)/cs² + (cᵢ·u)·cᵢ/cs⁴] · F

    This is applied as a post-collision correction to reduce spurious
    currents in multiphase flows — the standard approach used by
    waLBerla (``lbm::force_model::GuoField``).

    When *C_s* > 0 the per-cell effective relaxation time from the selected
    SGS model replaces the scalar τ in both the BGK relaxation and the
    Guo correction factor (1 − 1/(2τ_eff)).

    References
    ----------
    Guo, Zheng & Shi (2002) Phys. Rev. E 65, 046308
    """
    cs2 = 1.0 / 3.0
    cs4 = cs2 * cs2
    # Build weights in the working dtype; casting the float32 table to float64
    # would retain its rounding error in the force moments.
    w = W_EXACT64.to(device=device, dtype=f1.dtype).view(27, 1, 1, 1)
    c = _c_on_27(device)
    cx = c[:, 0].float().view(27, 1, 1, 1)
    cy = c[:, 1].float().view(27, 1, 1, 1)
    cz = c[:, 2].float().view(27, 1, 1, 1)

    if rho1_s is None:
        rho1_s = torch.clamp(rho1, min=1e-12)
    if rho2_s is None:
        rho2_s = torch.clamp(rho2, min=1e-12)

    # Guo uses the physical half-force velocity in BOTH equilibrium and source.
    # BGK then supplies F/(2*tau_eff), and the source supplies the remainder.
    # A tau*F/rho equilibrium shift would count the force twice.
    ux1, uy1, uz1 = ux1 + 0.5 * Fx1 / rho1_s, uy1 + 0.5 * Fy1 / rho1_s, uz1 + 0.5 * Fz1 / rho1_s
    ux2, uy2, uz2 = ux2 + 0.5 * Fx2 / rho2_s, uy2 + 0.5 * Fy2 / rho2_s, uz2 + 0.5 * Fz2 / rho2_s
    feq1 = equilibrium27(rho1, ux1, uy1, uz1)
    feq2 = equilibrium27(rho2, ux2, uy2, uz2)

    # Compute per-cell effective relaxation time if SGS is enabled
    if C_s > 0.0:
        tau_eff1 = _compute_tau_eff(
            sgs_model,
            tau1,
            f1 - feq1,
            rho1_s,
            ux1,
            uy1,
            uz1,
            C_s,
        )
        tau_eff2 = _compute_tau_eff(
            sgs_model,
            tau2,
            f2 - feq2,
            rho2_s,
            ux2,
            uy2,
            uz2,
            C_s,
        )
        # Broadcast (nz, ny, nx) → (1, nz, ny, nx) for division over 27 dirs
        tau_eff1_b = tau_eff1.unsqueeze(0)
        tau_eff2_b = tau_eff2.unsqueeze(0)
        guo_factor1 = (1.0 - 1.0 / (2.0 * tau_eff1)).unsqueeze(0)
        guo_factor2 = (1.0 - 1.0 / (2.0 * tau_eff2)).unsqueeze(0)
    else:
        tau_eff1_b = tau1
        tau_eff2_b = tau2
        guo_factor1 = 1.0 - 1.0 / (2.0 * tau1)
        guo_factor2 = 1.0 - 1.0 / (2.0 * tau2)

    f1_post = f1 - (f1 - feq1) / tau_eff1_b
    f2_post = f2 - (f2 - feq2) / tau_eff2_b

    # Guo correction term for component 1
    cu1 = cx * ux1.unsqueeze(0) + cy * uy1.unsqueeze(0) + cz * uz1.unsqueeze(0)
    term_a1 = (
        (cx - ux1.unsqueeze(0)) * Fx1.unsqueeze(0)
        + (cy - uy1.unsqueeze(0)) * Fy1.unsqueeze(0)
        + (cz - uz1.unsqueeze(0)) * Fz1.unsqueeze(0)
    )
    term_b1 = cu1 * (cx * Fx1.unsqueeze(0) + cy * Fy1.unsqueeze(0) + cz * Fz1.unsqueeze(0))
    delta_f1 = guo_factor1 * w * (term_a1 / cs2 + term_b1 / cs4)

    # Guo correction term for component 2
    cu2 = cx * ux2.unsqueeze(0) + cy * uy2.unsqueeze(0) + cz * uz2.unsqueeze(0)
    term_a2 = (
        (cx - ux2.unsqueeze(0)) * Fx2.unsqueeze(0)
        + (cy - uy2.unsqueeze(0)) * Fy2.unsqueeze(0)
        + (cz - uz2.unsqueeze(0)) * Fz2.unsqueeze(0)
    )
    term_b2 = cu2 * (cx * Fx2.unsqueeze(0) + cy * Fy2.unsqueeze(0) + cz * Fz2.unsqueeze(0))
    delta_f2 = guo_factor2 * w * (term_a2 / cs2 + term_b2 / cs4)

    return f1_post + delta_f1, f2_post + delta_f2


# ---------------------------------------------------------------------------
# Shan-Chen single-component (D3Q27)
# ---------------------------------------------------------------------------


def collide_sc_single_component_27(
    f: torch.Tensor,
    G: float = 5.0,
    tau: float = 1.0,
    psi_fn: Callable[[torch.Tensor], torch.Tensor] = psi_exp,
    gx: float = 0.0,
    gy: float = 0.0,
    gz: float = 0.0,
    solid_mask: torch.Tensor | None = None,
    C_s: float = 0.0,
    sgs_model: str = "smagorinsky",
) -> torch.Tensor:
    """Shan-Chen single-component multiphase BGK collision for D3Q27.

    Args:
        f:           Distribution tensor, shape ``(27, nz, ny, nx)``.
        G:           SC self-coupling constant (> 0 → attractive → phase sep.,
                     library convention; classic −4.0 is exactly critical).
        tau:         Relaxation time.
        psi_fn:      Pseudopotential callable.
        gx:          x body-force acceleration.
        gy:          y body-force acceleration.
        gz:          z body-force acceleration.
        solid_mask:  Optional boolean mask ``(nz, ny, nx)`` of solid/wall cells.
        C_s:         SGS model constant.  When > 0, an LES sub-grid model is
                     applied to the collision.  Interpreted as the Smagorinsky
                     constant C_s, WALE constant C_w, or Vreman constant C_V
                     depending on *sgs_model*.
        sgs_model:   Sub-grid model selector: ``'smagorinsky'`` (default),
                     ``'wale'``, or ``'vreman'``.  Only active when ``C_s > 0``.

    Returns:
        Updated distribution tensor of the same shape.
    """
    _validate_sgs_model(sgs_model)
    rho, ux, uy, uz = macroscopic27(f)
    psi = psi_fn(rho)
    sx, sy, sz = _sc_neighbor_weighted_sum_27(psi, solid_mask)
    rho_s = torch.clamp(rho, min=1e-12)
    Fx = -G * psi * sx + rho * gx
    Fy = -G * psi * sy + rho * gy
    Fz = -G * psi * sz + rho * gz
    feq = equilibrium27(
        rho,
        ux + tau * Fx / rho_s,
        uy + tau * Fy / rho_s,
        uz + tau * Fz / rho_s,
    )
    if C_s > 0.0:
        tau_eff = _compute_tau_eff(
            sgs_model,
            tau,
            f - feq,
            rho_s,
            ux,
            uy,
            uz,
            C_s,
        )
        f_out = f - (f - feq) / tau_eff.unsqueeze(0)
    else:
        f_out = f - (f - feq) / tau
    if solid_mask is not None:
        f_out = torch.where(solid_mask.unsqueeze(0), f, f_out)
    return f_out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    # D3Q27 SC two-component
    "sc_two_component_force_27",
    "collide_sc_two_component_27",
    "init_free_energy_g_3d_27",
    "free_energy_step_3d_27",
    # D3Q27 SC single-component
    "collide_sc_single_component_27",
    # Re-exported pseudopotential helpers (same as 2D / D3Q19)
    "psi_linear",
    "psi_exp",
    "psi_power",
    "psi_carnahan_starling",
    "psi_peng_robinson",
]


def init_free_energy_g_3d_27(
    phi: torch.Tensor,
    ux: torch.Tensor | None = None,
    uy: torch.Tensor | None = None,
    uz: torch.Tensor | None = None,
) -> torch.Tensor:
    """Initialise the D3Q27 FE order-parameter distribution in equilibrium.

    Args:
        phi: Initial phase field, shape ``(nz, ny, nx)``.
        ux:  Initial x-velocity (optional, defaults to zero).
        uy:  Initial y-velocity (optional, defaults to zero).
        uz:  Initial z-velocity (optional, defaults to zero).

    Returns:
        Equilibrium distribution g, shape ``(27, nz, ny, nx)``.
    """
    device = phi.device
    c = _c_on_27(device)
    w = _w_on_27(device).view(27, 1, 1, 1)

    if ux is None:
        ux = torch.zeros_like(phi)
    if uy is None:
        uy = torch.zeros_like(phi)
    if uz is None:
        uz = torch.zeros_like(phi)

    cx = c[:, 0].float().view(27, 1, 1, 1)
    cy = c[:, 1].float().view(27, 1, 1, 1)
    cz = c[:, 2].float().view(27, 1, 1, 1)
    cu = cx * ux.unsqueeze(0) + cy * uy.unsqueeze(0) + cz * uz.unsqueeze(0)
    u_sq = (ux**2 + uy**2 + uz**2).unsqueeze(0)
    return w * phi.unsqueeze(0) * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * u_sq)


def free_energy_step_3d_27(
    f: torch.Tensor,
    g: torch.Tensor,
    tau_f: float = 1.0,
    tau_g: float = 0.7,
    A: float = 0.1,
    B: float = 0.1,
    kappa: float = 0.02,
    Gamma: float = 0.5,
    gx: float = 0.0,
    gy: float = 0.0,
    gz: float = 0.0,
    rho_heavy: float | None = None,
    rho_light: float | None = None,
    C_s: float = 0.0,
    sgs_model: str = "smagorinsky",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Free-Energy two-phase step for D3Q27.

    Two coupled LBM equations:
      • **f**: momentum distribution for total density ρ and velocity u.
      • **g**: order-parameter distribution that advects the phase field φ.

    The Korteweg stress drives interface dynamics.  When *rho_heavy* and
    *rho_light* are given the gravitational body force is scaled by the local
    effective density (Boussinesq buoyancy).

    This follows the same algorithmic pattern as the D3Q19
    :func:`~tensorlbm.multiphase3d.free_energy_step_3d` but uses the
    27-direction velocity set.  The lattice-agnostic phase-field operators
    (chemical potential, Korteweg force) are reused from the
    :mod:`tensorlbm.phasefield` package.

    Args:
        f:          Momentum distribution, shape ``(27, nz, ny, nx)``.
        g:          Order-parameter distribution, shape ``(27, nz, ny, nx)``;
                    its zeroth moment is the phase field φ = Σᵢ gᵢ.
        tau_f:      Relaxation time for momentum (ν = cs²(τ_f − ½)).
        tau_g:      Relaxation time for phase field (M = cs²(τ_g − ½)).
        A:          Double-well coefficient.
        B:          Quartic coefficient.
        kappa:      Interfacial-tension parameter (gradient penalty).
        Gamma:      Phase-field mobility coupling.
        gx:         x body-force acceleration.
        gy:         y body-force acceleration.
        gz:         z body-force acceleration.
        rho_heavy:  Effective density for the φ=+1 phase (Boussinesq buoyancy).
        rho_light:  Effective density for the φ=−1 phase.
        C_s:        SGS model constant.  When > 0, an LES sub-grid model is
                    applied to the *f* collision.  Interpreted as the
                    Smagorinsky constant C_s, WALE constant C_w, or Vreman
                    constant C_V depending on *sgs_model*.
        sgs_model:  Sub-grid model selector: ``'smagorinsky'`` (default),
                    ``'wale'``, or ``'vreman'``.  Only affects the *f*
                    collision when ``C_s > 0``.

    Returns:
        Updated ``(f, g)`` after one collision step.
    """
    _VALID_SGS_MODELS = ("smagorinsky", "wale", "vreman")
    if sgs_model not in _VALID_SGS_MODELS:
        raise ValueError(f"sgs_model must be one of {_VALID_SGS_MODELS}, got {sgs_model!r}")
    device = f.device
    c = _c_on_27(device)
    w = _w_on_27(device)
    cx = c[:, 0].float().view(27, 1, 1, 1)
    cy = c[:, 1].float().view(27, 1, 1, 1)
    cz = c[:, 2].float().view(27, 1, 1, 1)
    w_v = w.view(27, 1, 1, 1)

    # Macroscopic quantities
    rho, ux, uy, uz = macroscopic27(f)
    phi = g.sum(dim=0)  # order parameter

    # Effective density for buoyancy (Boussinesq approximation)
    if rho_heavy is not None and rho_light is not None:
        phi_c = phi.clamp(-1.0, 1.0)
        rho_eff = 0.5 * ((1.0 + phi_c) * rho_heavy + (1.0 - phi_c) * rho_light)
    else:
        rho_eff = rho

    # Chemical potential and Korteweg force (lattice-agnostic, periodic stencil)
    mu = DoubleWellFreeEnergy(A=A, B=B, kappa=kappa).chemical_potential(phi, boundary="periodic")
    force_x, force_y, force_z = force_minus_phi_grad_mu(phi, mu, boundary="periodic")
    Fx = force_x + rho_eff * gx
    Fy = force_y + rho_eff * gy
    Fz = force_z + rho_eff * gz

    rho_s = torch.clamp(rho, min=1e-12)
    ux_eq = ux + tau_f * Fx / rho_s
    uy_eq = uy + tau_f * Fy / rho_s
    uz_eq = uz + tau_f * Fz / rho_s

    # Collision for f (BGK with Korteweg + buoyancy force)
    feq = equilibrium27(rho, ux_eq, uy_eq, uz_eq)
    if C_s > 0.0:
        if sgs_model == "smagorinsky":
            tau_eff = _smagorinsky_tau(
                tau_f,
                _neq_stress_norm_27(f - feq),
                rho_s,
                C_s,
            )
        elif sgs_model == "wale":
            nu_t = _wale_nu_t_3d(ux, uy, uz, C_s)
            tau_eff = _nu_t_to_tau_eff(tau_f, nu_t)
        else:  # vreman
            nu_t = _vreman_nu_t_3d(ux, uy, uz, C_s)
            tau_eff = _nu_t_to_tau_eff(tau_f, nu_t)
        f_out = f - (f - feq) / tau_eff.unsqueeze(0)
    else:
        f_out = f - (f - feq) / tau_f

    # Equilibrium for g  (D=3, cs²=1/3 → diff_factor = 3|c|² − 3)
    cu = cx * ux.unsqueeze(0) + cy * uy.unsqueeze(0) + cz * uz.unsqueeze(0)
    u_sq = (ux**2 + uy**2 + uz**2).unsqueeze(0)
    geq_adv = w_v * phi.unsqueeze(0) * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * u_sq)
    c_sq = cx**2 + cy**2 + cz**2
    diff_factor = c_sq / _CS2 - 3.0  # = 3|c|² − 3;  Σ_i wᵢ diff_factor = 0
    geq_diff = w_v * Gamma * diff_factor * mu.unsqueeze(0)
    geq = geq_adv + geq_diff
    g_out = g - (g - geq) / tau_g

    return f_out, g_out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    # D3Q27 SC two-component
    "sc_two_component_force_27",
    "collide_sc_two_component_27",
    # D3Q27 SC single-component
    "collide_sc_single_component_27",
    # D3Q27 Free-Energy / Phase-Field
    "init_free_energy_g_3d_27",
    "free_energy_step_3d_27",
    # Re-exported pseudopotential helpers (same as 2D / D3Q19)
    "psi_linear",
    "psi_exp",
    "psi_power",
    "psi_carnahan_starling",
    "psi_peng_robinson",
]
