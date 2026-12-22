"""Three-component entropic KBC collision for D3Q19 / D3Q27.

This module implements the full KBC collision with three distinct segments:
1. **K-segment**: Conservative (2 modes) + Shear (4 modes) with BGK rates ω_ν = 1/τ
2. **B-segment**: Bulk viscosity modes with ω_b (constant or ζ model)
3. **C-segment**: Ghost modes with entropy relaxation rate α solved via Newton/Bisection

Post-collision state:
    f* = f_eq + (1 - 1/τ)·s + (1 - ω_b)·k + α·h

where:
- s: shear (deviatoric) projection, relaxed by exact BGK factor (1 - 1/τ)
- k: kinetic (bulk) projection, relaxed by (1 - ω_b)
- h: higher-order residual (ghost modes), relaxed by entropy-optimal α

References
----------
Karlin, Bösch, Chikatamarla (2014).
*Multi-relaxation time lattice Boltzmann model for high Reynolds number flows.*
"""

from __future__ import annotations

import functools

import torch

from .d3q19 import W_EXACT64 as W19
from .d3q19 import C as C19
from .d3q19 import equilibrium3d, macroscopic3d
from .d3q27 import W_EXACT64 as W27
from .d3q27 import C as C27
from .d3q27 import equilibrium27, macroscopic27

_CS2 = 1.0 / 3.0  # lattice speed of sound squared
_FACTOR = 9.0 / 2.0  # Hermite projection factor = 1 / (2 * cs^4)


# ---------------------------------------------------------------------------
# 1. Discrete entropy functional
# ---------------------------------------------------------------------------


def discrete_entropy(f: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute the discrete Boltzmann entropy H(f) = Σ_i f_i ln(f_i / w_i)."""
    f_safe = torch.clamp(f, min=1e-30)
    return (f_safe * torch.log(f_safe / w)).sum(dim=0)


# ---------------------------------------------------------------------------
# 2. KBC decomposition helpers
# ---------------------------------------------------------------------------


@functools.cache
def _lattice_constants(
    c_tensor: torch.Tensor,
    w_tensor: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Pre-compute lattice views and Hermite basis tensors (cached)."""
    c = c_tensor.to(device=device, dtype=dtype if dtype.is_floating_point else torch.float32)
    w = w_tensor.to(device=device, dtype=dtype if dtype.is_floating_point else torch.float32)
    Q = c.shape[0]
    cx = c[:, 0].view(Q, 1, 1, 1)
    cy = c[:, 1].view(Q, 1, 1, 1)
    cz = c[:, 2].view(Q, 1, 1, 1)
    w_v = w.view(Q, 1, 1, 1)

    c_sq = cx * cx + cy * cy + cz * cz  # |c_i|^2, shape (Q, 1, 1, 1)

    # Full second-order Hermite basis: H_αβ = c_α c_β - cs^2 δ_αβ
    H_xx = cx * cx - _CS2
    H_yy = cy * cy - _CS2
    H_zz = cz * cz - _CS2
    H_xy = cx * cy
    H_xz = cx * cz
    H_yz = cy * cz

    # Deviatoric (traceless) Hermite basis: H_dev_αβ = c_α c_β - (1/3) |c|^2 δ_αβ
    Hd_xx = cx * cx - c_sq / 3.0
    Hd_yy = cy * cy - c_sq / 3.0
    Hd_zz = cz * cz - c_sq / 3.0
    # Off-diagonal components are the same (already traceless)
    Hd_xy = H_xy
    Hd_xz = H_xz
    Hd_yz = H_yz

    return {
        "cx": cx,
        "cy": cy,
        "cz": cz,
        "w": w_v,
        "c_sq": c_sq,
        "H_xx": H_xx,
        "H_yy": H_yy,
        "H_zz": H_zz,
        "H_xy": H_xy,
        "H_xz": H_xz,
        "H_yz": H_yz,
        "Hd_xx": Hd_xx,
        "Hd_yy": Hd_yy,
        "Hd_zz": Hd_zz,
        "Hd_xy": Hd_xy,
        "Hd_xz": Hd_xz,
        "Hd_yz": Hd_yz,
    }


def _kbc_decompose(
    f_neq: torch.Tensor,
    p: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose f_neq into (s, k, h): shear, kinetic (bulk), higher-order.

    * s — second-order deviatoric (traceless) stress projection
    * k — second-order trace (bulk) projection
    * h — residual higher-order (third-order and above)

    s + k + h = f_neq exactly.
    """
    cx, cy, cz, w = p["cx"], p["cy"], p["cz"], p["w"]

    # Second-order stress tensor Π_αβ = Σ_i c_iα c_iβ f_neq,i
    pi_xx = (cx * cx * f_neq).sum(0)
    pi_yy = (cy * cy * f_neq).sum(0)
    pi_zz = (cz * cz * f_neq).sum(0)
    pi_xy = (cx * cy * f_neq).sum(0)
    pi_xz = (cx * cz * f_neq).sum(0)
    pi_yz = (cy * cz * f_neq).sum(0)

    pi_tr = pi_xx + pi_yy + pi_zz

    # Deviatoric (traceless) stress
    pi_dev_xx = pi_xx - pi_tr / 3.0
    pi_dev_yy = pi_yy - pi_tr / 3.0
    pi_dev_zz = pi_zz - pi_tr / 3.0
    # Off-diagonal unchanged
    pi_dev_xy = pi_xy
    pi_dev_xz = pi_xz
    pi_dev_yz = pi_yz

    # Shear (deviatoric) projection: s = (9/2) w [Hd · Π_dev]
    s = (
        _FACTOR
        * w
        * (
            p["Hd_xx"] * pi_dev_xx.unsqueeze(0)
            + p["Hd_yy"] * pi_dev_yy.unsqueeze(0)
            + p["Hd_zz"] * pi_dev_zz.unsqueeze(0)
            + 2.0 * p["Hd_xy"] * pi_dev_xy.unsqueeze(0)
            + 2.0 * p["Hd_xz"] * pi_dev_xz.unsqueeze(0)
            + 2.0 * p["Hd_yz"] * pi_dev_yz.unsqueeze(0)
        )
    )

    # Full second-order projection: f_neq^(2) = (9/2) w [H · Π]
    f_neq_2 = (
        _FACTOR
        * w
        * (
            p["H_xx"] * pi_xx.unsqueeze(0)
            + p["H_yy"] * pi_yy.unsqueeze(0)
            + p["H_zz"] * pi_zz.unsqueeze(0)
            + 2.0 * p["H_xy"] * pi_xy.unsqueeze(0)
            + 2.0 * p["H_xz"] * pi_xz.unsqueeze(0)
            + 2.0 * p["H_yz"] * pi_yz.unsqueeze(0)
        )
    )

    # Kinetic (bulk/trace) part: k = f_neq^(2) - s
    k = f_neq_2 - s

    # Higher-order residual: h = f_neq - f_neq^(2)
    h = f_neq - f_neq_2

    return s, k, h


def kbc_decompose_d3q19(f_neq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KBC decomposition for D3Q19: f_neq → (s, k, h)."""
    p = _lattice_constants(C19, W19, f_neq.device, f_neq.dtype)
    return _kbc_decompose(f_neq, p)


def kbc_decompose_d3q27(f_neq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KBC decomposition for D3Q27: f_neq → (s, k, h)."""
    p = _lattice_constants(C27, W27, f_neq.device, f_neq.dtype)
    return _kbc_decompose(f_neq, p)


# ---------------------------------------------------------------------------
# 3. Entropy-condition 1-D minimisation solvers (vectorised bisection)
# ---------------------------------------------------------------------------


def solve_alpha_entropy(
    feq: torch.Tensor,
    s_relaxed: torch.Tensor,
    k_relaxed: torch.Tensor,
    h: torch.Tensor,
    w: torch.Tensor,
    alpha_init: torch.Tensor,
    max_iter: int = 28,
    tol: float = 1e-8,
) -> torch.Tensor:
    """Solve for the per-cell entropy-optimal ghost coefficient α by bisection.

    Minimises H(f_eq + s_relaxed + k_relaxed + α·h) over the admissibility domain
    (population positivity along the h direction) intersected with the
    physical ghost-relaxation bracket α ∈ [0, 1].

    The entropy H is convex in α (d²H/dα² = Σ h_i² / f_i > 0), so
    the minimum is unique and bisection on dH/dα converges.

    Args:
        feq:           Equilibrium distribution (Q, nz, ny, nx).
        s_relaxed:     Shear projection already relaxed (Q, nz, ny, nx).
        k_relaxed:     Bulk projection already relaxed (Q, nz, ny, nx).
        h:             Higher-order non-equilibrium (Q, nz, ny, nx).
        w:             Lattice weights (Q, 1, 1, 1).
        alpha_init:    Initial guess per cell (nz, ny, nx) (typically 1 - 1/τ).
        max_iter:      Maximum bisection iterations.
        tol:           Convergence tolerance on the bracket width (α resolution).

    Returns:
        Per-cell optimal α tensor of shape (nz, ny, nx).
    """
    # f_base = f at α=0: f_eq + s_relaxed + k_relaxed
    f_base = feq + s_relaxed + k_relaxed

    # --- Admissibility domain (positivity): f_i = f_base_i + α·h_i > 0 ---
    eps_h = 1e-30
    h_safe = torch.where(h.abs() > eps_h, h, torch.full_like(h, eps_h))
    ratio = -f_base / h_safe  # (Q, nz, ny, nx)

    neg_inf = torch.full_like(alpha_init, -1e6)
    pos_inf = torch.full_like(alpha_init, 1e6)

    # Lower bound: max over Q of ratio where h > 0
    pos_mask = h > eps_h
    ratio_pos = torch.where(pos_mask, ratio, neg_inf.unsqueeze(0).expand_as(ratio))
    alpha_lower = ratio_pos.amax(dim=0)

    # Upper bound: min over Q of ratio where h < 0
    neg_mask = h < -eps_h
    ratio_neg = torch.where(neg_mask, ratio, pos_inf.unsqueeze(0).expand_as(ratio))
    alpha_upper = ratio_neg.amin(dim=0)

    # If no constraint from either side (all h ≈ 0), return alpha_init
    no_constraint = (alpha_lower <= -1e5) & (alpha_upper >= 1e5)
    alpha_lower = torch.where(no_constraint, alpha_init, alpha_lower)
    alpha_upper = torch.where(no_constraint, alpha_init, alpha_upper)

    # Clamp alpha_init to the admissibility domain [lower, upper]
    alpha_init = torch.clamp(alpha_init, alpha_lower, alpha_upper)
    # Guarantee lower < upper
    alpha_lower = torch.minimum(alpha_lower, alpha_upper - 1e-10)

    # --- Bisection on dH/dα ---
    # dH/dα = Σ_i h_i [1 + ln(f_i / w_i)]
    for _ in range(max_iter):
        alpha_mid = 0.5 * (alpha_lower + alpha_upper)
        f_mid = feq + s_relaxed + k_relaxed + alpha_mid.unsqueeze(0) * h
        f_safe = torch.clamp(f_mid, min=1e-30)
        dH = (h * (1.0 + torch.log(f_safe / w))).sum(dim=0)

        # Convergence check
        if dH.abs().max().item() < tol:
            break

        # dH > 0 → minimum is to the left → shrink upper
        # dH ≤ 0 → minimum is to the right → shrink lower
        upper_mask = dH > 0
        alpha_upper = torch.where(upper_mask, alpha_mid, alpha_upper)
        alpha_lower = torch.where(~upper_mask, alpha_mid, alpha_lower)

    return 0.5 * (alpha_lower + alpha_upper)


# ---------------------------------------------------------------------------
# 4. Three-component KBC collision operators
# ---------------------------------------------------------------------------


def collide_kbc3_d3q19(
    f: torch.Tensor,
    tau: float,
    omega_b: float = 1.0,
    *,
    max_iter: int = 28,
    tol: float = 1e-8,
    alpha_fixed: float | None = None,
) -> torch.Tensor:
    """Three-component KBC collision for D3Q19.

    f* = f_eq + (1 - 1/τ)·s + (1 - ω_b)·k + α·h

    Args:
        f:         Distribution tensor of shape (19, nz, ny, nx).
        tau:       Shear relaxation time (τ > 0.5).
        omega_b:   Bulk viscosity relaxation rate (ω_b ∈ [0, 1]).
                   ω_b = 1 ⇒ k fully relaxed (pure KBC); ω_b < 1 ⇒ bulk viscosity.
        max_iter:  Maximum bisection iterations for the α-solve.
        tol:       Convergence tolerance on the bracket width (α resolution).
        alpha_fixed: If not None, use this constant α instead of solving.

    Returns:
        Post-collision distribution of the same shape.
    """
    if tau <= 0.5:
        raise ValueError(f"tau must be > 0.5, got {tau}")

    device = f.device
    dtype = f.dtype
    p = _lattice_constants(C19, W19, device, dtype)

    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)
    f_neq = f - feq

    s, k, h = _kbc_decompose(f_neq, p)

    # K-segment: Shear retention factor (exact BGK)
    sigma = 1.0 - 1.0 / tau
    s_relaxed = sigma * s

    # B-segment: Bulk retention factor
    k_relaxed = (1.0 - omega_b) * k

    # C-segment: Ghost retention
    if alpha_fixed is not None:
        alpha = torch.full(rho.shape, alpha_fixed, device=device, dtype=dtype)
    else:
        alpha_init = torch.full(
            rho.shape,
            min(max(sigma, 0.0), 1.0),
            device=device,
            dtype=dtype,
        )
        w = p["w"]
        alpha = solve_alpha_entropy(feq, s_relaxed, k_relaxed, h, w, alpha_init, max_iter=max_iter, tol=tol)

    # Post-collision: f* = f_eq + (1-1/τ)·s + (1-ω_b)·k + α·h
    return feq + s_relaxed + k_relaxed + alpha.unsqueeze(0) * h


def collide_kbc3_d3q27(
    f: torch.Tensor,
    tau: float,
    omega_b: float = 1.0,
    *,
    max_iter: int = 28,
    tol: float = 1e-8,
    alpha_fixed: float | None = None,
) -> torch.Tensor:
    """Three-component KBC collision for D3Q27.

    Same algorithm as collide_kbc3_d3q19 but for the 27-velocity lattice.

    Args:
        f:         Distribution tensor of shape (27, nz, ny, nx).
        tau:       Shear relaxation time (τ > 0.5).
        omega_b:   Bulk viscosity relaxation rate (ω_b ∈ [0, 1]).
        max_iter:  Maximum bisection iterations for the α-solve.
        tol:       Convergence tolerance on the bracket width (α resolution).
        alpha_fixed: If not None, use this constant α instead of solving.

    Returns:
        Post-collision distribution of the same shape.
    """
    if tau <= 0.5:
        raise ValueError(f"tau must be > 0.5, got {tau}")

    device = f.device
    dtype = f.dtype
    p = _lattice_constants(C27, W27, device, dtype)

    rho, ux, uy, uz = macroscopic27(f)
    feq = equilibrium27(rho, ux, uy, uz)
    f_neq = f - feq

    s, k, h = _kbc_decompose(f_neq, p)

    sigma = 1.0 - 1.0 / tau
    s_relaxed = sigma * s
    k_relaxed = (1.0 - omega_b) * k

    if alpha_fixed is not None:
        alpha = torch.full(rho.shape, alpha_fixed, device=device, dtype=dtype)
    else:
        alpha_init = torch.full(
            rho.shape,
            min(max(sigma, 0.0), 1.0),
            device=device,
            dtype=dtype,
        )
        w = p["w"]
        alpha = solve_alpha_entropy(feq, s_relaxed, k_relaxed, h, w, alpha_init, max_iter=max_iter, tol=tol)

    return feq + s_relaxed + k_relaxed + alpha.unsqueeze(0) * h
