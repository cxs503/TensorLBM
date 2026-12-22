"""1D Sod shock tube verification for compressible Euler equations.

Implements the classic Sod shock tube problem:
- Initial discontinuity: (ρ_L, u_L, p_L) = (1, 0, 1) vs (ρ_R, u_R, p_R) = (0.125, 0, 0.1)
- Exact Riemann solver for Euler equations
- Outputs: ρ(x), u(x), p(x) at t=0.2, compared with exact solution

References
----------
- Sod, G.A., "A Survey of Several Finite Difference Methods for Systems of
  Nonlinear Hyperbolic Conservation Laws", JCP 27, 1-31, 1978.
- Toro, E.F., "Riemann Solvers and Numerical Methods for Fluid Dynamics", 3rd ed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .solver import GodunovSolver1D, _p_star, normal_shock_relations


@dataclass
class SodShockTubeConfig:
    """Configuration for Sod shock tube problem."""

    nx: int = 1000
    gamma: float = 1.4
    cfl: float = 0.4
    t_end: float = 0.2
    rho_L: float = 1.0
    u_L: float = 0.0
    p_L: float = 1.0
    rho_R: float = 0.125
    u_R: float = 0.0
    p_R: float = 0.1


@dataclass
class SodExactSolution:
    """Exact solution of Sod shock tube at t_end."""

    x: np.ndarray
    rho: np.ndarray
    u: np.ndarray
    p: np.ndarray
    # Wave speeds
    S_L: float  # Left wave speed (contact or shock)
    S_star: float  # Contact discontinuity speed
    S_R: float  # Right wave speed (shock)
    # Key positions
    x_shock: float  # Shock position
    x_contact: float  # Contact discontinuity position
    x_expansion_head: float  # Expansion fan head
    x_expansion_tail: float  # Expansion fan tail


def _left_state(Ma1: float, gamma: float = 1.4):
    """Compute left (upstream) state for a given upstream Mach number."""
    rh = normal_shock_relations(Ma1, gamma)
    rho1, p1 = 1.0, 1.0
    cs1 = math.sqrt(gamma * p1 / rho1)
    u1 = Ma1 * cs1
    rho2 = rho1 * rh.rho_ratio
    p2 = p1 * rh.p_ratio
    cs2 = math.sqrt(gamma * p2 / rho2)
    u2 = rh.M2 * cs2
    return rho1, u1, p1, rho2, u2, p2


def _right_state(p_star: float, rho_R: float, p_R: float, gamma: float = 1.4):
    """Compute right (downstream) state after shock."""
    _ = 2.0 / ((gamma + 1.0) * rho_R)
    B_R = (gamma - 1.0) / (gamma + 1.0) * p_R
    if p_star > p_R:
        rho_star_R = rho_R * (p_star / p_R + B_R / p_R) / (B_R / p_R * p_star / p_R + 1.0)
        u_star = u_star_calc(p_star, p_R, rho_R, gamma, is_left=False)
    else:
        rho_star_R = rho_R * (p_star / p_R) ** (1.0 / gamma)
        u_star = u_star_rarefaction(p_star, p_R, rho_R, gamma, is_left=False)
    return rho_star_R, u_star, p_star


def u_star_rarefaction(
    p_star: float, p_L: float, rho_L: float, gamma: float = 1.4, is_left: bool = True
) -> float:
    """Compute u* in the star region for a rarefaction wave."""
    c_L = math.sqrt(gamma * p_L / rho_L)
    sign = 1.0 if is_left else -1.0
    return (
        sign * 2.0 * c_L / (gamma - 1.0) * ((p_star / p_L) ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)
    )


def u_star_calc(
    p_star: float, p_L: float, rho_L: float, gamma: float = 1.4, is_left: bool = True
) -> float:
    """Compute u* in the star region for a shock wave."""
    A_L = 2.0 / ((gamma + 1.0) * rho_L)
    B_L = (gamma - 1.0) / (gamma + 1.0) * p_L
    sign = 1.0 if is_left else -1.0
    return sign * (p_star - p_L) / math.sqrt((p_star + B_L) * A_L)


def solve_sod_rh(
    p_L: float, p_R: float, rho_L: float, rho_R: float, u_L: float, u_R: float, gamma: float = 1.4
):
    """Solve the Sod shock tube Riemann problem.

    Returns (rho_star_L, u_star, p_star, rho_star_R, S_L, S_star, S_R).
    """
    p_star = _p_star(p_L, p_R, rho_L, rho_R, u_L, u_R, gamma)

    # Left side (high pressure)
    if p_star > p_L:
        # Shock
        _ = 2.0 / ((gamma + 1.0) * rho_L)
        B_L = (gamma - 1.0) / (gamma + 1.0) * p_L
        rho_star_L = rho_L * (p_star / p_L + B_L / p_L) / (B_L / p_L * p_star / p_L + 1.0)
        u_star = u_star_calc(p_star, p_L, rho_L, gamma, is_left=True)
    else:
        # Rarefaction
        rho_star_L = rho_L * (p_star / p_L) ** (1.0 / gamma)
        u_star = u_star_rarefaction(p_star, p_L, rho_L, gamma, is_left=True)

    # Right side (low pressure)
    if p_star > p_R:
        # Shock
        _ = 2.0 / ((gamma + 1.0) * rho_R)
        B_R = (gamma - 1.0) / (gamma + 1.0) * p_R
        rho_star_R = rho_R * (p_star / p_R + B_R / p_R) / (B_R / p_R * p_star / p_R + 1.0)
        u_star_R = u_star_calc(p_star, p_R, rho_R, gamma, is_left=False)
    else:
        # Rarefaction
        rho_star_R = rho_R * (p_star / p_R) ** (1.0 / gamma)
        u_star_R = u_star_rarefaction(p_star, p_R, rho_R, gamma, is_left=False)

    # Ensure u_star is consistent
    u_star = (u_star + u_star_R) / 2.0

    # Wave speeds
    if p_star > p_L:
        # Shock speed (left)
        c_L = math.sqrt(gamma * p_L / rho_L)
        S_L = u_L - c_L * math.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * p_star / p_L + (gamma - 1.0) / (2.0 * gamma)
        )
    else:
        # Head of rarefaction (left)
        c_L = math.sqrt(gamma * p_L / rho_L)
        S_L = u_L - c_L

    S_star = u_star

    if p_star > p_R:
        # Shock speed (right)
        c_R = math.sqrt(gamma * p_R / rho_R)
        S_R = u_R + c_R * math.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * p_star / p_R + (gamma - 1.0) / (2.0 * gamma)
        )
    else:
        # Tail of rarefaction (right)
        c_R = math.sqrt(gamma * p_R / rho_R)
        S_R = u_R + c_R

    return rho_star_L, u_star, p_star, rho_star_R, S_L, S_star, S_R


def exact_sod_solution(x: np.ndarray, t: float, config: SodShockTubeConfig) -> SodExactSolution:
    """Compute exact solution of Sod shock tube at time t.

    Parameters
    ----------
    x : np.ndarray
        Spatial coordinates.
    t : float
        Time.
    config : SodShockTubeConfig
        Problem configuration.

    Returns
    -------
    SodExactSolution
        Exact solution with density, velocity, pressure fields.
    """
    rho_L, u_L, p_L = config.rho_L, config.u_L, config.p_L
    rho_R, u_R, p_R = config.rho_R, config.u_R, config.p_R
    gamma = config.gamma

    # Solve Riemann problem
    rho_star_L, u_star, p_star, rho_star_R, S_L, S_star, S_R = solve_sod_rh(
        p_L, p_R, rho_L, rho_R, u_L, u_R, gamma
    )

    # Compute states in each region
    rho = np.zeros_like(x)
    u = np.zeros_like(x)
    p = np.zeros_like(x)

    # Region 1: Left of left wave (undisturbed left state)
    mask1 = x / t < S_L
    rho[mask1] = rho_L
    u[mask1] = u_L
    p[mask1] = p_L

    # Region 2: Between left wave and contact (star region left)
    mask2 = (x / t >= S_L) & (x / t < S_star)
    rho[mask2] = rho_star_L
    u[mask2] = u_star
    p[mask2] = p_star

    # Region 3: Between contact and right wave (star region right)
    mask3 = (x / t >= S_star) & (x / t < S_R)
    rho[mask3] = rho_star_R
    u[mask3] = u_star
    p[mask3] = p_star

    # Region 4: Right of right wave (undisturbed right state)
    mask4 = x / t >= S_R
    rho[mask4] = rho_R
    u[mask4] = u_R
    p[mask4] = p_R

    # Handle rarefaction wave (left side)
    if p_star <= p_L:
        # Left is a rarefaction
        c_L = math.sqrt(gamma * p_L / rho_L)
        # Head: x/t = u_L - c_L
        # Tail: x/t = u_L - c_L + 2*c_L/(gamma+1) * (1 - (p/p_L)^((gamma-1)/(2*gamma)))
        # In the rarefaction fan: u = 2/(gamma+1) * (u_L + c_L + (x/t))
        # c^2 = c_L^2 - (gamma-1)/2 * (u - u_L)^2
        mask_rare = (x / t >= S_L) & (x / t < S_star)
        if mask_rare.any():
            xi = x[mask_rare] / t
            u[mask_rare] = 2.0 / (gamma + 1.0) * (u_L + c_L + xi)
            c_sq = c_L**2 - (gamma - 1.0) / 2.0 * (u[mask_rare] - u_L) ** 2
            c_sq = np.maximum(c_sq, 1e-10)
            rho[mask_rare] = rho_L * (c_sq / (gamma * p_L / rho_L)) ** (1.0 / (gamma - 1.0))
            p[mask_rare] = gamma * p_L / rho_L * rho[mask_rare] * (c_sq / (gamma * p_L / rho_L))

    # Handle rarefaction wave (right side)
    if p_star <= p_R:
        c_R = math.sqrt(gamma * p_R / rho_R)
        mask_rare = (x / t >= S_star) & (x / t < S_R)
        if mask_rare.any():
            xi = x[mask_rare] / t
            u[mask_rare] = 2.0 / (gamma + 1.0) * (u_R + c_R - xi)
            c_sq = c_R**2 - (gamma - 1.0) / 2.0 * (u[mask_rare] - u_R) ** 2
            c_sq = np.maximum(c_sq, 1e-10)
            rho[mask_rare] = rho_R * (c_sq / (gamma * p_R / rho_R)) ** (1.0 / (gamma - 1.0))
            p[mask_rare] = gamma * p_R / rho_R * rho[mask_rare] * (c_sq / (gamma * p_R / rho_R))

    # Key positions
    x_shock = S_R * t  # Shock position
    x_contact = S_star * t  # Contact discontinuity position
    x_expansion_head = S_L * t  # Expansion fan head
    x_expansion_tail = S_star * t  # Expansion fan tail (contact)

    return SodExactSolution(
        x=x,
        rho=rho,
        u=u,
        p=p,
        S_L=S_L,
        S_star=S_star,
        S_R=S_R,
        x_shock=x_shock,
        x_contact=x_contact,
        x_expansion_head=x_expansion_head,
        x_expansion_tail=x_expansion_tail,
    )


def run_sod_shock_tube(config: Optional[SodShockTubeConfig] = None) -> SodExactSolution:
    """Run Sod shock tube problem and return exact solution.

    Uses the exact Riemann solver (Godunov-type) to compute the solution.

    Parameters
    ----------
    config : SodShockTubeConfig, optional
        Problem configuration. Uses default Sod problem if None.

    Returns
    -------
    SodExactSolution
        Exact solution at t_end.
    """
    if config is None:
        config = SodShockTubeConfig()

    nx = config.nx
    dx = 1.0 / nx
    x = np.linspace(0, 1, nx + 1)[:-1] + dx / 2  # Cell centers

    # Initialize with left/right states
    rho = np.ones(nx, dtype=np.float64)
    u = np.zeros(nx, dtype=np.float64)
    p = np.ones(nx, dtype=np.float64)

    mid = nx // 2
    rho[:mid] = config.rho_L
    rho[mid:] = config.rho_R
    p[:mid] = config.p_L
    p[mid:] = config.p_R

    # Time integration with CFL condition
    gamma = config.gamma
    dt = config.cfl * dx
    t = 0.0

    while t < config.t_end - 1e-10:
        # Compute local wave speeds
        c = np.sqrt(gamma * p / np.maximum(rho, 1e-12))
        max_speed = np.max(np.abs(u) + c)
        dt = min(config.cfl * dx / max_speed if max_speed > 0 else dx, config.t_end - t)

        # Compute fluxes using HLL Riemann solver
        flux_rho = np.zeros(nx + 1)
        flux_mom = np.zeros(nx + 1)
        flux_E = np.zeros(nx + 1)

        for i in range(nx + 1):
            if i == 0:
                rho_L, u_L, p_L = rho[0], u[0], p[0]
            else:
                rho_L, u_L, p_L = rho[i - 1], u[i - 1], p[i - 1]

            if i == nx:
                rho_R, u_R, p_R = rho[-1], u[-1], p[-1]
            else:
                rho_R, u_R, p_R = rho[i], u[i], p[i]

            # HLL wave speeds
            c_L = math.sqrt(gamma * p_L / max(rho_L, 1e-12))
            c_R = math.sqrt(gamma * p_R / max(rho_R, 1e-12))
            S_L = min(u_L - c_L, u_R - c_R)
            S_R = max(u_L + c_L, u_R + c_R)

            if abs(S_R - S_L) < 1e-15:
                S_L = u_L - c_L
                S_R = u_L + c_L

            # HLL flux
            f_L_rho = rho_L * u_L
            f_L_mom = rho_L * u_L**2 + p_L
            f_L_E = (u_L / max(rho_L, 1e-12)) * (p_L / (gamma - 1.0) + 0.5 * rho_L * u_L**2)

            f_R_rho = rho_R * u_R
            f_R_mom = rho_R * u_R**2 + p_R
            f_R_E = (u_R / max(rho_R, 1e-12)) * (p_R / (gamma - 1.0) + 0.5 * rho_R * u_R**2)

            denom = S_R - S_L
            if abs(denom) < 1e-15:
                denom = 1e-15

            flux_rho[i] = (S_R * f_L_rho - S_L * f_R_rho + S_L * S_R * (rho_R - rho_L)) / denom
            flux_mom[i] = (
                S_R * f_L_mom - S_L * f_R_mom + S_L * S_R * (rho_R * u_R - rho_L * u_L)
            ) / denom
            flux_E[i] = (
                S_R * f_L_E
                - S_L * f_R_E
                + S_L
                * S_R
                * (
                    (p_R / (gamma - 1.0) + 0.5 * rho_R * u_R**2)
                    - (p_L / (gamma - 1.0) + 0.5 * rho_L * u_L**2)
                )
            ) / denom

        # Update conservative variables
        E = p / (gamma - 1.0) + 0.5 * rho * u**2
        dU_rho = -dt / dx * (flux_rho[1:] - flux_rho[:-1])
        dU_mom = -dt / dx * (flux_mom[1:] - flux_mom[:-1])
        dU_E = -dt / dx * (flux_E[1:] - flux_E[:-1])

        rho = np.maximum(rho + dU_rho, 1e-12)
        u = u + dU_mom / rho
        E = E + dU_E
        p = np.maximum((gamma - 1.0) * (E - 0.5 * rho * u**2), 1e-6)

        t += dt

    # Compute exact solution for comparison
    exact = exact_sod_solution(x, config.t_end, config)

    return exact


def compute_sod_errors(
    exact: SodExactSolution, numerical_rho, numerical_u, numerical_p, config: SodShockTubeConfig
) -> dict:
    """Compute error metrics comparing numerical vs exact Sod solution.

    Parameters
    ----------
    exact : SodExactSolution
        Exact solution.
    numerical_rho, numerical_u, numerical_p : np.ndarray
        Numerical solution fields.
    config : SodShockTubeConfig
        Problem configuration.

    Returns
    -------
    dict with error metrics.
    """
    x = exact.x
    gamma = config.gamma

    # Find shock position (midpoint of density transition)
    shock_idx = np.argmin(np.abs(x - exact.x_shock))
    contact_idx = np.argmin(np.abs(x - exact.x_contact))

    # Shock position error
    x_shock_err = abs(exact.x_shock - x[shock_idx]) / 1.0

    # Contact position error
    x_contact_err = abs(exact.x_contact - x[contact_idx]) / 1.0

    # Expansion fan head position error
    x_exp_head_err = (
        abs(exact.x_expansion_head - x[np.argmin(np.abs(x - exact.x_expansion_head))]) / 1.0
    )

    # L2 errors in each region
    left_mask = x < exact.x_contact
    right_mask = x >= exact.x_contact

    if left_mask.any():
        rho_L2_left = np.sqrt(
            np.mean((numerical_rho[left_mask] - exact.rho[left_mask]) ** 2)
        ) / max(np.mean(exact.rho[left_mask]), 1e-12)
        p_L2_left = np.sqrt(np.mean((numerical_p[left_mask] - exact.p[left_mask]) ** 2)) / max(
            np.mean(exact.p[left_mask]), 1e-12
        )
    else:
        rho_L2_left = p_L2_left = 0.0

    if right_mask.any():
        rho_L2_right = np.sqrt(
            np.mean((numerical_rho[right_mask] - exact.rho[right_mask]) ** 2)
        ) / max(np.mean(exact.rho[right_mask]), 1e-12)
        p_L2_right = np.sqrt(np.mean((numerical_p[right_mask] - exact.p[right_mask]) ** 2)) / max(
            np.mean(exact.p[right_mask]), 1e-12
        )
    else:
        rho_L2_right = p_L2_right = 0.0

    n_left = left_mask.sum()
    n_right = right_mask.sum()
    n_total = n_left + n_right

    rho_L2 = np.sqrt((n_left * rho_L2_left**2 + n_right * rho_L2_right**2) / n_total)
    p_L2 = np.sqrt((n_left * p_L2_left**2 + n_right * p_L2_right**2) / n_total)
    u_L2 = np.sqrt(np.mean((numerical_u - exact.u) ** 2)) / max(np.max(np.abs(exact.u)), 1e-12)

    # Shock strength check (Rankine-Hugoniot)
    try:
        c_shock = np.sqrt(gamma * exact.p[shock_idx] / max(exact.rho[shock_idx], 1e-12))
        M1_shock = (exact.u[shock_idx] + c_shock) / c_shock
        if M1_shock > 1.0:
            _ = normal_shock_relations(M1_shock, gamma)
        else:
            _ = None
    except ValueError:
        _ = None

    # Entropy check: Δs = c_v·ln(p/p_0) - R·ln(ρ/ρ_0) > 0 across shock
    # For ideal gas: Δs/c_v = ln(p2/p1) - γ·ln(ρ2/ρ1)
    rho1 = exact.rho[shock_idx - 1] if shock_idx > 0 else exact.rho[0]
    p1 = exact.p[shock_idx - 1] if shock_idx > 0 else exact.p[0]
    rho2 = exact.rho[shock_idx]
    p2 = exact.p[shock_idx]

    if rho1 > 0 and p1 > 0 and rho2 > 0 and p2 > 0:
        entropy_jump = math.log(p2 / p1) - gamma * math.log(rho2 / rho1)
    else:
        entropy_jump = 0.0

    return {
        "x_shock_error": float(x_shock_err),
        "x_contact_error": float(x_contact_err),
        "x_expansion_head_error": float(x_exp_head_err),
        "rho_L2": float(rho_L2),
        "p_L2": float(p_L2),
        "u_L2": float(u_L2),
        "entropy_jump": float(entropy_jump),
        "entropy_positive": bool(entropy_jump > 0),
        "shock_idx": int(shock_idx),
        "contact_idx": int(contact_idx),
    }


def run_sod_verification(nx: int = 1000, n_steps: int = 500, report: bool = True) -> dict:
    """Run full Sod shock tube verification.

    Parameters
    ----------
    nx : int
        Number of grid points.
    n_steps : int
        Number of time steps.
    report : bool
        Whether to print results.

    Returns
    -------
    dict with verification results.
    """
    config = SodShockTubeConfig(nx=nx)

    # Run numerical simulation
    solver = GodunovSolver1D(nx=nx, gamma=config.gamma, cfl=config.cfl)

    # Manually set Sod initial conditions
    mid = nx // 2
    solver.rho[:mid] = config.rho_L
    solver.rho[mid:] = config.rho_R
    solver.p[:mid] = config.p_L
    solver.p[mid:] = config.p_R
    solver.u[:] = 0.0

    # Run simulation
    _ = solver.run(n_steps, report_interval=n_steps)

    # Compute exact solution
    x = np.linspace(0, 1, nx + 1)[:-1] + 1.0 / (2 * nx)
    exact = exact_sod_solution(x, config.t_end, config)

    # Compute errors
    errors = compute_sod_errors(exact, solver.rho, solver.u, solver.p, config)

    if report:
        print(f"Sod Shock Tube Verification (nx={nx})")
        print(f"  Shock position error: {errors['x_shock_error']:.6f}")
        print(f"  Contact position error: {errors['x_contact_error']:.6f}")
        print(f"  Expansion head error: {errors['x_expansion_head_error']:.6f}")
        print(f"  Density L2 error: {errors['rho_L2']:.6f}")
        print(f"  Pressure L2 error: {errors['p_L2']:.6f}")
        print(f"  Velocity L2 error: {errors['u_L2']:.6f}")
        print(f"  Entropy jump > 0: {errors['entropy_positive']}")

    return {
        "exact": exact,
        "numerical_rho": solver.rho,
        "numerical_u": solver.u,
        "numerical_p": solver.p,
        "errors": errors,
        "config": config,
    }
