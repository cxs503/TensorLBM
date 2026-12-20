#!/usr/bin/env python3
"""
Analytical solution for MCMP stratified Poiseuille flow with diffuse interface.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_bvp

# Parameters
ny = 33
G = 5e-5
nu1 = 1 / 6  # lower component viscosity
nu2 = 5 / 6  # upper component viscosity
rho_heavy = 0.7
rho_light = 0.3
interface_width = 3.0  # lattice units
h_center = 16.0  # interface center (lattice units)


# Density profile (smooth transition)
def rho1(y):
    """Heavy component fraction as a function of y."""
    return 0.5 * (1.0 + np.tanh((h_center - y) / (np.sqrt(2) * interface_width)))


def rho2(y):
    return 1.0 - rho1(y)


def nu_eff(y):
    return rho1(y) * nu1 + rho2(y) * nu2


def nu_eff_prime(y):
    """Derivative of nu_eff."""
    dy = 1e-5
    return (nu_eff(y + dy) - nu_eff(y - dy)) / (2 * dy)


# ODE: d/dy ( nu_eff(y) * du/dy ) = -G
# Let v = du/dy. Then d/dy ( nu_eff * v ) = -G.
# nu_eff * v' + nu_eff' * v = -G.
# v' = (-G - nu_eff' * v) / nu_eff.
# u' = v.


def ode(y, u):
    v = u[1]
    nu_eff_val = nu_eff(y)
    nu_eff_p = nu_eff_prime(y)

    # Avoid division by zero
    mask = nu_eff_val < 1e-10
    nu_eff_val_safe = np.where(mask, 1e-10, nu_eff_val)

    dv_dy = (-G - nu_eff_p * v) / nu_eff_val_safe
    du_dy = v
    return np.vstack((du_dy, dv_dy))


def bc(ua, ub):
    # No-slip at walls: u(0) = 0, u(H) = 0
    H = 32.0
    return np.array([ua[0], ub[0] - 0.0])


# Solve on a fine grid
y_fine = np.linspace(0, 32, 1000)
u_init = np.zeros((2, y_fine.size))
# Initial guess: parabolic profile
u_init[0] = G * y_fine * (32 - y_fine) / (2 * nu1)  # rough guess
u_init[1] = G * (32 - 2 * y_fine) / (2 * nu1)

sol = solve_bvp(ode, bc, y_fine, u_init, max_nodes=5000)

if sol.success:
    u_smooth = sol.y[0]
    Q_smooth = np.trapezoid(u_smooth, sol.x)
    u_interface_smooth = np.interp(h_center, sol.x, u_smooth)

    print("Smooth Analytical Solution (H=32):")
    print(f"  Q_total = {Q_smooth:.6f}")
    print(f"  u_interface = {u_interface_smooth:.6f}")

    # Compare with simulation
    Q_sim = 0.27033
    u_ifc_sim = 0.012597
    print("\nSimulation (baseline):")
    print(f"  Q_total = {Q_sim:.6f}")
    print(f"  u_interface = {u_ifc_sim:.6f}")

    print("\nError vs Simulation:")
    print(f"  Q error = {(Q_smooth - Q_sim) / Q_sim * 100:.2f}%")
    print(f"  u_ifc error = {(u_interface_smooth - u_ifc_sim) / u_ifc_sim * 100:.2f}%")

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(sol.x, u_smooth, "b-", label="Smooth Analytical (MCMP)")
    plt.axvline(h_center, color="r", linestyle="--", label=f"Interface (y={h_center})")
    plt.xlabel("y (lattice units)")
    plt.ylabel("u (lattice units)")
    plt.title("Velocity Profile: Smooth Analytical vs Simulation")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "/root/tp-agent/work/m33619/artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/qw36/velocity_profile_smooth.png"
    )
    plt.close()

    # Also compute sharp-interface solution for comparison
    # Lower layer: nu = nu1, Upper layer: nu = nu2
    # H = 32, h = 16
    H = 32.0
    h = 16.0
    a_low = -G / (2 * nu1)
    a_up = -G / (2 * nu2)
    k = nu2 / nu1
    b_up = (a_up * (h**2 - H**2) - a_low * h**2) / (H - h + k * h)
    b_low = k * b_up
    c_up = -a_up * H**2 - b_up * H

    y_sharp = np.linspace(0, H, 1000)
    u_sharp = np.where(
        y_sharp <= h,
        a_low * y_sharp**2 + b_low * y_sharp,
        a_up * y_sharp**2 + b_up * y_sharp + c_up,
    )
    Q_sharp = np.trapezoid(u_sharp, y_sharp)
    u_ifc_sharp = np.interp(h, y_sharp, u_sharp)

    print("\nSharp Analytical Solution (H=32, Component Viscosities):")
    print(f"  Q_total = {Q_sharp:.6f}")
    print(f"  u_interface = {u_ifc_sharp:.6f}")
    print(f"  Error vs Sim: Q = {(Q_sharp - Q_sim) / Q_sim * 100:.2f}%")

    plt.figure(figsize=(10, 6))
    plt.plot(sol.x, u_smooth, "b-", label="Smooth Analytical (MCMP)")
    plt.plot(y_sharp, u_sharp, "r--", label="Sharp Analytical (Component)")
    plt.axvline(h, color="g", linestyle=":", label=f"Sharp Interface (y={h})")
    plt.xlabel("y (lattice units)")
    plt.ylabel("u (lattice units)")
    plt.title("Velocity Profile: Smooth vs Sharp Analytical")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "/root/tp-agent/work/m33619/artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/qw36/velocity_profile_comparison.png"
    )
    plt.close()

else:
    print("Solver failed.")
