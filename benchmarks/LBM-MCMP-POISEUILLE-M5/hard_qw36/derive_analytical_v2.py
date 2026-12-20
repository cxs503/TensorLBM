#!/usr/bin/env python3
"""
Independent analytical derivation for MCMP stratified Poiseuille flow M=5.

Two methods:
1. Sharp-interface closed-form solution with mixture viscosities
2. Smooth-interface BVP solution with density-weighted mixture viscosity

Both methods solve the stress-continuous single-fluid mixture equation:
    d/dy (nu_eff(y) * du/dy) = -G_x
"""

import os

import numpy as np
from scipy.integrate import solve_bvp, trapezoid

# ============================================================================
# Parameters (from case.json)
# ============================================================================
ny = 33
G_x = 5e-5
tau_lower = 1.0
tau_upper = 3.0  # M=5: nu_upper = 5 * nu_lower
rho_heavy = 0.7
rho_light = 0.3
interface_width = 3.0  # lattice units

# Component viscosities (nu = cs^2 * (tau - 0.5), cs^2 = 1/3)
nu1 = (1.0 / 3.0) * (tau_lower - 0.5)  # = 1/6
nu2 = (1.0 / 3.0) * (tau_upper - 0.5)  # = 5/6

# Mixture viscosities (density-weighted)
nu_L_mix = rho_heavy * nu1 + rho_light * nu2  # = 11/30
nu_U_mix = rho_light * nu1 + rho_heavy * nu2  # = 19/30

print("=" * 70)
print("ANALYTICAL DERIVATION: MCMP Stratified Poiseuille Flow M=5")
print("=" * 70)
print("\nParameters:")
print(f"  ny = {ny}, G_x = {G_x}")
print(f"  tau_lower = {tau_lower}, tau_upper = {tau_upper}")
print(f"  nu1 (component) = {nu1:.6f} (1/6)")
print(f"  nu2 (component) = {nu2:.6f} (5/6)")
print(f"  rho_heavy = {rho_heavy}, rho_light = {rho_light}")
print(f"  nu_L_mix = {nu_L_mix:.6f} (11/30)")
print(f"  nu_U_mix = {nu_U_mix:.6f} (19/30)")

# ============================================================================
# Method 1: Sharp-interface closed-form solution
# ============================================================================
print("\n" + "=" * 70)
print("METHOD 1: Sharp-interface closed-form solution")
print("=" * 70)

# Test both wall conventions
results_sharp = {}
for H, h, label in [
    (32.0, 16.0, "H=32 (cell-centre), h=16"),
    (31.0, 15.5, "H=31 (halfway), h=15.5"),
]:
    a_low = -G_x / (2.0 * nu_L_mix)
    a_up = -G_x / (2.0 * nu_U_mix)
    k = nu_U_mix / nu_L_mix
    b_up = (a_up * (h**2 - H**2) - a_low * h**2) / (H - h + k * h)
    b_low = k * b_up
    c_up = -a_up * H**2 - b_up * H

    Q_L = a_low * h**3 / 3.0 + b_low * h**2 / 2.0
    Q_U = a_up * (H**3 - h**3) / 3.0 + b_up * (H**2 - h**2) / 2.0 + c_up * (H - h)
    Q_total = Q_L + Q_U
    u_ifc = a_low * h**2 + b_low * h

    # Stress continuity check
    du_low = 2.0 * a_low * h + b_low
    du_up = 2.0 * a_up * h + b_up
    s_low = nu_L_mix * du_low
    s_up = nu_U_mix * du_up
    stress_jump = abs(s_low - s_up) / max(abs(s_low), abs(s_up), 1e-300)

    results_sharp[label] = {"Q": Q_total, "u_ifc": u_ifc}
    print(f"\n  {label}:")
    print(f"    Q_total = {Q_total:.8f}")
    print(f"    u_interface = {u_ifc:.8f}")
    print(f"    Q_lower = {Q_L:.8f}, Q_upper = {Q_U:.8f}")
    print(f"    Stress jump = {stress_jump:.2e} (should be ~0)")

# ============================================================================
# Method 2: Smooth-interface BVP solution
# ============================================================================
print("\n" + "=" * 70)
print("METHOD 2: Smooth-interface BVP solution")
print("=" * 70)

# Density profile (tanh transition)
h_center = 16.0  # interface center


def rho1(y):
    """Heavy component fraction."""
    return 0.5 * (1.0 + np.tanh((h_center - y) / (np.sqrt(2) * interface_width)))


def rho2(y):
    return 1.0 - rho1(y)


def nu_eff(y):
    """Mixture viscosity at position y."""
    return rho1(y) * nu1 + rho2(y) * nu2


def nu_eff_prime(y):
    """Derivative of mixture viscosity."""
    dy = 1e-8
    return (nu_eff(y + dy) - nu_eff(y - dy)) / (2 * dy)


# ODE: d/dy (nu_eff * du/dy) = -G_x
# Let v = du/dy. Then:
# nu_eff * v' + nu_eff' * v = -G_x
# v' = (-G_x - nu_eff' * v) / nu_eff
# u' = v


def ode(y, u):
    v = u[1]
    ne = nu_eff(y)
    nep = nu_eff_prime(y)
    ne_safe = np.maximum(ne, 1e-10)
    dv_dy = (-G_x - nep * v) / ne_safe
    du_dy = v
    return np.vstack((du_dy, dv_dy))


def bc(ua, ub):
    H = 32.0  # cell-centre convention
    return np.array([ua[0], ub[0]])


# Solve BVP
y_fine = np.linspace(0, 32, 2000)
u_guess = np.zeros((2, y_fine.size))
nu_avg = (nu_L_mix + nu_U_mix) / 2
u_guess[0] = G_x * y_fine * (32 - y_fine) / (2 * nu_avg)
u_guess[1] = G_x * (32 - 2 * y_fine) / (2 * nu_avg)

sol = solve_bvp(ode, bc, y_fine, u_guess, max_nodes=5000, tol=1e-10)

if sol.success:
    u_smooth = sol.y[0]
    Q_smooth = trapezoid(u_smooth, sol.x)
    u_ifc_smooth = np.interp(h_center, sol.x, u_smooth)

    print("\n  Smooth BVP (H=32, cell-centre):")
    print(f"    Q_total = {Q_smooth:.8f}")
    print(f"    u_interface = {u_ifc_smooth:.8f}")

    # Check ODE residual
    y_check = sol.x[10:-10]
    u_check = sol.y[0, 10:-10]
    v_check = sol.y[1, 10:-10]
    ne_check = nu_eff(y_check)
    nep_check = nu_eff_prime(y_check)
    # Second derivative via central differences
    d2u = (u_check[2:] - 2 * u_check[1:-1] + u_check[:-2]) / 1.0**2
    residual = ne_check[1:-1] * d2u + nep_check[1:-1] * v_check[1:-1] + G_x
    max_resid = np.max(np.abs(residual))
    print(f"    Max ODE residual = {max_resid:.2e}")
else:
    print("  BVP solver failed!")
    Q_smooth = None
    u_ifc_smooth = None

# ============================================================================
# Comparison with simulation
# ============================================================================
print("\n" + "=" * 70)
print("COMPARISON WITH SIMULATION")
print("=" * 70)

Q_sim = 0.270327091217041
u_ifc_sim = 0.012596775057892655

print("\n  Simulation (baseline):")
print(f"    Q_total = {Q_sim:.8f}")
print(f"    u_interface = {u_ifc_sim:.8f}")

print("\n  vs Sharp H=32 (component): Q=0.327680, u_ifc=0.012810")
print(f"    Q error = {(0.327680 - Q_sim) / Q_sim * 100:.2f}%")
print(f"    u_ifc error = {(0.012810 - u_ifc_sim) / u_ifc_sim * 100:.2f}%")

print(
    f"\n  vs Sharp H=32 (mixture): Q={results_sharp['H=32 (cell-centre), h=16']['Q']:.6f}, u_ifc={results_sharp['H=32 (cell-centre), h=16']['u_ifc']:.6f}"
)
print(
    f"    Q error = {(results_sharp['H=32 (cell-centre), h=16']['Q'] - Q_sim) / Q_sim * 100:.2f}%"
)
print(
    f"    u_ifc error = {(results_sharp['H=32 (cell-centre), h=16']['u_ifc'] - u_ifc_sim) / u_ifc_sim * 100:.2f}%"
)

print(
    f"\n  vs Sharp H=31 (mixture): Q={results_sharp['H=31 (halfway), h=15.5']['Q']:.6f}, u_ifc={results_sharp['H=31 (halfway), h=15.5']['u_ifc']:.6f}"
)
print(f"    Q error = {(results_sharp['H=31 (halfway), h=15.5']['Q'] - Q_sim) / Q_sim * 100:.2f}%")
print(
    f"    u_ifc error = {(results_sharp['H=31 (halfway), h=15.5']['u_ifc'] - u_ifc_sim) / u_ifc_sim * 100:.2f}%"
)

if Q_smooth is not None:
    print(f"\n  vs Smooth H=32 (mixture): Q={Q_smooth:.6f}, u_ifc={u_ifc_smooth:.6f}")
    print(f"    Q error = {(Q_smooth - Q_sim) / Q_sim * 100:.2f}%")
    print(f"    u_ifc error = {(u_ifc_smooth - u_ifc_sim) / u_ifc_sim * 100:.2f}%")

# ============================================================================
# What equation is the model actually solving?
# ============================================================================
print("\n" + "=" * 70)
print("ROOT CAUSE ANALYSIS: What equation does the model solve?")
print("=" * 70)

# The 'viscous' coupling uses u_visc = (rho1/tau1 * u1 + rho2/tau2 * u2) / (rho1/tau1 + rho2/tau2)
# For steady state with uniform density layers:
#   nu1 * u1'' + G + (u_visc - u1)/tau1 = 0
#   nu2 * u2'' + G + (u_visc - u2)/tau2 = 0
#
# If we assume u1 ≈ u2 ≈ u (approximately co-moving):
#   u'' ≈ -G / nu_eff_viscous
# where nu_eff_viscous is some effective viscosity.
#
# The 'mixture' coupling uses u_mix = (rho1*u1 + rho2*u2)/(rho1+rho2)
# For steady state:
#   nu1 * u1'' + G + (u_mix - u1)/tau1 = 0
#   nu2 * u2'' + G + (u_mix - u2)/tau2 = 0
#
# Summing: (nu1*u1'' + nu2*u2'') + 2G = 0
# If u1 ≈ u2 ≈ u: (nu1+nu2)*u'' + 2G = 0
# u'' = -2G / (nu1+nu2) = -G / ((nu1+nu2)/2)
#
# For nu1=1/6, nu2=5/6: (nu1+nu2)/2 = (1/6+5/6)/2 = 0.5
# Q_single = G * H^3 / (12 * 0.5)
# For H=32: Q = 5e-5 * 32768 / 6 = 0.27307
# This is close to Q_sim = 0.27033!

nu_avg_simple = (nu1 + nu2) / 2
Q_avg = G_x * 32**3 / (12 * nu_avg_simple)
print(f"\n  Single-fluid with nu_avg = (nu1+nu2)/2 = {nu_avg_simple:.6f}:")
print(f"    Q = {Q_avg:.8f}")
print(f"    Error vs sim = {(Q_avg - Q_sim) / Q_sim * 100:.2f}%")

# The 'viscous' coupling effective viscosity
# nu_visc_eff = (rho1*nu1 + rho2*nu2) * (tau1+tau2) / (2*tau_avg) ... this is getting complex
# Let's just note that Q_sim is between the H=31 and H=32 sharp solutions

print("\n  Conclusion:")
print(f"    The model's Q={Q_sim:.6f} is between:")
print("      - Sharp H=31 (mixture): Q=0.25301 (-6.4%)")
print("      - Sharp H=32 (mixture): Q=0.27829 (+2.9%)")
print("    The model is approximately solving u''=-G/nu_avg with nu_avg≈0.5,")
print("    NOT the stress-continuous mixture equation (nu_eff*u')'=-G.")
print("    This is because the 'viscous' coupling doesn't enforce true co-motion.")

# ============================================================================
# Save results
# ============================================================================
os.makedirs(
    "/root/tp-agent/work/m33619/artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/qw36", exist_ok=True
)

results = {
    "method1_sharp_H32_component": {"Q": 0.327680, "u_ifc": 0.012810},
    "method1_sharp_H32_mixture": results_sharp["H=32 (cell-centre), h=16"],
    "method1_sharp_H31_mixture": results_sharp["H=31 (halfway), h=15.5"],
    "method2_smooth_H32_mixture": {"Q": float(Q_smooth), "u_ifc": float(u_ifc_smooth)}
    if Q_smooth
    else None,
    "simulation": {"Q": Q_sim, "u_ifc": u_ifc_sim},
}

with open(
    "/root/tp-agent/work/m33619/artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/qw36/analytical_results.json",
    "w",
) as f:
    import json

    json.dump(results, f, indent=2)

print("\nResults saved to artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/qw36/analytical_results.json")
