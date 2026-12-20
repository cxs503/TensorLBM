#!/usr/bin/env python3
"""
Sharp analytical solution for MCMP stratified Poiseuille flow with mixture viscosity.
Tests both H=32 (cell-centre) and H=31 (halfway) conventions.
"""

import numpy as np

# Parameters
G = 5e-5
nu1 = 1/6  # lower component viscosity
nu2 = 5/6  # upper component viscosity
rho_heavy = 0.7
rho_light = 0.3

# Mixture viscosities
nu_L_mix = rho_heavy * nu1 + rho_light * nu2
nu_U_mix = rho_light * nu1 + rho_heavy * nu2

print(f"nu_L_mix = {nu_L_mix:.6f}")
print(f"nu_U_mix = {nu_U_mix:.6f}")

# Test H=32 (cell-centre)
H = 32.0
h = 16.0
a_low = -G / (2 * nu_L_mix)
a_up = -G / (2 * nu_U_mix)
k = nu_U_mix / nu_L_mix
b_up = (a_up * (h**2 - H**2) - a_low * h**2) / (H - h + k * h)
b_low = k * b_up
c_up = -a_up * H**2 - b_up * H

Q_L = a_low * h**3 / 3.0 + b_low * h**2 / 2.0
Q_U = a_up * (H**3 - h**3) / 3.0 + b_up * (H * H - h * h) / 2.0 + c_up * (H - h)
Q_total_H32 = Q_L + Q_U
u_ifc_H32 = a_low * h**2 + b_low * h

print(f"\nH=32 (cell-centre):")
print(f"  Q_total = {Q_total_H32:.6f}")
print(f"  u_interface = {u_ifc_H32:.6f}")

# Test H=31 (halfway)
H = 31.0
h = 15.5
a_low = -G / (2 * nu_L_mix)
a_up = -G / (2 * nu_U_mix)
k = nu_U_mix / nu_L_mix
b_up = (a_up * (h**2 - H**2) - a_low * h**2) / (H - h + k * h)
b_low = k * b_up
c_up = -a_up * H**2 - b_up * H

Q_L = a_low * h**3 / 3.0 + b_low * h**2 / 2.0
Q_U = a_up * (H**3 - h**3) / 3.0 + b_up * (H * H - h * h) / 2.0 + c_up * (H - h)
Q_total_H31 = Q_L + Q_U
u_ifc_H31 = a_low * h**2 + b_low * h

print(f"\nH=31 (halfway):")
print(f"  Q_total = {Q_total_H31:.6f}")
print(f"  u_interface = {u_ifc_H31:.6f}")

# Compare with simulation
Q_sim = 0.27033
u_ifc_sim = 0.012597

print(f"\nSimulation (baseline):")
print(f"  Q_total = {Q_sim:.6f}")
print(f"  u_interface = {u_ifc_sim:.6f}")

print(f"\nError vs Simulation:")
print(f"  H=32: Q = {(Q_total_H32 - Q_sim) / Q_sim * 100:.2f}%, u_ifc = {(u_ifc_H32 - u_ifc_sim) / u_ifc_sim * 100:.2f}%")
print(f"  H=31: Q = {(Q_total_H31 - Q_sim) / Q_sim * 100:.2f}%, u_ifc = {(u_ifc_H31 - u_ifc_sim) / u_ifc_sim * 100:.2f}%")
