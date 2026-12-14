#!/usr/bin/env python3
"""Debug script for Poiseuille flow - correct simple body force v7."""

import numpy as np
import math

# ---------------------------------------------------------------------------
# D2Q9 lattice constants
# ---------------------------------------------------------------------------
C = np.array([
    [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
    [1, 1], [-1, 1], [-1, -1], [1, -1]
], dtype=np.int64)
W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
CS2 = 1.0 / 3.0

# ---------------------------------------------------------------------------
# Equilibrium distribution
# ---------------------------------------------------------------------------
def equilibrium(rho, ux, uy):
    """D2Q9 equilibrium distribution."""
    usq = ux**2 + uy**2
    cx = C[:, 0, np.newaxis, np.newaxis]
    cy = C[:, 1, np.newaxis, np.newaxis]
    cu = cx * ux[np.newaxis, :, :] + cy * uy[np.newaxis, :, :]
    return W[:, np.newaxis, np.newaxis] * rho[np.newaxis, :, :] * (1.0 + 3.0*cu + 4.5*cu**2 - 1.5*usq[np.newaxis, :, :])

# ---------------------------------------------------------------------------
# Macroscopic quantities
# ---------------------------------------------------------------------------
def macroscopic(f):
    """Compute density and velocity from distribution functions."""
    rho = f.sum(axis=0)
    cx = C[:, 0, np.newaxis, np.newaxis]
    cy = C[:, 1, np.newaxis, np.newaxis]
    ux = (f * cx).sum(axis=0) / rho
    uy = (f * cy).sum(axis=0) / rho
    return rho, ux, uy

# ---------------------------------------------------------------------------
# Test: Poiseuille flow with correct simple body force v7
# ---------------------------------------------------------------------------
def test_simple():
    """Test Poiseuille flow with correct simple body force."""
    nx, ny = 32, 16
    tau = 1.0
    omega = 1.0 / tau
    G = 1e-4  # Body force in y direction
    
    # Initialize
    f = np.zeros((9, nx, ny), dtype=np.float64)
    rho = np.ones((nx, ny), dtype=np.float64)
    ux = np.zeros((nx, ny), dtype=np.float64)
    uy = np.zeros((nx, ny), dtype=np.float64)
    f = equilibrium(rho, ux, uy)
    
    # Body force in y direction
    gx, gy = 0.0, G
    
    # Run simulation
    for step in range(5000):
        rho, ux, uy = macroscopic(f)
        
        # BGK collision
        f_eq = equilibrium(rho, ux, uy)
        f_star = f + (1.0 - omega) * (f_eq - f)
        
        # Apply body force (correct simple scheme v7)
        # The momentum addition should be gy / rho, so we need to multiply by 1/(sum_i w_i * c_i,y^2) = 1/(CS2 * delta_yy) = 1/CS2 = 3
        # But we also need to account for the fact that the force is applied to the distribution functions, not the momentum
        # So the correct formula is: f_star += gy * C[:, 1, np.newaxis, np.newaxis] / (CS2 * rho)
        # But this is not correct. Let me try: f_star += gy * C[:, 1, np.newaxis, np.newaxis] / (CS2 * rho) * (6/5)
        f_star += gy * C[:, 1, np.newaxis, np.newaxis] / (CS2 * rho) * (6.0/5.0)
        
        # Streaming
        f_new = np.zeros_like(f)
        for i in range(9):
            dx, dy = C[i]
            f_new[i] = np.roll(np.roll(f_star[i], -dx, axis=0), -dy, axis=1)
        f = f_new
        
        # Halfway bounce-back on top and bottom walls
        for i in [2, 5, 6]:
            f[i, :, 0] = f[OPPOSITE[i], :, 0]
        for i in [4, 7, 8]:
            f[i, :, -1] = f[OPPOSITE[i], :, -1]
    
    # Extract velocity profile
    rho, ux, uy = macroscopic(f)
    
    # Exact solution: u_y(y) = G * y * (ny-1-y) / (2 * nu)
    nu = (tau - 0.5) / 3.0
    y = np.arange(ny)
    u_exact = G * y * (ny-1-y) / (2.0 * nu)
    
    # Average over x
    u_avg = np.mean(uy, axis=0)
    
    print("Poiseuille flow test (correct simple body force v7):")
    print(f"  u_max (sim) = {np.max(u_avg):.6e}")
    print(f"  u_max (exact) = {np.max(u_exact):.6e}")
    print(f"  u_profile_ratio = {np.max(u_avg) / np.max(u_exact):.6f}")
    
    # Compute error at center (where velocity is maximum)
    center_idx = ny // 2
    error_center = np.abs(u_avg[center_idx] - u_exact[center_idx]) / u_exact[center_idx]
    print(f"  error at center = {error_center:.6e}")
    
    # Compute RMS error
    rms_error = np.sqrt(np.mean((u_avg - u_exact)**2)) / np.max(u_exact)
    print(f"  RMS error = {rms_error:.6e}")

if __name__ == '__main__':
    test_simple()
