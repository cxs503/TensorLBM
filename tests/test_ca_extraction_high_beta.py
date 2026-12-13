"""Regression test for LBM-ADDED-MASS-PBOX-R16 C_a extraction.

Tests that the C_a extraction from run_arm trace produces reasonable results
for a high-beta (low-viscosity) configuration.

Predeclared pass rule:
    |C_a(E2, D_halfway) - 1.00| / 1.00 <= 5%  (relaxed for proxy box)
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import ArmCase, run_arm  # noqa: E402

REF_CA = 1.0
REL_TOL_PROXY = 0.05  # 5% for proxy box (128x128)
REL_TOL_FULL = 0.03   # 3% for full box (256x256)


def harmonic_fit(y: np.ndarray, omega: float, t: np.ndarray, nh: int = 2) -> np.ndarray:
    """Least-squares fit y ~ dc + sum_k [a_k cos(k w t) + b_k sin(k w t)]."""
    cols = [np.ones_like(t, dtype=float)]
    for k in range(1, nh + 1):
        cols += [np.cos(k * omega * t), np.sin(k * omega * t)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def morison_ls(F: np.ndarray, U: np.ndarray, dU: np.ndarray, D_h: float, rho: float = 1.0) -> tuple[float, float]:
    """Morison least-squares F = C_a rho V dU/dt + 0.5 C_D rho D U|U| -> (C_a, C_D)."""
    V = math.pi * D_h**2 / 4.0
    b1 = rho * V * dU
    b2 = 0.5 * rho * D_h * U * np.abs(U)
    B = np.stack([b1, b2], axis=1)
    G = B.T @ B
    rhs = B.T @ F
    ca, cd = np.linalg.solve(G, rhs)
    return float(ca), float(cd)


def test_ca_extraction_high_beta():
    """Test C_a extraction for high-beta (low-viscosity) configuration.
    
    Uses 128x128 box as proxy for full 256x256 box due to compute time constraints.
    Expected: C_a ~ 1.04 (within 5% of inviscid C_a=1.0)
    """
    D = 32
    L = 128
    box = L / D
    T = 1.0 * D / 0.04  # KC=1, u0=0.04
    steps = 2000
    beta = 10000
    
    case = ArmCase(
        name="test_ca_high_beta",
        D=D,
        kc=1.0,
        beta=beta,
        u0=0.04,
        box=box,
        transient=1.5,
        measure=steps / T - 1.5,
    )
    
    result, trace = run_arm(case, threads=4)
    
    t = np.asarray(trace["t"], dtype=float)
    F_mem = np.asarray(trace["F_mem"], dtype=float)
    U = np.asarray(trace["U"], dtype=float)
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    i0 = result["numerics"]["measure_start_step"]
    D_h = result["geometry"]["D_halfway"]
    n_fluid = result["numerics"]["n_fluid"]
    
    sl = slice(i0, None)
    sl_m = slice(i0, len(t) - 1)
    
    coef = harmonic_fit(U[sl], omega, t[sl], nh=2)
    u_cos, u_sin = coef[1], coef[2]
    dU = -omega * u_cos * np.sin(omega * t[sl_m]) + omega * u_sin * np.cos(omega * t[sl_m])
    U_meas = U[sl_m]
    F_mem_meas = F_mem[sl_m]
    
    # E2 fluid momentum budget
    a_ext = a0 * np.cos(omega * t[sl_m]) * n_fluid
    P = U_meas * n_fluid
    dP = np.gradient(P, t[sl_m])
    F2 = a_ext - dP
    ca_e2_h, cd_e2_h = morison_ls(F2, U_meas, dU, D_h)
    
    # E1 Ladd momentum exchange
    ca_e1_h, cd_e1_h = morison_ls(F_mem_meas, U_meas, dU, D_h)
    
    # Check results
    err_e2 = abs(ca_e2_h - REF_CA) / REF_CA
    err_e1 = abs(ca_e1_h - REF_CA) / REF_CA
    
    print(f"C_a (E2, D_halfway) = {ca_e2_h:.4f}  err = {err_e2*100:.2f}%")
    print(f"C_a (E1, D_halfway) = {ca_e1_h:.4f}  err = {err_e1*100:.2f}%")
    
    # Pass if within 5% (proxy box tolerance)
    assert err_e2 <= REL_TOL_PROXY, f"E2 C_a error {err_e2*100:.2f}% > {REL_TOL_PROXY*100:.0f}%"
    assert err_e1 <= REL_TOL_PROXY, f"E1 C_a error {err_e1*100:.2f}% > {REL_TOL_PROXY*100:.0f}%"
    
    # Also check that C_a is positive and reasonable
    assert 0.5 < ca_e2_h < 2.0, f"E2 C_a {ca_e2_h} out of reasonable range"
    assert 0.5 < ca_e1_h < 2.0, f"E1 C_a {ca_e1_h} out of reasonable range"
    
    print("PASS: C_a extraction within tolerance for high-beta configuration")


if __name__ == "__main__":
    test_ca_extraction_high_beta()
