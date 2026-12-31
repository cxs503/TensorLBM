#!/usr/bin/env python3
"""
AD gradient verification for 1D heat equation.

Problem:
    u_t = nu * u_xx,  x in (0,1),  t in (0, T)
    u(0,t) = u(1,t) = 0  (Dirichlet)
    u(x,0) = sum_{k=1}^{K} (1/k) sin(k*pi*x)

Exact solution:
    u_exact(x,t) = sum_{k=1}^{K} (1/k) sin(k*pi*x) * exp(-nu*pi^2*k^2*t)

Numerical scheme: explicit FTCS
    u^{n+1}_i = u^n_i + r*(u^n_{i+1} - 2*u^n_i + u^n_{i-1})
    r = nu * dt / dx^2,  stability: r <= 0.5

Error functional:
    E(nu) = sum_i w_i * (u_num_i - u_exact_i)^2   (trapezoidal weights)

AD gradient:  dE/dnu via torch.autograd
Analytical gradient (forward sensitivity):
    s^{n+1}_i = s^n_i + r*(s^n_{i+1} - 2*s^n_i + s^n_{i-1})
               + (dt/dx^2)*(u^n_{i+1} - 2*u^n_i + u^n_{i-1})
    s^0 = 0
    dE/dnu = 2 * sum_i w_i * (u_num_i - u_exact_i) * s_i

Both should agree to machine precision since they differentiate the same
discrete system.
"""
import json
import math
import sys
import time

import numpy as np
import torch


def run_ftcs_torch(u0: torch.Tensor, nu: torch.Tensor, dx: float, dt: float, n_steps: int) -> torch.Tensor:
    """Run FTCS in torch with autograd enabled. Returns final state."""
    u = u0.clone()
    r = nu * dt / (dx * dx)
    for _ in range(n_steps):
        lap = torch.zeros_like(u)
        lap[1:-1] = u[2:] - 2.0 * u[1:-1] + u[:-2]
        u = u + r * lap
    return u


def run_sensitivity(u0: np.ndarray, nu: float, dx: float, dt: float, n_steps: int):
    """Run FTCS + forward sensitivity equation in numpy. Returns (u_final, s_final)."""
    u = u0.copy()
    s = np.zeros_like(u)
    r = nu * dt / (dx * dx)
    for _ in range(n_steps):
        lap_u = np.zeros_like(u)
        lap_u[1:-1] = u[2:] - 2.0 * u[1:-1] + u[:-2]
        lap_s = np.zeros_like(s)
        lap_s[1:-1] = s[2:] - 2.0 * s[1:-1] + s[:-2]
        u = u + r * lap_u
        s = s + r * lap_s + (dt / (dx * dx)) * lap_u
    return u, s


def exact_solution(x: np.ndarray, t: float, nu: float, K: int = 5) -> np.ndarray:
    """Multi-mode exact solution."""
    u = np.zeros_like(x)
    for k in range(1, K + 1):
        u += (1.0 / k) * np.sin(k * np.pi * x) * np.exp(-nu * np.pi**2 * k**2 * t)
    return u


def trapezoidal_weights(x: np.ndarray) -> np.ndarray:
    """Trapezoidal rule weights for uniform grid."""
    dx = x[1] - x[0]
    w = np.full_like(x, dx)
    w[0] = dx / 2.0
    w[-1] = dx / 2.0
    return w


def main():
    results = {}
    K = 5          # number of Fourier modes
    nu = 0.1      # diffusion coefficient
    T = 0.01       # final time
    L = 1.0        # domain length

    for N in [64, 128, 256]:
        t0 = time.time()
        dx = L / N
        # Stability: r = nu*dt/dx^2 <= 0.5  =>  dt <= 0.5*dx^2/nu
        dt = 0.45 * dx * dx / nu
        n_steps = int(math.ceil(T / dt))
        # Adjust dt so we land exactly on T
        dt = T / n_steps

        x = np.linspace(0.0, L, N + 1)
        u0 = exact_solution(x, 0.0, nu, K)
        u_exact_T = exact_solution(x, T, nu, K)
        w = trapezoidal_weights(x)

        # --- Torch AD path ---
        u0_t = torch.tensor(u0, dtype=torch.float64)
        nu_t = torch.tensor(nu, dtype=torch.float64, requires_grad=True)
        u_num_t = run_ftcs_torch(u0_t, nu_t, dx, dt, n_steps)
        u_exact_t = torch.tensor(u_exact_T, dtype=torch.float64)
        w_t = torch.tensor(w, dtype=torch.float64)
        E = torch.sum(w_t * (u_num_t - u_exact_t) ** 2)
        E.backward()
        grad_ad = nu_t.grad.item()

        # --- Numpy sensitivity path ---
        u_num_np, s_final = run_sensitivity(u0, nu, dx, dt, n_steps)
        residual = u_num_np - u_exact_T
        grad_sens = 2.0 * float(np.sum(w * residual * s_final))

        # --- PDE discretization error ---
        err_l2 = float(np.sqrt(np.sum(w * residual**2)))
        norm_exact = float(np.sqrt(np.sum(w * u_exact_T**2)))
        rel_err = err_l2 / norm_exact if norm_exact > 0 else float('nan')

        # --- Gradient comparison ---
        grad_diff = abs(grad_ad - grad_sens)
        grad_scale = max(abs(grad_ad), abs(grad_sens), 1e-30)
        grad_rel_err = grad_diff / grad_scale

        elapsed = time.time() - t0
        results[f"N={N}"] = {
            "n_steps": n_steps,
            "dt": dt,
            "dx": dx,
            "grad_ad": grad_ad,
            "grad_sensitivity": grad_sens,
            "grad_rel_err": grad_rel_err,
            "pde_rel_err": rel_err,
            "elapsed_s": elapsed,
        }
        print(f"N={N:4d}  steps={n_steps:6d}  grad_AD={grad_ad:.10e}  "
              f"grad_sens={grad_sens:.10e}  grad_rel_err={grad_rel_err:.3e}  "
              f"pde_rel_err={rel_err:.3e}  [{elapsed:.2f}s]")

    # --- Verdict ---
    max_grad_err = max(v["grad_rel_err"] for v in results.values())
    pde_errs = [results[f"N={N}"]["pde_rel_err"] for N in [64, 128, 256]]
    monotone = pde_errs[0] > pde_errs[1] > pde_errs[2]

    verdict = {
        "max_grad_rel_err": max_grad_err,
        "grad_pass": max_grad_err < 1e-6,
        "pde_rel_errs": pde_errs,
        "pde_monotone_decrease": monotone,
        "overall_pass": max_grad_err < 1e-6 and monotone,
    }
    results["verdict"] = verdict
    print(f"\nVerdict: grad_pass={verdict['grad_pass']}  "
          f"pde_monotone={monotone}  overall={verdict['overall_pass']}")

    out_path = "docs/theme-adapp-1231-0355-94_ad_grad_verify_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {out_path}")

    return 0 if verdict["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
