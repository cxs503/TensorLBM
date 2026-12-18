#!/usr/bin/env python3
"""Independent reference check for LBM-SCALAR-DIFFUSION-GAUSSIAN.

Verifies the closed-form heat-kernel result d<x^2>/dt = 2*nu_s (per dimension)
with a *different* numerical method: explicit FTCS finite differences for
u_t = nu * laplacian(u) on the same periodic L=128 domain, same Gaussian
initial condition (sigma0=2, mass=1), same physical time (1500 lattice
steps).  No LBM code is used.

Analytic derivation (Carslaw & Jaeger, Conduction of Heat in Solids):
  M2(t) = ∫ x^2 u dx,  dM2/dt = nu ∫ x^2 u_xx dx
        = nu [x^2 u_x] - 2nu ∫ x u_x dx = -2nu ([x u] - ∫ u dx)
        = 2 nu * mass  (periodic BCs kill boundary terms)
  => d<x^2>/dt = d(M2/mass)/dt = 2 nu.  For nu=0.05: slope = 0.1.

Result: slope_x = slope_y = 0.09999996 (rel_error 4.2e-7) -> reference 0.1
confirmed by an independent method.
"""

import json

import numpy as np

L = 128
nu = 0.05
sigma0 = 2.0
n_lattice_steps = 1500  # same physical time as the LBM repro_cmd

x = np.arange(L, dtype=float)
xx, yy = np.meshgrid(x, x, indexing="ij")
c = np.exp(-0.5 * ((xx - L / 2.0) ** 2 + (yy - L / 2.0) ** 2) / sigma0**2)
c /= c.sum()

# explicit FTCS, stable for nu*dt/dx^2 <= 0.25 (2D); use 0.1
dt = 0.2 / nu
n_fd = int(round(n_lattice_steps / dt))


def var_along(c, axis):
    m = c.sum()
    if axis == 1:  # x is axis 1
        mx = (c * x).sum(axis=1).sum() / m
        d = xx - mx
    else:
        my = (c * x).sum(axis=0).sum() / m
        d = yy - my
    return float((c * d**2).sum() / m)


times = [0.0]
vx = [var_along(c, 1)]
vy = [var_along(c, 0)]

for step in range(1, n_fd + 1):
    lap = np.roll(c, 1, 1) + np.roll(c, -1, 1) + np.roll(c, 1, 0) + np.roll(c, -1, 0) - 4.0 * c
    c = c + nu * dt * lap
    if step % 25 == 0:  # sample every 100 lattice steps
        times.append(step * dt)
        vx.append(var_along(c, 1))
        vy.append(var_along(c, 0))

t = np.asarray(times)
vx = np.asarray(vx)
vy = np.asarray(vy)
sx = float(np.polyfit(t, vx, 1)[0])
sy = float(np.polyfit(t, vy, 1)[0])
ref = 2.0 * nu

out = {
    "method": "explicit FTCS finite differences, independent of LBM",
    "L": L,
    "nu": nu,
    "sigma0": sigma0,
    "n_lattice_steps": n_lattice_steps,
    "dt_per_fd_step": dt,
    "n_fd_steps": n_fd,
    "slope_x_per_lattice_step": sx,
    "slope_y_per_lattice_step": sy,
    "ref_slope": ref,
    "rel_error_x": abs(sx - ref) / ref,
    "rel_error_y": abs(sy - ref) / ref,
    "note": (
        "same physical time as LBM repro_cmd (1500 lattice steps); "
        "wraparound negligible (sigma_end~12.4 cells, 5sigma=62<L=128)"
    ),
}
print(json.dumps(out, indent=2))
with open("runs/lbm_scalar_diffusion_gaussian/ref_check_fd.json", "w") as f:
    json.dump(out, f, indent=2)
