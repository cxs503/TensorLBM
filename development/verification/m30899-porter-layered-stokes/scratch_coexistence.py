"""Measure coexistence densities for Porter+SC scheme (periodic, no walls)."""
import os, sys, time
sys.path.insert(0, '/root/tp-agent/work/m30899/src')
import numpy as np
from tensorlbm.porter_forcing import (
    equilibrium, momentum, physical_velocity, porter_collide,
    porter_force_pdf, stream_halfway_bb, viscosity_weighted_ueq,
    isotropic_gradient_weights, CS2,
)

def mirror_gradient(field, offsets, weights):
    ny, nx = field.shape
    f = field.copy()
    f[0, :] = f[1, :]
    f[-1, :] = f[-2, :]
    gx = np.zeros_like(field)
    gy = np.zeros_like(field)
    for (dx, dy), wk in zip(offsets.astype(int), weights):
        shifted = np.roll(np.roll(f, -dy, axis=0), -dx, axis=1)
        gx += wk * dx * shifted
        gy += wk * dy * shifted
    return gx, gy

def sc_force_mirror(pself, pother, G, order=4):
    off, w = isotropic_gradient_weights(order)
    gx, gy = mirror_gradient(pother, off, w)
    return G*CS2*pself*gx, G*CS2*pself*gy

def run_periodic(ny, nx, taus, G12, steps, check_every=2000):
    """Fully periodic flat interface (no walls), measure bulk densities."""
    half = ny/2
    y = (np.arange(ny)[:, None] - 0.5) * np.ones((1, nx))
    phi = 0.5*(1.0 - np.tanh((y - half)/4.0))
    r0 = 0.7*phi + 0.3*(1-phi)
    r1 = 0.37998*phi + 0.7*(1-phi)
    rho = [r0, r1]
    zero = np.zeros((ny, nx))
    fs = [equilibrium(rho[s], zero, zero) for s in range(2)]
    for t in range(1, steps+1):
        jxs, jys = [], []
        for s in range(2):
            jx, jy = momentum(fs[s]); jxs.append(jx); jys.append(jy)
        fsc0x, fsc0y = sc_force_mirror(rho[0], rho[1], G12, order=4)
        fsc1x, fsc1y = sc_force_mirror(rho[1], rho[0], G12, order=4)
        fx = [fsc0x, fsc1x]; fy = [fsc0y, fsc1y]
        rho_tot = sum(rho)
        ux, uy = physical_velocity(sum(jxs), sum(jys), sum(fx), sum(fy), rho_tot)
        ueqx, ueqy = viscosity_weighted_ueq(jxs, jys, fx, fy, rho, taus)
        feqs = [equilibrium(rho[s], ueqx, ueqy) for s in range(2)]
        fpdfs = [porter_force_pdf(fx[s], fy[s], feqs[s], rho[s], ueqx, ueqy) for s in range(2)]
        for s in range(2):
            fs[s] = porter_collide(fs[s], feqs[s], fpdfs[s], taus[s], variant='doc_literal')
        fs = [stream_halfway_bb(fs[s], np.zeros((ny,nx),bool)) for s in range(2)]
        rho = [fs[s].sum(axis=0) for s in range(2)]
        if not np.isfinite(float(np.max(np.abs(ux)))):
            return dict(unstable=True, steps=t)
    # bulk densities: average over rows far from interface
    r0m = rho[0][:,0]; r1m = rho[1][:,0]
    # find interface (where r0 crosses 0.5)
    idx = np.where(np.diff(np.sign(r0m - 0.5)) != 0)[0]
    if len(idx) == 0:
        return dict(unstable=False, mixed=True, rho0=float(r0m.mean()), rho1=float(r1m.mean()))
    yi = idx[0]
    lo = slice(2, max(3, yi-6)); hi = slice(min(ny-3, yi+6), ny-2)
    return dict(unstable=False, mixed=False,
                rhoA=float(r0m[lo].mean()), rhoB=float(r1m[lo].mean()),
                rhoA_up=float(r0m[hi].mean()), rhoB_up=float(r1m[hi].mean()),
                yi=float(yi))

ny, nx = 96, 4
tau_lower = 1.0
for G12 in [-2.5, -3.0, -4.0, -5.0, -6.0]:
    tau_upper = 0.5 + 5*(tau_lower-0.5)  # M=5
    out = run_periodic(ny, nx, [tau_lower, tau_upper], G12, 20000)
    print(f"G12={G12:5.1f} {out}")
