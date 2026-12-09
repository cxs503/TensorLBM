"""Quick experiment: SC force + Porter with MIRROR wall, single config."""
import sys, os, time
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

def sc_force_mirror(psi_self, psi_other, G, order=4):
    offsets, weights = isotropic_gradient_weights(order)
    gx, gy = mirror_gradient(psi_other, offsets, weights)
    return G * CS2 * psi_self * gx, G * CS2 * psi_self * gy

def layered_stokes(y, H, yi, nu_a, nu_b, g):
    y = np.asarray(y, float)
    a = np.array([[yi, H - yi], [nu_a, -nu_b]])
    rhs = np.array([(g/(2*nu_a) - g/(2*nu_b))*yi**2 + (g/(2*nu_b))*H**2, 0.0])
    c1, c3 = np.linalg.solve(a, rhs)
    c4 = (g/(2*nu_b))*H**2 - c3*H
    u_a = -(g/(2*nu_a))*y**2 + c1*y
    u_b = -(g/(2*nu_b))*y**2 + c3*y + c4
    return np.where(y <= yi, u_a, u_b)

def init(ny, nx, rho_heavy=0.7, rho_light=0.3, width=3.0, half=None):
    half = (ny-2)/2 if half is None else half
    y = (np.arange(ny)[:, None] - 0.5) * np.ones((1, nx))
    phi = 0.5*(1.0 - np.tanh((y - half)/width))
    r0 = rho_heavy*phi + rho_light*(1-phi)
    r1 = rho_light*phi + rho_heavy*(1-phi)
    return [r0, r1]

def run(ny, nx, taus, rho_init, g, G12, steps, check_every=2000, atol=1e-8):
    ncomp = len(taus)
    rho = [np.array(r, float).reshape(ny, nx) for r in rho_init]
    solid = np.zeros((ny, nx), bool)
    solid[0,:] = True; solid[-1,:] = True
    for r in rho:
        r[0,:] = 0.0; r[-1,:] = 0.0
    zero = np.zeros((ny, nx))
    fs = [equilibrium(rho[s], zero, zero) for s in range(ncomp)]
    mass0 = float(sum(r.sum() for r in rho))
    history = []
    prev = None
    n_done = steps
    unstable = False
    t0 = time.time()
    for t in range(1, steps+1):
        jxs, jys = [], []
        for s in range(ncomp):
            jx, jy = momentum(fs[s]); jxs.append(jx); jys.append(jy)
        fsc0x, fsc0y = sc_force_mirror(rho[0], rho[1], G12, order=4)
        fsc1x, fsc1y = sc_force_mirror(rho[1], rho[0], G12, order=4)
        fx = [g[s]*rho[s] + fsc0x, g[s]*rho[s] + fsc1x]
        fy = [fsc0y, fsc1y]
        rho_tot = sum(rho)
        ux, uy = physical_velocity(sum(jxs), sum(jys), sum(fx), sum(fy), rho_tot)
        ueqx, ueqy = viscosity_weighted_ueq(jxs, jys, fx, fy, rho, taus)
        feqs = [equilibrium(rho[s], ueqx, ueqy) for s in range(ncomp)]
        fpdfs = [porter_force_pdf(fx[s], fy[s], feqs[s], rho[s], ueqx, ueqy) for s in range(ncomp)]
        for s in range(ncomp):
            fs[s] = porter_collide(fs[s], feqs[s], fpdfs[s], taus[s], variant='doc_literal')
        fs = [stream_halfway_bb(fs[s], solid) for s in range(ncomp)]
        rho = [fs[s].sum(axis=0) for s in range(ncomp)]

        # zero out solid rows after streaming (they hold no fluid)
        for r in rho:
            r[0,:] = 0.0; r[-1,:] = 0.0

        if not np.isfinite(float(np.max(np.abs(ux)))):
            unstable = True; n_done = t; break
        if t % check_every == 0:
            amp = max(float(np.max(np.abs(ux))), 1e-30)
            if prev is not None:
                delta = float(np.max(np.abs(ux - prev)))/amp
                history.append((t, delta))
                if delta < atol:
                    n_done = t; break
            prev = ux.copy()
    wall = time.time() - t0
    rho_tot = sum(rho)
    return dict(ux=ux[:,0].copy(), rho0=rho[0][:,0].copy(), rho1=rho[1][:,0].copy(),
                steps=n_done, mass_drift=float(abs(rho_tot.sum()-mass0)/mass0),
                unstable=unstable, history=history, wall=wall)

ny, nx = 33, 4
G = 5e-5
tau_lower = 1.0
nu_lower = CS2*(tau_lower-0.5)
M = 5
tau_upper = 0.5 + M*(tau_lower-0.5)
nu_upper = M*nu_lower
H = ny-2; h = (ny-2)/2
ref = layered_stokes(np.arange(ny)-0.5, H, h, nu_lower, nu_upper, G)
Q_ref = float(np.sum(ref[1:-1]))

for G12 in [-3.0]:
    rho_init = init(ny, nx, 0.7, 0.3)
    g = np.array([G, G])
    out = run(ny, nx, [tau_lower, tau_upper], rho_init, g, G12, 10000)
    ux = out['ux']
    Q = float(ux.sum())
    err = (Q - Q_ref)/Q_ref
    rho0 = out['rho0']; rho1 = out['rho1']
    contrast = float(np.max(rho0[1:-1]) - np.min(rho0[1:-1]))
    print(f"M={M} G12={G12:5.1f} Q={Q:.6f} Q_ref={Q_ref:.6f} err={err*100:+.2f}% steps={out['steps']} contrast={contrast:.3f} unstable={out['unstable']} wall={out['wall']:.1f}s")
    print("  j  rho0   rho1   u_sim   u_ref")
    for j in [1,5,10,15,16,17,20,25,30,31]:
        print(f"  {j:2d} {rho0[j]:.4f} {rho1[j]:.4f} {ux[j]:.6f} {ref[j]:.6f}")
