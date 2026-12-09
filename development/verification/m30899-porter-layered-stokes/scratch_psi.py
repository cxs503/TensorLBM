"""Test psi_exp pseudopotential with collide_sc_two_component, M=10."""
import os, sys, time
sys.path.insert(0, 'src')
import numpy as np
import torch
from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.multiphase import collide_sc_two_component, psi_exp
from tensorlbm.solver import stream
from tensorlbm.boundary.boundaries import bounce_back_cells

def ls(y, H, yi, nua, nub, g):
    a = np.array([[yi, H-yi],[nua,-nub]])
    rhs = np.array([(g/(2*nua)-g/(2*nub))*yi**2+(g/(2*nub))*H**2,0.0])
    c1,c3 = np.linalg.solve(a,rhs)
    c4=(g/(2*nub))*H**2-c3*H
    return np.where(y<=yi, -(g/(2*nua))*y**2+c1*y, -(g/(2*nub))*y**2+c3*y+c4)

def run(ny, nx, steps, G_x, G_12, tau1, tau2, rho_heavy, rho_light, iw, psi=None):
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0,:] = True; wall[-1,:] = True
    ys = torch.arange(ny, dtype=torch.float32).view(ny,1).expand(ny,nx)
    alpha0 = 0.5*(1.0 - torch.tanh((ys - float(ny//2))/iw))
    r1_0 = rho_heavy*alpha0 + rho_light*(1-alpha0)
    r2_0 = rho_light*alpha0 + rho_heavy*(1-alpha0)
    z = torch.zeros((ny,nx))
    f1, f2 = equilibrium(r1_0, z, z), equilibrium(r2_0, z, z)
    for step in range(1, steps+1):
        f1, f2 = collide_sc_two_component(f1, f2, G_12=G_12, tau1=tau1, tau2=tau2,
            gx=G_x, solid_mask=wall, u_eq='viscous', force_scheme='guo',
            wall_mode='mirror', sc_form='edm', psi=psi)
        f1, f2 = stream(f1), stream(f2)
        f1, f2 = bounce_back_cells(f1, wall), bounce_back_cells(f2, wall)
        if not bool(torch.isfinite(f1).all() and torch.isfinite(f2).all()):
            return dict(finite=False, Q_mix=float('nan'))
    r1, ux1, uy1 = macroscopic(f1)
    r2, ux2, uy2 = macroscopic(f2)
    rho_tot = torch.clamp(r1+r2, min=1e-12)
    u_mix = (r1*ux1 + r2*ux2)/rho_tot
    Q = float(u_mix.mean(dim=1).sum())
    alpha = ((r1-rho_light)/(rho_heavy-rho_light)).mean(dim=1).clamp(0,1)
    return dict(finite=True, Q_mix=Q, alpha=alpha.tolist())

H=31; h=15.5; y=np.arange(33)-0.5
M=10; tau_up=0.5+M*(1.0-0.5)
nu_low=(1/3)*(1.0-0.5); nu_up=(1/3)*(tau_up-0.5)
Q_ref=float(np.sum(ls(y,H,h,nu_low,nu_up,5e-5)[1:-1]))

for psi_name, psi in [('exp', psi_exp)]:
    for G12 in [-2.5]:
        t0=time.time()
        rec = run(33, 4, 5000, 5e-5, G12, 1.0, tau_up, 0.7, 0.3, 3.0, psi=psi)
        err = (rec['Q_mix']-Q_ref)/Q_ref
        print(f"psi={psi_name} G12={G12} Q={rec['Q_mix']:.6f} err={err*100:+.2f}% fin={rec['finite']} t={time.time()-t0:.0f}s")
