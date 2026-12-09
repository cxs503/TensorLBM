"""Sweep G12/rho for run_two_layer_poiseuille (Guo+SC+EDM+mirror), M=5/10."""
import os, sys, time
sys.path.insert(0, 'src')
import numpy as np
from tensorlbm.cases.two_layer_poiseuille import run_two_layer_poiseuille

def ls(y, H, yi, nua, nub, g):
    a = np.array([[yi, H-yi],[nua,-nub]])
    rhs = np.array([(g/(2*nua)-g/(2*nub))*yi**2+(g/(2*nub))*H**2,0.0])
    c1,c3 = np.linalg.solve(a,rhs)
    c4=(g/(2*nub))*H**2-c3*H
    return np.where(y<=yi, -(g/(2*nua))*y**2+c1*y, -(g/(2*nub))*y**2+c3*y+c4)

H = 31; h = 15.5
y = np.arange(33)-0.5
for M in [5, 10]:
    tau_up = 0.5 + M*(1.0-0.5)
    nu_low = (1/3)*(1.0-0.5); nu_up = (1/3)*(tau_up-0.5)
    prof = ls(y, H, h, nu_low, nu_up, 5e-5)
    Q_ref = float(np.sum(prof[1:-1]))
    for G12 in [-2.5, -3.0, -3.5]:
        for rh, rl in [(0.7, 0.3), (0.85, 0.15), (0.9, 0.1)]:
            t0 = time.time()
            rec = run_two_layer_poiseuille(ny=33, steps=12000, G_x=5e-5, G_12=G12,
                tau_lower=1.0, tau_upper=tau_up, rho_heavy=rh, rho_light=rl,
                interface_width=3.0, wall_mode='mirror', sc_form='edm', u_eq='viscous', force_scheme='guo')
            err = (rec['Q_mix'] - Q_ref)/Q_ref
            print(f"M={M:2d} G12={G12:5.1f} rh={rh:.2f} Q={rec['Q_mix']:.6f} err={err*100:+.2f}% steady={rec['steady']} fin={rec['finite']} wall={time.time()-t0:.0f}s")
