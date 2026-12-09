"""Sweep interface_width/rho for run_two_layer_poiseuille, M=10, G12=-2.5."""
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

H=31; h=15.5; y=np.arange(33)-0.5
M=10; tau_up=0.5+M*(1.0-0.5)
nu_low=(1/3)*(1.0-0.5); nu_up=(1/3)*(tau_up-0.5)
Q_ref=float(np.sum(ls(y,H,h,nu_low,nu_up,5e-5)[1:-1]))

configs = [
    dict(interface_width=1.0, rho_heavy=0.7, rho_light=0.3),
    dict(interface_width=1.0, rho_heavy=0.85, rho_light=0.15),
    dict(interface_width=1.0, rho_heavy=0.9, rho_light=0.1),
    dict(interface_width=2.0, rho_heavy=0.85, rho_light=0.15),
    dict(interface_width=2.0, rho_heavy=0.9, rho_light=0.1),
]
for cfg in configs:
    t0=time.time()
    rec = run_two_layer_poiseuille(ny=33, steps=12000, G_x=5e-5, G_12=-2.5,
        tau_lower=1.0, tau_upper=tau_up, **cfg,
        wall_mode='mirror', sc_form='edm', u_eq='viscous', force_scheme='guo')
    err=(rec['Q_mix']-Q_ref)/Q_ref
    print(f"iw={cfg['interface_width']} rh={cfg['rho_heavy']} Q={rec['Q_mix']:.6f} err={err*100:+.2f}% steady={rec['steady']} fin={rec['finite']} t={time.time()-t0:.0f}s")
