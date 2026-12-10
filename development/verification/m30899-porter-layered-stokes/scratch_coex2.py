"""Test coexistence init + pressure_tensor for M=10 (run_two_layer_poiseuille)."""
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
    dict(rho_heavy=0.874, rho_light=0.137, sc_form='edm', steps=12000),
    dict(rho_heavy=0.874, rho_light=0.137, sc_form='pressure_tensor', steps=12000),
    dict(rho_heavy=0.7, rho_light=0.3, sc_form='pressure_tensor', steps=12000),
]
for cfg in configs:
    t0=time.time()
    rec = run_two_layer_poiseuille(ny=33, steps=cfg['steps'], G_x=5e-5, G_12=-2.5,
        tau_lower=1.0, tau_upper=tau_up, rho_heavy=cfg['rho_heavy'], rho_light=cfg['rho_light'],
        interface_width=3.0, wall_mode='mirror', sc_form=cfg['sc_form'], u_eq='viscous', force_scheme='guo')
    err=(rec['Q_mix']-Q_ref)/Q_ref
    print(f"rh={cfg['rho_heavy']} sc={cfg['sc_form']} Q={rec['Q_mix']:.6f} err={err*100:+.2f}% steady={rec['steady']} fin={rec['finite']} spurious={rec['spurious_mix']:.5f} t={time.time()-t0:.0f}s")
