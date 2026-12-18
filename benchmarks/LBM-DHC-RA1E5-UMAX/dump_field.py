#!/usr/bin/env python3
"""Field-dump variant of the LBM-DHC-RA1E5-UMAX benchmark (report figures only).
Identical physics/config to run.py (N=64, 300000 steps, ra=1e5, pr=0.71, nu=0.02, fp64);
the ONLY addition is dumping the final ux/uy/T fields to .npy for contour plotting.
Re-prints u_max so we can confirm the field dump did not perturb the scalar result.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'repo', 'src'))
from tensorlbm.conjugate_thermal.cases import cavity_natural_convection

N, NSTEPS = 64, 300000
t0 = time.time()
r = cavity_natural_convection(ra=1.0e5, pr=0.71, n=N, nu=0.02, nsteps=NSTEPS,
                              tol=1e-6, check_every=500, dtype=torch.float64)
el = time.time() - t0
ux = r['fields']['ux']; H = r['H']; alpha = r['alpha']
c = N // 2
u_max_lat = float(np.max(np.abs(ux[:, c])))
u_max_diff = u_max_lat * H / alpha
print(f"elapsed={el:.2f}s converged={r.get('converged')} nu_mean={r.get('nu_mean')}")
print(f"u_max_lattice={u_max_lat} u_max_diff={u_max_diff} rel_err={abs(u_max_diff-34.72)/34.72}")
out = os.path.join(os.path.dirname(__file__), '..', '..', 'runs')
os.makedirs(out, exist_ok=True)
np.save(os.path.join(out, 'dhc_field_ux.npy'), np.asarray(ux, dtype=np.float64))
np.save(os.path.join(out, 'dhc_field_uy.npy'), np.asarray(r['fields']['uy'], dtype=np.float64))
np.save(os.path.join(out, 'dhc_field_T.npy'), np.asarray(r['fields']['T'], dtype=np.float64))
np.save(os.path.join(out, 'dhc_centerline_ux.npy'), np.asarray(ux[:, c], dtype=np.float64))
print("fields dumped")
