#!/usr/bin/env python3
"""INDEPENDENT verification of LBM-BLACK-FORCE-POISEUILLE (reviewer m35444).

Does NOT trust the prior verdict (m35440). Recomputes:
  A. reference u_max / u_bar from first principles (pure arithmetic)
     + repo verify_exact_solution (ODE residual + BCs + Stokes limit)
  B. LBM rerun at H = 8,16,32,64  ->  convergence study (expect O(dx^2))
  C. L2 / max profile error with the analytic profile evaluated at the
     SIMULATION node abscissae (run.py evaluates it at linspace(-h,h,n),
     which mismatches the node positions -> inflates the reported L2)
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

G = 0.001
NU = 0.2
TAU = 1.1
assert abs(NU - (1/3)*(TAU-0.5)) < 1e-15, "tau/nu inconsistent"

print("="*70)
print("A. REFERENCE (first principles)")
print("="*70)
H = 8
h = H/2.0
u_max_ref = G*H**2/(8*NU)          # = G h^2/(2 nu)
u_bar_ref = G*h**2/(3*NU)          # = G H^2/(12 nu)
print(f"  H={H} (h={h}): u_max_ref = G*H^2/(8 nu) = {G}*{H}^2/(8*{NU}) = {u_max_ref}")
print(f"          u_bar_ref = G*h^2/(3 nu) = {G}*{h}^2/(3*{NU}) = {u_bar_ref}")
spec_val = 0.0005
lhs, rhs = G*H**2, 8*NU
print(f"  SPEC check: 0.001*64/(8*0.2) = {lhs}/{rhs} = {lhs/rhs}")
ok = abs(lhs/rhs - spec_val) < 1e-12
print(f"    -> spec ref {spec_val} is {'CONSISTENT' if ok else 'ARITHMETICALLY WRONG (correct = ' + str(lhs/rhs) + ')'}")

from tensorlbm.brinkman_channel import verify_exact_solution
v = verify_exact_solution(accel=G, nu=NU, permeability=1e10, half_width=h)
print("  repo verify_exact_solution (K->inf Stokes limit):")
for k, val in v.items():
    print(f"    {k} = {val:.3e}")

print()
print("="*70)
print("B/C. LBM rerun + errors (correct abscissa) + convergence")
print("="*70)
from tensorlbm.brinkman_channel import BrinkmanChannelConfig, run_brinkman_channel

rows = []
for H in (8, 16, 32, 64):
    ny = H + 2
    cfg = BrinkmanChannelConfig(nx=10, ny=ny, tau=TAU, accel=G,
                                n_steps=200000, permeability=1e10)
    r = run_brinkman_channel(cfg, drag=False)
    y_off = np.arange(1, ny-1) - 0.5*(ny-1)   # sim node abscissae (centre = 0)
    h = H/2.0
    u_num = np.array(r['u_num'])
    u_ana = G/(2.0*NU)*(h*h - y_off**2)       # analytic at SIM node positions
    u_max_num = r['u_centre_num']
    u_max_ref = G*H**2/(8*NU)
    u_bar_num = r['u_bar_num']
    u_bar_ref = G*h**2/(3*NU)
    l2 = float(np.linalg.norm(u_num-u_ana)/np.linalg.norm(u_ana))
    mx = float(np.max(np.abs(u_num-u_ana))/np.max(np.abs(u_ana)))
    emax = abs(u_max_num-u_max_ref)/u_max_ref
    ebar = abs(u_bar_num-u_bar_ref)/u_bar_ref
    rows.append((H, u_max_num, u_max_ref, emax, ebar, l2, mx))
    print(f"  H={H:3d}: u_max_num={u_max_num:.6f} ref={u_max_ref:.6f} "
          f"u_max_err={emax:+.4%} u_bar_err={ebar:+.4%} | "
          f"L2(correct abscissa)={l2:.4%}  maxpt={mx:.4%}")

print()
print("  convergence order (expect ~2 for O(dx^2)):")
for (H1, *_a), (H2, *_b) in zip(rows, rows[1:]):
    e1, e2 = _a[2], _b[2]
    if e2 > 0:
        order = math.log(e1/e2)/math.log(H2/H1)
        print(f"    u_max_err H={H1}->{H2}: {order:.2f}")

print()
print("DONE")
