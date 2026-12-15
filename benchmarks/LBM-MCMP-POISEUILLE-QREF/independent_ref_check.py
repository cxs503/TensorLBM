"""Independent reference cross-check for LBM-MCMP-POISEUILLE-QREF (R1 audit, m32336).

Deliberately does NOT import the repo's analytic.py. Re-derives the
two-layer Poiseuille closed form from the governing ODEs and solves the
interface-matching 2x2 linear system directly with numpy, then compares
against the design reference values pinned in case.json.

Governing problem (lattice units, rho=1):
  lower layer 0<=y<=h :  u'' = -G/nu_lo,  u(0)=0
  upper layer h<=y<=H :  u'' = -G/nu_up,  u(H)=0
  interface y=h        :  u_lo(h)=u_up(h),  nu_lo u_lo'(h) = nu_up u_up'(h)

u_lo = a_lo y^2 + b_lo y          (a_lo = -G/(2 nu_lo))
u_up = a_up y^2 + b_up y + c_up   (a_up = -G/(2 nu_up), c_up from u_up(H)=0)

Unknowns (b_lo, b_up):
  velocity continuity :  b_lo*h + b_up*(H-h) = (a_up-a_lo) h^2 - a_up H^2
  stress continuity   :  nu_lo b_lo - nu_up b_up = 0
"""

import json
import os

import numpy as np

G = 5e-5
RHO_H, RHO_L = 0.7, 0.3
TAU_LO, TAU_UP = 1.0, 0.75
CS2 = 1.0 / 3.0

# mixture-rule layer viscosities (density-weighted, co-moving continuum limit)
nu1 = CS2 * (TAU_LO - 0.5)  # component filling lower layer
nu2 = CS2 * (TAU_UP - 0.5)  # component filling upper layer
nu_lo = RHO_H * nu1 + RHO_L * nu2
nu_up = RHO_L * nu1 + RHO_H * nu2

DESIGN = {25: 0.4628850679, 33: 1.09720905}


def solve(ny):
    H = ny - 1
    h = ny // 2
    a_lo = -G / (2 * nu_lo)
    a_up = -G / (2 * nu_up)
    # [ h      H-h    ] [b_lo ]   [ (a_up-a_lo) h^2 - a_up H^2 ]
    # [ nu_lo  -nu_up ] [b_up ] = [ 0                        ]
    A = np.array([[h, H - h], [nu_lo, -nu_up]])
    rhs = np.array([(a_up - a_lo) * h**2 - a_up * H**2, 0.0])
    b_lo, b_up = np.linalg.solve(A, rhs)
    c_up = -a_up * H**2 - b_up * H
    # integrate per layer
    Q_lo = a_lo * h**3 / 3 + b_lo * h**2 / 2
    Q_up = a_up * (H**3 - h**3) / 3 + b_up * (H**2 - h**2) / 2 + c_up * (H - h)
    # self-consistency: stress jump at interface
    s_lo = nu_lo * (2 * a_lo * h + b_lo)
    s_up = nu_up * (2 * a_up * h + b_up)
    return float(Q_lo + Q_up), float(abs(s_lo - s_up) / max(abs(s_lo), abs(s_up)))


out = {
    "nu_lower": float(nu_lo),
    "nu_upper": float(nu_up),
    "grids": {},
    "all_match": True,
}
for ny in (25, 33):
    Q, sj = solve(ny)
    d = DESIGN[ny]
    rel = abs(Q - d) / d
    out["grids"]["ny%d" % ny] = {
        "independent_Q_total": Q,
        "design_Q_total": d,
        "rel_diff": float(rel),
        "stress_jump": sj,
        "match": bool(rel < 1e-9),
    }
    print(
        "ny=%d: independent Q=%.10f  design Q=%.10f  rel_diff=%.2e  stress_jump=%.2e"
        % (ny, Q, d, rel, sj)
    )
out["all_match"] = all(g["match"] for g in out["grids"].values())
print("ALL MATCH" if out["all_match"] else "MISMATCH")
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "independent_ref_check.json"), "w") as fh:
    json.dump(out, fh, indent=1)
