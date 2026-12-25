"""Capability gate for the nesting operators: forced channel flow.

A body force drives a parabolic channel flow; the exact solution is
u(y) = F/(2 nu) y (H-y) in lattice units of each grid.  Two uniform runs and one
AMR run whose patch covers the whole domain are compared.  The AMR run must
reproduce the uniform fine run to the discretisation error; comparing either to
the analytic parabola checks the forcing scheme.
"""
import json, sys, time
import numpy as np
from multilevel import MultiLevel, equilibrium, macroscopic

H_PHYS = 32.0          # channel height in level-0 cells
G0 = 8e-5              # body force on level 0
NU0 = 0.20             # viscosity on level 0


def build(levels, ny, nx, nu, g):
    f0 = equilibrium(np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)))
    solid = np.zeros((ny, nx), bool)
    ml = MultiLevel(f0, solid, 0.5 + 3 * nu, [], force=(g, 0.0),
                    periodic=(True, False))
    for _ in range(levels):
        p = ml.levels[-1]
        ml.add_level((1, p.solid.shape[1] - 1, 1, p.solid.shape[0] - 1))
    return ml


def sample(ml, x_phys):
    """u_lat on the finest level at the column nearest x_phys, and y_phys."""
    L = ml.levels[-1]
    rho, ux, uy = macroscopic(L.f)
    y = L.origin[1] + (np.arange(L.solid.shape[0]) + 0.5) * L.dx
    x = L.origin[0] + (np.arange(L.solid.shape[1]) + 0.5) * L.dx
    j = int(np.argmin(np.abs(x - x_phys)))
    u, yy = ux[:, j], y
    if L.lvl:                       # drop the ghost ring (parent data)
        u, yy = u[1:-1], yy[1:-1]
    return yy / L.dx, u, L.dx        # lattice units of the finest level


def run(tag, levels, ny, nx, nu, g, steps):
    t0 = time.time()
    ml = build(levels, ny, nx, nu, g)
    for _ in range(steps):
        ml.step()
    y, u, dx = sample(ml, 0.5 * H_PHYS)
    h_lat = 2 * H_PHYS / dx          # height in finest-level lattice units
    g_lat, nu_lat = g * dx ** 0 * 1.0, nu  # level-0 values, rescaled below
    if levels:
        g_lat, nu_lat = g * dx, nu * dx * 2.0
    return dict(tag=tag, y=y, u=u, dx=dx, h=h_lat, wall=time.time() - t0,
                umax_ana=g_lat * h_lat ** 2 / (8 * nu_lat))


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    A = run("uniform c/dx=32", 0, 32, 16, NU0, G0, steps)
    B = run("uniform c/dx=64", 0, 64, 32, NU0 * 2, G0 / 2, steps)
    C = run("AMR 32 + patch 64", 1, 32, 16, NU0, G0, steps)
    res = {}
    for r in (A, B, C):
        umax = r["umax_ana"]
        e = np.max(np.abs(r["u"] - umax * 4 * (r["y"] / r["h"])
                          * (1 - r["y"] / r["h"]))) / umax
        res[r["tag"]] = dict(wall=round(r["wall"], 1), umax=float(r["u"].max()),
                             umax_analytic=float(umax), rel_err_vs_analytic=float(e))
        print(f"{r['tag']:20s} u_max={r['u'].max():.6f} (ana {umax:.6f})  "
              f"max rel err {e:.2e}   {r['wall']:.0f}s", flush=True)
    uB = np.interp(C["y"], B["y"], B["u"])
    print(f"lattice heights: B h={B['h']:.1f} C h={C['h']:.1f}")
    d = np.max(np.abs(uB - C["u"])) / B["umax_ana"]
    res["amr_vs_uniform_fine_rel"] = float(d)
    print(f"AMR vs uniform fine: max|du|/u_max = {d:.2e}")
    json.dump(res, open("gate_poiseuille.json", "w"), indent=1)
