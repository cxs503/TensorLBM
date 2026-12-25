"""Capability gate: transverse shear wave  u = A sin(k x) e_y, A -> 0.

Why not the Taylor-Green vortex: its projected amplitude decays by a factor of
three in "nu_eff" as the vortex distorts, so it cannot resolve 10% questions.
A transverse shear wave is an exact linear eigenmode of the discrete BGK
operator: it decays as A0 exp(-nu k^2 t) with nothing else excited, provided the
non-equilibrium part is initialised analytically:
       f_i^neq = -3 w_i tau (c_ix c_iy) d_x u_y .
"""
import json
import numpy as np
from multilevel import MultiLevel, equilibrium, macroscopic

L = 32.0
A0 = 1.0e-3
W = np.array([4/9] + [1/9]*4 + [1/36]*4)
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)


def ic(ny, nx, dx, tau):
    x = (np.arange(nx) + 0.5) * dx
    X = np.broadcast_to(x[None, :], (ny, nx))
    k = 2 * np.pi / L
    uy = A0 * np.sin(k * X)
    duy_dx = A0 * k * np.cos(k * X)
    neq = (-3.0 * W[:, None, None] * tau
           * (CX[:, None, None] * CY[:, None, None]) * duy_dx[None, :, :])
    f = equilibrium(np.ones((ny, nx)), np.zeros((ny, nx)), uy) + neq
    return f


def build(levels, n, nu):
    dx = L / n
    tau = 0.5 + 3 * nu
    f0 = ic(n, n, dx, tau)
    ml = MultiLevel(f0, np.zeros((n, n), bool), tau, [], periodic=(True, True))
    if levels:
        p = ml.levels[-1]
        ml.add_level((1, p.solid.shape[1] - 1, 1, p.solid.shape[0] - 1))
    return ml


def amp(ml):
    Lf = ml.levels[-1]
    _, ux, uy = macroscopic(Lf.f)
    if Lf.lvl:
        uy = uy[1:-1, 1:-1]
    nx = uy.shape[1]
    x = (np.arange(nx) + 0.5) * L / nx
    k = 2 * np.pi / L
    return float((uy * np.sin(k * x)[None, :]).mean()) / 0.5


def fit(levels, n, nu, tmax=120.0):
    ml = build(levels, n, nu)
    k = 2 * np.pi / L
    ts, aa = [], []
    for s in range(int(tmax)):
        ml.step()
        ts.append(s + 1)
        aa.append(amp(ml))
    ts, aa = np.array(ts, float), np.array(aa)
    m = ts > 4
    slope = np.polyfit(ts[m], np.log(aa[m]), 1)[0]
    resid = np.log(aa[m]) - np.polyval(np.polyfit(ts[m], np.log(aa[m]), 1), ts[m])
    return float(-slope / k ** 2), float(np.abs(resid).max()), float(aa[-1])


if __name__ == "__main__":
    out = {}
    for tag, lev, n, nu in (("uniform 32", 0, 32, 0.20),
                            ("uniform 64", 0, 64, 0.40),
                            ("AMR 32+64", 1, 32, 0.20)):
        nu_eff, dev, aend = fit(lev, n, nu)
        out[tag] = {"nu_eff": nu_eff, "logfit_maxdev": dev, "A_end": aend,
                    "nominal": nu if lev == 0 and n == 32 else 0.40}
        nm = out[tag]["nominal"]
        print(f"{tag:12s} nu_eff={nu_eff:.5f} (nominal {nm:.2f}) err={100*(nu_eff/nm-1):+6.2f}%"
              f"  log-fit dev={dev:.1e}  A_end={aend:.3e}")
    json.dump(out, open("gate_shear.json", "w"), indent=1)
