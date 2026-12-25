"""Capability gate: Taylor-Green vortex decay on a composite grid.

The exact Navier-Stokes solution decays as A(t) = A0 exp(-2 nu k^2 t), so the
*effective viscosity of the composite grid* is measurable.  This is the sharpest
test of the transfer operators: the non-equilibrium rescaling s = tau_p/(r tau_c)
must give the fine level its own viscosity and nothing else.
"""
import json, sys
import numpy as np
from multilevel import MultiLevel, equilibrium, macroscopic

L = 32.0
U0 = 0.05


def ic(ny, nx, dx):
    """One period of the TGV in a box of side L."""
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    X, Y = np.meshgrid(x, y)
    k = 2 * np.pi / L
    return U0 * np.sin(k * X) * np.cos(k * Y), -U0 * np.cos(k * X) * np.sin(k * Y)


def build(levels, ny, nx, nu, dx=1.0):
    ux, uy = ic(ny, nx, dx)
    f0 = equilibrium(np.ones((ny, nx)), ux, uy)
    ml = MultiLevel(f0, np.zeros((ny, nx), bool), 0.5 + 3 * nu, [],
                    periodic=(True, True))
    for _ in range(levels):
        p = ml.levels[-1]
        ml.add_level((1, p.solid.shape[1] - 1, 1, p.solid.shape[0] - 1))
    return ml


def amp(ml):
    L_f = ml.levels[-1]
    _, ux, uy = macroscopic(L_f.f)
    if L_f.lvl:
        ux, uy = ux[1:-1, 1:-1], uy[1:-1, 1:-1]
    # amplitude of the fundamental mode (projection, not just the peak)
    n = ux.shape[0]
    x = (np.arange(n) + 0.5) * L / n
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi / L
    s = np.sin(k * X) * np.cos(k * Y)
    c = -np.cos(k * X) * np.sin(k * Y)
    a1 = float((ux * s + uy * c).mean()) / 0.25
    return a1, float(np.abs(ux).max())


def run(tag, levels, nu, steps, n=32):
    ml = build(levels, n, n, nu, L / n)
    hist = []
    for k in range(steps):
        ml.step()
        if (k + 1) % max(steps // 10, 1) == 0:
            hist.append(amp(ml))
    a_end, peak = hist[-1]
    lam = -np.log(a_end / U0) / steps          # per unit of physical time
    n_f = n * 2 ** levels
    kk = 2 * np.pi / n_f
    nu_f = nu * 2 ** levels                    # level tau doubles
    lam_th = 2 * nu_f * kk ** 2
    nu_eff = lam / (2 * kk ** 2)
    return dict(tag=tag, nu=nu_f, lam=float(lam), lam_th=float(lam_th),
                nu_eff=float(nu_eff),
                A_end=float(a_end), peak=peak,
                hist=[float(h[0]) for h in hist])


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    A = run("uniform 32x32", 0, 0.20, steps, 32)
    B = run("uniform 64x64", 0, 0.40, 2 * steps, 64)
    C = run("AMR 32 + patch 64", 1, 0.20, steps, 32)
    # the composite grid shares the fine grid's viscosity: rescale the decay
    kk = 2 * np.pi / L
    out = {}
    for r in (A, B, C):
        e = (r["nu_eff"] - r["nu"]) / r["nu"]
        out[r["tag"]] = dict(nu_nominal=r["nu"], nu_eff=r["nu_eff"],
                             rel_err=float(e), A_end=r["A_end"])
        print(f"{r['tag']:20s} nu_eff={r['nu_eff']:.5f} (nominal {r['nu']:.3f}, "
              f"{100*e:+.2f}%)  A_end={r['A_end']:.5f}", flush=True)
    json.dump(out, open("gate_tgv.json", "w"), indent=1)
