"""Cylinder flow on an eight-level nested composite LBM (see multilevel.py).

Geometry of the ladder
----------------------
level 1 : a 4D x 4D box centred on the body, dx = 1/2, so the whole circle is
          resolved at twice the base resolution;
level 2..8 : nested boxes anchored at the upper stagnation point, 24 parent
          cells wide each, so ``dx`` halves again at every level and the box
          footprint shrinks accordingly (L2 -> D, L3 -> D/2, ... L8 -> D/64).
          The finest cell is 1/128 of a base lattice cell.

    python3 ml_cyl.py --levels 8 --steps 14000 --out runs/l8
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy import ndimage

from multilevel import MultiLevel, equilibrium, macroscopic

CS2 = 1.0 / 3.0


def circle(fy, fx, cx, cy, r):
    return (fx - cx) ** 2 + (fy - cy) ** 2 <= r * r


def build(levels: int, D: int, wy: int, nx_d: int, nu: float, force: float,
          pc: int, seed: int):
    ny, nx = wy * D, nx_d * D
    cx, cy = 5 * D, (wy / 2) * D
    yy, xx = np.mgrid[0:ny, 0:nx]
    solid0 = circle(yy + 0.5, xx + 0.5, cx, cy, 0.5 * D)
    rng = np.random.default_rng(seed)
    u0 = 0.05
    uy = 8e-3 * np.exp(-(((xx + 0.5 - cx) / (0.6 * D)) ** 2
                         + ((yy + 0.5 - cy - 0.7 * D) / (0.6 * D)) ** 2))
    uy = uy + 1e-4 * rng.standard_normal((ny, nx))
    f0 = equilibrium(np.ones((ny, nx)), np.full((ny, nx), u0), uy)
    tau0 = 0.5 + 3 * nu
    ml = MultiLevel(f0, solid0, tau0, [], force=(force, 0.0), periodic=(True, False))
    sf = lambda fy, fx: circle(fy, fx, cx, cy, 0.5 * D)          # noqa: E731
    for k in range(1, levels + 1):
        parent = ml.levels[-1]
        if k == 1:
            n_phys = 4.0 * D
        else:
            n_phys = (pc if k <= 4 else (16 if k <= 6 else 12)) * parent.dx
        ax, ay = (cx, cy) if k == 1 else (cx, cy + 0.5 * D)
        qx = (ax - parent.origin[0]) / parent.dx
        qy = (ay - parent.origin[1]) / parent.dx
        pny, pnx = parent.solid.shape
        n = int(round(n_phys / parent.dx))
        n = min(n, min(pnx, pny) - 4)
        x0 = min(max(int(round(qx - 0.5 * n)), 1), pnx - n - 2)
        y0 = min(max(int(round(qy - 0.5 * n)), 1), pny - n - 2)
        ml.add_level((x0, x0 + n, y0, y0 + n), solid_fn=sf)
    return ml, dict(ny=ny, nx=nx, cx=cx, cy=cy, D=D, u0=u0, nu=nu, tau0=tau0)


def sample_level(L, xs, ys):
    """Bilinear sample of a level's rho, ux, uy at physical points."""
    rho, ux, uy = macroscopic(L.f)
    i = (np.asarray(ys) - L.origin[1]) / L.dx - 0.5
    j = (np.asarray(xs) - L.origin[0]) / L.dx - 0.5
    i = np.clip(i, 0, rho.shape[0] - 1.001)
    j = np.clip(j, 0, rho.shape[1] - 1.001)
    out = [ndimage.map_coordinates(a, [i, j], order=1, mode="nearest")
           for a in (rho, ux, uy)]
    return out


def sample(ml, xs, ys):
    """Finest available level at each point (level-0 state elsewhere)."""
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    ys = np.atleast_1d(np.asarray(ys, dtype=float))
    rho, ux, uy = sample_level(ml.levels[0], xs, ys)
    for L in ml.levels[1:]:
        n = L.solid.shape[0] - 2
        lo_x = L.origin[0] + L.dx
        lo_y = L.origin[1] + L.dx
        hi_x = lo_x + n * L.dx
        hi_y = lo_y + n * L.dx
        m = (xs >= lo_x) & (xs <= hi_x) & (ys >= lo_y) & (ys <= hi_y)
        if m.any():
            r2, u2, v2 = sample_level(L, xs[m], ys[m])
            rho[m], ux[m], uy[m] = r2, u2, v2
    return rho, ux, uy


def composite(ml, factor=4):
    ny, nx = ml.levels[0].solid.shape
    Y = (np.arange(ny * factor) + 0.5) / factor
    X = (np.arange(nx * factor) + 0.5) / factor
    Yg, Xg = np.meshgrid(Y, X, indexing="ij")
    rho, ux, uy = sample(ml, Xg.ravel(), Yg.ravel())
    sh = (ny * factor, nx * factor)
    return dict(rho=rho.reshape(sh), ux=ux.reshape(sh), uy=uy.reshape(sh)), X, Y


def drag_contour(ml, nu, n=512, off=4.0):
    """Steady momentum balance on a circle around the body (force on the body).

    ``F_i = \\oint (rho u_i u_j + p delta_ij - tau_ij) n_j dl`` with ``n`` the
    outward normal of the body.  Stresses come from the finest level available
    on the contour, which for ``off >= 2`` is the level-1 patch that covers the
    whole circle.
    """
    D, cx, cy = ml.meta["D"], ml.meta["cx"], ml.meta["cy"]
    r0 = 0.5 * D + off
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nx_, ny_ = np.cos(th), np.sin(th)
    X, Y = cx + r0 * nx_, cy + r0 * ny_
    h = 0.25
    rho, ux, uy = sample(ml, X, Y)
    p = rho / 3.0
    rxp, uxp, uyp = sample(ml, X + h * nx_, Y + h * ny_)
    rxm, uxm, uym = sample(ml, X - h * nx_, Y - h * ny_)
    txp, vxp, vyp = sample(ml, X - h * ny_, Y + h * nx_)     # tangential +h
    txm, vxm, vym = sample(ml, X + h * ny_, Y - h * nx_)
    dux_dn = (uxp - uxm) / (2 * h)
    duy_dn = (uyp - uym) / (2 * h)
    dux_dt = (vxp - vxm) / (2 * h)
    duy_dt = (vyp - vym) / (2 * h)
    mu = rho * nu
    fx = (rho * ux * (ux * nx_ + uy * ny_) + p * nx_
          - mu * (2 * dux_dn * nx_ + (dux_dt + duy_dn) * ny_))
    fy = (rho * uy * (ux * nx_ + uy * ny_) + p * ny_
          - mu * (2 * duy_dn * ny_ + (dux_dt + duy_dn) * nx_))
    dl = 2 * np.pi * r0 / n
    return float(fx.sum() * dl), float(fy.sum() * dl)


def reference(ml, x_lo=3.0, x_hi=4.0):
    D = ml.meta["D"]
    cx = ml.meta["cx"]
    rho, ux, uy = macroscopic(ml.levels[0].f)
    sl = slice(int(cx - 2 * D), int(cx - 1 * D))
    ml.u_ref = float(np.sqrt((ux[:, sl] ** 2 + uy[:, sl] ** 2).mean()))
    ml.rho_ref = float(rho[:, sl].mean())
    ml.p_ref = CS2 * ml.rho_ref
    return ml.u_ref, ml.rho_ref


def cp_surface(ml, ntheta=360):
    D, cx, cy = ml.meta["D"], ml.meta["cx"], ml.meta["cy"]
    th = np.linspace(-np.pi, np.pi, ntheta, endpoint=False)
    r = 0.5 * D + 0.5 * 0.125
    rho, ux, uy = sample(ml, cx + r * np.cos(th), cy + r * np.sin(th))
    cp = (CS2 * rho - ml.p_ref) / (0.5 * ml.rho_ref * ml.u_ref ** 2)
    return th, cp


def st_of(tt, cl, warmup, D, u_ref):
    sel = tt > warmup
    y = cl[sel] - cl[sel].mean()
    t = tt[sel].astype(float)
    if y.size < 16:
        return float("nan")
    sp = np.abs(np.fft.rfft(y))
    fr = np.fft.rfftfreq(y.size, d=t[1] - t[0])
    k = int(np.argmax(sp[1:]) + 1)
    return float(fr[k] * D / u_ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=1)
    ap.add_argument("--D", type=int, default=16)
    ap.add_argument("--wy", type=int, default=8)
    ap.add_argument("--nxd", type=int, default=20)
    ap.add_argument("--nu", type=float, default=0.008)
    ap.add_argument("--force", type=float, default=7e-7)
    ap.add_argument("--pc", type=int, default=24)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="runs/l1")
    args = ap.parse_args()

    t0 = time.time()
    ml, meta = build(args.levels, args.D, args.wy, args.nxd, args.nu,
                     args.force, args.pc, args.seed)
    ml.meta = meta
    reference(ml)
    info = [dict(level=L.lvl, dx=L.dx, tau=L.tau, box=L.box,
                 nodes=int(L.solid.shape[0] - 2),
                 width_in_D=L.dx * (L.solid.shape[0] - 2) / meta["D"],
                 solid_nodes=int(L.solid.sum())) for L in ml.levels]
    print(json.dumps(info, indent=1), flush=True)

    m0 = ml.mass()
    cd, cl, cd_me, tt, mass, uu = [], [], [], [], [], []
    t_start = time.time()
    for k in range(1, args.steps + 1):
        ml.step()
        if k % args.every == 0:
            f = ml.force_on_body()
            nh = ml.rho_ref * ml.u_ref ** 2 * args.D
            cd.append(2 * f[0] / nh)
            cl.append(2 * f[1] / nh)
            tt.append(k)
            mass.append(ml.mass() - m0)
            uu.append(float(np.abs(macroscopic(ml.levels[0].f)[1]).max()))
        if k % max(args.steps // 8, 1) == 0:
            print(f"step {k} {time.time()-t_start:.0f}s Cd={cd[-1]:.4f} "
                  f"dm={mass[-1]:.2e}", flush=True)

    cd = np.asarray(cd); cl = np.asarray(cl); tt = np.asarray(tt)
    mass = np.asarray(mass)
    sel = tt > args.warmup
    th, cp = cp_surface(ml)
    comp, X, Y = composite(ml, 4)
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "series.npz"), t=tt, cd=cd, cl=cl,
             mass=mass)
    np.savez(os.path.join(args.out, "cp.npz"), theta=th, cp=cp)
    np.savez(os.path.join(args.out, "fields.npz"), X=X, Y=Y, **comp)
    dx = 0.25
    ux, uy = comp["ux"], comp["uy"]
    vort = np.zeros_like(ux)
    vort[1:-1, 1:-1] = ((uy[1:-1, 2:] - uy[1:-1, :-2]) / (2 * dx)
                        - (ux[2:, 1:-1] - ux[:-2, 1:-1]) / (2 * dx))
    np.savez(os.path.join(args.out, "vort.npz"), vort=vort)
    res = dict(levels=args.levels, params=vars(args), geometry=meta,
               level_info=info, u_ref=ml.u_ref, rho_ref=ml.rho_ref,
               p_ref=ml.p_ref,
               cd_mean=float(cd[sel].mean()), cd_rms=float(cd[sel].std()),
               cl_rms=float(np.sqrt(((cl[sel] - cl[sel].mean()) ** 2).mean())),
               mass_drift=float(mass[-1]),

               max_speed=float(np.max(uu)),
               strouhal=st_of(tt, cl, args.warmup, args.D, ml.u_ref),
               cp_stag=float(cp[0]), cp_min=float(cp.min()),
               cp_base=float(cp[np.argmin(np.abs(th))]),
               wall_seconds=time.time() - t0)
    with open(os.path.join(args.out, "result.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
