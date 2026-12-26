"""NACA 0012 on the same eight-level nested composite LBM (`multilevel.py`).

Differences to `ml_cyl.py` are only geometric/post-processing:

* the solid mask is a rotated NACA 4-digit airfoil (symmetric by default,
  optional camber) instead of a circle;
* the level-1 patch covers the **whole** airfoil (chord + margin) at dx = 1/2,
  levels 2..8 are anchored on the leading-edge stagnation region and their
  footprint halves per level (same ladder design as the cylinder);
* post-processing samples pressure along the chord (upper and lower surface)
  instead of a circle, and the lift is cross-checked by a contour integral
  because the momentum-exchange sum carries a stream-wise offset.

    python3 ml_airfoil.py --levels 8 --steps 2500 --out runs/af8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy import ndimage

from multilevel import MultiLevel, equilibrium, macroscopic
from scipy import ndimage
from ml_cyl import sample, sample_level, macroscopic

CS2 = 1.0 / 3.0


# ---------------------------------------------------------------- geometry
def naca_half_thickness(xc, tc=0.12):
    xc = np.clip(xc, 0.0, 1.0)
    return 5.0 * tc * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2
                       + 0.2843 * xc ** 3 - 0.1036 * xc ** 4)


def naca_camber(xc, m=0.0, p=0.4):
    xc = np.clip(xc, 0.0, 1.0)
    if m == 0.0:
        return np.zeros_like(xc)
    f = np.where(xc < p, m / p ** 2 * (2 * p * xc - xc ** 2),
                 m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xc - xc ** 2))
    return f


def make_airfoil(chord, alpha, x_le, y_c, tc=0.12, camber=0.0, p=0.4, dilate=0.0):
    ca, sa = math.cos(alpha), math.sin(alpha)

    def solid_fn(fy, fx):
        dxr = fx - x_le
        dyr = fy - y_c
        xr = dxr * ca + dyr * sa          # chordwise, 0 at LE -> chord at TE
        yr = -dxr * sa + dyr * ca         # normal (positive = upper)
        xc = xr / chord
        yc_ = naca_camber(xc, camber, p) * chord
        yt = naca_half_thickness(xc, tc) * chord
        return (xc >= 0.0) & (xc <= 1.0) & (np.abs(yr - yc_) <= yt + dilate)

    def surface(xc):
        """Upper / lower surface points in world coordinates, normal out."""
        xc = np.atleast_1d(np.asarray(xc, float))
        yc_ = naca_camber(xc, camber, p) * chord
        yt = naca_half_thickness(xc, tc) * chord
        out = {}
        for name, s in (("upper", 1.0), ("lower", -1.0)):
            bx = xc * chord
            by = s * yt + yc_
            wx = x_le + bx * ca - by * sa
            wy = y_c + bx * sa + by * ca
            out[name] = (wx, wy, nx_ := -sa * s, ny_ := ca * s)
        return out

    return solid_fn, surface


# ---------------------------------------------------------------- build
def build(levels, chord, alpha, wy_c, nxd_c, nu, force, nlev, seed, u0=0.12,
          foot=0.0, nmax=64, halfway=False, dilate=0.0, patch1=None):
    ny, nx = int(round(wy_c * chord)), int(round(nxd_c * chord))
    x_le, y_c = 4.0 * chord, 0.5 * ny
    sf, surface = make_airfoil(chord, alpha, x_le, y_c, dilate=dilate)
    yy, xx = np.mgrid[0:ny, 0:nx]
    solid0 = sf(yy + 0.5, xx + 0.5)

    rng = np.random.default_rng(seed)
    uy = 1e-4 * rng.standard_normal((ny, nx))
    f0 = equilibrium(np.ones((ny, nx)), np.full((ny, nx), u0), uy)
    tau0 = 0.5 + 3 * nu
    ml = MultiLevel(f0, solid0, tau0, [], force=(force, 0.0),
                    periodic=(True, False), solid_fn0=None if halfway else sf)
    for k in range(1, levels + 1):
        parent = ml.levels[-1]
        if k == 1:
            # footprint plateau: lift matches a uniform c/48 grid to 0.4% only
            # above ~2 chords of half-width (measured, see README 11.1)
            w_phys = 2.2 * chord
            h_phys = 1.0 * chord
            if patch1 is not None:         # explicit level-1 footprint, in chords
                w_phys, h_phys = patch1[0] * chord, patch1[1] * chord
            ax, ay = x_le + 0.5 * chord * math.cos(alpha), y_c + 0.5 * chord * math.sin(alpha)
        else:
            if foot > 0.0:                 # fixed physical footprint ladder
                w_phys = h_phys = foot * chord
            else:                          # halving footprint ladder
                n = nlev if k <= 4 else (16 if k <= 6 else 12)
                w_phys = h_phys = n * parent.dx
            ax, ay = x_le, y_c             # leading edge stagnation arc
        pny, pnx = parent.solid.shape
        nx_ = min(int(round(w_phys / parent.dx)), pnx - 4, nmax)
        ny_ = min(int(round(h_phys / parent.dx)), pny - 4, nmax)
        qx = (ax - parent.origin[0]) / parent.dx
        qy = (ay - parent.origin[1]) / parent.dx
        x0 = min(max(int(round(qx - 0.5 * nx_)), 1), pnx - nx_ - 2)
        y0 = min(max(int(round(qy - 0.5 * ny_)), 1), pny - ny_ - 2)
        ml.add_level((x0, x0 + nx_, y0, y0 + ny_), solid_fn=sf)
    ml.surface = surface
    return ml, dict(ny=ny, nx=nx, chord=chord, alpha=alpha, x_le=x_le, y_c=y_c,
                    u0=u0, nu=nu, tau0=tau0)


# ---------------------------------------------------------------- diagnostics
def reference(ml, chord, x_le):
    """Free-stream speed from a strip well upstream, at the current state."""
    rho, ux, uy = macroscopic(ml.levels[0].f)
    sl = slice(int(max(x_le - 2 * chord, 1)), int(x_le - 1.2 * chord))
    ml.u_ref = float(np.sqrt((ux[:, sl] ** 2 + uy[:, sl] ** 2).mean()))
    ml.rho_ref = float(rho[:, sl].mean())
    ml.p_ref = CS2 * ml.rho_ref
    return ml.u_ref


def contour_force(ml, nu, cx, cy, r0, n=720):
    """Momentum balance on a closed loop around the body (force *on* the body)."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nx_, ny_ = np.cos(th), np.sin(th)
    X, Y = cx + r0 * nx_, cy + r0 * ny_
    h = 0.5
    rho, ux, uy = sample(ml, X, Y)
    p = CS2 * rho
    rxp, uxp, uyp = sample(ml, X + h * nx_, Y + h * ny_)
    rxm, uxm, uym = sample(ml, X - h * nx_, Y - h * ny_)
    txp, vxp, vyp = sample(ml, X - h * ny_, Y + h * nx_)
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
    # outward normal of the loop points *away* from the body, so this is -F
    dl = 2 * np.pi * r0 / n
    return -float(fx.sum() * dl), -float(fy.sum() * dl)


def rho_probe(ml, xs, ys):
    """Bilinear rho with solid cells filled by the nearest fluid value.

    A plain bilinear probe one cell off the wall mixes in ``rho = 0`` from the
    solid staircase, which produced the grid-scale sawtooth of the earlier Cp
    curves.
    """
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    ys = np.atleast_1d(np.asarray(ys, dtype=float))
    out = np.zeros(xs.shape)
    for L in ml.levels:
        if L.lvl:
            n = L.solid.shape[0] - 2
            lo_x, lo_y = L.origin[0] + L.dx, L.origin[1] + L.dx
            m = ((xs >= lo_x) & (xs <= lo_x + n * L.dx)
                 & (ys >= lo_y) & (ys <= lo_y + n * L.dx))
            if not m.any():
                continue
        else:
            m = np.ones(xs.shape, dtype=bool)
        rho = macroscopic(ml._solid_filled(L))[0]
        i = np.clip((ys[m] - L.origin[1]) / L.dx - 0.5, 0, rho.shape[0] - 1.001)
        j = np.clip((xs[m] - L.origin[0]) / L.dx - 0.5, 0, rho.shape[1] - 1.001)
        out[m] = ndimage.map_coordinates(rho, [i, j], order=1, mode="nearest")
    return out


def cp_chord(ml, surface, chord, ns=160, d1=0.06, d2=0.12):
    """Cp on both surfaces at *fixed physical* distances, extrapolated to the wall.

    Sampling a fixed number of *cells* off the wall makes the probe depend on
    the grid, which alone shifts Cp by 0.05-0.1 between resolutions.  Here the
    two probes sit at ``d1*c`` and ``d2*c`` (outside the widest staircase) and
    the wall value is the linear extrapolation of the two.
    """
    xc = 0.9 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ns))) / 2.0
    out = {"x": xc}
    q = 0.5 * ml.rho_ref * ml.u_ref ** 2
    h1, h2 = d1 * chord, d2 * chord
    for side in ("upper", "lower"):
        wx, wy, nx_, ny_ = surface(xc)[side]
        c1 = (CS2 * rho_probe(ml, wx + h1 * nx_, wy + h1 * ny_) - ml.p_ref) / q
        c2 = (CS2 * rho_probe(ml, wx + h2 * nx_, wy + h2 * ny_) - ml.p_ref) / q
        out[side] = (h2 * c1 - h1 * c2) / (h2 - h1)
        out[side + "_d1"], out[side + "_d2"] = c1, c2
    return out


def window_composite(ml, x0, x1, y0, y1, factor=4):
    X = np.arange(int((x1 - x0) * factor)) / factor + x0 + 0.5 / factor
    Y = np.arange(int((y1 - y0) * factor)) / factor + y0 + 0.5 / factor
    Yg, Xg = np.meshgrid(Y, X, indexing="ij")
    rho, ux, uy = sample(ml, Xg.ravel(), Yg.ravel())
    sh = Xg.shape
    return dict(rho=rho.reshape(sh), ux=ux.reshape(sh), uy=uy.reshape(sh)), X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=1)
    ap.add_argument("--chord", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=6.0)
    ap.add_argument("--wy", type=float, default=6.0)
    ap.add_argument("--nxd", type=float, default=12.0)
    ap.add_argument("--u0", type=float, default=0.12)
    ap.add_argument("--nu", type=float, default=0.008)
    ap.add_argument("--force", type=float, default=0.0)
    ap.add_argument("--nlev", type=int, default=20)
    ap.add_argument("--foot", type=float, default=0.0)
    ap.add_argument("--nmax", type=int, default=64)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="runs/af1")
    ap.add_argument("--dump-state", action="store_true")
    ap.add_argument("--patch1", type=float, nargs=2, default=None,
                    metavar=("W", "H"), help="level-1 footprint in chords")
    ap.add_argument("--dilate", type=float, default=0.0,
                    help="shift the solid mask outward by this many cells "
                         "(mask-quantisation sensitivity test)")
    ap.add_argument("--drive", type=float, default=0.0,
                    help="proportional gain holding the upstream speed (e.g. 0.05)")
    ap.add_argument("--neq", type=float, default=None,
                    help="override the non-equilibrium transfer scale (shear gate: 0.30)")
    ap.add_argument("--halfway", action="store_true",
                    help="plain half-way bounce-back (negative control)")
    args = ap.parse_args()
    alpha = math.radians(args.alpha)

    t0 = time.time()
    ml, meta = build(args.levels, args.chord, alpha, args.wy, args.nxd,
                     args.nu, args.force, args.nlev, args.seed, args.u0,
                     args.foot, args.nmax, args.halfway, args.dilate,
                     args.patch1)
    ml.meta = meta
    reference(ml, args.chord, meta["x_le"])
    info = [dict(level=L.lvl, dx=L.dx, tau=L.tau, box=L.box,
                 nodes_x=int(L.solid.shape[1] - 2),
                 nodes_y=int(L.solid.shape[0] - 2),
                 width_x=round(L.dx * (L.solid.shape[1] - 2), 4),
                 width_y=round(L.dx * (L.solid.shape[0] - 2), 4),
                 width_in_c=round(L.dx * (L.solid.shape[1] - 2) / args.chord, 4),
                 solid_nodes=int(L.solid.sum())) for L in ml.levels]
    print(json.dumps(info, indent=1), flush=True)
    print("base solid cells:", int(ml.levels[0].solid.sum()),
          " L1 solid cells:",
          int(ml.levels[1].solid.sum()) if len(ml.levels) > 1 else "-",
          flush=True)

    m0 = ml.mass()
    cd, cl, cdc, clc, tt, mass, uu = [], [], [], [], [], [], []
    cp_samples = []
    acc, nacc = {}, [0]
    t_start = time.time()
    for k in range(1, args.steps + 1):
        if args.drive > 0.0 and k > 1:
            # Drag balance: the body removes momentum at rate f_drag from a
            # streamwise-periodic box, so with no forcing the "free stream"
            # decays and no steady state exists.  Return exactly that momentum
            # to the fluid, spread uniformly, with relaxation `drive`.
            rho, uxx, uyy = macroscopic(ml.levels[0].f)
            sl = slice(int(max(meta["x_le"] - 2 * args.chord, 1)),
                       int(meta["x_le"] - 1.2 * args.chord))
            ur = float(np.sqrt((uxx[:, sl] ** 2 + uyy[:, sl] ** 2).mean()))
            fx = getattr(ml, "_fx", 0.0) + args.drive * (args.u0 - ur)
            fx = float(np.clip(fx, -2e-5, 2e-5))
            ml._fx = fx
            ml.force = (fx, 0.0)
        ml.step()
        if k % args.every == 0:
            if k % 200 == 0:
                reference(ml, args.chord, meta["x_le"])
            f = ml.force_on_body()
            nh = ml.rho_ref * ml.u_ref ** 2 * args.chord
            cd.append(2 * f[0] / nh)
            cl.append(2 * f[1] / nh)
            if k % 50 == 0:
                cx = meta["x_le"] + 0.5 * args.chord * math.cos(alpha)
                cy = meta["y_c"] + 0.5 * args.chord * math.sin(alpha)
                fc = contour_force(ml, args.nu, cx, cy, 0.7 * args.chord)
                cdc.append(2 * fc[0] / nh)
                clc.append(2 * fc[1] / nh)
            if k > args.warmup and k % 50 == 0:
                cp_samples.append(cp_chord(ml, ml.surface, args.chord))
                for L in ml.levels:
                    if L.lvl not in acc:
                        acc[L.lvl] = np.zeros(L.solid.shape)
                    acc[L.lvl] += macroscopic(L.f)[0]
                nacc[0] += 1
            tt.append(k)
            mass.append(ml.mass() - m0)
            uu.append(float(np.abs(macroscopic(ml.levels[0].f)[1]).max()))
        if k % max(args.steps // 8, 1) == 0:
            _c = f"{cd[-1]:.3f}" if cd else "-"
            _l = f"{cl[-1]:.3f}" if cl else "-"
            _lc = f"{clc[-1]:.3f}" if clc else "-"
            _m = f"{mass[-1]:.2e}" if mass else "-"
            print(f"step {k} {time.time()-t_start:.0f}s Cd={_c} Cl={_l} "
                  f"Cl_c={_lc} dm={_m} u_ref={ml.u_ref:.4f}", flush=True)

    cd, cl, tt = np.asarray(cd), np.asarray(cl), np.asarray(tt)
    mass, uu = np.asarray(mass), np.asarray(uu)
    sel = tt > args.warmup
    re_eff = ml.u_ref * args.chord / args.nu
    cp = cp_chord(ml, ml.surface, args.chord)
    if cp_samples:
        for side in ("upper", "lower"):
            A = np.vstack([c[side] for c in cp_samples])
            cp[side + "_mean"] = A.mean(axis=0)
            cp[side + "_std"] = A.std(axis=0)
    x0 = meta["x_le"] - 0.35 * args.chord
    y0 = meta["y_c"] - 0.55 * args.chord
    comp, X, Y = window_composite(ml, x0, x0 + 2.6 * args.chord,
                                  y0, y0 + 1.1 * args.chord, 4)
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "series.npz"), t=tt, cd=cd, cl=cl,
             cd_c=np.asarray(cdc), cl_c=np.asarray(clc),
             t_c=tt[::max(args.every // 5, 1)][:len(cdc)], mass=mass)
    np.savez(os.path.join(args.out, "cp.npz"), **cp)
    np.savez(os.path.join(args.out, "fields.npz"), X=X, Y=Y, **comp)
    dx = 0.25
    ux, uy = comp["ux"], comp["uy"]
    vort = np.zeros_like(ux)
    vort[1:-1, 1:-1] = ((uy[1:-1, 2:] - uy[1:-1, :-2]) / (2 * dx)
                        - (ux[2:, 1:-1] - ux[:-2, 1:-1]) / (2 * dx))
    np.savez(os.path.join(args.out, "vort.npz"), vort=vort)
    if args.dump_state:
        st = dict(n_acc=nacc[0], chord=args.chord, alpha=alpha,
                  x_le=meta["x_le"], y_c=meta["y_c"], u_ref=ml.u_ref,
                  rho_ref=ml.rho_ref, p_ref=ml.p_ref, nu=args.nu)
        for L in ml.levels:
            k = L.lvl
            st[f"rho_{k}"] = acc[k] / max(nacc[0], 1)
            st[f"solid_{k}"] = L.solid
            st[f"dx_{k}"] = L.dx
            st[f"origin_{k}"] = np.array(L.origin, dtype=float)
        np.savez(os.path.join(args.out, "state.npz"), **st)
    res = dict(levels=args.levels, params=vars(args), geometry=meta,
               level_info=info, u_ref=ml.u_ref, rho_ref=ml.rho_ref,
               p_ref=ml.p_ref, re_eff=re_eff,
               cd_mean=float(cd[sel].mean()), cd_rms=float(cd[sel].std()),
               cl_mean=float(cl[sel].mean()), cl_rms=float(cl[sel].std()),
               cd_c_mean=float(np.mean(cdc)), cl_c_mean=float(np.mean(clc)),
               cl_c_rms=float(np.std(clc)),
               mass_drift=float(mass[-1]),
               mass_drift_rel=float(mass[-1] / m0),
               max_speed=float(np.max(uu)),
               n_cp_samples=len(cp_samples),
               cp_upper_min_mean=float(cp["upper_mean"].min()) if cp_samples else None,
               xc_cp_upper_min_mean=float(cp["x"][np.argmin(cp["upper_mean"])]) if cp_samples else None,
               cp_upper_min=float(cp["upper"].min()),
               cp_lower_min=float(cp["lower"].min()),
               xc_cp_upper_min=float(cp["x"][np.argmin(cp["upper"])]),
               xc_cp_lower_min=float(cp["x"][np.argmin(cp["lower"])]),
               wall_seconds=time.time() - t0)
    with open(os.path.join(args.out, "result.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
