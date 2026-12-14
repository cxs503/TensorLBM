"""Exploration 4: save converged field + compare many angle estimators."""

import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/tp-agent/work/m32096/src")
from tensorlbm.wetting.wall_order_parameter_2d import (
    WallOrderWettingConfig,
    _circle_fit,
    analytic_contact_angle,
    grad_laplacian,
    initialise_drop_on_wall,
    interface_points,
)

torch.set_num_threads(8)


def converge(
    pw, top=-1.0, ny=56, nx=80, xi=3.0, sigma=0.01, omega=2.0, iters=30000, radius=16.0, cy=None
):
    cfg = WallOrderWettingConfig(
        ny=ny, nx=nx, psi_wall=pw, psi_wall_top=top, interface_width=xi, surface_tension=sigma
    )
    psi = initialise_drop_on_wall(cfg, radius=radius, centre_y=radius + 0.5 if cy is None else cy)[
        "g"
    ].sum(0)
    prev = psi.clone()
    drift = float("nan")
    for it in range(1, iters + 1):
        gx, gy, lap = grad_laplacian(psi, cfg.psi_wall, cfg.psi_wall_top_value)
        mu = cfg.a * psi * (psi**2 - 1.0) - cfg.kappa * lap
        psi = psi - omega * (mu - mu.mean())
        if it % 2000 == 0:
            drift = float((psi - prev).abs().max())
            prev = psi.clone()
    return psi, drift


def apex_of(psi, j, levels=(0.0,)):
    col = psi[:, j]
    out = {}
    for lev in levels:
        cr = None
        for i in range(psi.shape[0] - 1, 1, -1):
            a, b = float(col[i]), float(col[i - 1])  # scan downward
            if (a - lev) * (b - lev) <= 0 and a != b:
                cr = (i - 1) + (lev - b) / (a - b)
                break
        out[lev] = cr
    return out


def measure_all(psi, xi, wall_planes=(-1.0, -0.5, 0.0)):
    ny, nx = psi.shape
    res = {}
    pts = interface_points(psi)
    y, x = pts[:, 0].numpy(), pts[:, 1].numpy()
    res["n_pts"] = len(x)
    for wp in wall_planes:
        for thr in (1.0 * xi, 1.5 * xi, 2.0 * xi):
            m = y > wp + thr
            if m.sum() < 20:
                continue
            yc, xc, R = _circle_fit(torch.tensor(np.column_stack([y[m], x[m]]), dtype=psi.dtype))
            th = math.degrees(math.acos(max(-1.0, min(1.0, (wp - yc) / R))))
            # fit residual
            rr = np.sqrt((y[m] - yc) ** 2 + (x[m] - xc) ** 2)
            res[f"circ@{wp}|thr{thr / xi:.1f}xi"] = (th, R, yc, float(np.abs(rr - R).max()))
    # area / film
    w = (psi + 1.0) * 0.5
    edge = 6
    film_col = float(torch.cat((w[:, :edge], w[:, -edge:]), dim=1).mean(dim=1).sum())
    area = float((w.sum(dim=0) - film_col).sum())
    j = nx // 2
    ap = apex_of(psi, j)
    res["area"] = area
    res["film_col"] = film_col
    res["apex"] = ap
    for wp in wall_planes:
        for lev, a in ap.items():
            if a is None:
                continue
            h = a - wp
            target = area / h**2

            def f(th, t=target):
                return (th - math.sin(th) * math.cos(th)) / (1 - math.cos(th)) ** 2 - t

            lo, hi = 1e-6, math.pi - 1e-6
            if not (f(lo) > 0 >= f(hi)):
                continue
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if f(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            res[f"cap@{wp}|lev{lev}"] = math.degrees(0.5 * (lo + hi))
    # geometric: base radius + apex height (spherical cap)
    for wp in (-1.0, -0.5, 0.0):
        row = int(math.floor(wp)) + 1  # row just above the wall plane
        if row < 0:
            continue
        r = psi[row]
        # outermost crossings of 0 on that row
        idx = torch.nonzero((r[:-1] < 0) & (r[1:] >= 0)).flatten()
        if len(idx) == 0:
            continue
        # find the widest contiguous positive region
        pos = (r >= 0).nonzero().flatten()
        if len(pos) < 3:
            continue
        i0, i1 = int(pos.min()), int(pos.max())
        res[f"base@{wp}"] = (i0, i1, i1 - i0 + 1)
    return res


if __name__ == "__main__":
    pw = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
    psi, drift = converge(pw, iters=iters)
    m = measure_all(psi, 3.0)
    print(f"psi_w={pw:+.2f} ref={math.degrees(analytic_contact_angle(pw)):.2f} drift={drift:.2e}")
    for k, v in m.items():
        print("  ", k, v if not isinstance(v, tuple) else tuple(round(t, 3) for t in v))
    np.save(f"/root/tp-agent/work/m32096/docs/m32096/psi_{pw:+.2f}.npy", psi.numpy())
