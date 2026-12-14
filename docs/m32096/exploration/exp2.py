"""Exploration 2: stable g-closure, static contact angle at 56x80 xi=3."""

import math
import sys
import time

import torch

sys.path.insert(0, "/root/tp-agent/work/m32096/src")
from tensorlbm.wetting.wall_order_parameter_2d import (
    WallOrderWettingConfig,
    _circle_fit,
    analytic_contact_angle,
    initialise_drop_on_wall,
    interface_points,
    macroscopics,
    step,
)

torch.set_num_threads(8)
WALL_PLANES = (-1.0, -0.5, 0.0)


def measure(psi, xi, nx, ny):
    out = {}
    pts = interface_points(psi)
    y, _x = pts[:, 0], pts[:, 1]
    out["n_pts"] = int(pts.shape[0])
    for wp in WALL_PLANES:
        m = y > wp + 1.5 * xi
        if int(m.sum()) < 20:
            m = y > wp + xi
        try:
            yc, xc, R = _circle_fit(pts[m])
            out[f"circ@{wp}"] = (math.degrees(math.acos(max(-1.0, min(1.0, (wp - yc) / R)))), R, yc)
        except Exception:
            out[f"circ@{wp}"] = (float("nan"), float("nan"), float("nan"))
    w = (psi + 1.0) * 0.5
    edge = 6
    film = torch.cat((w[:, :edge], w[:, -edge:]), dim=1).mean(dim=1)
    film_col = float(film.sum())
    area = float((w.sum(dim=0) - film_col).sum())
    j = nx // 2
    col = w[:, j]
    apex = float("nan")
    for i in range(ny - 1, 1, -1):
        if float(col[i]) >= 0.5 > float(col[i - 1]):
            apex = (i - 1) + (0.5 - float(col[i - 1])) / (float(col[i]) - float(col[i - 1]))
            break
    out.update(area=area, film_col=film_col, apex=apex)
    for wp in WALL_PLANES:
        h = apex - wp
        target = area / h**2

        def f(th, t=target):
            return (th - math.sin(th) * math.cos(th)) / (1 - math.cos(th)) ** 2 - t

        lo, hi = 1e-6, math.pi - 1e-6
        if not (f(lo) > 0 >= f(hi)):
            out[f"cap@{wp}"] = float("nan")
            continue
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        out[f"cap@{wp}"] = math.degrees(0.5 * (lo + hi))
    return out


def run(
    psi_w,
    steps,
    ny=56,
    nx=80,
    xi=3.0,
    sigma=0.05,
    radius=16.0,
    tau_f=1.0,
    tau_g=0.7,
    mob=0.1,
    closure="zero_second_moment",
    check=2000,
):
    cfg = WallOrderWettingConfig(
        ny=ny,
        nx=nx,
        psi_wall=psi_w,
        interface_width=xi,
        surface_tension=sigma,
        tau_f=tau_f,
        tau_g=tau_g,
        mobility=mob,
        closure=closure,
    )
    st = initialise_drop_on_wall(cfg, radius=radius, centre_y=radius + 0.5)
    t0 = time.time()
    prev = st["g"].sum(0).clone()
    drift = float("nan")
    for _ in range(steps // check):
        for _ in range(check):
            st = step(st, cfg)
        psi = st["g"].sum(0)
        drift = float((psi - prev).abs().max())
        prev = psi.clone()
    rho, ux, uy = macroscopics(st)
    return st, dict(
        elapsed=time.time() - t0,
        drift=drift,
        umax=float(torch.sqrt(ux**2 + uy**2).max()),
        mass=float(st["g"].sum(0).sum()),
    )


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    pws = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [-0.5, 0.0, 0.35]
    for pw in pws:
        st, info = run(pw, steps)
        psi = st["g"].sum(0)
        m = measure(psi, 3.0, 80, 56)
        ref = math.degrees(analytic_contact_angle(pw))
        print(
            f"psi_w={pw:+.2f} ref={ref:6.2f} | "
            + " ".join(f"{k}={v[0]:.2f}" for k, v in m.items() if k.startswith("circ@")),
            flush=True,
        )
        print(
            "      cap: "
            + " ".join(f"{k}={v:.2f}" for k, v in m.items() if k.startswith("cap@"))
            + f" area={m['area']:.1f} film={m['film_col']:.2f} apex={m['apex']:.2f} npts={m['n_pts']}",
            flush=True,
        )
        print("      info:", {k: round(v, 6) for k, v in info.items()}, flush=True)
