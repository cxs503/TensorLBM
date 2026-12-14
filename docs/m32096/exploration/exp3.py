"""Exploration 3: descent convergence + top-wall convention."""

import math
import sys
import time

import torch

sys.path.insert(0, "/root/tp-agent/work/m32096/src")
from exp2 import measure

from tensorlbm.wetting.wall_order_parameter_2d import (
    WallOrderWettingConfig,
    analytic_contact_angle,
    grad_laplacian,
    initialise_drop_on_wall,
)

torch.set_num_threads(8)


def descent(cfg, radius, centre_y, iters, omega=0.25, report=None):
    psi = initialise_drop_on_wall(cfg, radius=radius, centre_y=centre_y)["g"].sum(dim=0)
    prev = psi.clone()
    hist = []
    for it in range(1, iters + 1):
        gx, gy, lap = grad_laplacian(psi, cfg.psi_wall, cfg.psi_wall_top_value)
        mu = cfg.a * psi * (psi**2 - 1.0) - cfg.kappa * lap
        psi = psi - omega * (mu - mu.mean())
        if report and it % report == 0:
            hist.append((it, float((psi - prev).abs().max())))
            prev = psi.clone()
    return psi, hist


if __name__ == "__main__":
    pw = float(sys.argv[1])
    top = float(sys.argv[2])
    iters = int(sys.argv[3])
    cfg = WallOrderWettingConfig(
        ny=56, nx=80, psi_wall=pw, psi_wall_top=top, interface_width=3.0, surface_tension=0.05
    )
    t0 = time.time()
    psi, hist = descent(cfg, 16.0, 16.5, iters, report=max(1, iters // 6))
    m = measure(psi, 3.0, 80, 56)
    print(f"psi_w={pw:+.2f} top={top:+.2f} ref={math.degrees(analytic_contact_angle(pw)):.2f}")
    for it, drift in hist:
        print(f"   it={it} drift={drift:.2e}")
    print(
        "   circ:",
        " ".join(f"{k}={v[0]:.2f}" for k, v in m.items() if k.startswith("circ@")),
        "| cap:",
        " ".join(f"{k}={v:.2f}" for k, v in m.items() if k.startswith("cap@")),
        f"| area={m['area']:.1f} film={m['film_col']:.2f} apex={m['apex']:.2f} psi[{float(psi.min()):.3f},{float(psi.max()):.3f}]",
    )
    print(f"   t={time.time() - t0:.0f}s")
