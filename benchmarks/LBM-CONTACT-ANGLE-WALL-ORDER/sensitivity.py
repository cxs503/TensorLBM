#!/usr/bin/env python3
"""Convergence and sensitivity study for LBM-CONTACT-ANGLE-WALL-ORDER.

Three controlled variations of the accepted configuration (56x80, xi=3, 30000
descent iterations, sigma=0.05, omega=2.0):

``iterations``  15000 vs 30000 vs 60000 iterations at psi_w = 0 and +0.5:
                is the angle converged, or only stopped?
``xi``          interface width 2 / 3 / 4 at psi_w = 0 and +0.5: is the residual
                bias a finite-interface-width effect?
``box``         56x80 vs 112x160 at the same xi=3, drop radius doubled 16 -> 32
                (same xi/R ratio as ... no: R doubles, so xi/R halves): does the
                residual shrink with resolution?
``sigma``       0.05 vs 0.01 at psi_w = 0: the static equilibrium of the free
                energy is invariant under a uniform scaling of (a, kappa), so the
                angle must not move.

Writes ``sensitivity.json`` next to this file; every number in the report is
injected from that file or from ``results.json`` (no hand copying).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.wetting.wall_order_parameter_2d import (  # noqa: E402
    analytic_contact_angle,
    static_contact_angle,
)

THREADS = 8
BASE = dict(
    ny=56,
    nx=80,
    radius=16.0,
    interface_width=3.0,
    surface_tension=0.05,
    psi_wall_top=-1.0,
    iterations=30000,
    omega=2.0,
    wall_y=-0.5,
)


def one(tag: str, psi_w: float, **over) -> dict:
    kw = dict(BASE)
    kw.update(over)
    t0 = time.time()
    res = static_contact_angle(psi_w, **kw)
    theta_ref = math.degrees(analytic_contact_angle(psi_w))
    row = {
        "tag": tag,
        "psi_w": psi_w,
        "theta_ref_deg": theta_ref,
        "theta_circle_deg": res["theta_circle_deg"],
        "theta_cap_deg": res["theta_cap_deg"],
        "rel_error": res["rel_error"],
        "rel_error_cap": res["rel_error_cap_crosscheck"],
        "drift": res["drift"],
        "mass_drift_rel": res["mass_drift_rel"],
        "params": {
            k: kw[k]
            for k in (
                "ny",
                "nx",
                "radius",
                "interface_width",
                "surface_tension",
                "iterations",
                "omega",
            )
        },
        "a": res["a"],
        "kappa": res["kappa"],
        "wall_seconds": time.time() - t0,
    }
    print(
        json.dumps(
            {k: row[k] for k in ("tag", "theta_circle_deg", "theta_cap_deg", "rel_error", "drift")}
        ),
        flush=True,
    )
    return row


def main() -> None:
    torch.set_num_threads(THREADS)
    rows = []
    # 1) iteration / stopping-rule convergence
    for iters in (15000, 30000, 60000):
        rows.append(one(f"iters{iters}_psi0", 0.0, iterations=iters))
    for iters in (15000, 30000):
        rows.append(one(f"iters{iters}_psi0.5", 0.5, iterations=iters))
    # 2) interface width
    for xi in (2.0, 4.0):
        rows.append(one(f"xi{xi:g}_psi0", 0.0, interface_width=xi))
    for xi in (2.0, 4.0):
        rows.append(one(f"xi{xi:g}_psi0.5", 0.5, interface_width=xi))
    # 3) box / resolution (same xi, drop radius doubled with the box)
    rows.append(one("box112x160_psi0", 0.0, ny=112, nx=160, radius=32.0, iterations=60000))
    rows.append(one("box112x160_psi0.5", 0.5, ny=112, nx=160, radius=32.0, iterations=60000))
    # 4) sigma invariance of the static equilibrium
    rows.append(one("sigma0.01_psi0", 0.0, surface_tension=0.01))
    rows.append(one("sigma0.01_psi0.5", 0.5, surface_tension=0.01))

    out = {
        "case": "LBM-CONTACT-ANGLE-WALL-ORDER",
        "mission_id": "m32096",
        "base_config": BASE,
        "rows": rows,
        "total_wall_seconds": sum(r["wall_seconds"] for r in rows),
    }
    (HERE / "sensitivity.json").write_text(json.dumps(out, indent=2))
    print("wrote", HERE / "sensitivity.json", flush=True)


if __name__ == "__main__":
    main()
