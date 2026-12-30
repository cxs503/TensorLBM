#!/usr/bin/env python3
"""m36811: Drag sensitivity verification for shape_gradient module.

Verifies that the unrolled AD gradient of C_D w.r.t. y_c and x_c matches
finite-difference reference in the 2-D channel disk case.

Run::

    PYTHONPATH=src python benchmarks/m36811_drag_sensitivity.py

Artifacts: ``artifacts/m36811_drag_sensitivity.json``
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.shape_gradient import (
    ChannelDisk,
    drag_from_probe,
    disk_fluid_weight,
    lift_from_probe,
    make_channel,
    run_to_steady,
    shape_gradient_through_flow,
)

# ---------------------------------------------------------------------------
# configurations
# ---------------------------------------------------------------------------


class Config:
    def __init__(self, name, nx, ny, diameter, yc_frac, tau=0.56, u_bulk=0.05, epsilon=0.40, wall_thickness=3):
        self.name = name
        self.nx = nx
        self.ny = ny
        self.diameter = diameter
        self.yc_frac = yc_frac
        self.tau = tau
        self.u_bulk = u_bulk
        self.epsilon = epsilon
        self.wall_thickness = wall_thickness


CONFIGS = [
    Config("Q_yc050", nx=48, ny=32, diameter=6.0, yc_frac=0.50),
    Config("Q_yc055", nx=48, ny=32, diameter=6.0, yc_frac=0.55),
]

FD_STEPS = (1.0, 0.5)


def build(cfg: Config) -> ChannelDisk:
    h = cfg.ny - 2 * cfg.wall_thickness
    return make_channel(
        nx=cfg.nx,
        ny=cfg.ny,
        diameter=cfg.diameter,
        center_y=(cfg.ny - 1) / 2.0 + (cfg.yc_frac - 0.5) * h,
        tau=cfg.tau,
        u_bulk=cfg.u_bulk,
        epsilon=cfg.epsilon,
        wall_thickness=cfg.wall_thickness,
    )


def cl_cd(geom: ChannelDisk, steady, u_ref: float) -> tuple[float, float]:
    scale = 0.5 * u_ref * u_ref * float(geom.diameter)
    return steady.lift / scale, steady.drag / scale


def solve(cfg: Config, yc: float, *, max_steps: int = 2000, tol: float = 1e-8, min_steps: int = 500):
    geom = build(cfg)
    geom.center_y = yc
    t0 = time.time()
    s = run_to_steady(geom, max_steps=max_steps, tol=tol, min_steps=min_steps, check_every=100)
    s.wall = time.time() - t0
    return s


def cosine(a, b) -> float:
    a = a if isinstance(a, (list, tuple)) else [a]
    b = b if isinstance(b, (list, tuple)) else [b]
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def run_config(cfg: Config) -> dict:
    geom0 = build(cfg)
    yc0 = float(geom0.center_y)
    xc0 = float(geom0.center_x)
    u_ref = geom0.bulk_velocity()

    rec: dict = {
        "name": cfg.name,
        "config": {
            "nx": cfg.nx,
            "ny": cfg.ny,
            "diameter": cfg.diameter,
            "y_c": yc0,
            "x_c": xc0,
            "y_c_over_H": cfg.yc_frac,
            "tau": cfg.tau,
            "nu": geom0.kinematic_viscosity(),
            "u_bulk": u_ref,
            "epsilon": cfg.epsilon,
            "wall_thickness": cfg.wall_thickness,
            "reynolds": geom0.reynolds(),
        },
        "fd": {},
        "ad": {},
    }

    # ---- base converged solution ----------------------------------------
    base = solve(cfg, yc0)
    cl0, cd0 = cl_cd(base.geom, base, u_ref)
    rec["base"] = {
        "C_L": cl0,
        "C_D": cd0,
        "steps": base.steps,
        "residual": base.residual,
        "wall_seconds": round(getattr(base, "wall", 0.0), 1),
    }
    print(f"[{cfg.name}] steady: {base.steps} steps, C_L={cl0:.6e}, C_D={cd0:.6e}", flush=True)

    # ---- finite-difference reference (y_c) ------------------------------
    for h in FD_STEPS:
        cp = solve(cfg, yc0 + h)
        cm = solve(cfg, yc0 - h)
        _, cd_p = cl_cd(cp.geom, cp, u_ref)
        _, cd_m = cl_cd(cm.geom, cm, u_ref)
        rec["fd"][f"y_c_h={h}"] = {
            "C_D_plus": cd_p,
            "C_D_minus": cd_m,
            "dJ_dy_c": (cd_p - cd_m) / (2.0 * h),
        }
        print(f"[{cfg.name}] FD y_c h={h}: dC_D/dy_c={(cd_p - cd_m) / (2 * h):.6e}", flush=True)
    
    h1, h2 = FD_STEPS
    g1 = rec["fd"][f"y_c_h={h1}"]["dJ_dy_c"]
    g2 = rec["fd"][f"y_c_h={h2}"]["dJ_dy_c"]
    f1, f2 = h1**2, h2**2
    rec["fd"]["y_c_extrapolated"] = {
        "dJ_dy_c": (g2 * f1 - g1 * f2) / (f1 - f2),
    }
    g_ref_y = rec["fd"]["y_c_extrapolated"]["dJ_dy_c"]

    # ---- finite-difference reference (x_c) ------------------------------
    hx = FD_STEPS[0]
    def solve_xc(xc: float):
        g = build(cfg)
        g.center_y = yc0
        g.center_x = xc
        t0 = time.time()
        st = run_to_steady(g, max_steps=2000, tol=1e-8, min_steps=500, check_every=100)
        st.wall = time.time() - t0
        return st

    cpp = solve_xc(xc0 + hx)
    cmm = solve_xc(xc0 - hx)
    _, cd_xp = cl_cd(cpp.geom, cpp, u_ref)
    _, cd_xm = cl_cd(cmm.geom, cmm, u_ref)
    g_x = (cd_xp - cd_xm) / (2.0 * hx)
    rec["fd"]["x_c_h"] = {
        "h": hx,
        "C_D_plus": cd_xp,
        "C_D_minus": cd_xm,
        "dJ_dx_c": g_x,
    }
    g_ref_x = g_x
    print(f"[{cfg.name}] FD x_c h={hx}: dC_D/dx_c={g_x:.6e}", flush=True)

    # ---- unrolled AD gradient (y_c, x_c) --------------------------------
    ad_result = shape_gradient_through_flow(
        base,
        n_unroll=50,
        window=25,
        checkpoint=False,
        u_ref=u_ref,
        differentiate=("y_c", "x_c"),
        objective="drag",
    )
    rec["ad"] = {
        "dJ_dy_c": ad_result["grad"]["y_c"],
        "dJ_dx_c": ad_result["grad"]["x_c"],
        "objective": ad_result["objective"],
        "shape_derivative_only": ad_result["shape_derivative_only"],
        "includes_flow_response": ad_result["includes_flow_response"],
    }
    print(f"[{cfg.name}] AD y_c: {ad_result['grad']['y_c']:.6e}, x_c: {ad_result['grad']['x_c']:.6e}", flush=True)

    # ---- comparison -----------------------------------------------------
    rec["comparison"] = {
        "y_c": {
            "fd": g_ref_y,
            "ad": ad_result["grad"]["y_c"],
            "cosine": cosine([g_ref_y], [ad_result["grad"]["y_c"]]),
            "rel_error": abs(g_ref_y - ad_result["grad"]["y_c"]) / abs(g_ref_y) if g_ref_y != 0 else 0.0,
        },
        "x_c": {
            "fd": g_ref_x,
            "ad": ad_result["grad"]["x_c"],
            "cosine": cosine([g_ref_x], [ad_result["grad"]["x_c"]]),
            "rel_error": abs(g_ref_x - ad_result["grad"]["x_c"]) / abs(g_ref_x) if g_ref_x != 0 else 0.0,
        },
    }
    
    print(f"[{cfg.name}] Comparison y_c: cos={rec['comparison']['y_c']['cosine']:.4f}, rel_err={rec['comparison']['y_c']['rel_error']:.4f}", flush=True)
    print(f"[{cfg.name}] Comparison x_c: cos={rec['comparison']['x_c']['cosine']:.4f}, rel_err={rec['comparison']['x_c']['rel_error']:.4f}", flush=True)

    return rec


def main():
    results = []
    for cfg in CONFIGS:
        results.append(run_config(cfg))
    
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/m36811_drag_sensitivity.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to artifacts/m36811_drag_sensitivity.json", flush=True)


if __name__ == "__main__":
    main()
