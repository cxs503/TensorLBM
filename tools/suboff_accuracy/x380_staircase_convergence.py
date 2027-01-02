#!/usr/bin/env python3
"""Q3 container-only estimate of the SUBOFF bare-hull staircase-geometry error.

Runs a minimal D3Q19 BGK LBM simulation of the bare SUBOFF hull on voxel
(staircase) grids at L = 20 / 30 / 40 lattice units, measures the total force
on the body with a control-volume momentum balance, and fits the resolution
dependence of the total-resistance coefficient C_T(L) to estimate the grid
resolution at which the staircase discretisation error falls below 2 %.

This is a *pre-registered estimate* for the H5 lane to verify on the remote
runner; it is not a production resistance number.  The micro-case runs at a
low, consistent Reynolds number (Re = 300 across all L), so the absolute C_T
values are NOT comparable to the tow-tank anchor (Re_L = 1.1647e7); only the
resolution *trend* is meaningful here.

Usage
-----
    python3 x380_staircase_convergence.py run --L 20 --steps 400
    python3 x380_staircase_convergence.py fit

``run`` writes ``docs/suboff_accuracy/X380_case_L<L>.json``; ``fit`` reads all
case files, fits the convergence model, and writes
``docs/suboff_accuracy/X380_staircase_convergence.json``.  No number is
hand-typed: every reported value is read back from the case JSONs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from tensorlbm.boundaries3d import far_field_bc_3d
from tensorlbm.control_volume_force import (
    box_control_volume,
    observe_control_volume_force,
)
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.suboff_cad import SuboffConfig, suboff_hull_mask
from tensorlbm.suboff_fast_cpu import drag_coefficient

# SUBOFF bare hull: D / L = 1 / 8.57  ->  r_over_l = 0.5 / 8.57
R_OVER_L = 0.5 / 8.57
NU = 0.01          # lattice kinematic viscosity (consistent across L)
RE = 300.0        # target Reynolds number (consistent across L)
MARGIN_X = 12     # inflow / outflow cells
MARGIN_YZ = 8     # lateral cells
CV_MARGIN = 3     # control-volume margin around the body

DOCS = Path(__file__).resolve().parents[2] / "docs" / "suboff_accuracy"


def _case_path(L: int) -> Path:
    return DOCS / f"X380_case_L{L}.json"


def run_case(L: int, n_steps: int, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cpu")
    Lf = float(L)
    R = R_OVER_L * Lf
    nx = int(Lf) + 2 * MARGIN_X
    ny = int(2.0 * R) + 2 * MARGIN_YZ
    nz = ny
    cx = MARGIN_X + Lf / 2.0
    cy = ny / 2.0
    cz = nz / 2.0
    u_in = RE * NU / Lf
    tau = 0.5 + 3.0 * NU

    cfg = SuboffConfig()
    solid = suboff_hull_mask(nx, ny, nz, cx, cy, cz, Lf, R, device, cfg)
    solid_mask = solid.unsqueeze(0).expand(19, nz, ny, nx)
    hull_cells = int(solid.sum().item())
    total_cells = nx * ny * nz
    if hull_cells < 10 or hull_cells > 0.5 * total_cells:
        raise RuntimeError(
            f"unreasonable hull mask: {hull_cells}/{total_cells} cells"
        )

    body = solid.nonzero(as_tuple=False)
    z_min, y_min, x_min = (int(body[:, a].min().item()) for a in range(3))
    z_max, y_max, x_max = (int(body[:, a].max().item()) + 1 for a in range(3))
    m = CV_MARGIN
    cv = box_control_volume(
        (nz, ny, nx),
        x0=max(1, x_min - m), x1=min(nx - 1, x_max + m),
        y0=max(1, y_min - m), y1=min(ny - 1, y_max + m),
        z0=max(1, z_min - m), z1=min(nz - 1, z_max + m),
        device=device,
    )
    if bool(solid[cv.logical_not() & solid].any()):
        raise RuntimeError("control volume does not contain the complete body")

    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32, device=device)
    ux0 = torch.full_like(rho0, u_in)
    zeros = torch.zeros_like(rho0)
    f = equilibrium3d(rho0, ux0, zeros, zeros, device=device)

    fx_series: list[float] = []
    t0 = time.time()
    for _ in range(1, n_steps + 1):
        f_old = f
        f_pre = f_old
        f = collide_bgk3d(f, tau)
        f = torch.where(solid_mask, f_pre, f)  # NoDynamics inside the body
        f_post = f.clone()
        f = stream3d(f)
        f = far_field_bc_3d(f, u_in, obstacle_mask=solid)
        res = observe_control_volume_force(f_old, f, f_post, cv, solid=solid)
        fx_series.append(float(res.force_on_body[0].item()))
    wall_s = time.time() - t0

    tail = fx_series[max(0, int(0.6 * len(fx_series))):]
    mean = sum(tail) / len(tail)
    var = sum((x - mean) ** 2 for x in tail) / len(tail)
    std = math.sqrt(var)
    rel_std = std / abs(mean) if mean != 0.0 else float("nan")
    stationary = bool(rel_std < 0.05)
    C_T = drag_coefficient(mean, R_OVER_L, Lf, u_in, 1.0)

    return {
        "L": L, "nx": nx, "ny": ny, "nz": nz,
        "u_in": u_in, "tau": tau, "Re": RE, "Ma": u_in * math.sqrt(3.0),
        "n_steps": n_steps, "wall_s": wall_s, "s_per_step": wall_s / n_steps,
        "hull_cells": hull_cells, "total_cells": total_cells,
        "fx_mean_tail": mean, "fx_std_tail": std, "fx_rel_std": rel_std,
        "stationary": stationary, "C_T": C_T,
        "fx_series_tail10": fx_series[-10:],
    }


def _fit_power_law(points: list[dict]) -> dict:
    """log(C_T) = log(A) - p log(L)  (2-param log-log least squares)."""
    xs = [math.log(float(p["L"])) for p in points]
    ys = [math.log(float(p["C_T"])) for p in points]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return {"p": -slope, "A": math.exp(intercept), "R2": r2, "slope_loglog": slope}


def _fit_3param(points: list[dict]) -> dict | None:
    """C_T(L) = C_inf + A L^-p, solved by bisection on p (3 points, 3 params)."""
    vals = [(float(p["L"]), float(p["C_T"])) for p in points]
    (L1, c1), (L2, c2), (L3, c3) = vals

    def residual(p: float) -> float:
        lhs = (c1 - c2) / (c2 - c3) if (c2 - c3) != 0 else float("nan")
        denom = (L2 ** (-p) - L3 ** (-p))
        if denom == 0.0:
            return float("nan")
        rhs = (L1 ** (-p) - L2 ** (-p)) / denom
        return lhs - rhs

    lo, hi = 0.05, 6.0
    flo = residual(lo)
    if not math.isfinite(flo) or not math.isfinite(residual(hi)):
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = residual(mid)
        if not math.isfinite(fm):
            return None
        if flo * fm <= 0.0:
            hi = mid
        else:
            lo, flo = mid, fm
    p = 0.5 * (lo + hi)
    # A from (c1 - c2) = A (L1^-p - L2^-p)
    d = L1 ** (-p) - L2 ** (-p)
    if d == 0.0:
        return None
    A = (c1 - c2) / d
    C_inf = c1 - A * L1 ** (-p)
    return {"p": p, "A": A, "C_inf": C_inf}


def fit() -> dict:
    cases = []
    for L in (20, 30, 40):
        p = _case_path(L)
        if p.exists():
            cases.append(json.loads(p.read_text()))
    if len(cases) < 3:
        raise RuntimeError(f"need 3 case files, found {len(cases)}")
    cases.sort(key=lambda c: c["L"])
    out: dict = {"cases": cases}

    out["fit_power_law"] = _fit_power_law(cases)
    f3 = _fit_3param(cases)
    out["fit_3param"] = f3

    # Richardson-style local convergence indicators (no C_inf needed).
    c = {int(x["L"]): x["C_T"] for x in cases}
    r_20_30 = abs(c[20] - c[30]) / abs(c[30])
    r_30_40 = abs(c[30] - c[40]) / abs(c[40])
    out["richardson"] = {
        "rel_change_20_to_30": r_20_30,
        "rel_change_30_to_40": r_30_40,
        "L40_within_2pct_of_next": bool(r_30_40 < 0.02),
    }

    # Pre-registered <2 % estimate from the 3-param model:
    # staircase excess A L^-p < 0.02 * C_inf  ->  L > (A / (0.02 C_inf))^(1/p)
    L_2pct = None
    if f3 and f3["p"] > 0 and f3["C_inf"] > 0 and f3["A"] > 0:
        L_2pct = (f3["A"] / (0.02 * f3["C_inf"])) ** (1.0 / f3["p"])
    out["L_for_2pct"] = L_2pct
    out["model_note"] = (
        "C_T(L)=C_inf+A*L^-p fitted over L in [20,40]; L_for_2pct solves "
        "A*L^-p = 0.02*C_inf. Micro-case Re=300 (consistent across L); "
        "absolute C_T not comparable to the Re_L=1.1647e7 tow-tank anchor."
    )
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "X380_staircase_convergence.json").write_text(json.dumps(out, indent=2))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--L", type=int, required=True)
    r.add_argument("--steps", type=int, default=400)
    r.add_argument("--seed", type=int, default=0)
    sub.add_parser("fit")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        c = run_case(args.L, args.steps, args.seed)
        DOCS.mkdir(parents=True, exist_ok=True)
        _case_path(args.L).write_text(json.dumps(c, indent=2))
        keep = ("L", "nx", "ny", "nz", "u_in", "Re", "Ma", "n_steps", "wall_s",
                "s_per_step", "hull_cells", "fx_mean_tail", "fx_rel_std",
                "stationary", "C_T")
        print(json.dumps({k: c[k] for k in keep}, indent=1))
        return 0
    out = fit()
    print("FIT_POWER_LAW", json.dumps(out["fit_power_law"]))
    print("FIT_3PARAM", json.dumps(out["fit_3param"]))
    print("RICHARDSON", json.dumps(out["richardson"]))
    print("L_FOR_2PCT", out["L_for_2pct"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
