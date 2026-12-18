#!/usr/bin/env python3
"""LBM-LINEAR-INTERPOLATED-BB-ALPHA benchmark runner (R1 fix)."""

import json
import os
import sys
import time

import torch

sys.path.insert(0, "src")
sys.path.insert(0, "benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME")

from verify_v4 import Channel, collide, equilibrium, moments, reference_profile, stream

from tensorlbm.boundary.interpolated_bounce_back import (
    alpha_bfl,
    alpha_cli,
    interpolated_bounce_back_2d,
)
from tensorlbm.d2q9 import OPPOSITE as OPP9
from tensorlbm.d2q9 import C as C9
from tensorlbm.d2q9 import W as W9

DT = torch.float64
Q = int(C9.shape[0])
CI = C9.to(torch.int64)
CX = CI[:, 0].to(DT).view(Q, 1, 1)
CY = CI[:, 1].to(DT).view(Q, 1, 1)
WI = W9.to(DT).view(Q, 1, 1)
OPP = OPP9.to(torch.int64)

NU = 0.1
GX = 1e-5
STEPS = 4000
NX = 2
N_WALL = 3

CARRIERS = {
    "bgk": "bgk",
    "trt_c": "trt_c",
    "trt_d2": "trt",
}
CLOSURES = {
    "halfway": dict(closure="halfway", correction=False),
    "bfl": dict(closure="bfl", correction=False),
    "bfl_par": dict(closure="bfl", correction=True),
    "cli": dict(closure="cli", correction=True),
}

DELTA_LIST = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
N_LIST = [8, 16]

results = []
t0 = time.time()

for N in N_LIST:
    for delta in DELTA_LIST:
        for carrier_name, carrier in CARRIERS.items():
            for closure_name, spec in CLOSURES.items():
                H = (N - 1) + 2.0 * delta
                u_max = GX * H**2 / (8.0 * NU)

                ch = Channel(N, delta, delta, nx=NX, n_wall=N_WALL)
                g = 8.0 * NU * u_max / ch.height**2

                lam_m = None
                if carrier == "trt":
                    lam_m = 0.5 * delta**2 / (3.0 * NU)
                elif carrier == "trt_c":
                    lam_m = (3.0 / 16.0) / (3.0 * NU)
                elif carrier == "bgk":
                    lam_m = 3.0 * NU

                uw = (lam_m * g, 0.0)
                wall_velocity = torch.tensor(uw, dtype=DT).expand(ch.ny, ch.nx, 2).contiguous()

                af = {
                    "halfway": lambda q: torch.full_like(q, 2.0),
                    "bfl": alpha_bfl,
                    "cli": alpha_cli,
                }[spec["closure"]]

                u0 = torch.zeros((ch.ny, ch.nx), dtype=DT)
                u0[ch.rows[0] : ch.rows[1], :] = (reference_profile(ch, g, NU) + 0.5 * g).unsqueeze(
                    1
                )
                f = equilibrium(torch.ones_like(u0), u0, torch.zeros_like(u0))
                f = torch.where(ch.fluid.unsqueeze(0), f, torch.zeros_like(f))
                src = torch.where(
                    ch.fluid.unsqueeze(0), 3.0 * WI * CX * g, torch.zeros_like(WI * CX)
                )

                fprev = None

                def boundary(f_new, f_pre, f_old, fprev=None):
                    kw = dict(
                        alpha=af,
                        wall_velocity=wall_velocity,
                        wall_density=1.0,
                        post_collision_correction=spec["correction"],
                    )
                    if spec["correction"]:
                        kw["f_old"] = f_old
                        if fprev is not None:
                            kw["fprev"] = fprev
                    return interpolated_bounce_back_2d(f_new, f_pre, ch.sdf, ch.solid, **kw)

                f = boundary(stream(f), f, f, None)  # init

                for step in range(STEPS):
                    f_old = f
                    rho, mx, my = moments(f_old)
                    f_post = collide(f_old, rho, mx / rho, my / rho, carrier, NU, lam_m)
                    f_post = torch.where(ch.fluid.unsqueeze(0), f_post, f_old)
                    f_post = torch.where(ch.fluid.unsqueeze(0), f_post + src, f_post)
                    f_new = stream(f_post)
                    f = boundary(f_new, f_post, f_old, fprev)
                    fprev = f_old
                    if not torch.isfinite(f).all():
                        break

                rho, mx, _ = moments(f)
                u = (mx / rho)[ch.rows[0] : ch.rows[1], 0] - 0.5 * g
                u_ref = reference_profile(ch, g, NU)
                scale = float(torch.max(torch.abs(u_ref)))
                l2 = float(torch.linalg.norm(u - u_ref) / torch.linalg.norm(u_ref))
                finite = bool(torch.isfinite(u).all())

                results.append(
                    {
                        "N": N,
                        "delta": delta,
                        "carrier": carrier_name,
                        "closure": closure_name,
                        "l2_rel": l2,
                        "finite": finite,
                        "steps": STEPS,
                    }
                )

                if step < STEPS - 1:
                    print(
                        f"NaN at step {step + 1}: N={N}, delta={delta}, carrier={carrier_name}, closure={closure_name}"
                    )
                else:
                    print(
                        f"OK: N={N}, delta={delta}, carrier={carrier_name}, closure={closure_name}, l2={l2:.6e}"
                    )

print(f"Total time: {time.time() - t0:.1f}s")
print(f"Total arms: {len(results)}")

# Check Q1 and Q2
q1_vals = [
    r["l2_rel"]
    for r in results
    if r["carrier"] == "trt_d2" and r["closure"] == "bfl_par" and r["finite"]
]
q2_vals = [
    r["l2_rel"]
    for r in results
    if r["carrier"] == "bgk" and r["closure"] == "bfl_par" and r["finite"]
]

print(f"Q1 (bfl_par, trt_d2) max l2_rel: {max(q1_vals) if q1_vals else 'N/A'}")
print(f"Q2 (bfl_par, bgk) max l2_rel: {max(q2_vals) if q2_vals else 'N/A'}")
print(f"Q1 passes (<= 0.15): {max(q1_vals) <= 0.15 if q1_vals else False}")
print(f"Q2 passes (<= 0.15): {max(q2_vals) <= 0.15 if q2_vals else False}")

# Save results
outpath = "benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/artifacts/sweep/results.json"
os.makedirs(os.path.dirname(outpath), exist_ok=True)
with open(outpath, "w") as f:
    json.dump(
        {
            "anchor": "LBM-LINEAR-INTERPOLATED-BB-ALPHA",
            "mission_id": 31407,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cases": results,
        },
        f,
        indent=1,
    )
print(f"Saved results to {outpath}")
