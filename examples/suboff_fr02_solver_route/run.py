#!/usr/bin/env python3
"""One-click solver route for the SUBOFF Fr=0.2 resistance case (W1P-AG-11).

Runs the in-repo fast CPU SUBOFF entry point (``tensorlbm.suboff_fast_cpu``) at a
fixed Froude number (Fr=0.2 -> Re = V*L/nu = 5.025e6 for the model-scale hull),
parses the solver's own ``SRES`` summary line, converts the reported drag force
``fx`` to a total-resistance coefficient ``Ct`` with the in-repo
``drag_coefficient`` normalisation, and writes a machine-readable result JSON.

The route is *laminar BGK* (the fast CPU path carries no turbulence closure); the
error attribution against the turbulent experimental reference is the scientific
output of this task, not a defect to hide.

Usage (one grid tier):
    python3 run.py --L 60 --threads 16 --steps 4500 --out result_L60.json

Usage (two-tier mesh trend, the default route):
    python3 run.py --route --out trend.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

# Physical SUBOFF model-scale case at Fr = 0.2 (TensorBench spec, Huang et al. DTRC-92/001).
L_PHYS_M = 4.356  # hull length, m
V_PHYS_MS = 1.314  # speed, m/s  (Fr = V/sqrt(g L) = 0.201)
NU_PHYS = 1.139e-6  # kinematic viscosity, fresh water 15 C, m^2/s
G = 9.81
RE_PHYS = V_PHYS_MS * L_PHYS_M / NU_PHYS  # = 5.025e6
FR_PHYS = V_PHYS_MS / math.sqrt(G * L_PHYS_M)  # = 0.201
CT_REF = 0.00315  # experimental total-resistance coefficient
TOL_PCT = 15.0  # acceptance tolerance, %


# ITTC-1957 friction line (laminar-free empirical turbulent friction reference).
def cf_ittc1957(re: float) -> float:
    return 0.075 / (math.log10(re) - 2.0) ** 2


def run_tier(
    L: float,
    threads: int,
    steps: int,
    u_in: float,
    eps: float,
    init: str,
    re: float,
    fx_file: str,
    tag: str,
    env_extra: dict | None = None,
) -> dict:
    """Run one grid tier of the fast CPU solver; return the parsed SRES record."""
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        str(L),
        "--re",
        str(re),
        "--u-in",
        str(u_in),
        "--eps",
        str(eps),
        "--P",
        "1",
        "--threads",
        str(threads),
        "--pin",
        "none",
        "--init",
        init,
        "--steps",
        str(steps),
        "--warm",
        "0",
        "--log-every",
        str(max(1, steps // 20)),
        "--fx-file",
        fx_file,
        "--tag",
        tag,
    ]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    sres = None
    for line in proc.stdout.splitlines():
        if line.startswith("SRES "):
            sres = json.loads(line[len("SRES ") :])
            break
    if sres is None:
        raise RuntimeError(
            "no SRES line; rc=%s stderr tail: %s" % (proc.returncode, proc.stderr[-800:])
        )
    sres["route_wall_s"] = round(wall_s, 1)
    sres["route_rc"] = proc.returncode
    return sres


def ct_from_sres(rec: dict) -> dict:
    """Convert the SRES drag force to Ct with the in-repo normalisation."""
    from tensorlbm.suboff_fast_cpu import drag_coefficient

    L = float(rec["L"])
    u_in = float(rec["u_in"])
    r_over_l = float(rec["r_over_l"])
    rho0 = 1.0
    out = {}
    for key in ("fx_last", "fx_mean_tail", "fx_min_tail", "fx_max_tail"):
        if rec.get(key) is not None:
            out["Ct_" + key.replace("fx_", "")] = drag_coefficient(
                float(rec[key]), r_over_l, L, u_in, rho0
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--L", type=float, default=0.0, help="hull length in lattice units (one tier)")
    ap.add_argument(
        "--route", action="store_true", help="run the default two-tier mesh-trend route"
    )
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--init", default="rest", choices=["uniform", "rest"])
    ap.add_argument("--re", type=float, default=RE_PHYS)
    ap.add_argument("--out", default="result.json")
    ap.add_argument("--fx-dir", default=".")
    a = ap.parse_args(argv)

    if a.route:
        tiers = [(60.0, 4500), (120.0, 560)]
    elif a.L > 0:
        tiers = [(a.L, a.steps)]
    else:
        ap.error("provide --L <value> or --route")

    results = []
    for L, steps in tiers:
        tag = "fr02_L%d" % int(L)
        fx_file = os.path.join(a.fx_dir, tag + "_fx.txt")
        print("== tier L=%g steps=%d threads=%d ==" % (L, steps, a.threads), flush=True)
        rec = run_tier(L, a.threads, steps, a.u_in, a.eps, a.init, a.re, fx_file, tag)
        ct = ct_from_sres(rec)
        rec.update(ct)
        if "Ct_fx_mean_tail" in ct:
            err_pct = (ct["Ct_fx_mean_tail"] - CT_REF) / CT_REF * 100.0
            rec["err_vs_ref_pct"] = round(err_pct, 3)
            rec["within_15pct"] = abs(err_pct) <= TOL_PCT
        results.append(rec)
        print(
            json.dumps(
                {
                    k: rec[k]
                    for k in (
                        "L",
                        "grid",
                        "steps",
                        "ms_per_step",
                        "wall_s",
                        "route_wall_s",
                        "Ct_fx_last",
                        "Ct_fx_mean_tail",
                        "err_vs_ref_pct",
                        "within_15pct",
                    )
                    if k in rec
                },
                indent=1,
            ),
            flush=True,
        )

    payload = {
        "case": "SUBOFF bare hull, Fr=0.2 (model scale)",
        "closure": "laminar BGK (fast CPU path, no turbulence model)",
        "physics": {
            "L_m": L_PHYS_M,
            "V_ms": V_PHYS_MS,
            "nu_m2s": NU_PHYS,
            "Re": RE_PHYS,
            "Fr": FR_PHYS,
            "Cf_ITTC1957": cf_ittc1957(RE_PHYS),
            "Ct_ref": CT_REF,
            "tolerance_pct": TOL_PCT,
        },
        "geometry_gate": {
            "L_over_B": L_PHYS_M / 0.508,
            "r_over_l": results[0].get("r_over_l") if results else None,
        },
        "tiers": results,
    }
    with open(a.out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print("wrote", a.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
