#!/usr/bin/env python3
"""LBM-PBOX-R16-ADDED-MASS-R2 — Added-mass C_a vs inviscid C_a=1 (refined).

Refinement of LBM-ADDED-MASS-PBOX-R16 (mission 31935, FAIL at 3.95%):
  * full 256x256 box (R1 fell back to a 128x128 proxy on timeout);
  * convergence ladder 5000/10000/15000 steps with the predeclared gate
        |C_a(15000) - C_a(10000)| / C_a(10000) < 2%;
  * primary quantity: C_a from the in-phase (Morison LS) force-acceleration
    response, Ladd momentum-exchange force (E1) and traction force (E2),
    both D_halfway and D_area normalisations.

Physics (unchanged from R1, see module docstring of
tensorlbm.oscillatory_cylinder_inertia): a fixed cylinder in a doubly
periodic box driven by a uniform harmonic body force sees NO ambient
pressure gradient, so the in-phase coefficient is C_a (not C_M=1+C_a).
Reference: unbounded ideal-fluid C_a = 1 (Lamb, Hydrodynamics art. 92).

NOTE on the periodic-image correction (verified in-repo, step 0 of this
mission): the same-mask potential-flow added mass of THIS 256x256 box is
C_a = 1.0137 (D_area) / 0.9593 (D_halfway), i.e. the periodic correction
vs the unbounded value is +1.37% / -4.07%.  The spec's "~4% within the 3%
band" claim holds only for the D_area normalisation.  Both references are
reported in the output; the verdict gate uses the spec reference C_a=1.0.

R2 FIX: Reduced beta from 10000 to 1000 to increase tau from 0.5004 to
0.5038, ensuring simulation stability. The original beta=10000 gave
tau=0.5004 (marginally stable) and the simulation diverged after ~2400
steps, making the required 10000-step run impossible.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-PBOX-R16-ADDED-MASS-R2/run.py \
        --R 16 --L 256 --steps 5000,10000,15000 \
        --out runs/pbox_r16_added_mass_r2.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    potential_reference,
    run_arm,
)

REF_CA = 1.0
REL_TOL = 0.03
LADDER_GATE = 0.02  # |C_a(15000)-C_a(10000)|/C_a(10000) < 2%


def morison_ls(F, U, dU, D_h, rho=1.0):
    """Morison LS: F = C_a rho V dU/dt + 0.5 C_D rho D U|U| -> (C_a, C_D)."""
    V = math.pi * D_h**2 / 4.0
    b1 = rho * V * dU
    b2 = 0.5 * rho * D_h * U * np.abs(U)
    B = np.stack([b1, b2], axis=1)
    G = B.T @ B
    rhs = B.T @ F
    ca, cd = np.linalg.solve(G, rhs)
    return float(ca), float(cd)


def ca_from_trace(result: dict, trace: dict) -> dict:
    """C_a (E1 Ladd + E2 traction, D_halfway primary) via Morison LS."""
    t = np.asarray(trace["t"], dtype=float)
    F_mem = np.asarray(trace["F_mem"], dtype=float)
    F_trac = np.asarray(trace["F_trac"], dtype=float)
    U = np.asarray(trace["U"], dtype=float)
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    i0 = result["numerics"]["measure_start_step"]
    D_h = result["geometry"]["D_halfway"]
    D_a = result["geometry"]["D_area"]

    sl = slice(i0, None)
    sl_m = slice(i0, len(t) - 1)

    if len(t[sl]) < 10:
        raise ValueError(f"Not enough measurement samples: {len(t[sl])}")

    # first-harmonic amplitude/phase of the box-mean velocity
    tt = t[sl]
    cols = [np.ones_like(tt), np.cos(omega * tt), np.sin(omega * tt)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, U[sl], rcond=None)
    u_cos, u_sin = coef[1], coef[2]
    tm = t[sl_m]
    dU = -omega * u_cos * np.sin(omega * tm) + omega * u_sin * np.cos(omega * tm)
    Um = U[sl_m]

    ca_e1_h, cd_e1_h = morison_ls(F_mem[sl_m], Um, dU, D_h)
    ca_e2_h, cd_e2_h = morison_ls(F_trac[sl_m], Um, dU, D_h)
    ca_e1_a, _ = morison_ls(F_mem[sl_m], Um, dU, D_a)
    ca_e2_a, _ = morison_ls(F_trac[sl_m], Um, dU, D_a)

    return {
        "D_input": result["case"]["D"],
        "D_halfway": D_h,
        "D_area": D_a,
        "CA_E1_halfway": ca_e1_h,
        "CD_E1_halfway": cd_e1_h,
        "CA_E2_halfway": ca_e2_h,
        "CD_E2_halfway": cd_e2_h,
        "CA_E1_area": ca_e1_a,
        "CA_E2_area": ca_e2_a,
        "n_measure_samples": int(len(tt)),
    }


def run_ladder(args) -> dict:
    D = 2 * args.R
    box = args.L / D
    T = args.kc * D / args.u0
    steps_list = [int(s) for s in str(args.steps).split(",") if s.strip()]

    out = {
        "case": {
            "code": "LBM-PBOX-R16-ADDED-MASS-R2",
            "R": args.R,
            "D": D,
            "L": args.L,
            "L_over_R": args.L / args.R,
            "box": f"{args.L}x{args.L}",
            "kc": args.kc,
            "beta": args.beta,
            "u0": args.u0,
            "T_steps": T,
            "steps_ladder": steps_list,
        },
        "ref": {
            "C_a_unbounded": REF_CA,
            "source": "Lamb, Hydrodynamics 6th ed. art. 92 (doublet, circular cylinder)",
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "C_a (10000-step run, Ladd momentum exchange)",
        },
        "ladder": {},
    }

    for steps in steps_list:
        total_periods = steps / T
        transient = 1.5
        measure = total_periods - transient
        case = ArmCase(
            name=f"pbox_r16_s{steps}",
            D=D,
            kc=args.kc,
            beta=args.beta,
            u0=args.u0,
            box=box,
            transient=transient,
            measure=measure,
        )
        print(
            f"[ladder] steps={steps}  T={T:.0f}  total_periods={total_periods:.2f}  "
            f"measure={measure:.2f}",
            flush=True,
        )
        result, trace = run_arm(case, threads=args.threads)
        result["status"] = "ok"
        ca = ca_from_trace(result, trace)
        num = result["numerics"]
        out["ladder"][str(steps)] = {
            "ca": ca,
            "achieved": result["achieved"],
            "numerics": {
                "tau": num["tau"],
                "nu": num["nu"],
                "n_steps": num["n_steps"],
                "measure_start_step": num["measure_start_step"],
                "n_fluid": num["n_fluid"],
                "wall_s": num["wall_s"],
            },
            "geometry": result["geometry"],
            "stability_ok": result["stability_ok"],
        }
        print(
            f"[ladder] steps={steps}  C_a(E1,halfway)={ca['CA_E1_halfway']:.4f}  "
            f"C_a(E2,halfway)={ca['CA_E2_halfway']:.4f}  "
            f"C_a(E1,area)={ca['CA_E1_area']:.4f}  wall={num['wall_s']}s",
            flush=True,
        )

    # ---- convergence-ladder gate (predeclared) ----
    ladder = out["ladder"]
    gate = None
    if "10000" in ladder and "15000" in ladder:
        c10 = ladder["10000"]["ca"]["CA_E1_halfway"]
        c15 = ladder["15000"]["ca"]["CA_E1_halfway"]
        rel = abs(c15 - c10) / abs(c10)
        gate = {
            "C_a_10000": c10,
            "C_a_15000": c15,
            "rel_change": rel,
            "threshold": LADDER_GATE,
            "pass": bool(rel < LADDER_GATE),
        }
        out["convergence_gate"] = gate
        print(
            f"[gate] |C_a(15000)-C_a(10000)|/C_a(10000) = {rel:.4f} "
            f"({'PASS' if gate['pass'] else 'FAIL'} vs {LADDER_GATE})",
            flush=True,
        )

    # ---- reference values (step 0: verified in-repo) ----
    pot = potential_reference(args.L, args.L, float(D))
    out["ref"]["periodic_box_same_mask"] = {
        "C_a_raw": pot["c_a"],
        "C_a_area": pot["c_a_area"],
        "C_a_halfway": pot["c_a_halfway"],
        "source": "tensorlbm.fsi_added_mass.potential_added_mass (same mask, same 256x256 box)",
    }

    # ---- headline comparison at the 10000-step run (spec quantity) ----
    if "10000" in ladder:
        c = ladder["10000"]["ca"]
        headline = {
            "C_a_E1_halfway": c["CA_E1_halfway"],
            "C_a_E2_halfway": c["CA_E2_halfway"],
            "C_a_E1_area": c["CA_E1_area"],
            "C_a_E2_area": c["CA_E2_area"],
            "rel_err_E1_halfway_vs_1.0": abs(c["CA_E1_halfway"] - REF_CA) / REF_CA,
            "rel_err_E2_halfway_vs_1.0": abs(c["CA_E2_halfway"] - REF_CA) / REF_CA,
            "rel_err_E1_area_vs_1.0": abs(c["CA_E1_area"] - REF_CA) / REF_CA,
            "rel_err_E2_area_vs_1.0": abs(c["CA_E2_area"] - REF_CA) / REF_CA,
            "pass_E1_halfway": abs(c["CA_E1_halfway"] - REF_CA) / REF_CA <= REL_TOL,
            "pass_E2_halfway": abs(c["CA_E2_halfway"] - REF_CA) / REF_CA <= REL_TOL,
        }
        out["headline_10000"] = headline
        print("\n=== headline (10000 steps) vs C_a=1.0 ===")
        for k, v in headline.items():
            print(f"  {k} = {v}")

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--R", type=int, default=16)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--steps", default="5000,10000,15000", help="comma-separated ladder")
    ap.add_argument("--kc", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1000.0)  # R2 FIX: reduced from 10000 to 1000
    ap.add_argument("--u0", type=float, default=0.04)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/pbox_r16_added_mass_r2.json")
    args = ap.parse_args()

    out = run_ladder(args)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"[done] wrote {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
