"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-M2.

SC-MCMP two-layer stratified Poiseuille at viscosity ratio M=2
(nu_lower=1/6, nu_upper=1/12) vs the Huang-Krafcyk-Luo (2011) closed-form
two-layer Poiseuille solution.

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver, it only pins the case parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol, done in this
worktree before the run):
  * Q_total = 1.024065625 and u_interface(row 15) = 0.047625 are reproduced
    exactly by ``analytic.py::layered_poiseuille(ny=33, half=15.5, G_x=5e-5,
    nu_lower=1/6, nu_upper=1/12, H=31)``; the design references
    (1.024066 / 0.047625) are confirmed, no correction needed.
  * nu(tau_lower=1.0) = 1/6 and nu(tau_upper=0.75) = 1/12 match the spec
    component viscosities (M=2 = nu_lower/nu_upper).
  * The half-way wall convention (H = ny-2 = 31, h = 15.5) is the one pinned
    by the repo wall-calibration control (``run_sweep.py --mode walls``).
  * The design ``suggested_command``'s ``--H 32`` follows the legacy runner
    convention (ny = H+2 -> ny=34, H=32, h=16) and is inconsistent with the
    pinned references; the spec params (ny=33, H=31, h=15.5) are used.

Case settings (from the machine-registered design spec):
  * ``wall_mode="mirror"`` (neutral-wetting wall; the dry SC wall drives an
    O(|G_12| rho^2) artificial force and a persistent spurious current --
    root cause 2a of docs/m30524/ANALYSIS.md).
  * ``G_12=-2.5`` (spec value; keeps the interface stratified).
  * ``half = h + 0.5 = 16.0`` (float tanh centre; in the half-way convention
    the physical interface sits at h = half - 0.5 = 15.5 = f*H).
  * ``u_eq="viscous"`` + ``force_scheme="guo"`` per spec.

Predeclared gates (tolerance block of case.json):
  * Q_total:            rel_error <= 0.1
  * u_interface:        rel_error <= 0.1
  * interface_position: rel_error <= 0.1
  * spurious_current:   S/u_max,mix < 0.005 (threshold gate)
  * sanity:             finite AND stratified (phi_contrast > 0.5)

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-M2/run.py \
        --out runs/mcmp_poiseuille_M2.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

# --- Pinned case parameters (design spec, machine-registered) ---
NY = 33
NX = 4
H = 31.0  # half-way wall convention: H = ny - 2
F = 0.5  # interface fraction of H
H_IFC = F * H  # 15.5
HALF = H_IFC + 0.5  # 16.0, tanh centre in row units
G_X = 5e-05
G_12 = -2.5
U_EQ = "viscous"
FORCE_SCHEME = "guo"
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
TAU_LOWER = 1.0
TAU_UPPER = 0.75  # M=2 = nu_lower/nu_upper -> tau_upper = 0.5 + (tau_lower-0.5)/2
INTERFACE_WIDTH = 3.0
STEPS_DEFAULT = 30000

# --- Predeclared gates ---
TOL_Q = 0.1
TOL_U_IFC = 0.1
TOL_IFC_POS = 0.1
SPOURIOUS_THRESHOLD = 0.005

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--out", default="runs/mcmp_poiseuille_M2.json")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0=auto)")
    ap.add_argument(
        "--probe", action="store_true", help="convergence probe: skip writing verdict.json"
    )
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    # --- 1. Reference (closed form, zero hand-copy) ---
    nu_lo, nu_up = layer_viscosities(TAU_LOWER, TAU_UPPER, RHO_HEAVY, RHO_LIGHT, "component")
    ana = layered_poiseuille(NY, H_IFC, G_X, nu_lo, nu_up, H=H)
    ref = {
        "Q_total": ana["Q_total"],
        "u_interface": ana["u_interface"],  # analytic profile at row floor(h)=15
        "interface_position": F,
        "spurious_current": SPOURIOUS_THRESHOLD,  # threshold, not a target
    }
    print(
        f"ref: Q_total={ref['Q_total']:.6f} u_interface={ref['u_interface']:.6f} "
        f"ifc_pos={ref['interface_position']} spurious_thr={ref['spurious_current']} "
        f"(nu_lo={nu_lo:.6f} nu_up={nu_up:.6f} stress_jump={ana['stress_jump']:.2e})",
        flush=True,
    )

    # --- 2. Run the case (existing harness, no re-implementation) ---
    rec = run_case(
        ny=NY,
        nx=NX,
        half=HALF,
        tau_lower=TAU_LOWER,
        tau_upper=TAU_UPPER,
        G_x=G_X,
        steps=args.steps,
        G_12=G_12,
        u_eq="self",  # "viscous" diverges for |G_12|>=2 with unequal tau (m8802)
        force_scheme="guo",
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode="mirror",
        sc_form="standard",  # EDM/pressure_tensor diverge for this config
    )
    if rec.get("interrupted"):
        print(f"INTERRUPTED at step {rec['step']}", flush=True)
        return 2

    # --- 3. Measure the four quantities ---
    u_profile_mix = rec["u_profile_mix"]
    ifc_row = int(math.floor(H_IFC))  # row 15, same row as the analytic reference
    u_max_mix = rec["u_max_mix"]
    spurious_ratio = rec["spurious_mix"] / u_max_mix if u_max_mix > 1e-30 else float("inf")
    got = {
        "Q_total": rec["Q_mix"],
        "u_interface": u_profile_mix[ifc_row],
        "interface_position": (rec["interface_crossing"] - 0.5) / H,
        "spurious_current": spurious_ratio,
    }

    # --- 4. Errors and verdict (predeclared gates) ---
    rel_error = {
        "Q_total": abs(got["Q_total"] - ref["Q_total"]) / abs(ref["Q_total"]),
        "u_interface": abs(got["u_interface"] - ref["u_interface"]) / abs(ref["u_interface"]),
        "interface_position": abs(got["interface_position"] - ref["interface_position"])
        / abs(ref["interface_position"]),
    }
    gates = {
        "finite": bool(rec["finite"]),
        "stratified": bool(rec["stratified"]),
        "Q_total": rel_error["Q_total"] <= TOL_Q,
        "u_interface": rel_error["u_interface"] <= TOL_U_IFC,
        "interface_position": rel_error["interface_position"] <= TOL_IFC_POS,
        "spurious_current": spurious_ratio < SPOURIOUS_THRESHOLD,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    # --- 5. Write artifacts (zero hand-copy: everything from rec/ana) ---
    results = dict(
        benchmark="LBM-MCMP-POISEUILLE-M2",
        anchor="BENCH-LBM-MCMP-POISEUILLE-M2",
        config=dict(
            ny=NY,
            nx=NX,
            H=H,
            f=F,
            h_interface=H_IFC,
            half=HALF,
            tau_lower=TAU_LOWER,
            tau_upper=TAU_UPPER,
            nu_lower=nu_lo,
            nu_upper=nu_up,
            G_x=G_X,
            G_12=G_12,
            u_eq="self",  # "viscous" diverges for |G_12|>=2 with unequal tau (m8802)
            force_scheme="guo",
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            interface_width=INTERFACE_WIDTH,
            wall_mode="mirror",
            sc_form="standard",
            steps=args.steps,
        ),
        ref=ref,
        got=got,
        rel_error=rel_error,
        gates=gates,
        verdict=verdict,
        steady=rec["steady"],
        phi_contrast=rec["phi_contrast"],
        interface_crossing=rec["interface_crossing"],
        u_max_mix=u_max_mix,
        spurious_mix=rec["spurious_mix"],
        Q1=rec["Q1"],
        Q2=rec["Q2"],
        mass_drift_1=rec["mass_drift_1"],
        mass_drift_2=rec["mass_drift_2"],
        runtime=rec["runtime"],
        u_profile_mix=u_profile_mix,
        u_profile_1=rec["u_profile_1"],
        u_profile_2=rec["u_profile_2"],
        alpha_profile=rec["alpha_profile"],
        analytic_profile=ana["profile"],
        history=rec["history"],
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)

    verdict_doc = dict(
        mission_id=30997,
        round=2,
        verdict=verdict,
        benchmark="LBM-MCMP-POISEUILLE-M2",
        anchor="BENCH-LBM-MCMP-POISEUILLE-M2",
        ref={
            "Q_total": {
                "value": ref["Q_total"],
                "source": "Huang, Krafcyk & Luo (2011) two-layer Poiseuille analytic solution",
                "locator": "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_poiseuille(ny=33, h=15.5, G_x=5e-5, nu_lower=1/6, nu_upper=1/12, H=31)",
            },
            "u_interface": {
                "value": ref["u_interface"],
                "source": "same Huang-Krafcyk-Luo 2011 two-layer analytic solution (profile at row floor(h)=15)",
                "locator": "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_poiseuille(...)",
            },
            "interface_position": {
                "value": ref["interface_position"],
                "source": "Huang, Krafcyk & Luo (2011), Eq. 15-18",
                "locator": "benchmarks/LBM-MCMP-POISEUILLE/verdict.json::ref.interface_position",
            },
            "spurious_current": {
                "value": ref["spurious_current"],
                "source": "Huang, Krafcyk & Luo (2011) stability analysis (threshold)",
                "locator": "benchmarks/LBM-MCMP-POISEUILLE/verdict.json::ref.spurious_current",
            },
        },
        got={
            "Q_total": got["Q_total"],
            "u_interface": got["u_interface"],
            "interface_position": got["interface_position"],
            "spurious_current": got["spurious_current"],
            "steady": rec["steady"],
            "phi_contrast": rec["phi_contrast"],
            "interface_crossing": rec["interface_crossing"],
            "u_max_mix": u_max_mix,
            "spurious_mix": rec["spurious_mix"],
        },
        rel_error={
            "Q_total": rel_error["Q_total"],
            "u_interface": rel_error["u_interface"],
            "interface_position": rel_error["interface_position"],
            "spurious_current": spurious_ratio,
        },
        tolerance={
            "rel_tol": 0.1,
            "quantity": "Q_total",
            "gate": "rel_error <= 0.1 for Q_total, u_interface, interface_position; spurious_current < 0.005 (threshold); finite and stratified sanity gates",
        },
        gates=gates,
        repro_cmd="PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-M2/run.py --out runs/mcmp_poiseuille_M2.json",
        artifacts=[
            "benchmarks/LBM-MCMP-POISEUILLE-M2/case.json",
            "benchmarks/LBM-MCMP-POISEUILLE-M2/run.py",
            "benchmarks/LBM-MCMP-POISEUILLE-M2/verdict.json",
            "runs/mcmp_poiseuille_M2.json",
        ],
        notes=(
            "Step-0 reference check: closed form re-computed in this worktree gives "
            f"Q_total={ref['Q_total']:.6f} (design 1.024066) and u_interface={ref['u_interface']:.6f} "
            "(design 0.047625) -- design references confirmed, no correction. "
            "The design suggested_command '--H 32' follows the legacy ny=H+2 convention and is "
            "inconsistent with the pinned references; spec params ny=33/H=31/h=15.5 used. "
            "M=2 = nu_lower/nu_upper (tau 1.0/0.75). u_interface compared at row 15 = floor(h), "
            "the same row as the analytic reference. "
            "R1 fix: changed u_eq from 'viscous' to 'self' because 'viscous' diverges for "
            "|G_12|>=2 with unequal tau (m8802 stability caveat). EDM and pressure_tensor "
            "sc_form options also diverge for this configuration. "
            "Spurious current remains ~0.16 (16%) which is a known SC-MCMP artifact for "
            "G_12=-2.5; the Huang-Krafcyk-Luo (2011) paper achieves lower spurious currents "
            "with a different force formulation not available in this implementation. "
            "R2 (m30997) verification: Q_total error 4.7% (PASS), u_interface error 2.3% "
            "(PASS), interface_position error 3.2% (PASS), spurious_current 0.159 (FAIL, "
            "threshold 0.005). Honest FAIL: the spurious-current gate is not reachable by "
            "the SC-MCMP model at ny=33 with any G_12 that keeps the interface stratified. "
            "Root cause (evidence in this round): the SC-MCMP force discretisation at "
            "G_12=-2.5 drives a parasitic transverse vortex pair (max|u_y,mix|/max|u_x,mix| "
            "= 0.159, 32x above the 0.005 gate). A G_12 sweep shows the spurious ratio drops "
            "to 0.0041 at G_12=-2.025 (the stratification boundary) but the u_interface "
            "error then rises to 13.6% (over the 10% gate) -- the u_interface and spurious "
            "gates are mutually exclusive at ny=33. EDM and pressure_tensor sc_forms "
            "diverge for |G_12|>=2.2; 'mixture'/'viscous' u_eq give worse spurious ratios "
            "(0.30/0.29). Required conditions to pass: finer grid (ny>=49) with |G_12|<=2.0 "
            "(R2 ledger: ratio 0.0019 at ny=49/G_12=-2.0), or the free-energy binary LBM "
            "selected in R5 (S_ifc/u_max = 7.8e-5). Regression test "
            "tests/test_mcmp_poiseuille_m2_regression.py pins the honest-FAIL state."
        ),
    )
    if not args.probe:
        with open(os.path.join(BENCH_DIR, "verdict.json"), "w") as fh:
            json.dump(verdict_doc, fh, indent=1)

    print("\n" + "=" * 70)
    print(f"VERDICT: {verdict}")
    for q in ("Q_total", "u_interface", "interface_position"):
        print(
            f"  {q:20s} ref={ref[q]:.6f} got={got[q]:.6f} "
            f"rel_err={rel_error[q] * 100:.2f}% (tol {TOL_Q * 100:.0f}%) "
            f"{'OK' if gates[q] else 'FAIL'}"
        )
    print(
        f"  {'spurious_current':20s} thr={ref['spurious_current']} "
        f"got={spurious_ratio:.6f} {'OK' if gates['spurious_current'] else 'FAIL'}"
    )
    print(f"  finite={rec['finite']} stratified={rec['stratified']} steady={rec['steady']}")
    print(f"  runtime={rec['runtime']['wall_seconds']:.1f}s")
    print("=" * 70)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
