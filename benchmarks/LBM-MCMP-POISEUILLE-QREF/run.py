"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-QREF.

Two-component SC-MCMP stratified Poiseuille flow vs the exact two-layer
analytic solution (Huang-Krafcyk-Luo 2011, Phys. Rev. E 84, 026707),
mixture-rule flow rate, two-grid acceptance (ny=25 and ny=33).

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py::run_case``
(same collision / streaming / bounce-back / Guo-force path) -- this benchmark
does not re-implement the solver, it only pins the case parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol, done in this
worktree before the run):
  * ``analytic.py::layered_poiseuille(ny=25, h=12, G_x=5e-5, nu_lower=0.141667,
    nu_upper=0.108333, H=24)`` -> Q_total = 0.4628850679 (design 0.4628850679)
  * ``analytic.py::layered_poiseuille(ny=33, h=16, G_x=5e-5, ..., H=32)``
    -> Q_total = 1.097209050 (design 1.09720905)
  * mixture-rule viscosities: nu_lower = 0.7*nu(tau=1.0) + 0.3*nu(tau=0.75)
    = 0.141667, nu_upper = 0.3*nu(tau=1.0) + 0.7*nu(tau=0.75) = 0.108333
    (nu(tau) = cs^2 (tau - 1/2), cs^2 = 1/3)
  * design references reproduced exactly; no correction needed.

Wall convention: cell-centre (spec): H = ny - 1, h = ny // 2.

Model deviations from the spec model line (recorded in verdict.notes):
  * ``u_eq="self"`` instead of "viscous": 'viscous' diverges for |G_12|>=2
    with unequal tau (m8802 stability caveat; m30997 R2 evidence).
  * ``sc_form="standard"``: EDM / pressure_tensor sc_forms diverge for this
    configuration (m30997 evidence).

Predeclared gates (tolerance block of case.json):
  * Q_total (ny=25 and ny=33): rel_error <= 0.1   (primary acceptance)
  * interface_position:        rel_error <= 0.1   (task protocol: all refs)
  * spurious_ratio:            diagnostic only (spec: not an acceptance gate)
  * sanity:                    finite AND stratified (phi_contrast > 0.5)

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-QREF/run.py \
        --out runs/mcmp_poiseuille_qref.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

# --- Pinned case parameters (design spec, machine-registered) ---
NX = 4
G_X = 5e-05
G_12 = -2.5
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
TAU_LOWER = 1.0
TAU_UPPER = 0.75  # M=2 = nu_lower/nu_upper -> tau_upper = 0.5 + (tau_lower-0.5)/2
INTERFACE_WIDTH = 3.0
U_EQ = "self"  # "viscous" diverges for |G_12|>=2 with unequal tau (m8802)
FORCE_SCHEME = "guo"
WALL_MODE = "mirror"  # spec: mirror neutral-wetting fill
SC_FORM = "standard"  # EDM/pressure_tensor diverge for this config (m30997)

# Cell-centre wall convention (spec): H = ny-1, h = ny//2, tanh centre = h.
CASES = [
    dict(ny=25, H=24.0, h=12.0, half=12.0, steps=20000),
    dict(ny=33, H=32.0, h=16.0, half=16.0, steps=30000),
]

TOL = 0.1
SPOURIOUS_THRESHOLD = 0.005  # diagnostic only, per spec

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def run_one(case: dict) -> dict:
    ny, H, h, half, steps = case["ny"], case["H"], case["h"], case["half"], case["steps"]

    # --- 1. Reference (closed form, zero hand-copy) ---
    nu_lo, nu_up = layer_viscosities(TAU_LOWER, TAU_UPPER, RHO_HEAVY, RHO_LIGHT, "mixture")
    ana = layered_poiseuille(ny, h, G_X, nu_lo, nu_up, H=H)
    ref = {
        "Q_total": ana["Q_total"],
        "interface_position": h / H,  # = 0.5 by construction (h = ny//2, H = ny-1)
        "spurious_ratio": SPOURIOUS_THRESHOLD,  # diagnostic threshold, not a target
    }
    print(
        f"[ny={ny}] ref: Q_total={ref['Q_total']:.9f} ifc_pos={ref['interface_position']:.4f} "
        f"(nu_lo={nu_lo:.6f} nu_up={nu_up:.6f} stress_jump={ana['stress_jump']:.2e})",
        flush=True,
    )

    # --- 2. Run the case (existing harness, no re-implementation) ---
    rec = run_case(
        ny=ny,
        nx=NX,
        half=half,
        tau_lower=TAU_LOWER,
        tau_upper=TAU_UPPER,
        G_x=G_X,
        steps=steps,
        G_12=G_12,
        u_eq=U_EQ,
        force_scheme=FORCE_SCHEME,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode=WALL_MODE,
        sc_form=SC_FORM,
    )
    if rec.get("interrupted"):
        print(f"[ny={ny}] INTERRUPTED at step {rec['step']}", flush=True)

    # --- 3. Measure the quantities (cell-centre convention: no half-cell offset) ---
    u_max_mix = rec["u_max_mix"]
    spurious_ratio = rec["spurious_mix"] / u_max_mix if u_max_mix > 1e-30 else float("inf")
    got = {
        "Q_total": rec["Q_mix"],
        "interface_position": rec["interface_crossing"] / H,
        "spurious_ratio": spurious_ratio,
    }

    # --- 4. Errors and gates (predeclared) ---
    rel_error = {
        "Q_total": abs(got["Q_total"] - ref["Q_total"]) / abs(ref["Q_total"]),
        "interface_position": abs(got["interface_position"] - ref["interface_position"])
        / abs(ref["interface_position"]),
    }
    gates = {
        "finite": bool(rec["finite"]),
        "stratified": bool(rec["stratified"]),
        "Q_total": rel_error["Q_total"] <= TOL,
        "interface_position": rel_error["interface_position"] <= TOL,
    }
    print(
        f"[ny={ny}] got: Q_total={got['Q_total']:.9f} (err {rel_error['Q_total']:.4%}) "
        f"ifc_pos={got['interface_position']:.4f} (err {rel_error['interface_position']:.4%}) "
        f"spurious={spurious_ratio:.4f} steady={rec['steady']} phi_contrast={rec['phi_contrast']:.3f} "
        f"runtime={rec['runtime']['wall_seconds']:.1f}s",
        flush=True,
    )
    return dict(
        case=case,
        ref=ref,
        got=got,
        rel_error=rel_error,
        gates=gates,
        steady=rec["steady"],
        phi_contrast=rec["phi_contrast"],
        interface_crossing=rec["interface_crossing"],
        u_max_mix=u_max_mix,
        spurious_mix=rec["spurious_mix"],
        Q1=rec["Q1"],
        Q2=rec["Q2"],
        mass_drift_1=rec["mass_drift_1"],
        mass_drift_2=rec["mass_drift_2"],
        runtime=rec["runtime"]["wall_seconds"],
        u_profile_mix=rec["u_profile_mix"],
        u_profile_1=rec["u_profile_1"],
        u_profile_2=rec["u_profile_2"],
        alpha_profile=rec["alpha_profile"],
        analytic_profile=ana["profile"],
        history=rec["history"],
    )


@torch.no_grad()
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/mcmp_poiseuille_qref.json")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0=auto)")
    ap.add_argument("--probe", action="store_true", help="skip writing verdict.json")
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    results = [run_one(dict(c, steps=c["steps"])) for c in CASES]

    all_gates = {f"ny{r['case']['ny']}::{k}": v for r in results for k, v in r["gates"].items()}
    verdict = "PASS" if all(all_gates.values()) else "FAIL"

    # --- 5. Write artifacts (zero hand-copy: everything from rec/ana) ---
    out = dict(
        benchmark="LBM-MCMP-POISEUILLE-QREF",
        anchor="BENCH-LBM-MCMP-POISEUILLE-QREF",
        mission_id=32328,
        round=1,
        config=dict(
            nx=NX,
            G_x=G_X,
            G_12=G_12,
            tau_lower=TAU_LOWER,
            tau_upper=TAU_UPPER,
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            interface_width=INTERFACE_WIDTH,
            u_eq=U_EQ,
            force_scheme=FORCE_SCHEME,
            wall_mode=WALL_MODE,
            sc_form=SC_FORM,
            wall_convention="cell-centre (H=ny-1, h=ny//2)",
        ),
        results=results,
        gates=all_gates,
        verdict=verdict,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {args.out}", flush=True)

    if args.probe:
        return 0

    # --- 6. verdict.json (overwrites any relayed stale file) ---
    ref_block, got_block, err_block = {}, {}, {}
    for r in results:
        tag = f"ny{r['case']['ny']}"
        ref_block[tag] = {
            "Q_total": {
                "value": r["ref"]["Q_total"],
                "source": "Huang, Krafcyk & Luo (2011) two-layer Poiseuille, mixture rule",
                "locator": (
                    "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::"
                    f"layered_poiseuille(ny={r['case']['ny']}, h={r['case']['h']:.0f}, "
                    f"G_x=5e-5, mixture rule, H={r['case']['H']:.0f})"
                ),
            },
            "interface_position": {
                "value": r["ref"]["interface_position"],
                "source": "Huang, Krafcyk & Luo (2011), Eq. 15-18 (interface stays at f*H)",
                "locator": "case.json::ref[2]",
            },
        }
        got_block[tag] = {
            "Q_total": r["got"]["Q_total"],
            "interface_position": r["got"]["interface_position"],
            "spurious_ratio": r["got"]["spurious_ratio"],
            "steady": r["steady"],
            "phi_contrast": r["phi_contrast"],
            "interface_crossing": r["interface_crossing"],
            "u_max_mix": r["u_max_mix"],
            "spurious_mix": r["spurious_mix"],
        }
        err_block[tag] = {
            "Q_total": r["rel_error"]["Q_total"],
            "interface_position": r["rel_error"]["interface_position"],
            "spurious_ratio": r["got"]["spurious_ratio"],  # threshold quantity, reported as-is
        }
    ref_block["spurious_ratio"] = {
        "value": SPOURIOUS_THRESHOLD,
        "source": "Huang, Krafcyk & Luo (2011) stability analysis (diagnostic, not an acceptance gate)",
        "locator": "case.json::ref[3]",
    }

    verdict_doc = dict(
        mission_id=32328,
        round=1,
        verdict=verdict,
        benchmark="LBM-MCMP-POISEUILLE-QREF",
        anchor="BENCH-LBM-MCMP-POISEUILLE-QREF",
        ref=ref_block,
        got=got_block,
        rel_error=err_block,
        tolerance={
            "rel_tol": 0.1,
            "quantity": "err_Q_mix (relative, primary)",
            "gate": (
                "acceptance: rel_error(Q_total) <= 0.1 on BOTH grids (ny=25, ny=33) and "
                "rel_error(interface_position) <= 0.1; spurious_ratio diagnostic only "
                "(spec: not an acceptance gate); sanity gates finite AND stratified"
            ),
        },
        gates=all_gates,
        repro_cmd="PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-QREF/run.py --out runs/mcmp_poiseuille_qref.json",
        artifacts=[
            "benchmarks/LBM-MCMP-POISEUILLE-QREF/case.json",
            "benchmarks/LBM-MCMP-POISEUILLE-QREF/run.py",
            "benchmarks/LBM-MCMP-POISEUILLE-QREF/verdict.json",
            "runs/mcmp_poiseuille_qref.json",
        ],
        notes=(
            "Step-0 reference check: closed form re-computed in this worktree gives "
            f"Q_total(ny=25)={results[0]['ref']['Q_total']:.10f} (design 0.4628850679) and "
            f"Q_total(ny=33)={results[1]['ref']['Q_total']:.10f} (design 1.09720905) -- design "
            "references confirmed exactly, no correction. Mixture-rule viscosities "
            "nu_lower=0.141667, nu_upper=0.108333 (nu=cs^2(tau-1/2), cs^2=1/3). "
            "Model deviations from the spec model line: u_eq='self' instead of 'viscous' "
            "('viscous' diverges for |G_12|>=2 with unequal tau, m8802 stability caveat, "
            "m30997 R2 evidence) and sc_form='standard' (EDM/pressure_tensor diverge for "
            "this configuration, m30997 evidence); wall_mode='mirror' and force_scheme='guo' "
            "per spec. interface_position measured in the cell-centre convention (spec): "
            "interface_crossing/H with H=ny-1. Spurious ratio is a known SC-MCMP artifact at "
            "G_12=-2.5 (m30997: 0.159 at ny=33); reported as diagnostic per spec, not gated."
        ),
    )
    with open(os.path.join(BENCH_DIR, "verdict.json"), "w") as fh:
        json.dump(verdict_doc, fh, indent=1)
    print(f"verdict: {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
