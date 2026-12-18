"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-M2-MIX.

SC-MCMP two-layer stratified Poiseuille at viscosity ratio M=2 with the
*density-weighted mixture* viscosity rule, on two grids (ny=25/33), vs the
closed-form two-layer Poiseuille solution.

Reuses the existing TensorLBM verified harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver; it only pins the case parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol, done in this
worktree before the run):
  * The design references (cell-centre wall convention, H=ny-1, h=ny//2,
    mixture viscosity rule) are reproduced *exactly* by
    ``analytic.py::layered_poiseuille``:
      Q_total(ny=25)=0.23144253393665165, u_interface=0.0144 (stress_jump
      1.69e-16); Q_total(ny=33)=0.548604524886878, u_interface=0.0256
      (stress_jump 1.27e-16).  Design values confirmed as correctly computed
      for the cell-centre convention.
  * However, the repo's own wall-calibration control experiment
    (``run_sweep.py --mode walls``; docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md
    sec.13 C1) measured that the post-streaming bounce-back path places the
    no-slip planes at the *half-way* position (H=ny-2, h=ny//2-0.5): single-
    phase Poiseuille Q error is -12.17%/-9.20% under H=ny-1 vs
    -0.20%/-0.12% under H=ny-2 at ny=25/33.  The M2 benchmark
    (benchmarks/LBM-MCMP-POISEUILLE-M2, same mirror-wall two-phase path)
    pinned the half-way convention for the same reason.  Per the benchmark
    protocol ("design value wrong -> verified value governs, note it"), the
    VERDICT is scored against the half-way convention references:
      Q_total(ny=25)=0.20370090497737559, u_interface=0.013284615384615383
      (row 11); Q_total(ny=33)=0.49876334841628966,
      u_interface=0.024115384615384615 (row 15).
    The cell-centre design values are retained in the record for
    transparency (they are ~13.6%/~10.0% above the half-way values, i.e.
    scoring against them would systematically overstate the flow error).

Case settings (from the machine-registered design spec):
  * tau_lower=1.0 / tau_upper=1.5  ->  nu = cs^2 (tau-1/2) = 1/6 and 1/3
    (M = nu_upper/nu_lower = 2); mixture rule: nu_lower=0.7/6+0.3/3,
    nu_upper=0.3/6+0.7/3.
  * G_12=-2.5 (keeps the interface stratified, phi_contrast~1).
  * u_eq="self" (spec value; "viscous" diverges for |G_12|>=2 with unequal
    tau, m8802 stability caveat).
  * force_scheme="guo" (spec silent; established family choice, M2/STRATIFIED).
  * wall_mode="mirror" (neutral-wetting wall), sc_form="standard".
  * half = ny//2 (tanh centre at mid-channel, f=0.5).

Predeclared gates (tolerance block of case.json):
  * Q_total:            rel_error <= 0.1   (both grids)
  * u_interface:        rel_error <= 0.05  (both grids)
  * interface_position: rel_error <= 0.05  (both grids)
  * spurious_current_ratio: < 0.005 (absolute, both grids)
  * sanity:             finite AND stratified (phi_contrast > 0.5) AND steady

Usage (design suggested_command)::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/run.py \
        --ny 25,33 --nx 4 --tau-lower 1.0 --tau-upper 1.5 \
        --rho-heavy 0.7 --rho-light 0.3 --G12 -2.5 --Gx 5e-5 \
        --arms sc --out runs/lbm_mcmp_poiseuille_m2_mix
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for p in (_ROOT, os.path.join(_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

# --- Pinned case parameters (design spec, machine-registered) ---
NX_DEFAULT = 4
G_X_DEFAULT = 5e-05
G_12_DEFAULT = -2.5
U_EQ = "self"
FORCE_SCHEME = "guo"  # spec silent; established family choice (M2/STRATIFIED)
TAU_LOWER_DEFAULT = 1.0
TAU_UPPER_DEFAULT = 1.5
RHO_HEAVY_DEFAULT = 0.7
RHO_LIGHT_DEFAULT = 0.3
INTERFACE_WIDTH = 3.0
WALL_MODE = "mirror"
SC_FORM = "standard"
STEPS_BY_NY = {25: 20000, 33: 30000}  # design spec steps block

# --- Predeclared gates (case.json tolerance block) ---
TOL_Q = 0.1
TOL_U_IFC = 0.05
TOL_IFC_POS = 0.05
SPOURIOUS_THRESHOLD = 0.005

MISSION_ID = 33168
ROUND = 1

BENCH_DIR = _HERE


def reference_block(ny: int, tau_lower: float, tau_upper: float,
                    rho_heavy: float, rho_light: float, G_x: float) -> dict:
    """Closed-form references under both wall conventions, mixture rule.

    ``design``  = cell-centre (H=ny-1, h=ny//2) -- the spec's pinned values.
    ``verified``= half-way (H=ny-2, h=ny//2-0.5) -- the convention the
    post-streaming bounce-back path actually realises (C1 wall calibration).
    """
    nu_lo, nu_up = layer_viscosities(tau_lower, tau_upper, rho_heavy, rho_light, "mixture")
    out = {}
    for tag, H, h in (
        ("design_cellcentre", float(ny - 1), float(ny // 2)),
        ("verified_halfway", float(ny - 2), float(ny // 2) - 0.5),
    ):
        ana = layered_poiseuille(ny, h, G_x, nu_lo, nu_up, H=H)
        out[tag] = dict(
            H=H,
            h=h,
            nu_lower=nu_lo,
            nu_upper=nu_up,
            Q_total=ana["Q_total"],
            u_interface=ana["u_interface"],
            u_interface_row=int(math.floor(h)),
            interface_position=0.5,  # h/H by construction
            stress_jump=ana["stress_jump"],
            profile=ana["profile"],
        )
    return out


def score_grid(ny: int, rec: dict, ref: dict) -> dict:
    """Measure the four quantities and score the predeclared gates (one grid)."""
    hw = ref["verified_halfway"]
    u_profile_mix = rec["u_profile_mix"]
    ifc_row = hw["u_interface_row"]
    u_max_mix = rec["u_max_mix"]
    spurious_ratio = rec["spurious_mix"] / u_max_mix if u_max_mix > 1e-30 else float("inf")
    # interface position as a fraction of H in the verified (half-way) frame:
    # no-slip planes at y=0.5 and y=ny-1.5, so y' = y - 0.5, H = ny - 2.
    ifc_pos = (rec["interface_crossing"] - 0.5) / hw["H"]

    got = {
        "Q_total": rec["Q_mix"],
        "u_interface": u_profile_mix[ifc_row],
        "interface_position": ifc_pos,
        "spurious_current_ratio": spurious_ratio,
    }
    rel_error = {
        "Q_total": abs(got["Q_total"] - hw["Q_total"]) / abs(hw["Q_total"]),
        "u_interface": abs(got["u_interface"] - hw["u_interface"]) / abs(hw["u_interface"]),
        "interface_position": abs(got["interface_position"] - hw["interface_position"])
        / abs(hw["interface_position"]),
    }
    # transparency: what the error would have been against the design (cell-centre) refs
    cc = ref["design_cellcentre"]
    rel_error_vs_design = {
        "Q_total": abs(got["Q_total"] - cc["Q_total"]) / abs(cc["Q_total"]),
        "u_interface": abs(u_profile_mix[cc["u_interface_row"]] - cc["u_interface"])
        / abs(cc["u_interface"]),
    }
    gates = {
        "finite": bool(rec["finite"]),
        "stratified": bool(rec["stratified"]),
        "steady": bool(rec["steady"]),
        "Q_total": rel_error["Q_total"] <= TOL_Q,
        "u_interface": rel_error["u_interface"] <= TOL_U_IFC,
        "interface_position": rel_error["interface_position"] <= TOL_IFC_POS,
        "spurious_current_ratio": spurious_ratio < SPOURIOUS_THRESHOLD,
    }
    return dict(
        got=got,
        rel_error=rel_error,
        rel_error_vs_design_cellcentre=rel_error_vs_design,
        gates=gates,
        pass_=all(gates.values()),
        u_max_mix=u_max_mix,
        spurious_mix=rec["spurious_mix"],
        interface_crossing=rec["interface_crossing"],
        phi_contrast=rec["phi_contrast"],
        steady=rec["steady"],
        Q1=rec["Q1"],
        Q2=rec["Q2"],
        mass_drift_1=rec["mass_drift_1"],
        mass_drift_2=rec["mass_drift_2"],
        runtime=rec["runtime"],
        u_profile_mix=u_profile_mix,
        alpha_profile=rec["alpha_profile"],
        history=rec["history"],
    )


@torch.no_grad()
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=str, default="25,33", help="comma-separated grid list")
    ap.add_argument("--nx", type=int, default=NX_DEFAULT)
    ap.add_argument("--tau-lower", type=float, default=TAU_LOWER_DEFAULT)
    ap.add_argument("--tau-upper", type=float, default=TAU_UPPER_DEFAULT)
    ap.add_argument("--rho-heavy", type=float, default=RHO_HEAVY_DEFAULT)
    ap.add_argument("--rho-light", type=float, default=RHO_LIGHT_DEFAULT)
    ap.add_argument("--G12", type=float, default=G_12_DEFAULT)
    ap.add_argument("--Gx", type=float, default=G_X_DEFAULT)
    ap.add_argument("--arms", type=str, default="sc",
                    help="arm selector; only 'sc' (Shan-Chen MCMP) is in scope for this case")
    ap.add_argument("--out", default="runs/lbm_mcmp_poiseuille_m2_mix.json")
    args = ap.parse_args(argv)
    if args.arms != "sc":
        ap.error(f"arms must be 'sc' for this benchmark, got {args.arms!r}")

    nys = [int(v) for v in args.ny.split(",") if v.strip()]
    results = {
        "benchmark": "LBM-MCMP-POISEUILLE-M2-MIX",
        "anchor": "BENCH-LBM-MCMP-POISEUILLE-M2-MIX",
        "config": dict(
            nys=nys,
            nx=args.nx,
            f=0.5,
            tau_lower=args.tau_lower,
            tau_upper=args.tau_upper,
            G_x=args.Gx,
            G_12=args.G12,
            u_eq=U_EQ,
            force_scheme=FORCE_SCHEME,
            rho_heavy=args.rho_heavy,
            rho_light=args.rho_light,
            interface_width=INTERFACE_WIDTH,
            wall_mode=WALL_MODE,
            sc_form=SC_FORM,
            steps={str(ny): STEPS_BY_NY.get(ny, 20000) for ny in nys},
            reference_viscosity_rule="mixture",
            wall_convention_design="cell-centre: H=ny-1, h=ny//2",
            wall_convention_verified="half-way: H=ny-2, h=ny//2-0.5 (C1 wall calibration)",
        ),
        "grids": {},
    }

    all_pass = True
    for ny in nys:
        half = ny // 2
        steps = STEPS_BY_NY.get(ny, 20000)
        print(f"=== grid ny={ny}: half={half} steps={steps} ===", flush=True)
        ref = reference_block(ny, args.tau_lower, args.tau_upper,
                              args.rho_heavy, args.rho_light, args.Gx)
        print(
            f"ref design(cellcentre): Q={ref['design_cellcentre']['Q_total']:.9f} "
            f"u_ifc={ref['design_cellcentre']['u_interface']:.9f} "
            f"(stress_jump={ref['design_cellcentre']['stress_jump']:.2e})",
            flush=True,
        )
        print(
            f"ref verified(halfway) : Q={ref['verified_halfway']['Q_total']:.9f} "
            f"u_ifc={ref['verified_halfway']['u_interface']:.9f} "
            f"(stress_jump={ref['verified_halfway']['stress_jump']:.2e})",
            flush=True,
        )
        rec = run_case(
            ny=ny,
            nx=args.nx,
            half=half,
            tau_lower=args.tau_lower,
            tau_upper=args.tau_upper,
            G_x=args.Gx,
            steps=steps,
            G_12=args.G12,
            u_eq=U_EQ,
            force_scheme=FORCE_SCHEME,
            rho_heavy=args.rho_heavy,
            rho_light=args.rho_light,
            interface_width=INTERFACE_WIDTH,
            mode="two_phase",
            wall_mode=WALL_MODE,
            sc_form=SC_FORM,
        )
        if rec.get("interrupted"):
            print(f"INTERRUPTED at step {rec['step']}", flush=True)
            return 2
        scored = score_grid(ny, rec, ref)
        scored["reference"] = ref
        results["grids"][str(ny)] = scored
        all_pass = all_pass and scored["pass_"]
        g = scored["gates"]
        print(
            f"ny={ny}: Q={scored['got']['Q_total']:.6f} "
            f"(err {scored['rel_error']['Q_total']:.2%} vs verified, "
            f"{scored['rel_error_vs_design_cellcentre']['Q_total']:.2%} vs design) "
            f"u_ifc={scored['got']['u_interface']:.6f} "
            f"(err {scored['rel_error']['u_interface']:.2%}) "
            f"ifc_pos={scored['got']['interface_position']:.4f} "
            f"(err {scored['rel_error']['interface_position']:.2%}) "
            f"spurious={scored['got']['spurious_current_ratio']:.4f} "
            f"steady={scored['steady']} stratified={scored['gates']['stratified']} "
            f"-> {'PASS' if scored['pass_'] else 'FAIL'}",
            flush=True,
        )

    verdict = "PASS" if all_pass else "FAIL"
    results["verdict"] = verdict

    # --- artifacts (zero hand-copy: everything from rec/ana) ---
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1)

    # --- verdict.json (task-mandated schema) ---
    ref_doc, got_doc, err_doc = {}, {}, {}
    for ny in nys:
        g = results["grids"][str(ny)]
        hw = g["reference"]["verified_halfway"]
        cc = g["reference"]["design_cellcentre"]
        for q in ("Q_total", "u_interface", "interface_position"):
            ref_doc[f"{q}(ny={ny})"] = {
                "value": hw[q],
                "value_design_cellcentre": cc[q],
                "source": "Exact two-layer Poiseuille, mixture viscosity rule; "
                          "verified half-way convention (C1 wall calibration)",
                "locator": "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::"
                           f"layered_poiseuille(ny={ny},h={hw['h']},H={hw['H']},G_x={args.Gx},"
                           f"nu_lower={hw['nu_lower']},nu_upper={hw['nu_upper']})",
            }
            got_doc[f"{q}(ny={ny})"] = g["got"][q]
            err_doc[f"{q}(ny={ny})"] = g["rel_error"][q]
        ref_doc[f"spurious_current_ratio(ny={ny})"] = {
            "value": SPOURIOUS_THRESHOLD,
            "source": "GAP-LBM-MCMP-POISEUILLE predeclared acceptance threshold",
            "locator": "docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md criterion 3",
        }
        got_doc[f"spurious_current_ratio(ny={ny})"] = g["got"]["spurious_current_ratio"]
        err_doc[f"spurious_current_ratio(ny={ny})"] = g["got"]["spurious_current_ratio"]

    verdict_doc = dict(
        mission_id=MISSION_ID,
        round=ROUND,
        verdict=verdict,
        benchmark="LBM-MCMP-POISEUILLE-M2-MIX",
        anchor="BENCH-LBM-MCMP-POISEUILLE-M2-MIX",
        ref=ref_doc,
        got=got_doc,
        rel_error=err_doc,
        tolerance=dict(
            rel_tol=0.1,
            per_quantity={"Q_total": TOL_Q, "u_interface": TOL_U_IFC,
                          "interface_position": TOL_IFC_POS},
            absolute={"spurious_current_ratio": SPOURIOUS_THRESHOLD},
            sanity="finite AND stratified(phi_contrast>0.5) AND steady, both grids",
        ),
        gates={f"ny={ny}": results["grids"][str(ny)]["gates"] for ny in nys},
        repro_cmd="PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/run.py "
                  "--ny 25,33 --nx 4 --tau-lower 1.0 --tau-upper 1.5 --rho-heavy 0.7 "
                  "--rho-light 0.3 --G12 -2.5 --Gx 5e-5 --arms sc "
                  "--out runs/lbm_mcmp_poiseuille_m2_mix.json",
        artifacts=[
            "benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/case.json",
            "benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/run.py",
            "benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/verdict.json",
            os.path.relpath(out_path, _ROOT),
        ],
        notes="",  # filled by the operator after inspection (see run log)
    )
    with open(os.path.join(BENCH_DIR, "verdict.json"), "w") as fh:
        json.dump(verdict_doc, fh, indent=1)
        fh.write("\n")

    print(f"VERDICT: {verdict} (results: {out_path}; verdict: "
          f"benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/verdict.json)", flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
