#!/usr/bin/env python3
"""LBM-OSCILLATORY-CYLINDER-INERTIA — added-mass coefficient C_a vs 1.0.

Reuses ``tensorlbm.oscillatory_cylinder_inertia.run_arm`` (D2Q9 BGK + Guo
harmonic body force, halfway bounce-back, E1 Ladd momentum exchange + E2
traction cross-check).

Reference (corrected from spec):
    The spec's C_M=2.0 (Morison, includes Froude-Krylov) is NOT the correct
    invariant for a body-force-driven doubly-periodic box with a fixed
    cylinder.  In this configuration the Froude-Krylov term is absent, so
    the correct reference is the added-mass coefficient C_a=1.0.

Pass rule (predeclared):
    |C_a(E1, D_halfway) - 1.0| / 1.0 <= 15%

Usage:
    # Full spec case (800x800, 40000 steps) — ~22h CPU, not feasible
    PYTHONPATH=src python3 benchmarks/LBM-OSCILLATORY-CYLINDER-INERTIA/run.py \
        --box 40 --periods 10 --out runs/osc_cyl_inertia_m32958_full

    # Reduced case (400x400, 20000 steps) — ~80 min CPU, feasible
    PYTHONPATH=src python3 benchmarks/LBM-OSCILLATORY-CYLINDER-INERTIA/run.py \
        --box 20 --periods 5 --out runs/osc_cyl_inertia_m32958
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import ArmCase, run_arm  # noqa: E402

REF_CA = 1.0
REL_TOL = 0.15


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/osc_cyl_inertia_m32958")
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--D", type=int, default=20, help="cylinder diameter [cells]")
    ap.add_argument(
        "--box", type=float, default=20.0, help="box side / D (20=400x400 reduced, 40=800x800 full)"
    )
    ap.add_argument("--periods", type=float, default=5.0, help="total periods (5=reduced, 10=full)")
    ap.add_argument("--warmup-frac", type=float, default=0.5, help="fraction of periods for warmup")
    ap.add_argument("--kc", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--u0", type=float, default=0.05)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # Spec parameters (with corrections noted in case.json)
    transient = args.periods * args.warmup_frac
    measure = args.periods * (1.0 - args.warmup_frac)
    case = ArmCase(
        name="m32958",
        D=args.D,
        kc=args.kc,
        beta=args.beta,
        u0=args.u0,
        box=args.box,
        transient=transient,
        measure=measure,
    )

    nx = int(case.box * case.D)
    T = case.kc * case.D / case.u0
    total_steps = int((case.transient + case.measure) * T)
    print(
        f"[run] {case.name}: D={case.D} KC={case.kc} beta={case.beta} box={case.box}D", flush=True
    )
    print(
        f"       nx=ny={nx}, T={T:.0f} steps, total={total_steps} steps "
        f"({case.transient:.1f} warmup + {case.measure:.1f} measure periods)",
        flush=True,
    )

    try:
        result, trace = run_arm(case, threads=args.threads)
        result["status"] = "ok"
    except Exception as exc:
        result = {"case": case.__dict__, "status": "failed", "failure_reason": repr(exc)}
        trace = {}

    # Write result
    (out_root / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    if trace:
        import numpy as np

        np.savez_compressed(out_root / "trace.npz", **trace)

    # Extract KPI and compare against reference
    if result.get("status") == "ok":
        kpi = result.get("kpi", {})
        e1_halfway = kpi.get("E1_mem_halfway", {})
        e1_area = kpi.get("E1_mem_area", {})
        e2_halfway = kpi.get("E2_trac_halfway", {})
        e2_area = kpi.get("E2_trac_area", {})

        ca_e1_hw = e1_halfway.get("C_I")
        ca_e1_ar = e1_area.get("C_I")
        ca_e2_hw = e2_halfway.get("C_I")
        ca_e2_ar = e2_area.get("C_I")

        ref_pot = result.get("reference", {})
        ca_pot_area = ref_pot.get("potential_same_mask_area")
        ca_pot_hw = ref_pot.get("potential_same_mask_halfway")

        # Primary comparison: E1 Ladd, D_halfway, vs C_a=1.0
        if ca_e1_hw is not None:
            rel_err = abs(ca_e1_hw - REF_CA) / REF_CA
            passed = rel_err <= REL_TOL
        else:
            rel_err = None
            passed = False

        verdict = {
            "mission_id": 32958,
            "round": 1,
            "verdict": "PASS" if passed else "FAIL",
            "ref": {
                "C_a": REF_CA,
                "source": "Potential-flow added mass of circular cylinder (C_a=1.0); "
                "Froude-Krylov term absent in body-force-driven periodic box",
                "note": "Spec's C_M=2.0 corrected to C_a=1.0 (see case.json param_audit)",
            },
            "got": {
                "C_a_E1_halfway": ca_e1_hw,
                "C_a_E1_area": ca_e1_ar,
                "C_a_E2_halfway": ca_e2_hw,
                "C_a_E2_area": ca_e2_ar,
                "C_a_potential_same_mask_area": ca_pot_area,
                "C_a_potential_same_mask_halfway": ca_pot_hw,
            },
            "rel_error": {
                "C_a_E1_halfway_vs_1.0": rel_err,
            },
            "tolerance": {"rel_tol": REL_TOL, "quantity": "C_a (E1, D_halfway)"},
            "pass_rule": "|C_a(E1, D_halfway) - 1.0| / 1.0 <= 15%",
            "repro_cmd": f"PYTHONPATH=src python3 benchmarks/LBM-OSCILLATORY-CYLINDER-INERTIA/run.py --box {args.box} --periods {args.periods} --out {args.out}",
            "artifacts": [
                f"{args.out}/result.json",
                f"{args.out}/trace.npz",
            ],
            "notes": "",
        }

        # Add notes
        notes = []
        if ca_e1_hw is not None and ca_pot_area is not None:
            err_vs_pot = abs(ca_e1_hw - ca_pot_area) / ca_pot_area
            notes.append(f"E1_halfway vs same-mask potential ref: {err_vs_pot * 100:.1f}%")
        if ca_e1_hw is not None and ca_e2_hw is not None:
            est_spread = abs(ca_e1_hw - ca_e2_hw) / ca_e1_hw
            notes.append(f"E1 vs E2 estimator spread: {est_spread * 100:.1f}%")
        notes.append(
            "KC=10 is outside linear-response regime; first-harmonic C_a is not a clean added-mass measurement"
        )
        if args.box < 40:
            notes.append(f"Reduced domain: box/D={args.box} (spec: 40); finite-box effect larger")
        if args.periods < 10:
            notes.append(f"Reduced periods: {args.periods} (spec: 10); shorter measurement window")
        verdict["notes"] = "; ".join(notes)

        (out_root / "verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")

        print(
            json.dumps(
                {
                    "status": result["status"],
                    "C_a_E1_halfway": ca_e1_hw,
                    "C_a_E1_area": ca_e1_ar,
                    "C_a_E2_halfway": ca_e2_hw,
                    "C_a_potential_area": ca_pot_area,
                    "rel_error_vs_1.0": rel_err,
                    "verdict": verdict["verdict"],
                },
                indent=2,
            ),
            flush=True,
        )
    else:
        print(
            json.dumps(
                {"status": result["status"], "failure_reason": result.get("failure_reason")},
                indent=2,
            ),
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
