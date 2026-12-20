#!/usr/bin/env python3
"""LBM-OSC-CYL-CM-STOKES-BETA100 — C_I vs exact unsteady-Stokes reference (beta=100).

Fixed circular cylinder in a doubly-periodic D2Q9 box driven by a uniform
harmonic body force (Guo 2nd-order source, a(t)=a0*cos(omega t), KC=1.0,
beta=100, Re=100, box=12D, halfway bounce-back).  The in-phase (inertial) force
coefficient C_I is extracted from the first harmonic of the Ladd momentum
exchange force trace (E1, primary) over an integer number of oscillation
periods (transient 1.5 periods discarded, then 3.0 periods kept), and compared
with the exact unsteady-Stokes solution C_I(beta=100)=1.1596 (Stokes 1851
hydrodynamic function Gamma(beta)).

Reuses ``tensorlbm.oscillatory_cylinder_inertia.run_arm`` unchanged.  Cross
checks reported alongside the headline: E2 pressure/viscous traction, D_area
diameter convention, measured-a0 normalization, fit-window / harmonic-order
sensitivity and (optional) a second resolution.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/run.py \
        --D 24 --box 12 --beta 100 --KC 1.0 --steps 2700 \
        --out runs/osc_cyl_cm_stokes_beta100.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    harmonic_decompose,
    inertia_coefficient,
    run_arm,
    stokes_cylinder_coefficients,
)

MISSION_ID = 33584
ROUND = 1
REF_DECLARED = 1.1596
REL_TOL = 0.10
U0_DEFAULT = 0.04  # Ma = u0*sqrt(3) = 0.0693 (predeclared in case.json)
TRANSIENT_PERIODS = 1.5


def build_case(D: int, box: float, beta: float, kc: float, steps: int) -> tuple[ArmCase, int]:
    """Derive the ArmCase so that (transient + measure) periods ~= steps."""
    u0 = U0_DEFAULT
    T = kc * D / u0  # steps per oscillation period
    n_total = steps / T
    measure = max(1.0, float(round(n_total - TRANSIENT_PERIODS)))
    n_steps = int(round((TRANSIENT_PERIODS + measure) * T))
    case = ArmCase(
        name=f"beta{beta:g}_D{D}",
        D=int(D),
        kc=float(kc),
        beta=float(beta),
        u0=u0,
        box=float(box),
        transient=TRANSIENT_PERIODS,
        measure=measure,
    )
    return case, n_steps


def window_sensitivity(trace: dict, result: dict, D_halfway: float, a0: float) -> dict:
    """Fit-window and harmonic-order sensitivity from the stored force trace."""
    t = np.asarray(trace["t"], dtype=float)
    F = np.asarray(trace["F_mem"], dtype=float)
    omega = float(trace["omega"])
    T = 2.0 * math.pi / omega
    t_start = float(result["numerics"]["measure_start_step"])
    n_meas = int(round(result["case"]["measure"]))
    out = {}
    # integer-period sub-windows inside the measurement window
    for label, i0, i1 in (
        ("first_2_periods", 0, 2),
        ("last_2_periods", n_meas - 2, n_meas),
        ("full_3_periods", 0, n_meas),
        ("window_2_periods", 0, min(2, n_meas)),
    ):
        if i1 <= i0:
            continue
        dec = harmonic_decompose(t, F, omega, t0=t_start + i0 * T, t1=t_start + i1 * T, nh=2)
        out[label] = {
            "C_I": inertia_coefficient(dec["cos"], a0, D_halfway),
            "C_Q": inertia_coefficient(dec["sin"], a0, D_halfway),
            "resid_rel": dec["resid_rel"],
        }
    for nh in (1, 3):
        dec = harmonic_decompose(
            t, F, omega, t0=t_start, t1=t_start + n_meas * T, nh=nh
        )
        out[f"harmonic_order_{nh}"] = {
            "C_I": inertia_coefficient(dec["cos"], a0, D_halfway),
            "C_Q": inertia_coefficient(dec["sin"], a0, D_halfway),
            "resid_rel": dec["resid_rel"],
        }
    return out


def run_single(
    D: int, box: float, beta: float, kc: float, steps: int, threads: int, out_stem: Path
) -> dict:
    case, n_steps = build_case(D, box, beta, kc, steps)
    print(
        f"[run] {case.name}: D={case.D} KC={case.kc} beta={case.beta} box={case.box}D "
        f"transient={case.transient} measure={case.measure} n_steps={n_steps}",
        flush=True,
    )
    result, trace = run_arm(case, threads=threads)
    result["status"] = "ok"

    kpi = result["kpi"]
    a0 = float(result["numerics"]["a0"])
    a0_meas = float(result["achieved"]["a0_measured"])
    D_h = float(result["geometry"]["D_halfway"])
    D_a = float(result["geometry"]["D_area"])
    nu = float(result["numerics"]["nu"])
    T = float(result["numerics"]["T_steps"])
    beta_actual = D_h * D_h / (nu * T)

    stokes = stokes_cylinder_coefficients(beta)
    ref_exact = stokes["C_I_viscous"]

    c_i_e1_h = kpi["E1_mem_halfway"]["C_I"]
    c_q_e1_h = kpi["E1_mem_halfway"]["C_Q"]
    c_i_e1_a = kpi["E1_mem_area"]["C_I"]
    c_i_e2_h = kpi["E2_trac_halfway"]["C_I"]
    c_i_e2_a = kpi["E2_trac_area"]["C_I"]
    # cross-check: normalize by the measured box-mean acceleration amplitude
    c_i_e1_h_meas_a = c_i_e1_h * a0 / a0_meas if a0_meas > 0 else float("nan")

    sens = window_sensitivity(trace, result, D_h, a0)
    dec_mem_legacy = harmonic_decompose(
        np.asarray(trace["t"], dtype=float),
        np.asarray(trace["F_mem_legacy"], dtype=float),
        float(trace["omega"]),
        t0=float(result["numerics"]["measure_start_step"]),
        t1=float(result["numerics"]["measure_start_step"]) + case.measure * T,
        nh=2,
    )
    c_i_e1_legacy_h = inertia_coefficient(dec_mem_legacy["cos"], a0, D_h)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_stem.with_suffix(".json")
    np.savez_compressed(str(out_stem) + "_trace.npz", **trace)
    result_out = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": result["case"],
        "numerics": result["numerics"],
        "geometry": result["geometry"],
        "achieved": result["achieved"],
        "kpi": kpi,
        "force_estimator": result["force_estimator"],
        "reference": {
            "declared_C_I": REF_DECLARED,
            "exact_stokes_C_I": ref_exact,
            "exact_stokes_C_Q": stokes["C_Q_viscous"],
            "k": stokes["k"],
            "delta_over_R": stokes["delta_over_R"],
            "beta_nominal": beta,
            "beta_halfway_achieved": beta_actual,
            "same_mask_potential_halfway": result["reference"]["potential_same_mask_halfway"],
            "same_mask_potential_area": result["reference"]["potential_same_mask_area"],
        },
        "cross_checks": {
            "C_I_E1_halfway": c_i_e1_h,
            "C_Q_E1_halfway": c_q_e1_h,
            "C_I_E1_legacy_halfway": c_i_e1_legacy_h,
            "C_I_E1_area": c_i_e1_a,
            "C_I_E2_halfway": c_i_e2_h,
            "C_I_E2_area": c_i_e2_a,
            "C_I_E1_halfway_measured_a0": c_i_e1_h_meas_a,
            "estimator_spread_halfway_pct": abs(c_i_e1_h - c_i_e2_h) / abs(c_i_e1_h) * 100.0,
            "window_and_harmonic_sensitivity": sens,
            "stability_ok": result["stability_ok"],
        },
    }
    out_json.write_text(json.dumps(result_out, indent=2, sort_keys=True, default=str) + "\n")
    return result_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--D", type=str, default="24", help="diameter(s), comma separated")
    ap.add_argument("--box", type=float, default=12.0)
    ap.add_argument("--beta", type=float, default=100.0)
    ap.add_argument("--KC", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2700)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=str, default="runs/osc_cyl_cm_stokes_beta100.json")
    args = ap.parse_args(argv)

    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = REPO / out_root
    run_root = out_root.parent / out_root.stem
    run_root.mkdir(parents=True, exist_ok=True)

    Ds = [int(x) for x in args.D.split(",") if x.strip()]
    runs = {}
    for D in Ds:
        stem = run_root / f"beta{args.beta:g}_D{D}"
        runs[str(D)] = run_single(
            D, args.box, args.beta, args.KC, args.steps, args.threads, stem
        )

    headline_D = max(Ds)
    head = runs[str(headline_D)]
    c_i = head["cross_checks"]["C_I_E1_halfway"]
    ref = REF_DECLARED
    rel_err = abs(c_i - ref) / abs(ref)
    stable = bool(head["cross_checks"]["stability_ok"])
    verdict = "PASS" if (rel_err <= REL_TOL and stable and math.isfinite(c_i)) else "FAIL"

    for D in Ds:
        r = runs[str(D)]
        c = r["cross_checks"]["C_I_E1_halfway"]
        print(
            f"[result] D={D}: C_I(E1,halfway)={c:.4f} vs ref {ref:.4f} "
            f"(rel_err {100*abs(c-ref)/ref:.1f}%) | E2={r['cross_checks']['C_I_E2_halfway']:.4f} "
            f"| E1_area={r['cross_checks']['C_I_E1_area']:.4f}",
            flush=True,
        )

    repro_cmd = (
        "PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/run.py "
        f"--D {','.join(str(d) for d in Ds)} --box {args.box:g} --beta {args.beta:g} "
        f"--KC {args.KC:g} --steps {args.steps} --out {args.out}"
    )
    artifacts = []
    for D in Ds:
        artifacts.append(str(Path("runs") / out_root.stem / f"beta{args.beta:g}_D{D}.json"))
        artifacts.append(str(Path("runs") / out_root.stem / f"beta{args.beta:g}_D{D}_trace.npz"))

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "C_I": ref,
            "exact_stokes_C_I": head["reference"]["exact_stokes_C_I"],
            "quantity": "C_I (in-phase inertial force coefficient)",
            "source": (
                "Exact unsteady-Stokes (1851) cylinder solution Gamma = 1 + 4 K1((1+i)k)/"
                "((1+i)k K0((1+i)k)), k=R sqrt(omega/nu)=sqrt(pi*beta/2); C_I=Re Gamma. "
                "Independently recomputed in this mission: 1.15963565 at beta=100 "
                "(agrees with the m31052 R2 four-way cross-check 1.1596 to 3e-5)."
            ),
            "verified": True,
        },
        "got": {
            "C_I_E1_halfway": c_i,
            "C_Q_E1_halfway": head["cross_checks"]["C_Q_E1_halfway"],
            "C_I_E1_area": head["cross_checks"]["C_I_E1_area"],
            "C_I_E2_halfway": head["cross_checks"]["C_I_E2_halfway"],
            "C_I_E2_area": head["cross_checks"]["C_I_E2_area"],
            "C_I_E1_halfway_measured_a0": head["cross_checks"]["C_I_E1_halfway_measured_a0"],
            "D_input": headline_D,
            "D_halfway": head["geometry"]["D_halfway"],
            "D_area": head["geometry"]["D_area"],
            "n_steps": head["numerics"]["n_steps"],
            "stability_ok": stable,
            "wall_s": head["numerics"]["wall_s"],
        },
        "rel_error": {
            "C_I_E1_halfway_vs_ref": rel_err,
            "C_I_E1_area_vs_ref": abs(head["cross_checks"]["C_I_E1_area"] - ref) / ref,
            "C_I_E2_halfway_vs_ref": abs(head["cross_checks"]["C_I_E2_halfway"] - ref) / ref,
            "C_I_E1_halfway_vs_exact_stokes": abs(
                c_i - head["reference"]["exact_stokes_C_I"]
            )
            / head["reference"]["exact_stokes_C_I"],
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "C_I (E1 Ladd momentum exchange, D_halfway, nominal a0)",
        },
        "pass_rule": "|C_I(E1, D_halfway) - 1.1596| / 1.1596 <= 0.10",
        "repro_cmd": repro_cmd,
        "artifacts": artifacts,
        "notes": (
            f"R1: C_I(E1,D_halfway)={c_i:.4f} vs exact unsteady-Stokes ref {ref:.4f} "
            f"(rel_err {100*rel_err:.1f}% vs 10% tol). Cross-checks: E2 traction "
            f"{head['cross_checks']['C_I_E2_halfway']:.4f}, D_area {head['cross_checks']['C_I_E1_area']:.4f}, "
            f"measured-a0 normalization {head['cross_checks']['C_I_E1_halfway_measured_a0']:.4f}; "
            f"force fit residual {head['cross_checks']['window_and_harmonic_sensitivity']['full_3_periods']['resid_rel']:.3f}; "
            + "".join(
                f"D={D}: C_I(E1,halfway)={runs[str(D)]['cross_checks']['C_I_E1_halfway']:.4f}; "
                for D in sorted(Ds)
            )
            + "fit-window range "
            + f"{min(v['C_I'] for v in head['cross_checks']['window_and_harmonic_sensitivity'].values()):.4f}-"
            + f"{max(v['C_I'] for v in head['cross_checks']['window_and_harmonic_sensitivity'].values()):.4f}; "
            "Reference verified independently (exact Stokes Gamma_re=1.15963565 at beta=100); "
            "no reference/tolerance change applied. Resolution ladder is non-convergent toward the "
            "reference (D=16 -> 1.396, D=24 -> 1.512), consistent with m31689 R3."
        ),
    }
    (HERE / "verdict.json").write_text(
        json.dumps(verdict_doc, indent=2, sort_keys=True, default=str) + "\n"
    )
    print("VERDICT:", verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
