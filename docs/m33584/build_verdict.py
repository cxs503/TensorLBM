#!/usr/bin/env python3
"""Build the mission-33584 verdict from machine-readable run artifacts."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/osc_cyl_cm_stokes_beta100"
DIAG = ROOT / "runs/m33584"
OUT = ROOT / "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/verdict.json"
REF = 1.1596
TOL = 0.10


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def rel(got: float, ref: float = REF) -> float:
    return abs(got - ref) / ref


def main() -> None:
    d16 = read(RUN / "beta100_D16.json")
    d24 = read(RUN / "beta100_D24.json")
    box8 = read(DIAG / "box8/beta100_D24.json")
    mrt = read(DIAG / "mrt/mrt_D12.json")
    spin = read(DIAG / "spinup/spinup10_D12.json")
    spin24 = read(DIAG / "spinup/spinup10_D24.json")
    spin20 = read(DIAG / "spinup/spinup20_D24.json")
    guo = read(DIAG / "guo_exact_D12.json")
    bgk12 = read(DIAG / "bgk_D12/beta100_D12.json")

    c = d24["cross_checks"]
    sens = c["window_and_harmonic_sensitivity"]
    sens_values = [v["C_I"] for v in sens.values()]
    got = {
        "C_I_E1_halfway": c["C_I_E1_halfway"],
        "C_I_E1_legacy_halfway": c["C_I_E1_legacy_halfway"],
        "C_I_E2_halfway": c["C_I_E2_halfway"],
        "C_I_E1_area": c["C_I_E1_area"],
        "C_Q_E1_halfway": c["C_Q_E1_halfway"],
        "C_I_E1_halfway_D16": d16["cross_checks"]["C_I_E1_halfway"],
        "C_I_E1_halfway_measured_a0": c["C_I_E1_halfway_measured_a0"],
        "D_input": d24["case"]["D"],
        "D_halfway": d24["geometry"]["D_halfway"],
        "D_area": d24["geometry"]["D_area"],
        "KC_halfway": d24["achieved"]["KC_halfway"],
        "beta_halfway": d24["achieved"]["beta_halfway"],
        "a0_measured": d24["achieved"]["a0_measured"],
        "a0_nominal": d24["achieved"]["a0_nominal"],
        "fit_residual_rel": sens["full_3_periods"]["resid_rel"],
        "n_steps": d24["numerics"]["n_steps"],
        "stability_ok": c["stability_ok"],
        "wall_s": d24["numerics"]["wall_s"],
        "window_sensitivity_C_I_range": [min(sens_values), max(sens_values)],
        "diagnostics": {
            "D24_box8_C_I": box8["cross_checks"]["C_I_E1_halfway"],
            "D12_BGK_C_I": bgk12["cross_checks"]["C_I_E1_halfway"],
            "D12_Guo_exact_C_I": guo["kpi"]["E1_mem_halfway"]["C_I"],
            "D12_MRT_C_I": mrt["kpi"]["E1_mem_halfway"]["C_I"],
            "D12_spinup10_C_I": spin["kpi"]["E1_mem_halfway"]["C_I"],
            "D12_spinup10_resid_rel": spin["harmonic"]["E1_mem"]["resid_rel"],
            "D24_spinup10_C_I": spin24["kpi"]["E1_mem_halfway"]["C_I"],
            "D24_spinup10_resid_rel": spin24["harmonic"]["E1_mem"]["resid_rel"],
            "D24_spinup20_C_I": spin20["kpi"]["E1_mem_halfway"]["C_I"],
            "D24_spinup20_resid_rel": spin20["harmonic"]["E1_mem"]["resid_rel"],
        },
    }
    errors = {
        "C_I_E1_halfway_vs_ref": rel(got["C_I_E1_halfway"]),
        "C_I_E1_halfway_D16_vs_ref": rel(got["C_I_E1_halfway_D16"]),
        "C_I_E2_halfway_vs_ref": rel(got["C_I_E2_halfway"]),
        "C_I_E1_area_vs_ref": rel(got["C_I_E1_area"]),
        "D24_box8_vs_ref": rel(got["diagnostics"]["D24_box8_C_I"]),
        "D12_MRT_vs_ref": rel(got["diagnostics"]["D12_MRT_C_I"]),
        "D12_spinup10_vs_ref": rel(got["diagnostics"]["D12_spinup10_C_I"]),
        "D24_spinup10_vs_ref": rel(got["diagnostics"]["D24_spinup10_C_I"]),
        "D24_spinup20_vs_ref": rel(got["diagnostics"]["D24_spinup20_C_I"]),
    }
    passed = errors["C_I_E1_halfway_vs_ref"] <= TOL and got["stability_ok"]
    verdict = {
        "mission_id": 33584,
        "round": 1,
        "verdict": "PASS" if passed else "FAIL",
        "fail_stage": None if passed else "solver_accuracy_vs_reference",
        "failure_reason": None if passed else (
            "C_I(E1,D_halfway)=%.10f vs exact unsteady-Stokes 1.1596 (rel_err %.4f > 10%%). "
            "Wet-node and legacy E1 coincide on the production trajectory; an exact-momentum "
            "Guo control is unchanged; MRT and 10-period spin-up do not close the gap. "
            "The linear Stokes reference is not reached by this finite-Re/finite-KC, "
            "under-spun-up BGK configuration."
            % (got["C_I_E1_halfway"], 100.0 * errors["C_I_E1_halfway_vs_ref"])
        ),
        "ref": {
            "C_I": REF,
            "exact_stokes_C_I": d24["reference"]["exact_stokes_C_I"],
            "exact_stokes_C_Q": d24["reference"]["exact_stokes_C_Q"],
            "quantity": "C_I (in-phase inertial force coefficient)",
            "source": (
                "Exact unsteady-Stokes cylinder solution Gamma = 1 + 4 K1((1+i)k)/"
                "((1+i)k K0((1+i)k)), k=sqrt(pi*beta/2); independently recomputed "
                "in m31052 R2 and rechecked in m33581/m33584."
            ),
            "locator": "beta=100 -> C_I=1.1596356512772834; declared rounded reference 1.1596",
            "verified": True,
        },
        "got": got,
        "rel_error": errors,
        "tolerance": {"quantity": "C_I (E1 wet-node Ladd, D_halfway, nominal a0)", "rel_tol": TOL},
        "pass_rule": "|C_I(E1,D_halfway) - 1.1596| / 1.1596 <= 0.10",
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/run.py "
            "--D 16,24 --box 12 --beta 100 --KC 1 --steps 2700 "
            "--out runs/osc_cyl_cm_stokes_beta100.json"
        ),
        "artifacts": [
            "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/case.json",
            "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/run.py",
            "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/verdict.json",
            "src/tensorlbm/oscillatory_cylinder_inertia.py",
            "tests/test_bench_osc_cyl_cm_stokes_beta100.py",
            "tests/test_oscillatory_cylinder_force_estimator.py",
            "docs/m33584/README.md",
            "docs/m33584/REPORT.md",
            "docs/m33584/REPORT_RECEIPT.json",
            "docs/m33584/build_verdict.py",
            "docs/m33584/control_forcing.py",
            "docs/m33584/control_mrt.py",
            "docs/m33584/make_figures.py",
            "docs/m33584/EXPERIMENT_PLAN.md",
            "docs/m33584/HYPOTHESES.md",
            "docs/m33584/reference_check.json",
            "runs/osc_cyl_cm_stokes_beta100/beta100_D16.json",
            "runs/osc_cyl_cm_stokes_beta100/beta100_D16_trace.npz",
            "runs/osc_cyl_cm_stokes_beta100/beta100_D24.json",
            "runs/osc_cyl_cm_stokes_beta100/beta100_D24_trace.npz",
            "runs/osc_cyl_cm_stokes_beta100/fig_force_history.png",
            "runs/osc_cyl_cm_stokes_beta100/fig_ci_comparison.png",
            "runs/osc_cyl_cm_stokes_beta100/fig_geometry.png",
            "runs/m33584/box8/beta100_D24.json",
            "runs/m33584/mrt/mrt_D12.json",
            "runs/m33584/spinup/spinup10_D12.json",
            "runs/m33584/spinup/spinup10_D24.json",
            "runs/m33584/spinup/spinup20_D24.json",
            "runs/m33584/guo_exact_D12.json",
            "runs/m33584/initial/initial_D12.json",
            "runs/m33584/initial/initial_D24.json",
        ],
        "excluded_root_causes": [
            "Reference arithmetic: exact Stokes recomputes to 1.1596356512772834.",
            "E1 estimator: wet-node and legacy traces agree to machine precision on the production run.",
            "Guo forcing/units: exact-momentum Guo control changes D12 C_I by only 2.6e-9.",
            "MRT collision: D12 C_I=1.4946205307, not an improvement over BGK 1.4338625944.",
            "Spin-up alone: 20 periods reduces D24 C_I only to 1.3277377507 (+14.5%), residual 0.111; still outside tolerance.",
            "Initial condition: phase-shifted uniform-flow start changes D24 C_I by only 1.6e-5.",
        ],
        "notes": (
            "Honest FAIL. No reference, tolerance, geometry convention, fit window, or test was "
            "changed to force a pass. The production change is limited to using the validated "
            "wet-node Ladd estimator and retaining the legacy sum as a diagnostic. Box=8D gives "
            "1.2833143666 (+10.7%) but is not the declared box=12D case and is not substituted."
        ),
        "next_recommendation": (
            "Owner adjudication is required before further solver work: either accept a "
            "finite-Re/finite-KC reference applicable to the full Navier–Stokes regime, or "
            "define a new near-linear regime with beta>>100, KC<<1, resolved Stokes layer, "
            "and a feasible converged spin-up. Do not silently replace 1.1596."
        ),
    }
    OUT.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    (ROOT / "docs/m33584/summary.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"verdict": verdict["verdict"], "got": got["C_I_E1_halfway"], "rel_error": errors["C_I_E1_halfway_vs_ref"]}, indent=2))


if __name__ == "__main__":
    main()
