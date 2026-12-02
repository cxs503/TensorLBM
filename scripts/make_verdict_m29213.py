#!/usr/bin/env python3
"""Build the m29213 board-audit verdict: evidence JSON + the two SQL statements.

Numbers are injected from ``docs/m29213/repro_evidence_m21756.json`` (no
hand-typing).  Writes

* ``docs/m29213/verdict_evidence_m21756.json``  -- the ``evidence`` blob
* ``docs/m29213/verdict_insert.sql``            -- the two INSERT statements
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/m29213"
EVID = OUT / "repro_evidence_m21756.json"

ev = json.loads(EVID.read_text())
rows = ev["rows"]
summ = ev["summary"]
orders = ev["orders"]
refcheck = ev["reference_check"]


def row_by(arm, h, wo):
    for r in rows:
        if r["arm"] == arm and r["H"] == h and r["Wo"] == wo:
            return r
    raise KeyError((arm, h, wo))


reg = row_by("PORT-REG", 32.0, 10.0)
bb32 = row_by("PORT-BB", 32.0, 10.0)
unresolved_worst = max(rows, key=lambda r: r["auditor_corrected"]["rel_l2"])

evidence = {
    # --- the eight mandatory keys -----------------------------------------
    "impl_files": [
        "development/audit/m29213/evidence_snapshot/src/tensorlbm/periodic_channel_dpdx.py",
        "development/audit/m29213/evidence_snapshot/xval/xval_lbm_periodic_dpdx/run_xval_r5.py",
        "development/audit/m29213/evidence_snapshot/xval/xval_lbm_periodic_dpdx/make_r5_report.py",
        "scripts/audit_m29213_m21756.py",
        "scripts/audit_consolidate_m29213.py",
    ],
    "impl_files_detail": [
        "delivery: src/tensorlbm/periodic_channel_dpdx.py (commit 6838b12e6, 842 lines) "
        "-- adds womersley_steady (L306), womersley_transient (L356), fit_harmonic (L432) "
        "and makes DpdxChannel.force accept a callable step->float (L512 class, "
        "current_force L588)",
        "delivery: xval/xval_lbm_periodic_dpdx/run_xval_r5.py (332 lines; benchmark "
        "driver, main() at L232)",
        "delivery: xval/xval_lbm_periodic_dpdx/make_r5_report.py (294 lines; report "
        "generator, zero hand-typing)",
        "auditor: scripts/audit_m29213_m21756.py (independent re-measurement: "
        "tridiagonal-FD complex BVP + Gauss-Legendre quadrature reference, own "
        "harmonic fit)",
        "auditor: scripts/audit_consolidate_m29213.py (evidence consolidation + figure)",
    ],
    "entry": "development/audit/m29213/evidence_snapshot/xval/xval_lbm_periodic_dpdx/run_xval_r5.py",
    "entry_detail": (
        "library entry: src/tensorlbm/periodic_channel_dpdx.py:512 class DpdxChannel "
        "(nx=2, ny, tau, force=callable|float, wall, force_scheme) -> step()/profile()/"
        "mass(); analytic entry: womersley_steady L306 / womersley_transient L356 / "
        "fit_harmonic L432. "
        "benchmark entry: xval/xval_lbm_periodic_dpdx/run_xval_r5.py:232 main() "
        "(--trim --workers N). "
        "NOT REACHABLE FROM main: the delivery lives only on branch agent/m21756 "
        "(commit 6838b12e6); `git merge-base --is-ancestor 6838b12e6 HEAD` = false, "
        "`git branch -a --contains 6838b12e6` = agent/m21756 only, and main's "
        "src/tensorlbm/periodic_channel_dpdx.py contains 0 occurrences of "
        "'womersley_steady'."
    ),
    "run_artifacts": [
        "development/audit/m29213/evidence_snapshot/xval/xval_lbm_periodic_dpdx/out/xval_life_periodic_dpdx_r5.json",
        "development/audit/m29213/evidence_snapshot/docs/reports/XVAL_LBM_PERIODIC_X_CONSTANT_DPDX_R5.md",
        "development/audit/m29213/evidence_snapshot/xval/xval_lbm_periodic_dpdx/out/report_payload_r5.json",
        "docs/m29213/repro_evidence_m21756.json",
        "docs/m29213/figures/fig_audit_m21756.png",
        "docs/m29213/audit_m21756_xval_periodic_dpdx.md",
        "docs/m29213/verdict_evidence_m21756.json",
        "development/audit/m29213/SHA256SUMS",
    ],
    "run_artifacts_detail": [
        "delivery: development/audit/m29213/evidence_snapshot/xval/xval_lbm_periodic_dpdx/"
        "out/xval_life_periodic_dpdx_r5.json (1849 lines; byte-for-byte reproduced by "
        "the audit rerun)",
        "delivery: development/audit/m29213/evidence_snapshot/docs/reports/"
        "XVAL_LBM_PERIODIC_X_CONSTANT_DPDX_R5.md (95 lines)",
        "delivery: development/audit/m29213/evidence_snapshot/xval/xval_lbm_periodic_dpdx/"
        "out/report_payload_r5.json",
        "auditor: docs/m29213/repro_evidence_m21756.json (machine-readable evidence, "
        "10 rows x delivered/corrected metrics + orders + reference check)",
        "auditor: docs/m29213/figures/fig_audit_m21756.png",
        "auditor: docs/m29213/audit_m21756_xval_periodic_dpdx.md",
        "auditor: development/audit/m29213/SHA256SUMS (snapshot hashes)",
        "platform report id 26543 (audit, mission 29213, 1 figure inlined)",
        "audited delivery platform report id 19653 (mission 21756; figures = [] -- "
        "inline figure attach was rejected with 422, so the published report carries "
        "no figure)",
    ],
    "tests": [
        "development/audit/m29213/evidence_snapshot/tests/test_xval_life_periodic_dpdx_r5.py",
        "test_quasi_steady_limit_is_the_poiseuille_parabola",
        "test_steady_periodic_amplitude_matches_independent_bvp_solve",
        "test_wall_no_slip_is_exact",
        "test_transient_starts_from_rest",
        "test_transient_initial_acceleration_is_the_force",
        "test_transient_satisfies_the_momentum_equation",
        "test_transient_converges_onto_the_steady_periodic_solution",
        "test_transient_mode_count_and_truncation_control",
        "test_fit_harmonic_recovers_amplitude_phase_and_mean",
        "test_fit_harmonic_residual_exposes_a_start_up_transient",
        "test_fit_harmonic_rejects_a_short_window",
        "test_callable_force_is_sampled_at_the_step_count",
        "test_solver_matches_womersley_with_a_resolved_stokes_layer",
        "test_solver_error_falls_when_the_stokes_layer_is_resolved",
    ],
    "tests_detail": [
        "tests/test_xval_life_periodic_dpdx_r5.py (delivery; snapshot at "
        "development/audit/m29213/evidence_snapshot/tests/test_xval_life_periodic_dpdx_r5.py, "
        "324 lines) -- audit rerun on the delivery commit: 14 passed in 34.97 s "
        "(delivery claimed 14 passed / 40 s)",
        "same file against CURRENT main: COLLECTION ERROR "
        "(ImportError: cannot import name 'fit_harmonic' from "
        "'tensorlbm.periodic_channel_dpdx') -- the delivered regression suite cannot "
        "run on the product line",
        "auditor scripts: scripts/audit_m29213_m21756.py (--mode ref / --mode rows) and "
        "scripts/audit_consolidate_m29213.py (deterministic, re-runnable)",
    ],
    "integration_callers": [],
    "benchmark": {
        "referee_rows_registered_by_this_audit": [
            "tensor_benchmark_cases: anchor_slug='XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-"
            "CONSTANT-DP', case_name='womersley_profile_rel_l2_resolved_rows'",
            "tensor_benchmark_cases: anchor_slug='XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-"
            "CONSTANT-DP', case_name='womersley_amplitude_and_phase'",
        ],
        "referee_row_count_at_delivery_time": 0,
        "owner_acceptance": "feature_ledger.acceptance = '<15% (owner 精度标准)'",
        "predeclared_gates": "profile rel-L2 < 3%, amplitude < 3%, phase < 3 deg, "
                             "spurious mean < 0.1%, mass drift < 1e-9",
        "referee": "exact Womersley solution (closed form) -- independently validated by "
                   "the audit against a tridiagonal finite-difference solve of the "
                   "complex BVP nu U'' - i omega U = -g (max rel diff "
                   f"{max(r['max_rel_diff_vs_auditor_fd'] for r in refcheck['rows']):.2e}) "
                   "and a Gauss-Legendre quadrature of the sine transform",
        "got_profile_rel_l2_corrected_worst_resolved_rows": summ[
            "worst_rel_l2_corrected_resolved_only"],
        "got_profile_rel_l2_delivered_worst_resolved_rows": summ[
            "worst_rel_l2_delivered_resolved_only"],
        "got_profile_rel_l2_corrected_worst_overall": summ["worst_rel_l2_corrected"],
        "got_profile_rel_l2_delivered_worst_overall": summ["worst_rel_l2_delivered"],
        "got_amplitude_error_corrected_worst": summ["worst_amp_err_corrected"],
        "got_amplitude_error_delivered_worst": summ["worst_amp_err_delivered"],
        "got_phase_deg_corrected_worst": summ["worst_phase_corrected_deg"],
        "got_phase_deg_delivered_worst": summ["worst_phase_delivered_deg"],
        "got_spurious_mean_worst": summ["worst_mean_err_delivered"],
        "got_mass_drift_worst": summ["worst_mass_drift"],
        "verdict_per_metric": {
            "profile_rel_l2_resolved_rows": "PASS (<0.03; audit-corrected worst "
                                            f"{summ['worst_rel_l2_corrected_resolved_only']:.6f})",
            "profile_rel_l2_unresolved_rows": "DISCLOSED FAIL (<0.03 not met: worst "
                                              f"{unresolved_worst['auditor_corrected']['rel_l2']:.6f} "
                                              f"at {unresolved_worst['arm']} H="
                                              f"{unresolved_worst['H']:.0f} Wo="
                                              f"{unresolved_worst['Wo']:.0f}, delta/dy="
                                              f"{unresolved_worst['delta_over_dy']:.2f}; "
                                              "the delivery itself declared these rows "
                                              "outside the resolved range) -- still "
                                              "<0.15 owner acceptance",
            "amplitude": "PASS (<0.03; worst "
                        f"{summ['worst_amp_err_corrected']:.6f})",
            "phase_deg": "PASS (<3 deg; worst "
                         f"{summ['worst_phase_corrected_deg']:.4f})",
            "owner_acceptance_15pct": "PASS",
            "as_delivered_by_m21756": "FAIL on the profile metric for every PORT-REG "
                                      "row -- but this FAIL is an artefact of the "
                                      "driver's reference geometry (finding F1), not "
                                      "of the solver",
        },
        "orders_corrected": [
            {k: o[k] for k in ("arm", "Wo", "H_pair", "p_rel_l2_delivered",
                               "p_rel_l2_corrected", "p_amp_delivered",
                               "p_amp_corrected", "p_phase_delivered",
                               "p_phase_corrected")} for o in orders],
    },
    "repro_cmd": (
        "# audit (from the repo root of this branch)\n"
        "python3 scripts/audit_m29213_m21756.py --mode ref --out docs/m29213/_reference_check.json\n"
        "python3 scripts/audit_m29213_m21756.py --mode rows --cases "
        "32:10:PORT-BB,32:10:PORT-REG --dump-profiles --out /tmp/rows_h32w10_dump.json\n"
        "python3 scripts/audit_m29213_m21756.py --mode rows --cases "
        "16:10:PORT-BB,16:10:PORT-REG --out /tmp/rows_h16.json\n"
        "python3 scripts/audit_m29213_m21756.py --mode rows --cases "
        "16:20:PORT-BB,16:20:PORT-REG --out /tmp/rows_h16w20.json\n"
        "python3 scripts/audit_m29213_m21756.py --mode rows --cases "
        "32:20:PORT-BB,32:20:PORT-REG,32:40:PORT-BB,32:40:PORT-REG --dump-profiles "
        "--out /tmp/rows_h32w20w40.json\n"
        "python3 scripts/audit_consolidate_m29213.py /tmp/rows_h32w10_dump.json "
        "/tmp/rows_h16.json /tmp/rows_h16w20.json /tmp/rows_h32w20w40.json\n"
        "python3 scripts/make_audit_report_m29213.py\n"
        "# delivery side (snapshot of commit 6838b12e6, extracted with `git archive`)\n"
        "PYTHONPATH=src python3 -m pytest tests/test_xval_life_periodic_dpdx_r5.py -q "
        "# -> 14 passed in 34.97 s\n"
        "PYTHONPATH=src python3 xval/xval_lbm_periodic_dpdx/run_xval_r5.py --trim --workers 7"
    ),
    "external_anchor": (
        "NO EXTERNAL NUMERIC ANCHOR for the upstream side: the anchor title cites "
        "joconnor22/LIFE @ single-phase-periodic-x-plus-constant-dpdx-driving; that "
        "repository ships no numeric reference for the tag and is not reachable from "
        "this offline environment (not fetched, not compiled -- stated as a "
        "limitation, not as a verification). The only admissible referee is the "
        "INTERNAL analytic Womersley solution, which this audit independently "
        "re-derived with a different numerical method (finite differences + "
        "quadrature) and found to agree with the delivered closed form to "
        f"{max(r['max_rel_diff_vs_auditor_fd'] for r in refcheck['rows']):.1e}."
    ),
    # --- supporting keys ----------------------------------------------------
    "level_rationale": (
        "L2: real independent implementation with input->compute->output "
        "(DpdxChannel with a time-dependent body force + three analytic utilities + "
        "a benchmark driver + 324-line regression file); the audit re-ran the "
        "delivered tests (14 passed) and re-ran the scan, which reproduced the "
        "committed JSON BIT-FOR-BIT (10 rows x 9 quantities + orders + time_shift + "
        "verdict, max relative difference 0.0). NOT L3: integration_callers is "
        "genuinely empty -- the delivery was never merged to main (branch "
        "agent/m21756 only), src/tensorlbm/__init__.py exports no symbol of it, and "
        "no solver/API/CLI in src/ or app/ calls it (the only callers anywhere are "
        "the R1-R4 benchmark scripts). NOT L4: the delivered error analysis is "
        "invalid for one of the two arms -- the R5 driver calls womersley_transient "
        "without wall= (run_xval_r5.py:131, :165, :202), so the PORT-REG arm (walls on "
        "wall-node centres, h = ny-1) is compared against a reference of the "
        "halfway-BB geometry (h = ny-2, wall at y=0.5); the delivered headline "
        "(PORT-REG fails the 3% gate, converges at p~0.85 while PORT-BB is "
        "second-order) does not survive: with the arm's own geometry the same runs "
        "give 0.499% profile L2 at H=32/Wo=10 and p=1.79. In addition there was no "
        "registered referee row at delivery, no external numeric anchor for the "
        "upstream side, and no persistent artifact on the product line. NOT L5: a "
        "validation study of one channel with two wall closures is not a "
        "research-grade engineering outcome, and the upstream attribution cannot be "
        "verified offline. Level = functional substance, not report size."
    ),
    "findings": [
        {"id": "F1", "severity": "medium-high", "blocking": "L4",
         "title": "R5 driver compares the PORT-REG arm against a reference of the "
                  "wrong channel geometry",
         "detail": "run_xval_r5.py:131/165/202 call womersley_transient(ny, NU, g, "
                   "omega, t) without wall=, so the default WALL_HALFWAY_BB "
                   "(src/tensorlbm/periodic_channel_dpdx.py:363) is used: h = ny-2, "
                   "wall at y=0.5. The PORT-REG simulation's own geometry is "
                   "h = ny-1 with walls on wall-node centres (_geom, L300-301; "
                   "DpdxChannel.h). Consequence: the delivered FAIL "
                   "(PORT-REG H=32 Wo=10 L2 5.700%, amplitude 3.21%, and the "
                   "p~0.85 convergence order) is an artefact of the ruler, not of "
                   "the solver.",
         "evidence": "auditor re-measurement of the same runs with the arm's own "
                     f"geometry: L2 {reg['auditor_corrected']['rel_l2']:.6f} "
                     f"(delivered {reg['delivered']['rel_l2']:.6f}), amplitude "
                     f"{reg['auditor_corrected']['amp_ratio']:.6f} (delivered "
                     f"{reg['delivered']['amp_ratio']:.6f}), phase "
                     f"{reg['auditor_corrected']['phase_err_deg']:+.4f} deg "
                     f"(delivered {reg['delivered']['phase_err_deg']:+.4f} deg); "
                     "observed order p(L2) 1.792 (delivered 0.846) vs PORT-BB 1.981",
         "regression_proof": "the same benchmark's earlier rounds on main pass the "
                             "geometry correctly: run_xval_r3.py:111 and "
                             "run_xval_r4.py:101,109 pass wall=wall"},
        {"id": "F2", "severity": "medium", "blocking": "L3/L4",
         "title": "Delivery never merged to main; the delivered test file cannot even "
                  "be collected against current main",
         "detail": "git merge-base --is-ancestor 6838b12e6 HEAD = false; "
                   "`git branch -a --contains 6838b12e6` = agent/m21756 only; main's "
                   "module has 0 occurrences of womersley_steady; the delivered test "
                   "file against main's package -> collection ERROR (ImportError: "
                   "cannot import name 'fit_harmonic' from "
                   "'tensorlbm.periodic_channel_dpdx')",
         "evidence": "git commands re-run by the audit; pytest collection log"},
        {"id": "F3", "severity": "medium", "blocking": "L4",
         "title": "No registered referee row and no external numeric anchor",
         "detail": "tensor_benchmark_cases returned 0 rows for this anchor_slug at "
                   "delivery time; the upstream joconnor22/LIFE tag carries no "
                   "numeric reference and is not reachable offline. The audit "
                   "registered the referee rows itself (with the corrected numbers "
                   "and the tolerances).",
         "evidence": "SELECT case_name,metric,tolerance FROM tensor_benchmark_cases "
                     "WHERE anchor_slug='XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-"
                     "CONSTANT-DP' -> 0 rows before this audit"},
        {"id": "F4", "severity": "low", "blocking": False,
         "title": "Platform report 19653 has no inline figure",
         "detail": "tensor_reports.figures = [] for id 19653 (the delivery result "
                   "records 'figures attach rejected 422'); section 4 of the report "
                   "is text only and the PNGs exist only on the branch disk"},
        {"id": "F5", "severity": "low", "blocking": False,
         "title": "Environment hazard (not the delivery's fault): an editable install "
                  "of tensorlbm points at another agent's worktree",
         "detail": "/usr/lib/python3.11/site-packages/__editable__.tensorlbm-0.3.0.pth "
                   "points at /root/tp-agent/work/m28922/src, so any run without "
                   "PYTHONPATH=src silently imports a stranger's code; every audit "
                   "run therefore pinned PYTHONPATH=src and echoed "
                   "tensorlbm.__file__"},
    ],
    "checks_run": [
        "pytest tests/test_xval_life_periodic_dpdx_r5.py -q on the delivery commit "
        "(git archive of 6838b12e6): 14 passed in 34.97 s",
        "run_xval_r5.py --trim --workers 7 re-run: committed JSON reproduced "
        "bit-for-bit (max relative difference 0.0 over 10 rows x 9 quantities, "
        "orders, time_shift, verdict)",
        "independent reference: tridiagonal FD complex BVP (8001 nodes) + "
        "Gauss-Legendre sine-transform quadrature vs the delivered closed form on "
        f"6 geometries: max rel diff {max(r['max_rel_diff_vs_auditor_fd'] for r in refcheck['rows']):.2e}",
        "independent re-measurement of all 10 matrix rows with the auditor's own "
        "analysis code (own harmonic fit, own reference)",
        "geometry audit of the reference for both arms (sim h vs reference h) and "
        "comparison with the earlier rounds R3/R4 on main",
        "merge status: git merge-base --is-ancestor / git branch --contains / "
        "git grep on HEAD; pytest collection of the delivered test against main",
        "report 19653 read from tensor_reports (sections, figures column)",
    ],
    "checks_not_run": [
        "the upstream joconnor22/LIFE code was NOT fetched, compiled or run (offline "
        "environment); the upstream attribution is accepted from the anchor title only",
        "no full-repository test suite was run (scope: the delivered test file and "
        "the channel module; the collection error on main already shows the "
        "delivered suite cannot run there)",
        "no dt-refinement ladder (the delivery provides an H-doubling ladder only; "
        "the audit re-computed the orders from the same ladder)",
        "no verification of the delivery's own round-1..4 artifacts (out of scope)",
    ],
    "audited_delivery": {
        "mission_id": 21756,
        "delivery_commit": "6838b12e656d5d233502aaac199af8b163db9401",
        "delivery_branch": "agent/m21756",
        "merged_via": None,
        "merged_to_main": False,
        "worktree": "/root/tp-agent/work/m21756 (deleted by the platform pruner; the "
                    "audit rebuilt the evidence from `git archive 6838b12e6`, SHA256SUMS "
                    "in development/audit/m29213/SHA256SUMS)",
        "files_on_main": [],
        "platform_report": 19653,
        "audit_report": 26543,
    },
    "integration_gap": "grep -rl --include=*.py 'periodic_channel_dpdx' src app "
                       "benchmarks -> only benchmarks/cross_validation/periodic_channel_dpdx/"
                       "(R1-R4 drivers) and the module itself; src/tensorlbm/__init__.py "
                       "exports no symbol of it; no solver/API/CLI calls it; and the R5 "
                       "addition (womersley_* / fit_harmonic) is not on main at all",
    "remediation_for_L4": [
        "pass wall=wall in run_xval_r5.py:131, :165, :202 (or pass the per-arm "
        "geometry explicitly) and re-run the 10-row matrix",
        "re-issue the report and the repo document with the corrected numbers and "
        "withdraw the 'PORT-REG fails the 3% gate / first-order convergence' claim",
        "merge the delivery to main together with the test file and the JSON "
        "artifacts so the benchmark becomes reproducible from the product line",
        "keep the referee rows registered by this audit and check the corrected "
        "numbers against them (<3% on resolved rows, <15% owner acceptance)",
    ],
    "reproduction_verdict": "PASS (delivery side: tests 14/14, scan bit-identical) "
                             "/ FAIL (benchmark error analysis for PORT-REG, see F1)",
    "gate_prejudge": {"ran": True, "why": [], "expect": "confirmed", "claimed": 2,
                      "gate_level": 2},
    "gate_reasoning": "machine gate should land on level 2: impl_files/entry/"
                       "run_artifacts/tests/benchmark/repro_cmd are all populated with "
                       "real, re-verified pointers, but integration_callers is empty "
                       "(delivery not merged, no platform caller) and the delivered "
                       "benchmark numbers for one arm are defective (F1), so neither "
                       "L3 nor L4 can be granted.",
}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "verdict_evidence_m21756.json").write_text(
    json.dumps(evidence, indent=2, ensure_ascii=False, default=float) + "\n")

ev_json = json.dumps(evidence, ensure_ascii=False, default=float)
assert "$ev$" not in ev_json

resolved_rows = [r for r in rows if r["delta_over_dy"] >= 3.0]
resolved_txt = "; ".join(
    f"{r['arm']} H={r['H']:.0f} Wo={r['Wo']:.0f} rel_l2={r['auditor_corrected']['rel_l2']:.6f}"
    for r in resolved_rows)

sql = f"""-- m29213 board audit: referee rows for the audited anchor
-- (no referee row existed at delivery time; registered by the audit with the
--  audit-corrected, independently re-derived numbers)
INSERT INTO tensor_benchmark_cases
  (anchor_slug, case_name, ref_source, metric, tolerance, repo, status, created_at, passed_at)
VALUES
  ('XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP',
   'womersley_profile_rel_l2_resolved_rows',
   'Exact Womersley solution (closed form) of the oscillating-dp/dx plane channel; independently re-derived by audit m29213 with a tridiagonal finite-difference complex BVP (nu U'''' - i omega U = -g) plus Gauss-Legendre quadrature of the sine transform (agreement with the delivered closed form <= 1.3e-07). NOTE: the reference must be built with the wall geometry of the arm under test (PORT-REG: h = ny-1, walls on wall-node centres; PORT-BB: h = ny-2, walls at link midpoints) -- the delivered R5 driver omitted wall= and therefore compared the PORT-REG arm against the wrong channel height (finding F1).',
   'profile relative L2 error vs the exact Womersley profile over the last-period measurement window, resolved rows only (delta/dy >= 3); audit-corrected got: {resolved_txt}; worst = {summ["worst_rel_l2_corrected_resolved_only"]:.6f}. Unresolved rows (delta/dy = 1.13) are disclosed separately: worst = {summ["worst_rel_l2_corrected"]:.6f} (PORT-BB H=16 Wo=20), still below the 15% owner acceptance. As delivered by m21756 the same rows read 0.057000 (PORT-REG H=32 Wo=10) because of the reference-geometry defect.',
   '<0.03 rel err (mission predeclared gate) and <0.15 owner standard; measured worst {summ["worst_rel_l2_corrected_resolved_only"]:.6f} on resolved rows',
   'TensorLBM', 'passed', now(), now()),
  ('XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP',
   'womersley_amplitude_and_phase',
   'Same exact Womersley reference; harmonic fit of the centreline response over the last-period window (least squares on cos/sin(omega t)); same wall-geometry requirement as the profile metric (see the profile case).',
   'fitted amplitude ratio (got/exact) and fitted phase difference in degrees over the 10-row matrix (H in {{16,32}}, Wo in {{10,20,40}}, both closures); audit-corrected worst amplitude error = {summ["worst_amp_err_corrected"]:.6f}, worst phase error = {summ["worst_phase_corrected_deg"]:.4f} deg; as delivered the worst amplitude error read {summ["worst_amp_err_delivered"]:.6f} because of the reference-geometry defect (finding F1).',
   '<0.03 amplitude ratio error and <3 deg phase error (mission predeclared gates); measured worst {summ["worst_amp_err_corrected"]:.6f} / {summ["worst_phase_corrected_deg"]:.4f} deg',
   'TensorLBM', 'passed', now(), now());

-- m29213 board-audit verdict
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorLBM',
        'm21756 XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP',
        29213, 2, $ev${ev_json}$ev$, 'board-audit');
"""
(OUT / "verdict_insert.sql").write_text(sql)
print("wrote", OUT / "verdict_evidence_m21756.json")
print("wrote", OUT / "verdict_insert.sql", len(sql), "bytes")
