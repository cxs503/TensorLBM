#!/usr/bin/env python3
"""m29205 audit: insert maturity verdict for m21235 (XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND, R4)."""
import json
import subprocess

evidence = {
    "impl_files": [
        "src/tensorlbm/step_hooks.py (m21235 solid-limit fix, +41/-11, commit f5c72a87c; eps_s==1 switches reflection base to pre-collision so the solid limit is bit-wise the binary layer)",
        "benchmarks/xval_per_step_hook_mask_blend/run_r4_moving.py (492-line R4 benchmark driver, commit f5c72a87c)",
        "benchmarks/xval_per_step_hook_mask_blend/predeclared_r4_moving.json (predeclared spec, frozen_before_measurement=true, frozen_at_utc 2026-11-15T02:40:00Z, 4 arms, 6 predictions P1-P6, thresholds 3% internal / 15% owner ceiling)",
        "tests/test_moving_subcell_wall.py (148 lines, 5 tests, commit f5c72a87c)",
        "_scratch/probe2.py, _scratch/probe3.py, _scratch/probe_moving_subcell.py (probe scripts, commit f5c72a87c)"
    ],
    "entry": "benchmarks/xval_per_step_hook_mask_blend/run_r4_moving.py (main() drives 3 arms x 4 eps_s x 2 ny + tau sensitivity + limit check + hook cases against the closed-form Couette u(y)=U(y_t-y)/H)",
    "run_artifacts": [
        "artifacts/xval_moving_subcell_wall/table.csv (30 rows: arm,ny,nx,tau,eps_s,y_b,H,steps,profile_l2_pct,max_err_pct,u_wall_recovered,offset_err_dx,mass_rel_drift,finite; in main via f5c72a87c)",
        "artifacts/xval_moving_subcell_wall/profiles.npz (11018 bytes; in main via f5c72a87c)",
        "MISSING: artifacts/xval_moving_subcell_wall/result.json (runner crashed at finalization: matplotlib absent + numpy scalar serialization, per mission result)",
        "MISSING: artifacts/xval_moving_subcell_wall/figures/*.png (same crash)",
        "MISSING: docs/XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND-R4-MOVING-SUBCELL-WALL.md (listed in predeclared deliverables; NOT in main; the merged step_hooks.py docstring references it -> dangling reference)"
    ],
    "tests": [
        "tests/test_moving_subcell_wall.py re-run by this audit on main @ 389e2a863: 1 failed, 4 passed",
        "FAILED test_per_step_hook_drives_a_sub_cell_wall (tests/test_moving_subcell_wall.py:82): bitwise hook-equivalence, observed max|diff| = 3.824755963333093e-10 vs tolerance 1e-12*U = 2e-14 (~1.9e4 x over)",
        "PASSED: solid-limit bitwise tests (moving+stationary, eps_s=1) and the pinned-limitation test (underdrive for eps_s<1)",
        "mission's own result admits 'tests/test_moving_subcell_wall.py 未跑' - the delivered suite was never executed by the author"
    ],
    "integration_callers": [
        "src/tensorlbm/step_hooks.py is library production code (partial_cell_layer path used by the solver); merged to main via PR #2449 and PR #2651 (commit f5c72a87c 'm21235: matured mission deliverables')",
        "benchmarks/xval_per_step_hook_mask_blend/ is part of the repo benchmark suite (siblings run_xval.py, run_r3_fractional.py, predeclared.json)"
    ],
    "benchmark": {
        "registered_referee_row": "ABSENT - SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND' returns 0 rows",
        "feature_ledger_acceptance": "<15% (owner precision standard)",
        "got_vs_ref": [
            "nt_post (library default) eps_s=0.25: profile_l2_pct = 48.136 (ny=16) / 48.149 (ny=24) vs analytic Couette -> FAIL, 3.2x the 15% owner ceiling",
            "nt_post eps_s=0.5: 7.597 (ny=16) / 7.504 (ny=24) -> under 15% ceiling but over the 3% internal target",
            "nt_post eps_s=0.75: 19.598 (ny=16) / 20.089 (ny=24) -> FAIL, over the 15% owner ceiling",
            "nt_post eps_s=1.0: 0.00015% (ny=16) / 0.00030% (ny=24) -> solid limit bit-wise (P3 holds after the fix)",
            "nt_pre eps_s=0.25: 54.086 / 54.221 -> worst arm; naive_eps eps_s=0.25: 14.949 / 15.967 -> also over ceiling at ny=24",
            "u_wall_recovered for nt_post at eps_s=0.25: 0.519 (wall velocity only half recovered) - the NT momentum term 6 w_i (c_i.u_w) scaled by B underdrives the wall for small eps_s"
        ],
        "verdict": "FAIL vs feature_ledger acceptance (<15%): the moving sub-cell wall (anchor subject) is severely inaccurate for eps_s in {0.25, 0.75}; the mission's own headline reports this honestly (nt_post L2 = 48.15)"
    },
    "repro_cmd": "python benchmarks/xval_per_step_hook_mask_blend/run_r4_moving.py (driver in main; mission's own cluster runs cj3301/cj3304 produced table.csv/profiles.npz but crashed writing result.json; this audit did NOT re-run the full scan - heavy multi-hour job, marked not_run)",
    "external_anchor": "closed-form plane Couette u(y) = U (y_t - y) / H with the bottom wall moving at U=0.02, Ma=0.034641, tau=0.8 (internal analytic reference, same convention as R1-R3; no external literature anchor needed for this geometry)",
    "level_rationale": "L3. The core deliverable is an R4 benchmark verification (predeclared frozen spec + 492-line driver + 30-row measurement table + profiles + error analysis vs analytic Couette) - L4-class work - plus a real solid-limit fix integrated into the library boundary layer (step_hooks.py, merged via PR #2449/#2651). NOT L4: the acceptance triple is incomplete - no tensor_benchmark_cases referee row, no tensor_reports row for mission 21235, result.json/figures/R4 docs missing (runner crashed at finalization), and the delivered regression suite is RED on main (1/5 failing, never run by the author). NOT L2: the fix is integrated into production library code and the benchmark is wired into the repo suite with a frozen predeclared spec, beyond a standalone script. Level = functional substance, not report size.",
    "gate_reasoning": "machine gate should land on level 3: impl_files/entry/run_artifacts/tests/integration_callers/benchmark/repro_cmd are populated with real re-verified pointers, but the referee row is absent, the platform report is absent, two of six predeclared deliverables are missing, and the delivered test suite fails 1/5 on main - L4 cannot be granted.",
    "findings": [
        "F1 (blocking): benchmark FAILs the owner 15% ceiling - nt_post L2 = 48.14/48.15% (eps_s=0.25), 19.60/20.09% (eps_s=0.75); u_wall_recovered = 0.519 at eps_s=0.25. Real library defect: NT momentum term scaled by B underdrives the moving sub-cell wall for small eps_s.",
        "F2 (blocking): tests/test_moving_subcell_wall.py is red on main - test_per_step_hook_drives_a_sub_cell_wall fails (3.82e-10 vs tol 2e-14 at line 82); author never ran the suite.",
        "F3 (blocking): acceptance triple incomplete - no tensor_benchmark_cases row, no tensor_reports row (mission_id=21235), result.json + figures + R4 docs missing; merged step_hooks.py docstring dangles a reference to the missing R4 docs file.",
        "F4 (process): fail_stage=budget_exhausted+forced_finish; auto-approved with server_quality_audit gate_valid=false; author's own result admits tests not run, reports not published, git commit not done (platform later committed via f5c72a87c)."
    ],
    "remediation_for_L4": [
        "fix or justify the failing bitwise hook-equivalence test (3.8e-10 vs 2e-14) and re-run the full suite green",
        "complete the predeclared deliverables: result.json, figures/*.png, docs/XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND-R4-MOVING-SUBCELL-WALL.md (fix the dangling docstring reference), publish the platform report, register the tensor_benchmark_cases referee row",
        "address the measured defect: either fix the NT momentum scaling for the moving sub-cell wall (target <15% owner ceiling, <3% internal) or pin the limitation with an xfail and a follow-up mission"
    ],
    "audited_delivery": {
        "mission_id": 21235,
        "status": "succeeded (auto-approved; fail_stage=budget_exhausted+forced_finish)",
        "merged_to_main": True,
        "merged_via": "PR #2449 + PR #2651, commit f5c72a87c 'm21235: matured mission deliverables'",
        "worktree": "/root/tp-agent/work/m21235 (recycled by platform pruner; evidence rebuilt from main @ 389e2a863 + mission result JSON)",
        "platform_report": "ABSENT (no tensor_reports row for mission_id=21235)"
    }
}

ev_json = json.dumps(evidence, ensure_ascii=False)
sql = (
    "INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) "
    "VALUES ('TensorLBM', 'm21235 XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND', 29205, 3, "
    + "'" + ev_json.replace("'", "''") + "'"
    + ", 'board-audit') RETURNING id, level, gate_state, gate_level, gate_note"
)
out = subprocess.run(
    ["psql", "-U", "postgres", "-d", "tensorplatform", "-v", "ON_ERROR_STOP=1", "-c", sql],
    capture_output=True, text=True)
print("STDOUT:", out.stdout)
print("STDERR:", out.stderr)
print("rc:", out.returncode)
