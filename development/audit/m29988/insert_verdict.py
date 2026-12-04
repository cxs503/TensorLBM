#!/usr/bin/env python3
"""m29988 board-audit: insert L4 verdict for m29970 CASE-MCMP-LAPLACE."""
import json, subprocess

evidence = {
    "impl_files": [
        "src/tensorlbm/mcmp_verification.py:255 (simulate_static_droplet), :472 (measure_laplace), :577 (estimate_coexistence)",
        "src/tensorlbm/scmc_pressure_tensor.py:101 (scmc_pressure_tensor), :281 (sigma_eos_flat), :202 (simulate_flat_interface)",
        "benchmarks/case_pool/mcmp_laplace/run_case.py:735 (main), :414 (build)"
    ],
    "entry": "benchmarks/case_pool/mcmp_laplace/run_case.py:735 (main)",
    "run_artifacts": [
        "benchmarks/case_pool/mcmp_laplace/artifacts/summary.json",
        "benchmarks/case_pool/mcmp_laplace/artifacts/hero_fields.npz",
        "benchmarks/case_pool/mcmp_laplace/artifacts/hero_profile.json",
        "benchmarks/case_pool/mcmp_laplace/artifacts/round3_closed_virial.json"
    ],
    "tests": [
        "tests/benchmarks/test_case_mcmp_laplace_report.py",
        "tests/test_mcmp_laplace_anchor_gate.py",
        "tests/test_scmc_closed_virial.py"
    ],
    "integration_callers": [
        "src/tensorlbm/mcmp_verification.py (library solver: simulate_static_droplet/measure_laplace/estimate_coexistence)",
        "benchmarks/case_pool/run_pool.py:55 (run_case driver imports case_pool.<case>.run_case)"
    ],
    "benchmark": {
        "tolerance_pct": 5.0,
        "ref_source": "Delta p = sigma / R (Laplace 解析律, 2D 圆滴/圆柱界面); tensor_case_pool id=16 case_code=MCMP-LAPLACE tol_policy=<5%",
        "primary_rows": 15,
        "primary_pass": True,
        "max_rel_err_law_pct": 2.539,
        "absolute_anchor_rows": 12,
        "absolute_anchor_pass": False,
        "absolute_anchor_rel_err_pct": "-68~-69",
        "note": "honest negative: absolute sigma anchor (EOS/KB) fails 0/12; Laplace radius-independence passes all <5%"
    },
    "repro_cmd": "python benchmarks/case_pool/mcmp_laplace/run_case.py --jobs 8 && python benchmarks/case_pool/mcmp_laplace/make_report.py",
    "external_anchor": "benchmarks/problems.md:59 (B23 Laplace 定律 Δp=σ/R 解析)"
}

ev = json.dumps(evidence, ensure_ascii=False).replace("'", "''")
sql = (
    "INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) "
    "VALUES ('TensorLBM', 'm29970 CASE-MCMP-LAPLACE', 29988, 4, '" + ev + "', 'board-audit') "
    "ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET "
    "mission_id=EXCLUDED.mission_id, level=EXCLUDED.level, evidence=EXCLUDED.evidence, "
    "gate_state='pending', gate_level=NULL, gate_note=NULL "
    "RETURNING id, repo, scope, mission_id, level, verdict_by, gate_state;"
)
r = subprocess.run(["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform",
                    "-tA", "-c", sql], capture_output=True, text=True)
print("STDOUT:", r.stdout)
print("STDERR:", r.stderr)
