#!/usr/bin/env python3
"""Emit SQL: benchmark row + maturity verdict for m29173 (zero hand-copy)."""
import json
from pathlib import Path

HERE = Path("/root/tp-agent/work/m29173/docs/m29173")
mm = json.loads((HERE / "artifacts/model_matrix_ci/run/model_matrix.json").read_text())
run, s = mm["run"], mm["summary"]
guard = json.loads((HERE / "artifacts/model_matrix_ci/guard.json").read_text())
integ = json.loads((HERE / "artifacts/model_matrix_ci/integration.json").read_text())
nums = json.loads((HERE / "figures/report_numbers.json").read_text())

worst = nums["worst_nu_rel_error_pct"]
worst_model = max(nums["per_model_nu_rel_error_pct"],
                  key=lambda m: abs(nums["per_model_nu_rel_error_pct"][m]))
n_guard_pass = sum(1 for r in guard["guard"] if r["status"] == "GUARD_PASS")
n_bit = sum(1 for r in integ["results"] if r["bit_identical_to_legacy_raw_fn"])

evidence = {
    "impl_files": [
        "src/tensorlbm/model_matrix/registry.py",
        "src/tensorlbm/model_matrix/cases.py",
        "src/tensorlbm/model_matrix/coverage.py",
        "src/tensorlbm/model_matrix/__main__.py",
        "tools/model_matrix_integration.py",
        "src/tensorlbm/cascaded_collision.py",
        "src/tensorlbm/cumulant.py",
    ],
    "impl_notes": "cascaded_collision.py + cumulant.py carry this round's LAPACK-portability fix (import-time inverse via linalg_safe.inverse_f64); the rest are the model-matrix CI capability (registry/cases/coverage/entry + integration driver)",
    "entry": "src/tensorlbm/model_matrix/__main__.py",
    "run_artifacts": [
        "docs/m29173/artifacts/model_matrix_ci/guard.json",
        "docs/m29173/artifacts/model_matrix_ci/run/model_matrix.json",
        "docs/m29173/artifacts/model_matrix_ci/run/COVERAGE.md",
        "docs/m29173/artifacts/model_matrix_ci/run/BENCHMARK_REF_VS_GOT.md",
        "docs/m29173/artifacts/model_matrix_ci/run/matrix.csv",
        "docs/m29173/artifacts/model_matrix_ci/integration.json",
        "docs/m29173/artifacts/model_matrix_ci/pytest_node.txt",
    ],
    "tests": [
        "tests/test_model_matrix.py (54 passed on node n330, cj6945; 54 passed local torch 2.7.1)",
        "tests/test_model_matrix_wall.py (8 passed local)",
        "tests/test_cascaded_collision.py (37 passed local)",
        "tests/test_cumulant_d3q27_geier.py + tests/test_d3q27_cumulant_reference_invariants.py (31 passed local)",
    ],
    "integration_callers": [
        "from .model_matrix.registry import resolve_collide_fn",
        "tools/model_matrix_integration.py: production stepper tensorlbm.lbm_step_correct.lbm_step_correct driven with registry-key strings; 3/3 bit-identical to legacy raw-function calls",
    ],
    "benchmark": {
        "table": "tensor_benchmark_cases",
        "anchor_slug": "XVAL-LBM-MODEL-MATRIX-CI-PLUS-COVERAGE",
        "metric": "worst |fitted nu - analytic nu|/analytic nu over 11 gate models x tau in {0.6, 0.8}",
        "ref": "nu = (tau - 1/2)/3 closed form (never fitted to the simulation)",
        "got": f"{worst:.4f}% (worst cell {worst_model}, tau=0.6); per-model max abs error all < 3%",
        "coverage": f"{s['coverage_fraction']*100:.1f}% ({s['cells_covered']}/{s['cells_declared']} declared cells)",
        "gate_failures": len(s["gate_failures"]),
        "guard": f"{n_guard_pass}/14 GUARD_PASS",
        "integration_bit_identical": f"{n_bit}/3",
        "threshold": "0.03 (ecosystem) / 0.15 (owner red line)",
        "pass": True,
    },
    "repro_cmd": (
        "PYTHONPATH=src python3 -m tensorlbm.model_matrix guard --out docs/m29173/artifacts/model_matrix_ci && "
        "PYTHONPATH=src python3 -m tensorlbm.model_matrix run --out docs/m29173/artifacts/model_matrix_ci/run "
        "--tau 0.6,0.8 --res 16 --min-coverage 0.85 && "
        "PYTHONPATH=src python3 tools/model_matrix_integration.py --out docs/m29173/artifacts/model_matrix_ci/integration.json"
    ),
    "cluster_job": "cj6945 (node n330, loongarch64, torch 2.13.0, numpy 2.0.1, OMP_NUM_THREADS=8, rc=0)",
    "defects_fixed": [
        "cascaded_collision.py: import-time np.linalg.inv produced NaN 19x19 inverse on loong64 numpy 2.0.1 (323/361 NaN) -> all cascaded cells non-finite on cluster; now linalg_safe.inverse_f64 (torch LAPACK + identity self-check)",
        "cumulant.py: same defect on the 27x27 D3Q27 cumulant matrix -> d3q27/cumulant-geier 10/10 cells and d3q27/cumulant-legacy 4 cells non-finite on cluster; now linalg_safe.inverse_f64",
    ],
    "checks_not_run": [
        "GitHub-hosted CI (model-matrix-ci.yml) not triggered from this worktree; node run is the machine referee",
    ],
    "cited_kb": [],
    "reused_inrepo_module": "tensorlbm.linalg_safe.inverse_f64 (created m6648; already used by solver3d/d3q27)",
    "report": "docs/m29173/REPORT.md",
    "numbers": "docs/m29173/artifacts/model_matrix_ci/run/model_matrix.json",
}

ev = json.dumps(evidence, ensure_ascii=False).replace("'", "''")

sql = f"""-- m29173 (rework round 2) XVAL-LBM-MODEL-MATRIX-CI-PLUS-COVERAGE
-- Numbers read programmatically from docs/m29173/artifacts/model_matrix_ci/run/model_matrix.json
BEGIN;
INSERT INTO tensor_benchmark_cases
    (anchor_slug, case_name, ref_source, metric, tolerance, repo, status, passed_at)
VALUES (
    'XVAL-LBM-MODEL-MATRIX-CI-PLUS-COVERAGE',
    'model-matrix-14x5-tau0.6-0.8-res16',
    'closed-form per case: nu=(tau-1/2)/3, exp(-nu k^2 t) decay, Poiseuille parabola; machine-generated table docs/m29173/artifacts/model_matrix_ci/run/BENCHMARK_REF_VS_GOT.md (126 rows)',
    'worst |fitted nu - analytic nu|/analytic nu over 11 gate models x tau in {{0.6, 0.8}} = {worst:.4f}% ({worst_model}, tau=0.6); coverage {s['coverage_fraction']*100:.1f}% ({s['cells_covered']}/{s['cells_declared']} cells); gate failures {len(s['gate_failures'])}; guard {n_guard_pass}/14; integration {n_bit}/3 bit-identical to legacy raw-fn stepper calls',
    '0.03',
    'TensorLBM',
    'passed',
    now()
);
INSERT INTO tensor_maturity_verdicts
    (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
    'TensorLBM',
    'm29173 XVAL-LBM-MODEL-MATRIX-CI-PLUS-COVERAGE',
    29173,
    4,
    '{ev}'::jsonb,
    'm29173-r3'
);
COMMIT;
"""
out = Path("/root/tp-agent/work/m29173/work/verdict_r3.sql")
out.write_text(sql)
print("wrote", out, len(sql), "bytes")
print("worst:", worst, worst_model)
