#!/usr/bin/env python3
"""Board-audit verdict for m29601 (CASE-LBM-SQUARE-CYL-NORBERG, TensorLBM).

Independence: this auditor (m29647) never touched m29601's implementation.
Every number below was recomputed by this audit from m29601's on-disk artifacts
and from the sole-judge table tensor_benchmark_cases.

Level: L3 (system integration). L4 REFUSED.

Why L4 is refused (the benchmark's judgement criteria are the sole judge):
  * tensor_benchmark_cases id=34 (anchor CASE-LBM-SQUARE-CYL-NORBERG) defines
    the OFFICIAL case as square_cylinder_re100_free_stream_vortex_shedding:
    Re=100, free-stream, blockage 2.5%, 40D domain; refs Cd_ref=1.48,
    St_ref=0.147 (arXiv 2411.03124v4 Tab.1, 2309.09197 Tab.2, 2308.08085v3
    Tab.7/8, 2404.12123, 2405.12834); tolerance |Cd err|<=3% AND |St err|<=3%;
    status=pending (passed_at NULL).
  * m29601 did NOT run that case. It ran Re=200, blockage 5% (1/20), 24D x 20D
    domain, scored against Norberg 1993 refs (St 0.13, Cd 1.5) at 8%/10% tol.
    A different physical case under the same anchor slug.
  * Even comparing m29601's got values to the TABLE refs:
      St 0.1551 vs 0.147 -> 5.51% > 3%  FAIL
      Cd 1.5204 vs 1.48  -> 2.73% < 3%  PASS
    And against m29601's own Norberg refs:
      St 0.1551 vs 0.13  -> 19.31% > 8%  FAIL
      Cd 1.5204 vs 1.5   -> 1.36%  < 10% PASS
    St fails under BOTH reference sets -> benchmark not verified.
  * The Norberg 1993 refs m29601 used are provenance WITHHELD (closed full
    text, secondary transcription), not machine-verified.

Why L3 is granted:
  * L2: real non-placeholder code (run_case.py/reduce.py/make_report.py),
    a working CLI entry (run_case.py --help RC=0), and real run artifacts
    (result_D20.json, field_D20.npz, series_D20.npz, 4 figs).
  * L3: integrated into the platform-side case-pool driver
    (benchmarks/case_pool/run_pool.py discover() finds square_cyl_norberg;
    asserted by tests/test_square_cyl_norberg.py::test_pool_driver_discovers_case).

Evidence pointers are ABSOLUTE paths into the audited worktree
/root/tp-agent/work/m29601 (canonical deliverable location) so the
maturity_gate files_exist/impl_real re-checks resolve them.

Idempotent: one row per (repo, scope, verdict_by) -> ON CONFLICT update.
Run: python3 docs/m29647/insert_verdict_m29601.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

DSN = dict(
    host="127.0.0.1", port="5432", dbname="tensorplatform", user="foundation",
    password="uGTN-KwuQv_7l8Tw0MMWUx_kf-nF2Rzz")
REPO = "TensorLBM"
SCOPE = "m29601 CASE-LBM-SQUARE-CYL-NORBERG"
MISSION = 29647
BY = "board-audit"
LEVEL = 3
SUBJ = "/root/tp-agent/work/m29601"

EVIDENCE = {
    "impl_files": [
        f"{SUBJ}/benchmarks/case_pool/square_cyl_norberg/run_case.py",
        f"{SUBJ}/benchmarks/case_pool/square_cyl_norberg/reduce.py",
        f"{SUBJ}/benchmarks/case_pool/square_cyl_norberg/make_report.py",
        f"{SUBJ}/benchmarks/case_pool/square_cyl_norberg/__init__.py",
    ],
    "entry": f"{SUBJ}/benchmarks/case_pool/square_cyl_norberg/run_case.py",
    "run_artifacts": [
        f"{SUBJ}/runs/square_cyl_norberg/result_D20.json",
        f"{SUBJ}/runs/square_cyl_norberg/field_D20.npz",
        f"{SUBJ}/runs/square_cyl_norberg/series_D20.npz",
        f"{SUBJ}/runs/square_cyl_norberg/fig1_vorticity.png",
        f"{SUBJ}/runs/square_cyl_norberg/fig2_forces.png",
        f"{SUBJ}/runs/square_cyl_norberg/fig3_spectrum.png",
        f"{SUBJ}/runs/square_cyl_norberg/fig4_ref_vs_got.png",
    ],
    "tests": [
        "tests/test_square_cyl_norberg.py::test_square_mask_geometry",
        "tests/test_square_cyl_norberg.py::test_strouhal_synthetic_recovery",
        "tests/test_square_cyl_norberg.py::test_refs_match_ledger_anchor",
        "tests/test_square_cyl_norberg.py::test_smoke_run_finite_and_forcing",
        "tests/test_square_cyl_norberg.py::test_pool_driver_discovers_case",
    ],
    "integration_callers": [
        "run_pool.py",
        "benchmarks/case_pool/run_pool.py discover() finds square_cyl_norberg "
        "(asserted by tests/test_square_cyl_norberg.py::test_pool_driver_discovers_case)",
    ],
    "benchmark": {
        "sole_judge_row": "tensor_benchmark_cases id=34 (status=pending, passed_at NULL)",
        "table_case": "square_cylinder_re100_free_stream_vortex_shedding (Re=100, free-stream, blockage 2.5%, 40D)",
        "table_refs": {"cd": 1.48, "st": 0.147},
        "table_tol_pct": {"cd": 3.0, "st": 3.0},
        "m29601_case": "Re=200, blockage 5% (1/20), 24D x 20D domain (DIFFERENT case than table row)",
        "m29601_refs": {"cd": 1.5, "st": 0.13, "provenance": "WITHHELD (Norberg 1993 closed, secondary)"},
        "got": {"cd": 1.5204, "st": 0.1551},
        "err_vs_table": {"cd_pct": 2.73, "st_pct": 5.51, "cd_pass": True, "st_pass": False},
        "err_vs_norberg": {"cd_pct": 1.36, "st_pct": 19.31, "cd_pass": True, "st_pass": False},
        "verdict": "St FAILS under both reference sets -> benchmark NOT verified -> L4 refused",
    },
    "repro_cmd": "PYTHONPATH=src python3 benchmarks/case_pool/square_cyl_norberg/run_case.py --D 20 --steps 20000 --threads 8 --out runs/square_cyl_norberg",
    "external_anchor": {
        "norberg1993": "DOI:10.1016/0167-6105(93)90014-f (WITHHELD, secondary transcription)",
        "table_refs": "arXiv 2411.03124v4 Tab.1, 2309.09197 Tab.2, 2308.08085v3 Tab.7/8, 2404.12123, 2405.12834",
    },
    "l4_refused_reason": (
        "m29601 ran Re=200/blockage-5% (Norberg refs, WITHHELD), not the table's "
        "official Re=100 free-stream case; St err 5.51%>3% vs table refs and "
        "19.31%>8% vs Norberg refs -> benchmark not passed (sole judge)."),
}


def psql(sql: str) -> str:
    env = dict(os.environ, PGPASSWORD=DSN["password"])
    out = subprocess.run(
        ["psql", "-h", DSN["host"], "-p", DSN["port"], "-U", DSN["user"],
         "-d", DSN["dbname"], "-At", "-c", sql],
        capture_output=True, text=True, env=env, check=True)
    return out.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ev = json.dumps(EVIDENCE, ensure_ascii=False).replace("'", "''")
    sql = (
        "INSERT INTO tensor_maturity_verdicts "
        "(repo, scope, mission_id, level, evidence, verdict_by) "
        f"VALUES ('{REPO}', '{SCOPE}', {MISSION}, {LEVEL}, '{ev}', '{BY}') "
        "ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET "
        "mission_id = EXCLUDED.mission_id, level = EXCLUDED.level, "
        "evidence = EXCLUDED.evidence;"
    )
    if args.dry_run:
        print(sql)
        return
    psql(sql)
    row = psql(
        "SELECT id, level, gate_state FROM tensor_maturity_verdicts "
        f"WHERE repo='{REPO}' AND scope='{SCOPE}' AND verdict_by='{BY}';")
    print("INSERTED/UPDATED:", row)


if __name__ == "__main__":
    main()
