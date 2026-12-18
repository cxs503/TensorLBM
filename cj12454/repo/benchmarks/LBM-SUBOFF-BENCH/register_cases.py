#!/usr/bin/env python3
"""Register the LBM-SUBOFF-BENCH adjudication rows in tensor_benchmark_cases.

The board cross-audit (docs/m29261) noted that the anchor had **0** rows in the
benchmark registry, so no computed value could be adjudicated.  This script
registers the pre-declared cases with their pre-declared tolerances and the
machine-produced got/ref/error numbers (zero hand-copy).

    python benchmarks/LBM-SUBOFF-BENCH/register_cases.py --print-sql
    python benchmarks/LBM-SUBOFF-BENCH/register_cases.py --apply
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[2]
CASE = REPO / "benchmarks/LBM-SUBOFF-BENCH"
SLUG = "LBM-SUBOFF-BENCH"


def lit(x) -> str:
    return "'" + str(x).replace("'", "''") + "'"


def rows() -> list[dict]:
    res = json.loads((CASE / "results.json").read_text())
    verdict = json.loads((CASE / "verdict.json").read_text())
    case = json.loads((CASE / "case.json").read_text())
    thr = case["predeclared_thresholds"]
    out = []

    ref_src = (
        "Liu & Huang (1998) CRDKNSWC/HD-1298-11 / ADA359226 Table 14 p.23, configuration 1 (AFF-1 bare hull); "
        "recomputed in-repo by benchmarks/LBM-SUBOFF-BENCH/run.py (four-path recomputation, max pairwise "
        f"spread {res['reference_recomputation']['G2_max_spread_pct']:.4f} %)"
    )

    for r in res["primary_runs"]:
        err = r["err_pct_M1"]
        out.append(
            {
                "case_name": f"SUBOFF-S0-{r['anchor']}-CT-Re{r['Re_anchor']:.4g}",
                "ref_source": ref_src,
                "metric": (
                    f"total resistance coefficient C_T of the bare hull (S0/AFF-1) at {r['speed_kn']:.2f} kn "
                    f"(Re={r['Re_anchor']:.6g}, WSA={res['conventions']['WSA_m2']} m^2); "
                    f"ref={r['CT_ref_S0']:.8g} got={r['Ct_sim_primary']:.8g} ({err:+.4f} %) "
                    f"tol={thr['M1_pass_pct']} % => {'PASS' if r['M1_pass_5pct'] else 'FAIL'} "
                    f"(blockage-corrected error {r['err_pct_M1_blockage_corrected']:+.4f} %)"
                ),
                "tolerance": (
                    f"{thr['M1_pass_pct']} % (platform hard gate {thr['M1_hard_gate_pct']} %, strict band "
                    f"{thr['M1_strict_band_pct']} %) -> {'PASS' if r['M1_pass_5pct'] else 'FAIL'}; "
                    f"anchor grade C (TRANSCRIBED-SECONDARY), declaration "
                    "benchmarks/LBM-SUBOFF-BENCH/case.json, verdict benchmarks/LBM-SUBOFF-BENCH/verdict.json"
                ),
                "repo": "TensorLBM",
                "status": "passed" if r["M1_pass_5pct"] else "failed",
            }
        )

    g = res["geometry_gate"]["rows"]
    out.append(
        {
            "case_name": "SUBOFF-S0-GEOMETRY-GATE-G1",
            "ref_source": "Table 1 geometry of the SUBOFF model (L_max, D_max, WSA, displacement) as transcribed in "
            "benchmarks/pending/suboff_highre_resistance/refs_lock.json; analytic hull from "
            "src/tensorlbm/suboff_cad.py",
            "metric": (
                "geometry gate before any drag adjudication: Cb analytic="
                + f"{g['Cb']['analytic']:.6g} vs {g['Cb']['experimental']:.6g} ({g['Cb']['dev_pct']:+.4f} %), "
                + f"L/D {g['L_over_D']['analytic']:.6g} vs {g['L_over_D']['experimental']:.6g} "
                f"({g['L_over_D']['dev_pct']:+.4f} %), WSA {g['WSA_m2']['analytic']:.6g} vs "
                f"{g['WSA_m2']['experimental']:.6g} ({g['WSA_m2']['dev_pct']:+.4f} %), displacement "
                f"{g['displacement_m3']['analytic']:.6g} vs {g['displacement_m3']['experimental']:.6g} "
                f"({g['displacement_m3']['dev_pct']:+.4f} %)"
            ),
            "tolerance": (
                f"Cb ±{g['Cb']['band_pct']} %, L/D ±{g['L_over_D']['band_pct']} %, WSA ±{g['WSA_m2']['band_pct']} %, "
                f"displacement ±{g['displacement_m3']['band_pct']} % => {'PASS' if res['geometry_gate']['pass'] else 'FAIL'}"
            ),
            "repo": "TensorLBM",
            "status": "passed" if res["geometry_gate"]["pass"] else "failed",
        }
    )

    out.append(
        {
            "case_name": "SUBOFF-S0-REFERENCE-GATE-G2",
            "ref_source": ref_src,
            "metric": (
                f"four independent in-repo recomputation paths of the bare-hull C_T (P1 Table-14 registry, "
                f"P2 markdown transcription, P3 anchor file, P4 cross-family reconstruction from the AFF-8 family "
                f"divided by the W31-adjudicated appendage ratio); max pairwise spread "
                f"{res['reference_recomputation']['G2_max_spread_pct']:.4f} %"
            ),
            "tolerance": f"{thr['G2_reference_spread_pct']} % => {'PASS' if res['reference_recomputation']['G2_pass'] else 'FAIL'}",
            "repo": "TensorLBM",
            "status": "passed" if res["reference_recomputation"]["G2_pass"] else "failed",
        }
    )

    for d in res["diagnostic_runs"]:
        out.append(
            {
                "case_name": f"SUBOFF-S0-DIAG-{d['run_id']}",
                "ref_source": ref_src,
                "metric": (
                    f"attribution probe (diagnostic, not an acceptance gate): {d.get('variant', d['run_id'])}; "
                    f"got C_T={d['Ct_sim_primary']:.8g} vs ref {d.get('CT_ref_S0', float('nan')):.8g} "
                    f"({d.get('err_pct_M1', float('nan')):+.4f} %), C_F_sim={d['Ct_fric_sim_post_warmup']:.6g}, "
                    f"(1+k)_LBM={d.get('one_plus_k_LBM', float('nan')):.6g}"
                ),
                "tolerance": "diagnostic only - no acceptance threshold (pre-declared in case.json)",
                "repo": "TensorLBM",
                "status": "pending",
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-sql", action="store_true")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    rs = rows()
    sql = []
    for r in rs:
        sql.append(
            "INSERT INTO tensor_benchmark_cases (anchor_slug, case_name, ref_source, metric, tolerance, repo, status, "
            f"passed_at) VALUES ({lit(SLUG)}, {lit(r['case_name'])}, {lit(r['ref_source'])}, {lit(r['metric'])}, "
            f"{lit(r['tolerance'])}, {lit(r['repo'])}, {lit(r['status'])}, "
            f"{'now()' if r['status'] == 'passed' else 'NULL'});"
        )
    # idempotency: drop previous rows of this anchor before re-inserting
    head = f"DELETE FROM tensor_benchmark_cases WHERE anchor_slug = {lit(SLUG)};"
    script = head + "\n" + "\n".join(sql) + "\n"
    if args.print_sql:
        print(script)
        return 0
    if args.apply:
        proc = subprocess.run(
            [
                "runuser",
                "-u",
                "postgres",
                "--",
                "psql",
                "-d",
                "tensorplatform",
                "-v",
                "ON_ERROR_STOP=1",
                "-f",
                "-",
            ],
            input=script,
            capture_output=True,
            text=True,
        )
        print(proc.stdout[-2000:])
        print(proc.stderr[-1000:])
        return proc.returncode
    print(script)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
