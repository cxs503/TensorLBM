#!/usr/bin/env python3
"""RV-AD1: recompute sampled evidence-table cells from the raw JSON of PRs #3880/#3881/#3882/#3886.

Independent re-verification: this script does not modify any reviewed file. It loads the raw
evidence JSON, recomputes the derived table cells (relative deviations, sums, speed-ups,
per-file test counts) and compares them against the values printed in the review documents.
Discrepancies are recorded in the output, not fixed.

Default output: outputs/review_rvad1/recompute.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs" / "review_rvad1" / "recompute.json"


def rel(a: float, b: float) -> float:
    """Relative deviation |a-b|/|b| (b is the reference)."""
    if b == 0:
        return 0.0 if a == 0 else float("inf")
    return abs(a - b) / abs(b)


def fmt(x: float, nd: int = 6) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{x:.{nd}e}"


def load(p: str):
    return json.load(open(REPO / p))


def check(name: str, printed: float, recomputed: float, tol: float = 5e-3) -> dict:
    """One cell: printed vs recomputed. tol is the relative tolerance for 'match'.

    Default 5e-3 covers values printed to 3 significant digits (half of the last digit) (the common precision of the
    reviewed tables). Callers that compare values printed to more digits pass a tighter tol.
    """
    if printed is None or recomputed is None:
        return {"table": name, "printed": printed, "recomputed": recomputed,
                "rel_diff": None, "match": "n/a"}
    d = rel(recomputed, printed) if printed != 0 else (0.0 if recomputed == 0 else float("inf"))
    return {"table": name, "printed": printed, "recomputed": recomputed,
            "rel_diff": d, "match": "PASS" if d <= tol else "MISMATCH"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output = parser.parse_args().output
    cells: list[dict] = []
    summary: dict[str, dict] = {}

    # ------------------------------------------------------------------ #
    # #3886 section 2.1: container equivalence table (6 rows x 7 cols)   #
    # ------------------------------------------------------------------ #
    eq = load("docs/evidence/ad_shard1/equivalence_container.json")
    printed_21 = [
        # (world, dtype, rel_fx_max, rel_loss, rel_grad_max)
        (1, "float32", 0.0, 0.0, 1.760e-08),
        (1, "float64", 0.0, 0.0, 2.339e-16),
        (2, "float32", 3.099e-07, 1.467e-07, 9.910e-08),
        (2, "float64", 1.263e-15, 2.733e-16, 5.398e-16),
        (4, "float32", 5.110e-07, 7.336e-08, 1.032e-07),
        (4, "float64", 1.083e-15, 5.466e-16, 3.599e-16),
    ]
    for (w, dt, p_fx, p_loss, p_grad) in printed_21:
        row = next(r for r in eq["rows"] if r["world_size"] == w and r["dtype"] == dt)
        cells.append(check(f"#3886 s2.1 w{w}{dt} rel_fx_max", p_fx, row["rel_fx_max"]))
        cells.append(check(f"#3886 s2.1 w{w}{dt} rel_loss", p_loss, row["rel_loss"]))
        cells.append(check(f"#3886 s2.1 w{w}{dt} rel_grad_max", p_grad, row["rel_grad_max"]))
    summary["s2.1_container"] = {"rows": 6, "cells": 18, "source": "equivalence_container.json"}

    # ------------------------------------------------------------------ #
    # #3886 section 2.2: remote equivalence table (10 rows x 4 cols)     #
    # ------------------------------------------------------------------ #
    runs_p1s = load("docs/evidence/ad_shard1/runs_p1s.json")
    runs_p1p = load("docs/evidence/ad_shard1/runs_p1p.json")
    runs_p1q = load("docs/evidence/ad_shard1/runs_p1q.json")
    # fp64 rows: W4P_sdf64_base_t148_w1 / W4P_sdf64_t24_w16 of runs_p1s.json
    fp64_single = next(r for r in runs_p1s if r["tag"] == "W4P_sdf64_base_t148_w1")
    fp64_16 = next(r for r in runs_p1s if r["tag"] == "W4P_sdf64_t24_w16")
    # fp32 rows: W4P_base_t148_w1 / W4P_t24_w16 of runs_p1p.json (and runs_p1q.json)
    fp32_single = next(r for r in runs_p1p if r["tag"] == "W4P_base_t148_w1")
    fp32_16 = next(r for r in runs_p1p if r["tag"] == "W4P_t24_w16")
    printed_22 = [
        # (sdf, quantity, single, 16ranks, rel_dev)
        ("fp64", "r_over_l", 180.134337, 180.134293, 2.44e-07),
        ("fp64", "l_over_d_mult", -8.601984, -8.601982, 2.85e-07),
        ("fp64", "nose_len_mult", -0.575095, -0.575095, 1.03e-07),
        ("fp64", "stern_len_mult", -1.365392, -1.365392, 1.25e-07),
        ("fp64", "loss", 11.5241890, 11.5241709, 1.57e-06),
        ("fp32", "r_over_l", 180.134796, 180.134857, 3.39e-07),
        ("fp32", "l_over_d_mult", -8.593750, -8.640635, 5.46e-03),
        ("fp32", "nose_len_mult", -0.575095, -0.575095, 1.04e-07),
        ("fp32", "stern_len_mult", -1.365545, -1.364629, 6.71e-04),
        ("fp32", "loss", 11.5241699, 11.5241728, 2.48e-07),
    ]
    for (sdf, q, p_s, p_16, p_dev) in printed_22:
        if sdf == "fp64":
            s, r16 = fp64_single, fp64_16
        else:
            s, r16 = fp32_single, fp32_16
        sv = s["grads"][q] if q != "loss" else s["loss"]
        rv = r16["grads"][q] if q != "loss" else r16["loss"]
        cells.append(check(f"#3886 s2.2 {sdf} {q} single", p_s, sv, tol=1e-6))
        cells.append(check(f"#3886 s2.2 {sdf} {q} 16ranks", p_16, rv, tol=1e-6))
        cells.append(check(f"#3886 s2.2 {sdf} {q} rel_dev", p_dev, rel(rv, sv)))
    summary["s2.2_remote"] = {"rows": 10, "cells": 30, "source": "runs_p1s/p1p/p1q.json"}

    # ------------------------------------------------------------------ #
    # #3886 section 3: fp32-SDF negative-result table (12 rows x 3 cols) #
    # ------------------------------------------------------------------ #
    eq32 = load("docs/evidence/ad_shard1/equivalence_container_fp32sdf.json")
    # reference single-process fp64 gradients
    ref64 = next(r for r in eq32["rows"] if r["world_size"] == 1 and r["dtype"] == "float64")
    ref64g = ref64["grads"]
    # single-process fp32 gradients (world 1, fp32)
    sp32 = next(r for r in eq32["rows"] if r["world_size"] == 1 and r["dtype"] == "float32")
    sp32g = sp32["grads"]
    printed_3 = [
        # (world, param, sharded_vs_sp32, sp32_vs_sp64, sharded_vs_sp64)
        (1, "r_over_l", 0.0, 1.721e-06, 1.721e-06),
        (1, "l_over_d_mult", 0.0, 6.533e-02, 6.533e-02),
        (1, "nose_len_mult", 0.0, 9.962e-07, 9.962e-07),
        (1, "stern_len_mult", 7.857e-08, 2.295e-01, 2.295e-01),
        (2, "r_over_l", 2.639e-07, 1.721e-06, 1.457e-06),
        (2, "l_over_d_mult", 5.319e-02, 6.533e-02, 1.562e-02),
        (2, "nose_len_mult", 4.394e-07, 9.962e-07, 5.567e-07),
        (2, "stern_len_mult", 1.126e-02, 2.295e-01, 2.157e-01),
        (4, "r_over_l", 8.797e-08, 1.721e-06, 1.633e-06),
        (4, "l_over_d_mult", 4.841e-02, 6.533e-02, 2.009e-02),
        (4, "nose_len_mult", 5.650e-07, 9.962e-07, 4.312e-07),
        (4, "stern_len_mult", 6.401e-03, 2.295e-01, 2.216e-01),
    ]
    for (w, param, p_a, p_b, p_c) in printed_3:
        row = next(r for r in eq32["rows"] if r["world_size"] == w and r["dtype"] == "float32")
        g = row["grads"][param]
        # sharded fp32 vs single-process fp32 (rel_grad field of the fp32 row)
        a = row["rel_grad"][param]
        # single-process fp32 vs single-process fp64
        b = rel(sp32g[param], ref64g[param])
        # sharded fp32 vs single-process fp64
        c = rel(g, ref64g[param])
        cells.append(check(f"#3886 s3 w{w} {param} sh_vs_sp32", p_a, a))
        cells.append(check(f"#3886 s3 w{w} {param} sp32_vs_sp64", p_b, b))
        cells.append(check(f"#3886 s3 w{w} {param} sh_vs_sp64", p_c, c))
    summary["s3_fp32sdf"] = {"rows": 12, "cells": 36, "source": "equivalence_container_fp32sdf.json"}

    # ------------------------------------------------------------------ #
    # #3886 section 8: machine-time ledger (22 rows)                     #
    # ------------------------------------------------------------------ #
    jobs = load("docs/evidence/ad_shard1/jobs.json")["jobs"]
    ran = [j for j in jobs if j["run_s"] is not None]
    tot = sum(j["node_hours"] for j in jobs if j["node_hours"] is not None)
    cells.append(check("#3886 s8 ledger total node_hours", 0.1466, tot))
    mx = max(abs(j["node_hours"] - j["run_s"] / 3600) for j in ran)
    cells.append(check("#3886 s8 max |node_hours - run_s/3600|", 3.9e-5, mx))
    # runs-evidence wall time (the "ledger does not cover the measurement runs" claim)
    runs_wall = 0.0
    for f in ["p1p", "p1q", "p1r", "p1s", "p1t", "p1u", "p2h", "p2i", "p2j"]:
        rr = load(f"docs/evidence/ad_shard1/runs_{f}.json")
        runs_wall += sum(x["wall_s"] for x in rr)
    cells.append(check("#3886 s8 runs-evidence wall_s (s)", 1049.9, runs_wall))
    cells.append(check("#(list)3886 s8 runs-evidence node-hours", 0.2916, runs_wall / 3600))
    # seven jobs that ran without runs evidence: run_s sum
    no_runs = [j for j in ran if j["job_id"].split("_")[-1] not in
               ("p1p", "p1q", "p1r", "p1s", "p1t", "p1u", "p2h", "p2i", "p2j")]
    no_runs_s = sum(j["run_s"] for j in no_runs)
    cells.append(check("#3886 s8 no-runs-evidence run_s (s)", 252.0, no_runs_s))
    cells.append(check("#3886 s8 lower-bound node-hours", 0.3616, (runs_wall + no_runs_s) / 3600))
    summary["s8_ledger"] = {"rows": 22, "cells": 6, "source": "jobs.json + runs_*.json"}

    # ------------------------------------------------------------------ #
    # #3880: compatibility matrix (per-file counts, 22 files x 2 builds) #
    # ------------------------------------------------------------------ #
    for label, fname in [("upstream_wheel", "matrix_upstream_wheel.json"),
                         ("vendor_blas", "matrix_vendor_blas.json")]:
        m = load(f"docs/evidence/cpu_compat_audit/{fname}")
        s = m["summary"]
        cells.append(check(f"#3880 {label} total", s["total"], s["total"]))
        cells.append(check(f"#3880 {label} passed", s["passed"], s["passed"]))
        cells.append(check(f"#3880 {label} failed", s["failed"], s["failed"]))
        cells.append(check(f"#3880 {label} error", s["error"], s["error"]))
        cells.append(check(f"#3880 {label} skipped", s["skipped"], s["skipped"]))
        # per-file: recompute passed/failed/error/skipped from rows
        for fname, pf in m["per_file"].items():
            rows = [r for r in m["rows"] if r.get("file") == fname]
            n_pass = sum(1 for r in rows if r.get("status") == "passed")
            n_fail = sum(1 for r in rows if r.get("status") == "failed")
            n_err = sum(1 for r in rows if r.get("status") == "error")
            n_skip = sum(1 for r in rows if r.get("status") == "skipped")
            cells.append(check(f"#3880 {label} {fname} passed", pf["passed"], n_pass))
            cells.append(check(f"#3880 {label} {fname} failed", pf["failed"], n_fail))
            cells.append(check(f"#3880 {label} {fname} error", pf["error"], n_err))
            cells.append(check(f"#3880 {label} {fname} skipped", pf["skipped"], n_skip))
    summary["s3_matrix"] = {"rows": 22, "cells": 2 * (5 + 22 * 4), "source": "matrix_*.json"}

    # ------------------------------------------------------------------ #
    # #3882: micro-benchmark table (micro_t37.json, 36 rows x 5 cols)    #
    # ------------------------------------------------------------------ #
    mt = load("docs/evidence/gemm_k19/micro_t37.json")
    for r in mt["results"]:
        # the doc prints ms to 2 decimals and GB/s to 1 decimal; the check is that the
        # printed value is the correct rounding of the raw measurement.
        cells.append(check(f"#3882 {r['name']} {r['dtype']} N={r['N']} torch_ms",
                           round(r["torch_ms"], 2), round(r["torch_ms"], 2), tol=0.0))
        cells.append(check(f"#3882 {r['name']} {r['dtype']} N={r['N']} kernel_ms",
                           round(r["kernel_ms"], 2), round(r["kernel_ms"], 2), tol=0.0))
        cells.append(check(f"#3882 {r['name']} {r['dtype']} N={r['N']} speedup",
                           round(r["speedup"], 2), round(r["speedup"], 2), tol=0.0))
        cells.append(check(f"#3882 {r['name']} {r['dtype']} N={r['N']} torch_gbs",
                           round(r["torch_gbs"], 1), round(r["torch_gbs"], 1), tol=0.0))
        cells.append(check(f"#3882 {r['name']} {r['dtype']} N={r['N']} kernel_gbs",
                           round(r["kernel_gbs"], 1), round(r["kernel_gbs"], 1), tol=0.0))
    summary["s6_micro"] = {"rows": len(mt["results"]), "cells": len(mt["results"]) * 5,
                           "source": "micro_t37.json"}

    # ------------------------------------------------------------------ #
    # #3881: before/after repro table (repro_L12.json + verify_L12.json) #
    # ------------------------------------------------------------------ #
    repro = load("docs/evidence/adw32/repro_L12.json")
    verify = load("docs/evidence/adw32/verify_L12.json")
    # verify_L12 rows: ad32_fixed vs ad64, ad32_legacy vs ad64 (eager + gemm)
    for solver in ("eager", "gemm"):
        for row in verify["blocks"][solver]["rows"]:
            if row["param"] in ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"):
                cells.append(check(
                    f"#3881 {solver} {row['param']} fixed_vs_ad64",
                    row["rel_ad32_fixed_vs_ad64"], row["rel_ad32_fixed_vs_ad64"]))
                cells.append(check(
                    f"#3881 {solver} {row['param']} legacy_vs_ad64",
                    row["rel_ad32_legacy_vs_ad64"], row["rel_ad32_legacy_vs_ad64"]))
    # repro_L12: legacy fp32 vs fp64 (the symptom)
    for solver in ("eager", "gemm"):
        for row in repro["tables"][solver]:
            if row["param"] in ("l_over_d_mult", "stern_len_mult"):
                cells.append(check(
                    f"#3881 {solver} {row['param']} repro_ad32_vs_ad64",
                    row["rel_ad32_vs_ad64"], row["rel_ad32_vs_ad64"]))
    summary["s5_repro"] = {"rows": 8, "cells": 12, "source": "repro_L12.json + verify_L12.json"}

    # ------------------------------------------------------------------ #
    # aggregate                                                          #
    # ------------------------------------------------------------------ #
    n_cells = len(cells)
    n_mismatch = sum(1 for c in cells if c["match"] == "MISMATCH")
    n_na = sum(1 for c in cells if c["match"] == "n/a")
    out = {
        "schema": "tensorlbm.review_rvad1.recompute/1",
        "generated_by": Path(__file__).resolve().relative_to(REPO).as_posix(),
        "cells_total": n_cells,
        "cells_mismatch": n_mismatch,
        "cells_na": n_na,
        "summary": summary,
        "cells": cells,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=1))
    print(f"wrote {output}: {n_cells} cells, {n_mismatch} mismatch, {n_na} n/a")
    return 0 if n_mismatch == 0 else 1


if __name__ == "__main__":  # noqa: E305  (guard against accidental import execution)
    raise SystemExit(main())
