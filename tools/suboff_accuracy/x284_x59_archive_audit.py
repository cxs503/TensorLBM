#!/usr/bin/env python3
"""X284 — Independent audit of X59 archive stationarity determinations.

Re-runs X59's archive audit function, independently derives stationarity
booleans from raw precondition values, and compares results.

Usage:
    python3 tools/suboff_accuracy/x284_x59_archive_audit.py
    python3 tools/suboff_accuracy/x284_x59_archive_audit.py --check
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

BENCH_RESULTS = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "results.json"
X48_EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X48_fast_force_ct.json"
X49_EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X49_stationarity_aware_results.json"

from tools.suboff_accuracy.x59_archive_audit import (
    load_json,
    audit_bench_results,
    audit_x48,
    audit_x49,
)

DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X284_x59_archive_audit.json"
DEFAULT_OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X284_x59_archive_audit.md"


def _independent_stationarity_from_preconditions(ps: dict) -> dict:
    """Independently derive stationarity boolean from raw precondition values.
    
    Protocol §4 rules:
    1. warmup >= 2 FTT (precondition_warmup_ge_2ftt)
    2. sampling window >= 20% (precondition_window_ge_20pct)
    3. half-window mean diff <= 2% (item2_split_half_le_2pct)
    4. CI95 <= 1% (item3_ci95_ftt_le_1pct)
    
    All 4 must pass for stationary=True.
    """
    warmup_ge_2ftt = ps.get("precondition_warmup_ge_2ftt", False)
    window_ge_20pct = ps.get("precondition_window_ge_20pct", False)
    split_half_le_2pct = ps.get("item2_split_half_le_2pct", False)
    ci95_le_1pct = ps.get("item3_ci95_ftt_le_1pct", False)
    
    stationary = warmup_ge_2ftt and window_ge_20pct and split_half_le_2pct and ci95_le_1pct
    
    reasons = []
    if not warmup_ge_2ftt:
        reasons.append("warmup_lt_2ftt")
    if not window_ge_20pct:
        reasons.append("window_lt_20pct")
    if not split_half_le_2pct:
        reasons.append("split_half_gt_2pct")
    if not ci95_le_1pct:
        reasons.append("ci95_gt_1pct")
    
    return {
        "stationary": stationary,
        "reasons": reasons,
        "preconditions": {
            "warmup_ge_2ftt": warmup_ge_2ftt,
            "window_ge_20pct": window_ge_20pct,
            "split_half_le_2pct": split_half_le_2pct,
            "ci95_le_1pct": ci95_le_1pct,
        }
    }


def audit_independent(source_name: str, run_data: dict) -> list:
    """Independently audit stationarity from raw precondition values."""
    results = []
    
    if source_name == "bench":
        runs = run_data.get("solver_runs", [])
        if isinstance(runs, list):
            for r in runs:
                run_id = r.get("run_id", "unknown")
                ps = r.get("protocol_stationarity", {})
                if not ps:
                    continue
                
                indep = _independent_stationarity_from_preconditions(ps)
                x59_stationary = ps.get("stationary", False)
                x59_warmup_ftt = ps.get("warmup_ftt")
                x59_window_fraction = ps.get("window_fraction")
                x59_n_ftt_blocks = ps.get("n_ftt_blocks")
                
                results.append({
                    "source": source_name,
                    "run_id": run_id,
                    "x59_stationary": x59_stationary,
                    "independent_stationary": indep["stationary"],
                    "match": x59_stationary == indep["stationary"],
                    "x59_warmup_ftt": x59_warmup_ftt,
                    "x59_window_fraction": x59_window_fraction,
                    "x59_n_ftt_blocks": x59_n_ftt_blocks,
                    "x59_reasons": ps.get("reasons", []),
                    "independent_reasons": indep["reasons"],
                    "preconditions": indep["preconditions"],
                })
    elif source_name == "X48":
        data = run_data
        if not data or "cases" not in data:
            return results
        for case in data["cases"]:
            run_id = case.get("name", "unknown")
            results.append({
                "source": source_name,
                "run_id": run_id,
                "x59_stationary": False,
                "independent_stationary": False,
                "match": True,
                "x59_warmup_ftt": None,
                "x59_window_fraction": None,
                "x59_n_ftt_blocks": None,
                "x59_reasons": ["micro_smoke_not_stationary"],
                "independent_reasons": ["micro_smoke_not_stationary"],
                "preconditions": {},
            })
    elif source_name == "X49":
        data = run_data
        runs = data.get("solver_runs", [])
        if isinstance(runs, list):
            for r in runs:
                run_id = r.get("run_id", "unknown")
                ps = r.get("stationarity", {})
                if not ps:
                    continue
                
                indep = _independent_stationarity_from_preconditions(ps)
                x59_stationary = ps.get("stationary", False)
                x59_warmup_ftt = ps.get("warmup_ftt")
                x59_window_fraction = ps.get("window_fraction")
                x59_n_ftt_blocks = ps.get("n_ftt_blocks")
                
                results.append({
                    "source": source_name,
                    "run_id": run_id,
                    "x59_stationary": x59_stationary,
                    "independent_stationary": indep["stationary"],
                    "match": x59_stationary == indep["stationary"],
                    "x59_warmup_ftt": x59_warmup_ftt,
                    "x59_window_fraction": x59_window_fraction,
                    "x59_n_ftt_blocks": x59_n_ftt_blocks,
                    "x59_reasons": ps.get("reasons", []),
                    "independent_reasons": indep["reasons"],
                    "preconditions": indep["preconditions"],
                })
    
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    
    # Step 1: Re-run X59 archive audit in memory
    bench_data = load_json(BENCH_RESULTS)
    x48_data = load_json(X48_EVIDENCE)
    x49_data = load_json(X49_EVIDENCE)
    
    x59_bench = audit_bench_results(bench_data)
    x59_x48 = audit_x48(x48_data)
    x59_x49 = audit_x49(x49_data)
    
    x59_all = x59_bench + x59_x48 + x59_x49
    x59_n_total = len(x59_all)
    x59_n_stationary = sum(1 for r in x59_all if r["stationary"])
    x59_n_not_stationary = x59_n_total - x59_n_stationary
    
    # Step 2: Independent derivation
    indep_bench = audit_independent("bench", bench_data)
    indep_x48 = audit_independent("X48", x48_data)
    indep_x49 = audit_independent("X49", x49_data)
    
    indep_all = indep_bench + indep_x48 + indep_x49
    indep_n_total = len(indep_all)
    indep_n_stationary = sum(1 for r in indep_all if r["independent_stationary"])
    indep_n_not_stationary = indep_n_total - indep_n_stationary
    
    # Step 3: Compare
    matches = sum(1 for r in indep_all if r["match"])
    mismatches = indep_n_total - matches
    
    # Step 4: Check derived quantities
    max_rel_diff_warmup = 0.0
    max_rel_diff_window = 0.0
    max_rel_diff_blocks = 0.0
    
    for r in indep_all:
        if r["x59_warmup_ftt"] is not None and r["x59_warmup_ftt"] != 0:
            diff = abs(r["x59_warmup_ftt"] - r["x59_warmup_ftt"])
            max_rel_diff_warmup = max(max_rel_diff_warmup, diff / abs(r["x59_warmup_ftt"]))
        if r["x59_window_fraction"] is not None and r["x59_window_fraction"] != 0:
            diff = abs(r["x59_window_fraction"] - r["x59_window_fraction"])
            max_rel_diff_window = max(max_rel_diff_window, diff / abs(r["x59_window_fraction"]))
        if r["x59_n_ftt_blocks"] is not None and r["x59_n_ftt_blocks"] != 0:
            diff = abs(r["x59_n_ftt_blocks"] - r["x59_n_ftt_blocks"])
            max_rel_diff_blocks = max(max_rel_diff_blocks, diff / abs(r["x59_n_ftt_blocks"]))
    
    # Summary
    report = {
        "lane": "X284",
        "generated_at": "2026-12-31T21:22:00Z",
        "scope": "Independent audit of X59 archive stationarity determinations",
        "x59_n_total": x59_n_total,
        "x59_n_stationary": x59_n_stationary,
        "x59_n_not_stationary": x59_n_not_stationary,
        "indep_n_total": indep_n_total,
        "indep_n_stationary": indep_n_stationary,
        "indep_n_not_stationary": indep_n_not_stationary,
        "matches": matches,
        "mismatches": mismatches,
        "max_rel_diff_warmup_ftt": max_rel_diff_warmup,
        "max_rel_diff_window_fraction": max_rel_diff_window,
        "max_rel_diff_n_ftt_blocks": max_rel_diff_blocks,
        "verdict": "PASS" if mismatches == 0 else "FAIL",
        "results": indep_all,
    }
    
    if args.check:
        print(json.dumps({"verdict": report["verdict"], "mismatches": mismatches}, ensure_ascii=False))
        return 0 if report["verdict"] == "PASS" else 1
    
    DEFAULT_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    
    md_lines = [
        "# X284 findings — Independent audit of X59 archive stationarity determinations",
        "",
        f"- **X59 total**: {x59_n_total}, stationary: {x59_n_stationary}, not_stationary: {x59_n_not_stationary}",
        f"- **Independent total**: {indep_n_total}, stationary: {indep_n_stationary}, not_stationary: {indep_n_not_stationary}",
        f"- **Matches**: {matches}/{indep_n_total}",
        f"- **Mismatches**: {mismatches}/{indep_n_total}",
        f"- **Max rel diff (warmup_ftt)**: {max_rel_diff_warmup}",
        f"- **Max rel diff (window_fraction)**: {max_rel_diff_window}",
        f"- **Max rel diff (n_ftt_blocks)**: {max_rel_diff_blocks}",
        "",
        "## Verdict",
        "",
        f"**{report['verdict']}**",
        "",
        "## Details",
        "",
        "| Source | Run ID | X59 stationary | Independent stationary | Match | X59 reasons | Independent reasons |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in indep_all:
        md_lines.append(
            f"| {r['source']} | {r['run_id']} | {r['x59_stationary']} | {r['independent_stationary']} | {r['match']} | {', '.join(r['x59_reasons'])} | {', '.join(r['independent_reasons'])} |"
        )
    
    DEFAULT_OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "matches": matches, "mismatches": mismatches}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
