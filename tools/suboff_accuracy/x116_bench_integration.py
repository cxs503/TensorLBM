#!/usr/bin/env python3
"""X116 — Integrate X49 stationarity into main LBM-SUBOFF-BENCH pipeline.

Reads the main benchmark results.json and verdict.json (produced by run.py),
merges in the X49 stationarity-aware fields, and writes updated files.

Protocol §4 stationarity items added per run:
  - warmup_ftt, window_fraction, n_post_warmup_samples, n_ftt_blocks
  - half_mean_drift_pct, trend_pct, ci95_pct_ftt_blocks, ci95_pct_equal_blocks
  - stationary, stationarity_verdict
  - precondition_warmup_ge_2ftt, precondition_window_ge_20pct
  - item2_split_half_le_2pct, item3_ci95_ftt_le_1pct

S1_protocol_stationarity gate added to verdict criteria.

Usage:
  python3 tools/suboff_accuracy/x116_bench_integration.py            # full integration
  python3 tools/suboff_accuracy/x116_bench_integration.py --dry-run   # show diff only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tools.suboff_accuracy import x49_bench_update as x49  # noqa: E402

CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
RESULTS_REL = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
VERDICT_REL = Path("benchmarks/LBM-SUBOFF-BENCH/verdict.json")
X46_EVIDENCE_REL = Path("docs/suboff_accuracy/X46_bench_stationarity.json")

STATIONARITY_KEYS = (
    "flow_through_steps",
    "warmup_steps",
    "warmup_ftt",
    "window_fraction",
    "n_post_warmup_samples",
    "n_ftt_blocks",
    "half_mean_drift_pct",
    "trend_pct",
    "ci95_pct_ftt_blocks",
    "ci95_pct_equal_blocks",
    "post_warmup_mean",
    "stationary",
    "stationarity_verdict",
    "precondition_warmup_ge_2ftt",
    "precondition_window_ge_20pct",
    "item2_split_half_le_2pct",
    "item3_ci95_ftt_le_1pct",
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def merge_stationarity_into_results(
    results: dict[str, Any], x49_results: dict[str, Any]
) -> dict[str, Any]:
    """Merge X49 stationarity fields into the main results.json solver_runs."""
    merged = json.loads(json.dumps(results))  # deep copy
    x49_runs = {r["run_id"]: r for r in x49_results.get("solver_runs", [])}

    for row in merged.get("solver_runs", []):
        run_id = row["run_id"]
        if run_id not in x49_runs:
            continue
        x49_row = x49_runs[run_id]
        x49_stat = x49_row.get("stationarity", {})

        # Add protocol §4 stationarity fields
        row["protocol_stationarity"] = {k: x49_stat.get(k) for k in STATIONARITY_KEYS}

        # Add eligibility flags
        row["valid_for_M1"] = x49_row.get("valid_for_M1", False)
        row["eligible_M1_pass"] = x49_row.get("eligible_M1_pass", False)

        # Add warmup metadata
        row["warmup_metadata"] = x49_row.get("warmup_metadata", {})

    # Update primary_runs and diagnostic_runs references
    for role_key in ("primary_runs", "diagnostic_runs"):
        for row in merged.get(role_key, []):
            run_id = row.get("run_id")
            if run_id in x49_runs:
                x49_row = x49_runs[run_id]
                row["valid_for_M1"] = x49_row.get("valid_for_M1", False)
                row["eligible_M1_pass"] = x49_row.get("eligible_M1_pass", False)

    return merged


def merge_stationarity_into_verdict(
    verdict: dict[str, Any], x49_verdict: dict[str, Any]
) -> dict[str, Any]:
    """Merge X49 S1 protocol stationarity gate into the main verdict.json."""
    merged = json.loads(json.dumps(verdict))  # deep copy

    # Add S1_protocol_stationarity gate
    x49_s1 = x49_verdict.get("criteria", {}).get("S1_protocol_stationarity", {})
    merged["criteria"]["S1_protocol_stationarity"] = {
        "pass": x49_s1.get("pass", False),
        "rule": x49_s1.get(
            "rule",
            "all declared primary anchors must satisfy protocol stationarity",
        ),
        "n_anchors": x49_s1.get("n_anchors", 0),
        "n_stationary": x49_s1.get("n_stationary", 0),
        "not_stationary_runs": x49_s1.get("not_stationary_runs", []),
        "per_anchor": x49_s1.get("per_anchor", []),
    }

    # Update per_anchor in M1 to include stationarity info
    for anchor_row in merged.get("criteria", {}).get("M1_primary_anchor_error", {}).get(
        "per_anchor", []
    ):
        run_id = anchor_row.get("run_id")
        x49_s1_per = {r["run_id"]: r for r in x49_s1.get("per_anchor", [])}
        if run_id in x49_s1_per:
            x49_anchor = x49_s1_per[run_id]
            anchor_row["stationary"] = x49_anchor.get("stationary", False)
            anchor_row["eligible_pass"] = x49_anchor.get("eligible_pass", False)

    # Update overall: FAIL if S1 fails
    s1_pass = x49_s1.get("pass", False)
    m1_pass = merged.get("criteria", {}).get("M1_primary_anchor_error", {}).get("pass", False)
    g1_pass = merged.get("criteria", {}).get("G1_geometry", {}).get("pass", False)
    g2_pass = merged.get("criteria", {}).get("G2_reference_spread", {}).get("pass", False)

    # S1 is a hard gate: if any primary anchor is not stationary, overall is FAIL
    if not s1_pass:
        merged["overall"] = "FAIL"
        if merged.get("honest_flags"):
            merged["honest_flags"]["blocking_issue"] = (
                "S1 protocol stationarity gate failed: "
                f"{x49_s1.get('n_anchors', 0) - x49_s1.get('n_stationary', 0)} "
                f"of {x49_s1.get('n_anchors', 0)} primary anchors not stationary"
            )

    return merged


def build_integration(
    repo: Path | None = None, dry_run: bool = False
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run X49 and merge into main benchmark files.

    Returns (merged_results, merged_verdict, audit).
    """
    if repo is None:
        repo = REPO

    # Load main benchmark files
    case = _load_json(repo / CASE_REL)
    results = _load_json(repo / RESULTS_REL)
    verdict = _load_json(repo / VERDICT_REL)

    # Run X49 to get stationarity-aware data
    x49_results, x49_verdict, x49_audit = x49.build_payloads(repo=repo)

    # Merge
    merged_results = merge_stationarity_into_results(results, x49_results)
    merged_verdict = merge_stationarity_into_verdict(verdict, x49_verdict)

    # Build audit
    audit = {
        "schema": "suboff-accuracy/x116/integration-audit/v1",
        "case_id": case.get("case_id", "LBM-SUBOFF-BENCH"),
        "checks": {
            "all_solver_runs_have_stationarity": all(
                "protocol_stationarity" in r for r in merged_results.get("solver_runs", [])
            ),
            "S1_gate_present": "S1_protocol_stationarity" in merged_verdict.get("criteria", {}),
            "M1_per_anchor_has_stationary": all(
                "stationary" in a for a in merged_verdict.get("criteria", {})
                .get("M1_primary_anchor_error", {})
                .get("per_anchor", [])
            ),
            "overall_consistent": merged_verdict.get("overall") == "FAIL",
        },
        "metrics": {
            "n_solver_runs": len(merged_results.get("solver_runs", [])),
            "n_primary_runs": len(merged_results.get("primary_runs", [])),
            "n_stationary": x49_verdict.get("criteria", {})
            .get("S1_protocol_stationarity", {})
            .get("n_stationary", 0),
            "n_not_stationary": x49_verdict.get("criteria", {})
            .get("S1_protocol_stationarity", {})
            .get("n_anchors", 0)
            - x49_verdict.get("criteria", {})
            .get("S1_protocol_stationarity", {})
            .get("n_stationary", 0),
        },
        "payload_sha256": _payload_sha256(merged_verdict),
        "source_files": {
            str(CASE_REL): _sha256(repo / CASE_REL),
            str(RESULTS_REL): _sha256(repo / RESULTS_REL),
            str(VERDICT_REL): _sha256(repo / VERDICT_REL),
            str(X46_EVIDENCE_REL): _sha256(repo / X46_EVIDENCE_REL),
        },
    }

    if dry_run:
        return merged_results, merged_verdict, audit

    # Write merged files
    out_dir = repo / RESULTS_REL.parent
    (out_dir / "results.json").write_text(
        json.dumps(merged_results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (out_dir / "verdict.json").write_text(
        json.dumps(merged_verdict, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    # Write audit
    audit_path = repo / "docs" / "suboff_accuracy" / "X116_integration_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return merged_results, merged_verdict, audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="X116: Integrate X49 stationarity into main LBM-SUBOFF-BENCH pipeline"
    )
    ap.add_argument("--dry-run", action="store_true", help="Show merged output without writing")
    ap.add_argument("--repo", type=Path, default=None, help="Repository root")
    args = ap.parse_args(argv)

    try:
        merged_results, merged_verdict, audit = build_integration(
            repo=args.repo, dry_run=args.dry_run
        )
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
