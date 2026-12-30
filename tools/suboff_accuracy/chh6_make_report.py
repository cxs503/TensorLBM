#!/usr/bin/env python3
"""Render the CH-H6 challenge report from machine-readable evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}%"


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def build_report(claims: dict[str, Any], case: dict[str, Any], verification: dict[str, Any] | None) -> str:
    runs = claims["runs"]
    controls = claims["long_run_controls"]
    geometry = case["geometry_inputs"]["experimental_table1"]
    lines: list[str] = []
    add = lines.append

    add("# CH-H6-r2 — independent challenge of the H6 lane")
    add("")
    add(f"**Anchor:** `{claims['anchor']}`")
    add(f"**Challenged lane:** `{claims['challenged_lane']}`")
    add(f"**Evidence commit:** `{claims.get('source_commit') or 'unknown'}`")
    add("**Disposition:** request changes. Retain the qualitative finding that the four archived runs are non-stationary; withdraw the protocol CI95 numbers, the undefined swing multipliers, and the five-flow-through prediction.")
    add("**Independent verification:** pending separate review.")
    add("")

    add("## 1. Case introduction")
    add("")
    add(
        "The challenged evidence concerns the SUBOFF AFF-1 bare-hull resistance benchmark. "
        "This review does not re-run the solver and does not re-adjudicate physical C_T accuracy. "
        "It audits whether four archived 1200-step scalar force histories support H6's statistical conclusions."
    )
    add("")
    lines.extend(
        _table(
            ["Quantity", "Value", "Source / status"],
            [
                ["Nominal block coefficient Cb", _fmt(geometry["Cb_nominal"], 3), "case transcription; not re-adjudicated"],
                ["LPP", f"{_fmt(geometry['LPP_m'], 3)} m", "case transcription; not re-adjudicated"],
                ["Maximum diameter", f"{_fmt(geometry['Dmax_m'], 3)} m", "case transcription; not re-adjudicated"],
                ["Wetted surface area", f"{_fmt(geometry['WSA_m2'], 3)} m²", "case transcription; not re-adjudicated"],
                ["Archived runs", ", ".join(runs), "raw per-step `ct_cv` histories"],
                ["Primary accuracy gate", _pct(case["predeclared_thresholds"]["M1_pass_pct"], 1), "frozen case threshold"],
            ],
        )
    )
    add("")
    lines.extend(
        _table(
            ["Run", "Shape (z,y,x)", "Cells", "Domain FTT steps", "Total domain FTT", "H6 hull FTT", "ct_cv min", "ct_cv max"],
            [
                [
                    run_id,
                    str(run["raw"]["shape_zyx"]),
                    run["raw"]["cells_total"],
                    _fmt(run["raw"]["domain_ftt_steps"], 3),
                    _fmt(run["raw"]["domain_total_flow_throughs"], 3),
                    _fmt(run["raw"]["hull_total_flow_throughs"], 3),
                    _fmt(run["raw"]["ct_cv_min"], 6),
                    _fmt(run["raw"]["ct_cv_max"], 6),
                ]
                for run_id, run in runs.items()
            ],
        )
    )
    add("")
    add(
        "The domain-length flow-through time is twice H6's hull-length value for G1 and 2.4/1.2 = 2 times larger for G0. "
        "The archived G1 runs therefore contain 0.9 domain flow-throughs, not 1.8; G0 contains 1.2, not 2.4."
    )
    add("")

    add("## 2. Method")
    add("")
    add(
        "The recomputation is clean-room: `tools/suboff_accuracy/chh6_recompute.py` does not import `h6_*`. "
        "It reads the archived raw series, independently replays H6's arithmetic, and separately implements frozen protocol §4:"
    )
    add("")
    add("1. Domain-length flow-through time `L_domain / U_lattice`.")
    add("2. At least two warmup flow-throughs and a sample window of at least 20% of the record.")
    add("3. Two-half mean difference ≤2%, with no trend whose fitted change over the full sample window exceeds 1%.")
    add("4. At least eight complete post-warmup flow-through blocks; Student-t 95% interval ≤1% of mean C_T.")
    add("5. Fail closed: unavailable CI95 or fewer than eight blocks means `未定常`; no finite interval is invented.")
    add("")
    add(
        "The tool also checks area by two quadratures, cell counts, throughput conversion, and an error-budget helper. "
        "Long-run archived controls at a different Reynolds number provide a positive control and a partial-run counterexample."
    )
    add("")

    add("## 3. Recomputed results")
    add("")
    add("### 3.1 Protocol §4 adjudication")
    add("")
    lines.extend(
        _table(
            ["Run", "Warmup pass", "Minimum warmup feasible", "Complete blocks", "CI95 half-width", "CI95 full width", "Half difference", "Trend", "Stationary"],
            [
                [
                    run_id,
                    _fmt(run["protocol"]["warmup_pass"]),
                    _fmt(run["protocol"]["minimum_warmup_feasible"]),
                    run["protocol"]["complete_flow_through_blocks"],
                    _pct(run["protocol"]["ci95_half_width_pct"]),
                    _pct(run["protocol"]["ci95_full_width_pct"]),
                    _pct(run["protocol"]["half_diff_pct_maxabs"]),
                    _pct(run["protocol"]["trend_pct_full_window"]),
                    _fmt(run["protocol"]["stationary"]),
                ]
                for run_id, run in runs.items()
            ],
        )
    )
    add("")
    add(
        "All four are non-stationary, but not for the reason stated by H6: none has a protocol-valid CI95. "
        "The minimum two-flow-through warmup alone exceeds the entire 1200-step record in every case."
    )
    add("")

    add("### 3.2 H6 arithmetic replay")
    add("")
    lines.extend(
        _table(
            ["Run", "H6 best key", "Claimed CI95", "Replayed CI95", "Relative difference", "Replayed half difference", "Replayed trend"],
            [
                [
                    run_id,
                    run["h6_reported_best"]["key"],
                    _pct(run["claimed_ci95_pct"], 2),
                    _pct(run["h6_replayed_best"]["ci95_pct"], 6),
                    _pct(run["h6_replay_relative_difference_pct"], 12),
                    _pct(run["h6_replayed_best"]["half_test"]["rel_diff_pct"], 6),
                    _pct(run["h6_replayed_best"]["half_test"]["trend_pct"], 6),
                ]
                for run_id, run in runs.items()
            ],
        )
    )
    add("")
    add(
        "The H6 numbers replay to numerical precision. That confirms the implementation arithmetic, not protocol compliance. "
        "H6 uses hull-length FTT, no warmup gate, 10% windows, arbitrary equal blocks with discarded remainders, a second-half trend length, and a finite CI even when complete flow-through blocks are absent."
    )
    add("")

    add("### 3.3 Oscillation multiplier challenge")
    add("")
    lines.extend(
        _table(
            ["Run", "Claimed swing", "Full range / 0.2", "Max |ct| / first-50 mean", "Legacy block max/min |mean|", "Metrics within 5% of claim"],
            [
                [
                    run_id,
                    _fmt(run["claimed_swing"], 2),
                    _fmt(run["oscillation_metrics"]["full_range_over_0p2"], 6),
                    _fmt(run["oscillation_metrics"]["max_abs_over_first_50_mean"], 6),
                    _fmt(run["oscillation_metrics"]["legacy_best_block_max_abs_over_min_abs"], 6),
                    ", ".join(run["swing_metrics_within_5pct_of_claim"]) or "none",
                ]
                for run_id, run in runs.items()
            ],
        )
    )
    add("")
    add(
        "No single metric reproduces the quartet. The 19× value matches a first-50 normalization for S0-A1; "
        "87× matches a legacy block-extrema ratio for S0-A1-G0; 16× and 30× match full-range/0.2 for S0-A3 and S0-A5. "
        "The largest relative error across the four runs is at least "
        + _pct(min(claims["summary"]["single_metric_max_relative_difference_pct"].values()), 2)
        + " for every single metric tested."
    )
    add("")

    add("### 3.4 Long-run controls and repository counterexample")
    add("")
    lines.extend(
        _table(
            ["Control", "Re", "Total FTT", "Actual sampled FTT", "Blocks", "CI95 half-width", "Half difference", "Trend", "Stationary"],
            [
                [
                    name,
                    _fmt(control["Re"], 0),
                    _fmt(control["total_flow_throughs"], 3),
                    _fmt(control["actual_sampled_flow_throughs"], 3),
                    control["recomputed"]["block_count"],
                    _pct(control["recomputed"]["ci95_half_width_pct"]),
                    _pct(control["recomputed"]["half_diff_pct"]),
                    _pct(control["recomputed"]["trend_pct"]),
                    _fmt(control["recomputed"]["stationary"]),
                ]
                for name, control in controls.items()
            ],
        )
    )
    add("")
    add(
        "The three complete controls independently reproduce CI95 half-widths below 0.001% at about ten total flow-throughs. "
        "The partial control has about five sampled flow-throughs and CI95 below 1%, yet only five complete blocks and is correctly non-stationary. "
        "This is a direct in-repository counterexample to treating five flow-throughs or CI95 alone as sufficient."
    )
    add("")

    add("## 4. Claim adjudication")
    add("")
    lines.extend(
        _table(
            ["ID", "Verdict", "Headline", "Confirmed component", "Refuted / unverified component"],
            [
                [
                    claim["id"],
                    f"**{claim['verdict']}**",
                    claim["headline"],
                    claim.get("confirmed_component", ""),
                    claim.get("refuted_component", ""),
                ]
                for claim in claims["claims"]
            ],
        )
    )
    add("")

    add("## 5. Adversarial findings, severity ranked")
    add("")
    lines.extend(
        _table(
            ["Severity", "Finding", "Evidence", "Required remediation"],
            [
                ["High", "Quoted CI95 values are not protocol CI95 values.", "Protocol table: 0/4 CI95 available; H6 replay uses arbitrary blocks and no warmup.", "Withdraw the four numbers as convergence evidence; report `未定常` with unavailable CI95."],
                ["High", "Flow-through time uses hull length rather than domain length.", "G1 domain/hull FTT-step ratio = 2; G0 ratio = 2.", "Use domain-length FTT in every statistic and ledger field."],
                ["High", "Swing multipliers have no single operational definition.", "Each claimed value matches a different metric; every single metric has >5% maximum error.", "Define the metric and window before reporting a multiplier."],
                ["High", "Five-flow-through prediction is not a protocol sufficiency condition.", "Partial control: ~5 sampled FTT, CI95 <1%, 5 blocks, non-stationary.", "Require 2 warmup + 8 complete post-warmup blocks; treat 5 FTT only as a diagnostic ladder point."],
                ["Medium", "Causal claim that uncertainty is nearly 100% statistical is unsupported.", "Four short oscillatory records cannot separate sampling from numerical instability.", "Run same-configuration long controls and numerical-stability diagnostics."],
                ["Medium", "H6 report and code disagree on the half-window threshold.", "Report mentions 10%; frozen protocol and code use 2%.", "Use one frozen threshold everywhere."],
                ["Low", "CI half-width versus full-width convention is ambiguous.", "H6 reports full width; long-run controls report half-width.", "Report both and predeclare the gated convention."],
            ],
        )
    )
    add("")

    add("## 6. Refutation attempts")
    add("")
    lines.extend(
        _table(
            ["ID", "Test", "Result"],
            [[test["id"], test["test"], test["result"]] for test in claims["challenge_tests"]],
        )
    )
    add("")

    add("## 7. Inputs for SP1")
    add("")
    add("### 7.1 Error-budget table")
    add("")
    lines.extend(
        _table(
            ["Evidence grade", "Item", "Status"],
            [
                ["A", claims["sp1_inputs"]["admissible_error_budget"][0]["item"], "not available"]
            ]
            + [
                ["B", item["item"], item["status"]]
                for item in claims["sp1_inputs"]["cross_configuration_inference"]
            ]
            + [
                ["C", item["item"], item["status"]]
                for item in claims["sp1_inputs"]["single_source_diagnostic"]
            ],
        )
    )
    add("")
    add("### 7.2 Required distinguishing experiments")
    add("")
    for index, item in enumerate(claims["sp1_inputs"]["required_distinguishing_experiments"], 1):
        add(f"{index}. {item}")
    add("")

    add("## 8. Reproduction")
    add("")
    add("```bash")
    add("python3 tools/suboff_accuracy/chh6_recompute.py --repo-root . --output docs/suboff_accuracy/CHH6_claims.json")
    add("python3 -m pytest -q tools/suboff_accuracy/chh6_test_recompute.py")
    add("python3 tools/suboff_accuracy/chh6_make_report.py --claims docs/suboff_accuracy/CHH6_claims.json --output docs/suboff_accuracy/CHH6_challenge.md")
    add("```")
    add("")

    add("## 9. Execution account")
    add("")
    if verification is None:
        add("Verification receipt not supplied; test and wall-clock fields are unknown.")
    else:
        lines.extend(
            _table(
                ["Field", "Value"],
                [
                    ["Started (first commit)", verification.get("started_utc", "unknown")],
                    ["Finished", verification.get("finished_utc", "unknown")],
                    ["Wall time", verification.get("wall_time_human", "unknown")],
                    ["Agent tool calls", verification.get("tool_calls", "unknown")],
                    ["Remote jobs", verification.get("remote_jobs", 0)],
                    ["Targeted tests", verification.get("tests", {}).get("summary", "unknown")],
                    ["Test exit code", verification.get("tests", {}).get("exit_code", "unknown")],
                    ["Site gate", verification.get("site_gate_summary", "unknown")],
                    ["Final git status", verification.get("git_status_porcelain", "unknown") or "clean"],
                ],
            )
        )
    add("")

    add("## 10. Limitations and checks not run")
    add("")
    for item in claims["checks_not_run"]:
        add(f"- {item}")
    add("- The challenged lane's remote submission failure was not independently reproduced.")
    add("- No new field cloud or comparison curve was produced: this is a scalar statistical audit of archived evidence, and the task restricts evidence to text/JSON.")
    add("- Geometry Cb/L/B values are quoted from the frozen case and were not re-adjudicated in this challenge.")
    add("")

    add("## 11. Error judgment")
    add("")
    add(
        "- **H6 numeric replay error <3%:** yes. The four replayed CI95 values agree with H6 to numerical precision."
    )
    add(
        "- **Protocol CI95 available:** no. The correct protocol result is `未定常` with CI95 unavailable for all four runs."
    )
    add(
        "- **Physical C_T error <3%:** not evaluated. No same-configuration protocol-valid C_T exists in the challenged evidence, and this task did not run the solver."
    )
    add(
        "- **Five-flow-through CI95 <1% prediction:** unverified; the repository partial control shows CI95 <1% is insufficient without eight complete blocks."
    )
    add("")

    add("## 12. Independence limitations and disposition")
    add("")
    add(
        "This review is independent of the H6 implementation but not independent of the archived raw data. "
        "It is container-only, uses no remote solver time, and cannot determine whether the large oscillations arise from sampling, numerical instability, or both. "
        "The disposition is **request changes**: keep the qualitative non-stationary conclusion, replace the invalid statistical evidence with protocol-fail-closed reporting, and predeclare the same-configuration experiments listed for SP1."
    )
    add("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--case", type=Path, default=Path("benchmarks/LBM-SUBOFF-BENCH/case.json"))
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    claims = json.loads(args.claims.read_text(encoding="utf-8"))
    case = json.loads(args.case.read_text(encoding="utf-8"))
    verification = json.loads(args.verification.read_text(encoding="utf-8")) if args.verification else None
    report = build_report(claims, case, verification)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"wrote {args.output} ({len(report)} bytes)")


if __name__ == "__main__":
    main()
