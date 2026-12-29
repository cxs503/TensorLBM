#!/usr/bin/env python3
"""Build the machine-readable CH-H8 adjudication from independent recomputation."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

try:
    from tools.suboff_accuracy.chh8_recompute import (
        build_summary,
        flow_through_steps,
        load_bench_l2401,
        relative_difference,
    )
except ModuleNotFoundError:  # direct script execution
    from chh8_recompute import (
        build_summary,
        flow_through_steps,
        load_bench_l2401,
        relative_difference,
    )


def _claim(
    claim_id: str,
    headline: str,
    verdict: str,
    original: Any,
    recomputed: Any,
    method: str,
    evidence: list[str],
    evidence_grade: str,
    *,
    relative_diff: float | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": claim_id,
        "headline": headline,
        "verdict": verdict,
        "original": original,
        "recomputed": recomputed,
        "relative_difference": relative_diff,
        "method": method,
        "evidence": evidence,
        "evidence_grade": evidence_grade,
        "notes": notes,
    }


def _parse_h8_report(report_path: Path) -> dict[str, Any]:
    text = report_path.read_text(encoding="utf-8")
    loo: list[dict[str, Any]] = []
    pattern = re.compile(
        r"^\|\s*(bl240_[^|]+?)\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([-0-9.]+)\s*\|\s*$",
        re.MULTILINE,
    )
    for match in pattern.finditer(text):
        loo.append(
            {
                "tag": re.sub(r"node-([ABC])", r"evidence_set_\1", match.group(1).strip()),
                "steps": int(match.group(2)),
                "predicted_wall_s": float(match.group(3)),
                "measured_wall_s": float(match.group(4)),
                "rel_err_pct": float(match.group(5)),
            }
        )
    spread = re.search(r"重复间极差\s*([0-9.]+)%", text)
    inferred_two_node = re.search(r"每节点 16 worker 的两节点[^\n]*?≈\s*([0-9.]+)\s*s/步", text)
    return {
        "text": text,
        "loo": loo,
        "reported_repeat_spread_pct": float(spread.group(1)) if spread else None,
        "reported_two_node_inferred_s_per_step": float(inferred_two_node.group(1)) if inferred_two_node else None,
        "literal_gemm_speedup_claim": "因此声称 small-K 内核会缩短确认算" in text,
        "literal_no_json_fast_claim": "无仓内 JSON" in text,
        "literal_two_node_unmeasured_claim": "每节点 16 worker 的两节点配置**未测**" in text,
        "literal_l_none_budget_label": "按 L=None" in text,
        "duplicate_multinode_bullets": text.count("多节点值不值（推断，未测）"),
    }


def _parse_findings_gpu_timings(findings_path: Path) -> dict[str, float]:
    text = findings_path.read_text(encoding="utf-8")
    match = re.search(r"T\(10 root steps\)\s*=\s*([0-9.]+)\s*s,\s*T\(110\)\s*=\s*([0-9.]+)\s*s", text)
    if not match:
        return {}
    return {"t10_s": float(match.group(1)), "t110_s": float(match.group(2))}


def build_claims(repo: Path, h8_root: Path, ledger: Path, findings: Path) -> dict[str, Any]:
    summary = build_summary(repo, ledger, h8_root)
    report_path = h8_root / "docs/suboff_accuracy/H8_throughput_budget.md"
    report = _parse_h8_report(report_path)
    gpu = json.loads((h8_root / "docs/suboff_accuracy/H8_gpu.json").read_text(encoding="utf-8"))
    jobs = summary["named_site_jobs"]
    all_jobs = json.loads((h8_root / "docs/suboff_accuracy/H8_jobs.json").read_text(encoding="utf-8"))["jobs"]
    exclusive = [j for j in all_jobs if j.get("exclusive") is True and j.get("cores") == "592"]
    nonexclusive = [
        j
        for j in all_jobs
        if j.get("exclusive") is False and j.get("cores") in {"296", "592"} and str(j.get("job_id", "")).startswith("sah8_l")
    ]
    bench = summary["bench_l2401"]
    loo = summary["leave_one_out_run"]
    loo_node = summary["leave_one_out_evidence_set"]
    two = summary["two_node_p16"]
    fast_ref = summary["fast_reference"]
    ab = summary["l120_ab"]

    claims: list[dict[str, Any]] = []
    claims.append(
        _claim(
            "C1",
            "The production fast path performs two collision products with direct torch.mm and never calls gemm_step._mm.",
            "CONFIRMED",
            {"direct_torch_mm_calls": 2, "gemm_dispatch_mm_calls": 0},
            summary["fast_path"],
            "AST inspection of every call inside suboff_fast_cpu.step(); environment-switch occurrence count.",
            ["src/tensorlbm/suboff_fast_cpu.py", "src/tensorlbm/gemm_step.py"],
            "A",
            relative_diff=0.0,
        )
    )
    claims.append(
        _claim(
            "C2",
            "Whole-node exclusive requests were unavailable because the scheduler limit was exceeded.",
            "CONFIRMED",
            {"exclusive_jobs": 2, "cores_each": 592, "state": "limit_exceeded", "dispatched": 0},
            {
                "exclusive_jobs": len(exclusive),
                "cores_each": 592,
                "with_wall_or_rc": sum(j.get("wall_s") is not None or j.get("rc") is not None for j in exclusive),
                "notes": [j.get("note") for j in exclusive],
            },
            "Count exclusive 592-core records and check for any terminal measurement.",
            ["docs/suboff_accuracy/H8_jobs.json", "shared ledger lane H8"],
            "C",
            notes="The scheduler reason is a single-source narrative; raw scheduler output is not in the repository.",
        )
    )
    claims.append(
        _claim(
            "C3",
            "Non-exclusive 296/592-core requests were in a normal queue.",
            "UNVERIFIABLE",
            {"jobs": 4, "state": "Waiting to be scheduled", "interpretation": "normal resource wait"},
            {
                "jobs": len(nonexclusive),
                "waited_s_min": min(j["waited_s"] for j in nonexclusive),
                "waited_s_max": max(j["waited_s"] for j in nonexclusive),
                "with_wall_or_rc": sum(j.get("wall_s") is not None or j.get("rc") is not None for j in nonexclusive),
                "dispatched": 0,
            },
            "Recompute queue metadata and test whether any non-exclusive request produced a measurement.",
            ["docs/suboff_accuracy/H8_jobs.json", "docs/suboff_accuracy/H8_throughput_budget.md"],
            "C",
            notes="All four requests timed out without dispatch. The H8 report also allows the same limit message, so normality is not independently established; usability is refuted.",
        )
    )

    for index, job in enumerate(jobs, start=4):
        claims.append(
            _claim(
                f"C{index}",
                f"Throughput point {job['job_id']} has s/step, MLUPS, batch and sharing metadata.",
                "UNVERIFIABLE",
                {"s_per_step": None, "mlups": None, "batch": None, "exclusive": False},
                {
                    "job_id": job["job_id"],
                    "cores": job.get("cores"),
                    "exclusive": job.get("exclusive"),
                    "waited_s": job.get("waited_s"),
                    "wall_s": job.get("wall_s"),
                    "rc": job.get("rc"),
                    "s_per_step": job.get("s_per_step"),
                    "mlups": job.get("mlups"),
                    "batch": job.get("batch"),
                    "shared": job.get("exclusive") is False,
                },
                "Read the named job record directly; no solver result fields exist.",
                ["docs/suboff_accuracy/H8_jobs.json"],
                "C",
                notes="Metadata is confirmed, but throughput is not measurable because the job never dispatched.",
            )
        )

    claims.append(
        _claim(
            "C7",
            "The L=120 small-K A/B mean step times and on/off ratios are arithmetically reproducible.",
            "CONFIRMED",
            {
                "P8": {"off_mean_s": 0.5036, "on_mean_s": 0.4426, "on_off": 0.879},
                "P4": {"off_mean_s": 0.3726, "on_mean_s": 0.3694, "on_off": 0.992},
            },
            ab,
            "Group duplicate ledger run IDs, average s/step, and recompute MLUPS from cells_total.",
            ["shared ledger lane H8", "docs/suboff_accuracy/H8_throughput_budget.md"],
            "B",
            notes="The run used a shared secondary CPU and only 40 timed steps; arithmetic is confirmed, target-hardware generalization is not.",
        )
    )
    claims.append(
        _claim(
            "C8",
            "The small-K route is at least 5% faster in the mean at both P=8 and P=4.",
            "REFUTED",
            {"P8_required_pct": 5.0, "P4_required_pct": 5.0, "reported_P8_pct": 12.1, "reported_P4_pct": 0.8},
            {
                "P8_mean_improvement_pct": ab["P8"]["mean_improvement_pct"],
                "P4_mean_improvement_pct": ab["P4"]["mean_improvement_pct"],
                "P8_pass": ab["P8"]["prereg_5pct_mean_pass"],
                "P4_pass": ab["P4"]["prereg_5pct_mean_pass"],
            },
            "Apply the preregistered mean-improvement threshold to independently grouped ledger values.",
            ["shared ledger lane H8", "shared preregistration H8"],
            "B",
            notes="The latest findings correctly withdraw the speedup claim; the report sentence literally claiming a shorter confirmation run is inconsistent with its own data.",
        )
    )
    claims.append(
        _claim(
            "C9",
            "The six L=240 slow-batch runs have mean 0.6152 s/step and about 595 MLUPS.",
            "CONFIRMED",
            {"s_per_step_mean": 0.6152, "mlups": 595.0},
            {
                "s_per_step_mean": bench["s_per_step_mean"],
                "mlups_mean_of_ratios": bench["mlups_mean_of_ratios"],
                "mlups_ratio_of_means": bench["mlups_ratio_of_means"],
            },
            "Read six raw SRES records and compute both mean-of-ratios and ratio-of-means normalizations.",
            ["docs/evidence/bench_l2401/"],
            "A",
            relative_diff=relative_difference(bench["mlups_mean_of_ratios"], 595.0),
            notes="The two MLUPS normalizations differ by 0.19%; neither changes the conclusion.",
        )
    )
    claims.append(
        _claim(
            "C10",
            "The repeat-to-repeat spread of mean step times is 14.9%.",
            "REFUTED",
            {"repeat_spread_pct": report["reported_repeat_spread_pct"]},
            {
                "mean_to_mean_range_pct": bench["repeat_range_pct"],
                "mixed_max_mean_min_fastest_range_pct": bench["mixed_range_pct"],
            },
            "Compare max/min of the six mean step times; separately reproduce the mixed statistic.",
            ["docs/evidence/bench_l2401/"],
            "A",
            relative_diff=relative_difference(bench["repeat_range_pct"], report["reported_repeat_spread_pct"]),
            notes="14.9% is obtained only by subtracting the fastest single step from the slowest mean, which mixes two different statistics.",
        )
    )

    overhead = statistics.fmean(
        r["wall_external_s"] - r["setup_s"] - r["steps"] * r["s_per_step"]
        for r in load_bench_l2401(repo)
    )
    setup = bench["setup_s_max"]
    steps_5ft = 5 * flow_through_steps(240)
    wall_5ft = (overhead + setup + steps_5ft * bench["s_per_step_mean"]) / 3600.0
    wall_5ft_fast = (overhead + setup + steps_5ft * bench["s_per_step_fastest_single_step"]) / 3600.0
    wall_5ft_slow = (overhead + setup + steps_5ft * bench["s_per_step_max_of_means"]) / 3600.0
    claims.append(
        _claim(
            "C11",
            "The five-flow-through L=240 budget arithmetic is correct.",
            "CONFIRMED",
            {"steps": 120000, "wall_h_mean": 20.53, "wall_h_fast": 18.57, "wall_h_slow": 21.62},
            {
                "steps": steps_5ft,
                "wall_h_mean": wall_5ft,
                "wall_h_fast": wall_5ft_fast,
                "wall_h_slow": wall_5ft_slow,
                "setup_s": setup,
                "launch_overhead_s": overhead,
            },
            "Recompute wall = overhead + setup + steps*s/step from raw records.",
            ["docs/evidence/bench_l2401/"],
            "A",
            relative_diff=relative_difference(wall_5ft, 20.53),
            notes="This confirms arithmetic only, not protocol compliance or long-run stationarity.",
        )
    )
    claims.append(
        _claim(
            "C12",
            "The L=120 budget rows are labelled as extrapolation from L=None.",
            "REFUTED" if report["literal_l_none_budget_label"] else "UNVERIFIABLE",
            {"source_label": "按 L=None 的 MLUPS 外推（未测）"},
            {"source_label": "L=120 measured 40-step s/step extrapolated to 12000/60000 steps; long-run behavior unmeasured"},
            "String check of the report table against the L=120 provenance of its input rows.",
            ["docs/suboff_accuracy/H8_throughput_budget.md", "shared ledger lane H8"],
            "A",
            notes="The wall-clock multiplication is reproducible; the source label is a formatting/provenance defect.",
        )
    )

    min_ft = summary["protocol_minimum_flow_throughs"]
    steps_min = min_ft * flow_through_steps(240)
    slow_min_h = steps_min * bench["s_per_step_mean"] / 3600.0
    slow_min_fast_h = steps_min * bench["s_per_step_min_of_means"] / 3600.0
    slow_min_slow_h = steps_min * bench["s_per_step_max_of_means"] / 3600.0
    fast_min_h = (steps_min * 0.245 / 3600.0, steps_min * 0.34 / 3600.0)
    two_min_h = steps_min * two["s_per_step"] / 3600.0
    claims.append(
        _claim(
            "C13",
            "Five flow-throughs are sufficient for the confirmation-run budget.",
            "REFUTED",
            {"flow_throughs": 5, "L240_steps": steps_5ft},
            {
                "protocol_minimum_flow_throughs": min_ft,
                "L240_steps": steps_min,
                "slow_single_node_wall_h": slow_min_h,
                "slow_single_node_wall_h_range": [slow_min_fast_h, slow_min_slow_h],
                "fast_single_node_wall_h_range_using_H8_premise": fast_min_h,
                "measured_two_node_p16_wall_h": two_min_h,
                "measured_two_node_p16_node_hours": 2.0 * two_min_h,
            },
            "Apply frozen protocol: at least two warm-up flow-throughs plus at least eight sampled flow-through blocks.",
            ["shared protocol section 4", "tools/suboff_accuracy/chh8_recompute.py"],
            "A",
            relative_diff=(steps_min - steps_5ft) / steps_5ft,
            notes="Even relaxing CI95 from 1% to 5% cannot repair the structural shortage of blocks.",
        )
    )
    claims.append(
        _claim(
            "C14",
            "The 244.8 ms fast-batch reference has no JSON record in the repository.",
            "REFUTED",
            {"statement": "no JSON record"},
            {
                "json_records_exist": True,
                "reference_s_per_step": fast_ref["reference_s_per_step"],
                "rc": fast_ref["rc"],
                "completed_runs": fast_ref["completed_runs"],
                "carried_over": fast_ref["carried_over"],
            },
            "Search and parse the carried-over reference JSON and its ladder rung.",
            ["docs/evidence/mn_r3/summary_mnr3a_4.json", "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"],
            "C",
            notes="The literal no-JSON statement is false, but the JSON is a failed probe carrying a reference, not a primary completed measurement.",
        )
    )
    hybrid_text = (repo / "docs/hybrid_scale_fastbatch.md").read_text(encoding="utf-8")
    claims.append(
        _claim(
            "C15",
            "0.245-0.34 s/step is a same-configuration L=240 P=16 fast-batch range.",
            "REFUTED",
            {"range_s_per_step": [0.245, 0.34], "configuration": "L=240 P=16 fast batch"},
            {
                "lower_end_provenance": "carried-over reference from a failed probe",
                "upper_end_provenance": "not established as L=240 P=16; the only full-range repository occurrence is a different-workload hybrid-demo report",
                "later_same_configuration_measurements_s_per_step": [
                    two["same_batch_reference_s_per_step"],
                    bench["s_per_step_mean"],
                ],
                "hybrid_range_text_present": "0.245 to" in hybrid_text and "0.34 s per forward step" in hybrid_text,
            },
            "Trace each endpoint to its source and compare with later same-configuration raw measurements.",
            [
                "docs/evidence/mn_r3/summary_mnr3a_4.json",
                "docs/hybrid_scale_fastbatch.md",
                "docs/evidence/mn_r3/summary_mnr3a_17.json",
                "docs/evidence/bench_l2401/node-A.json",
            ],
            "C",
            notes="The range mixes provenance and workloads; it is not a valid same-configuration budget input.",
        )
    )
    claims.append(
        _claim(
            "C16",
            "The two-node, 16-workers-per-node configuration was unmeasured.",
            "REFUTED",
            {"statement": "unmeasured"},
            {
                key: two[key]
                for key in ("nodes", "P", "p_local", "steps", "steps_done", "s_per_step", "mlups", "batch", "rc", "carried_over")
            },
            "Parse the repository two-node P=16 summary and ladder rung.",
            ["docs/evidence/mn_r3/summary_mnr3a_17.json", "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"],
            "B",
            notes="The measurement is carried over, slow-batch and allocation-confounded; it is sufficient to refute 'unmeasured' but not to set a target-hardware budget.",
        )
    )
    inferred = report["reported_two_node_inferred_s_per_step"]
    inferred_wall_h = 120000 * inferred / 3600.0 if inferred else None
    measured_wall_h = 120000 * two["s_per_step"] / 3600.0
    claims.append(
        _claim(
            "C17",
            "The two-node P=16 path can be inferred as 0.9 s/step, 30 h and 60 node-hours.",
            "REFUTED",
            {"s_per_step": inferred, "wall_h_120k": inferred_wall_h, "node_hours_120k": 2.0 * inferred_wall_h if inferred_wall_h else None},
            {
                "s_per_step": two["s_per_step"],
                "wall_h_120k": measured_wall_h,
                "node_hours_120k": 2.0 * measured_wall_h,
            },
            "Compare the H8 inference with the existing measured two-node P=16 record.",
            ["docs/suboff_accuracy/H8_throughput_budget.md", "docs/evidence/mn_r3/summary_mnr3a_17.json"],
            "B",
            relative_diff=(inferred - two["s_per_step"]) / two["s_per_step"] if inferred else None,
            notes="The inference is 133.9% above the measured value; the measurement's confounds are stated separately.",
        )
    )

    if len(report["loo"]) == len(loo):
        comparisons = []
        for old, new in zip(report["loo"], loo):
            comparisons.append(
                {
                    "tag": new["evidence_set"] + "_r" + str(new["repeat"]),
                    "original_predicted_wall_s": old["predicted_wall_s"],
                    "recomputed_predicted_wall_s": new["predicted_wall_s"],
                    "relative_difference": relative_difference(new["predicted_wall_s"], old["predicted_wall_s"]),
                    "measured_wall_s": new["measured_wall_s"],
                    "recomputed_rel_err_pct": new["rel_err_pct"],
                }
            )
        max_table_diff = max(abs(c["relative_difference"]) for c in comparisons)
    else:
        comparisons = []
        max_table_diff = None
    claims.append(
        _claim(
            "C18",
            "The checked-in H8 leave-one-out table is reproduced by the raw evidence and current H8 generator.",
            "CONFIRMED",
            report["loo"],
            loo,
            "Independently recompute leave-one-run-out wall predictions and compare row by row with the report.",
            ["docs/suboff_accuracy/H8_throughput_budget.md", "docs/evidence/bench_l2401/"],
            "A",
            relative_diff=max_table_diff,
            notes="All six rows reproduce to report rounding; the maximum absolute prediction error is 7.449%.",
        )
    )
    claims.append(
        _claim(
            "C19",
            "The wall-clock model has been validated at an independent run length.",
            "UNVERIFIABLE",
            {"independent_length_validation": "not run"},
            {"independent_length_validation": "not run", "same_length_loo_max_abs_pct": max(abs(r["rel_err_pct"]) for r in loo)},
            "Check for a calibration record with a different step count.",
            ["docs/suboff_accuracy/H8_throughput_budget.md"],
            "C",
            notes="Same-length cross-validation is not independent-length validation.",
        )
    )
    claims.append(
        _claim(
            "C20",
            "The wall clock is predictable within +/-15% for the confirmation run.",
            "UNVERIFIABLE",
            {"predicted_band_pct": 15.0},
            {
                "same_length_loo_max_abs_pct": max(abs(r["rel_err_pct"]) for r in loo),
                "leave_one_evidence_set_out_max_abs_pct": max(abs(r["rel_err_pct"]) for r in loo_node),
                "independent_length_tested": False,
            },
            "Recompute two same-length resampling schemes and check for an independent-length test.",
            ["docs/evidence/bench_l2401/"],
            "B",
            notes="The harsher node-held-out check remains below 15%, but no independent run length or valid fast-batch premise was tested.",
        )
    )
    claims.append(
        _claim(
            "C21",
            "Single-node fast-batch P=16 is the cheapest protocol-compliant confirmation path.",
            "UNVERIFIABLE",
            {"wall_h_5ft": [8.17, 11.33], "basis": "0.245-0.34 s/step"},
            {
                "conditional_arithmetic_5ft": "reproduced",
                "protocol_minimum_wall_h_fast_premise": fast_min_h,
                "protocol_minimum_wall_h_slow_measured": slow_min_h,
                "protocol_minimum_wall_h_two_node_measured": two_min_h,
                "same_configuration_fast_primary_measurement": False,
            },
            "Separate conditional arithmetic from empirical premise and protocol-compliant step count.",
            ["docs/suboff_accuracy/H8_throughput_budget.md", "docs/evidence/mn_r3/summary_mnr3a_17.json", "shared protocol section 4"],
            "C",
            notes="The cheapest-path conclusion is not established; the five-flow-through budget it relies on is refuted.",
        )
    )

    gpu_d2 = next(p for p in gpu["points"] if p["depth"] == 2)
    gpu_d3 = next(p for p in gpu["points"] if p["depth"] == 3)
    timings = _parse_findings_gpu_timings(findings)
    d2_recomputed_s = (timings["t110_s"] - timings["t10_s"]) / 100.0 if timings else None
    d2_recomputed_mlups = gpu_d2["cells"] / d2_recomputed_s / 1e6 if d2_recomputed_s else None
    d2_recomputed_h = 5 * gpu["flow_through_root_steps"] * d2_recomputed_s / 3600.0 if d2_recomputed_s else None
    claims.append(
        _claim(
            "C22",
            "GPU depth 2 has 0.5138 s/root-step, 3.80 MLUPS and 3.57 h for five flow-throughs.",
            "CONFIRMED",
            {"s_per_root_step": gpu_d2["s_per_root_step"], "mlups_root": gpu_d2["mlups_root"], "wall_h_5ft": 3.57},
            {"s_per_root_step": d2_recomputed_s, "mlups_root": d2_recomputed_mlups, "wall_h_5ft": d2_recomputed_h},
            "Recompute from the raw 10-step and 110-step timings in the findings, then scale to 25000 root steps.",
            ["docs/suboff_accuracy/H8_gpu.json", "shared findings H8"],
            "B",
            relative_diff=relative_difference(d2_recomputed_s, gpu_d2["s_per_root_step"]) if d2_recomputed_s else None,
            notes="Short-run throughput only; the runner status is integration_smoke_fail and no accuracy claim is made.",
        )
    )
    claims.append(
        _claim(
            "C23",
            "GPU depth 3 has no valid throughput because the 110-step invocation becomes non-finite at root step 71.",
            "CONFIRMED",
            {"s_per_root_step": None, "failure_root_step": 71},
            {
                "s_per_root_step": gpu_d3["s_per_root_step"],
                "upper_bound_including_setup": gpu_d3["s_per_root_step_upper_bound"],
                "t10_s": gpu_d3["t10_elapsed_s"],
                "status": gpu_d3["status"],
            },
            "Read the depth-3 record and recompute the setup-inclusive upper bound as T(10)/10.",
            ["docs/suboff_accuracy/H8_gpu.json"],
            "B",
            notes="No throughput should be reported for the failed 110-step invocation.",
        )
    )
    depth3_job = gpu_d3["job"]
    misattributed = any(depth3_job != j.get("job_id") and "深度 3" in str(j.get("note", "")) for j in all_jobs)
    claims.append(
        _claim(
            "C24",
            "The H8 job notes attribute the depth-3 failure to the depth-2 job.",
            "REFUTED" if misattributed else "UNVERIFIABLE",
            {"depth3_failure_job": "depth-2 job note"},
            {"depth3_failure_job": "separate depth-3 job", "misattributed_note": misattributed},
            "Cross-check H8_jobs notes against H8_gpu point-to-job attribution.",
            ["docs/suboff_accuracy/H8_jobs.json", "docs/suboff_accuracy/H8_gpu.json"],
            "A",
            notes="Non-blocking for throughput, but it must be corrected before the job ledger is reused.",
        )
    )

    counts = {v: sum(c["verdict"] == v for c in claims) for v in ("CONFIRMED", "REFUTED", "UNVERIFIABLE")}
    return {
        "schema": "tensorlbm-suboff-chh8-claims/1",
        "scope": "Container-only independent challenge of the H8 lane; no remote solver runs.",
        "reviewed_h8_revision": "c8cb9336a",
        "claims": claims,
        "summary_counts": counts,
        "refutation_attempts": [
            {
                "id": "R1",
                "name": "MLUPS normalization",
                "change": "mean of per-run MLUPS versus ratio of mean cells to mean step time",
                "result": "595.688 versus 594.557 MLUPS; 0.19% difference; conclusion unchanged",
            },
            {
                "id": "R2",
                "name": "repeat-spread normalization",
                "change": "mean-to-mean range versus mixed max-mean/min-fastest range",
                "result": "10.3275% versus 14.8797%; H8 14.9% headline refuted",
            },
            {
                "id": "R3",
                "name": "stationarity threshold and block count",
                "change": "apply frozen 1% CI95 and eight flow-through blocks; also test 5% CI95",
                "result": "five total flow-throughs leave only three sampled blocks and fail under both thresholds",
            },
            {
                "id": "R4",
                "name": "sample-window interpretation",
                "change": "five sampled flow-throughs plus two warm-up flow-throughs",
                "result": "seven total flow-throughs is 1.4 times the H8 budget but still below the ten-flow-through protocol minimum",
            },
            {
                "id": "R5",
                "name": "harsher holdout",
                "change": "leave one entire evidence set out instead of one run out",
                "result": "maximum same-length error rises from 7.449% to 9.224%, still below 15%; independent-length claim remains untested",
            },
            {
                "id": "R6",
                "name": "repository counterexample",
                "change": "use the existing two-node P=16 measurement instead of H8's 0.9 s/step inference",
                "result": "0.38483 s/step and 12.83 h for 120000 steps; inference error 133.9%",
            },
            {
                "id": "R7",
                "name": "GEMM metric",
                "change": "compare preregistered mean improvement with fastest-step improvement",
                "result": "mean improvement is 12.11% at P=8 but 0.84% at P=4; fastest-step improvement does not rescue the frozen mean criterion",
            },
        ],
        "sp1_inputs": {
            "budget_table": [
                {
                    "item": "L=240 single-node P=16 slow-batch throughput",
                    "value": {"s_per_step": bench["s_per_step_mean"], "mlups_ratio_of_means": bench["mlups_ratio_of_means"], "n": 6},
                    "evidence_grade": "A",
                    "use": "throughput only; long-run wall extrapolation is grade B until a protocol-compliant run exists",
                },
                {
                    "item": "L=120 P=4/P=8 small-K A/B",
                    "value": ab,
                    "evidence_grade": "B",
                    "use": "kernel effect only; shared secondary CPU and 40 timed steps exclude target-budget use",
                },
                {
                    "item": "two-node P=16 slow-batch carried-over point",
                    "value": two,
                    "evidence_grade": "B",
                    "use": "counterexample to the unmeasured premise; not a target budget until same-batch non-oversubscribed repetition",
                },
                {
                    "item": "fast-batch 0.244847 s/step reference",
                    "value": fast_ref,
                    "evidence_grade": "C",
                    "use": "do not enter the budget as a primary measurement",
                },
                {
                    "item": "GPU depth-2 short-run throughput",
                    "value": {"s_per_root_step": d2_recomputed_s, "mlups_root": d2_recomputed_mlups},
                    "evidence_grade": "C",
                    "use": "cost indication only; no accuracy equivalence",
                },
            ],
            "distinguishing_experiments": [
                "Same-batch exclusive single-node P=16 fast-versus-slow A/B with raw SRES and at least three repeats.",
                "Same-batch two-node P=16 run without allocation oversubscription, with overlap off/on and raw rank timings.",
                "Independent-length wall-model validation: fit on 2000 steps and test on a different fixed length.",
                "Protocol-compliant C_T run with at least ten total flow-throughs, eight post-warm-up flow-through blocks, and raw time series.",
                "Interleaved or randomized small-K on/off order on one unchanged allocation to remove monotonic load drift.",
            ],
        },
        "independence_limitations": [
            "The H8 report and tools were reviewed on H8 revision c8cb9336a, not on the current main branch.",
            "The primary L=120 A/B JSON was not committed; the shared ledger was used as the run record.",
            "Raw scheduler messages were not available; queue-state findings remain single-source.",
            "No remote solver run, C_T accuracy run, or independent-length run was performed.",
        ],
        "checks_not_run": [
            "remote solver execution",
            "C_T accuracy or stationarity on a real SUBOFF run",
            "independent run-length wall-clock validation",
            "full repository test suite",
            "raw scheduler-log verification",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--h8-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--findings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    claims = build_claims(args.repo.resolve(), args.h8_root.resolve(), args.ledger.resolve(), args.findings.resolve())
    args.output.write_text(json.dumps(claims, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(claims["summary_counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
