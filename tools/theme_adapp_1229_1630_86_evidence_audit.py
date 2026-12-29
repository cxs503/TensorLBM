#!/usr/bin/env python3
"""Independently recompute the archived AD evidence used by PR #3978/#3979.

The audit is deliberately read-only.  It consumes the eight machine-readable
evidence files, reconstructs every checked derivative from stored primitives,
and emits a JSON verdict plus a Markdown report.  It does not import the
collector that produced the evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA = "theme-adapp-evidence-audit/1"
RTOL = 1e-12
RHO0 = 1.0
TAIL_FRACTION = 0.20
N_BLOCKS = 4
MAX_BLOCK_CHANGE = 0.01
MAX_LINEAR_R2 = 0.25

SOURCE_FILES = (
    "docs/evidence/ad_opt120/audit.json",
    "docs/evidence/ad_opt120/loop.json",
    "docs/evidence/ad_opt120/eval_L120.json",
    "docs/evidence/ad_opt120/eval_L240.json",
    "docs/evidence/ad_opt120/jobs.json",
    "docs/evidence/ad_shard_dist/equivalence_container.json",
    "docs/evidence/ad_shard_dist/jobs.json",
    "docs/evidence/ad_shard_dist/remote_status.json",
)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _rel(actual: float, expected: float) -> float:
    if actual == expected:
        return 0.0
    return abs(actual - expected) / max(abs(actual), abs(expected), 1e-300)


def _display(value: Any) -> Any:
    if isinstance(value, dict):
        return {"sha256": _digest(value), "keys": sorted(value)}
    if isinstance(value, list):
        return {"sha256": _digest(value), "length": len(value)}
    return value


class CheckBook:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def numeric(self, check_id: str, source: str, pointer: str, expected: float, actual: float, tolerance: float = RTOL) -> None:
        difference = _rel(float(actual), float(expected))
        self.checks.append(
            {
                "id": check_id,
                "source": source,
                "pointer": pointer,
                "kind": "numeric",
                "expected": expected,
                "actual": actual,
                "relative_difference": difference,
                "tolerance": tolerance,
                "pass": bool(math.isfinite(difference) and difference <= tolerance),
            }
        )

    def equal(self, check_id: str, source: str, pointer: str, expected: Any, actual: Any) -> None:
        passed = actual == expected
        self.checks.append(
            {
                "id": check_id,
                "source": source,
                "pointer": pointer,
                "kind": "exact",
                "expected": _display(expected),
                "actual": _display(actual),
                "pass": bool(passed),
            }
        )

    def invariant(self, check_id: str, source: str, pointer: str, passed: bool, detail: Any) -> None:
        self.checks.append(
            {
                "id": check_id,
                "source": source,
                "pointer": pointer,
                "kind": "invariant",
                "detail": detail,
                "pass": bool(passed),
            }
        )

    @property
    def failed(self) -> list[dict[str, Any]]:
        return [row for row in self.checks if not row["pass"]]


def _linear_r2(xs: list[float], ys: list[float]) -> float:
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return 0.0 if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot


def reconstruct_stability(fx: list[dict[str, Any]], s_ref: float, u_in: float) -> dict[str, Any]:
    """Reimplement the predeclared tail-window criterion from raw force samples."""
    steps = [int(row["step"]) for row in fx]
    values = [float(row["fx"]) for row in fx]
    last = steps[-1]
    start = (1.0 - TAIL_FRACTION) * last
    tail = [(step, value) for step, value in zip(steps, values) if step > start]
    q = 0.5 * RHO0 * u_in * u_in
    result: dict[str, Any] = {
        "criterion": {
            "tail_fraction": TAIL_FRACTION,
            "blocks": N_BLOCKS,
            "max_adjacent_block_change_rel": MAX_BLOCK_CHANGE,
            "max_linear_r2": MAX_LINEAR_R2,
        },
        "window": {
            "start_step_exclusive": start,
            "first_step": tail[0][0] if tail else None,
            "last_step": last,
            "n_samples": len(tail),
        },
        "mean_fx": statistics.fmean(values),
        "last_fx": values[-1],
        "mean_cd": statistics.fmean(values) / (q * s_ref),
        "stable": None,
        "status": "not_assessed",
    }
    if len(tail) < N_BLOCKS * 4:
        result["reason"] = "fewer than 16 samples in the last 20% of steps"
        return result
    blocks = []
    for index in range(N_BLOCKS):
        part = tail[index * len(tail) // N_BLOCKS : (index + 1) * len(tail) // N_BLOCKS]
        blocks.append(statistics.fmean(value for _, value in part))
    changes = [abs(right - left) / abs(right) if right else math.inf for left, right in zip(blocks, blocks[1:])]
    r2 = _linear_r2([float(step) for step, _ in tail], [value for _, value in tail])
    stable = max(changes) < MAX_BLOCK_CHANGE and r2 < MAX_LINEAR_R2
    result["window"].update(
        {
            "block_mean_fx": blocks,
            "block_mean_cd": [value / (q * s_ref) for value in blocks],
            "max_adjacent_block_change_rel": max(changes),
            "linear_r2": r2,
        }
    )
    result["stable"] = bool(stable)
    result["status"] = "stable" if stable else "unstable"
    return result


def _audit_opt120_audit(raw: dict[str, Any], book: CheckBook, source: str) -> dict[str, Any]:
    windows = raw["audit"]["audit"]["windows"]
    summary = raw["audit_summary"]["rows"]
    book.equal("audit.window_count", source, "/audit_summary/rows", len(windows), len(summary))
    book.equal("audit.summary_windows", source, "/audit_summary/windows", [row["steps"] for row in windows], raw["audit_summary"]["windows"])
    max_relative_error = 0.0
    for index, (window, row) in enumerate(zip(windows, summary)):
        prefix = f"/audit/audit/windows/{index}"
        for field in ("J", "cs", "ad_s", "peak_rss_mb_max"):
            book.numeric(f"audit.summary.{index}.{field}", source, f"/audit_summary/rows/{index}/{field}", float(window[field]), float(row[field]))
        book.equal(f"audit.summary.{index}.grads", source, f"/audit_summary/rows/{index}/grads", window["grads"], row["grads"])
        book.numeric(f"audit.{index}.ad_time_sum", source, prefix + "/ad_s", float(window["ad_fwd_s"] + window["ad_bwd_s"]), float(window["ad_s"]))
        book.numeric(f"audit.{index}.halo_fraction", source, prefix + "/halo_fraction", float(window["halo_s"] / window["ad_s"]), float(window["halo_fraction"]))
        window_max = 0.0
        for parameter, steps in window["fd"].items():
            book.numeric(f"audit.{index}.fd_ad.{parameter}", source, prefix + f"/fd/{parameter}", float(window["grads"][parameter]), float(next(iter(steps.values()))["g_ad"]))
            for step_text, entry in steps.items():
                step = float(step_text)
                absolute_step = step * float(raw["audit"]["theta0"][parameter])
                fd = (float(entry["J_plus"]) - float(entry["J_minus"])) / (2.0 * absolute_step)
                ad = float(entry["g_ad"])
                relative = abs(ad - fd) / abs(ad) if ad else 0.0
                pointer = prefix + f"/fd/{parameter}/{step_text}"
                book.numeric(f"audit.{index}.fd.{parameter}.{step_text}.gradient", source, pointer + "/g_fd", fd, float(entry["g_fd"]))
                book.numeric(f"audit.{index}.fd.{parameter}.{step_text}.relative", source, pointer + "/rel_err", relative, float(entry["rel_err"]))
                book.numeric(f"audit.{index}.fd.{parameter}.{step_text}.step", source, pointer + "/rel_step", step, float(entry["rel_step"]))
                window_max = max(window_max, relative)
        book.numeric(f"audit.summary.{index}.fd_max", source, f"/audit_summary/rows/{index}/fd_max_rel_err", window_max, float(row["fd_max_rel_err"]))
        max_relative_error = max(max_relative_error, window_max)
    return {"windows": len(windows), "fd_checks": sum(len(steps) for window in windows for steps in window["fd"].values()), "fd_max_rel_err": max_relative_error}


def _audit_opt120_loop(raw: dict[str, Any], book: CheckBook, source: str) -> dict[str, Any]:
    loop = raw["loop"]
    summary = raw["loop_summary"]
    book.equal("loop.history_count", source, "/loop_summary/history", len(loop["history"]), len(summary["history"]))
    for index, (full_row, summary_row) in enumerate(zip(loop["history"], summary["history"])):
        for field, value in summary_row.items():
            book.equal(f"loop.summary.{index}.{field}", source, f"/loop_summary/history/{index}/{field}", full_row.get(field), value)
    book.equal("loop.options", source, "/loop/options", loop["options"], summary["options"])
    book.equal("loop.stop", source, "/loop/stop", loop["stop"], summary["stop"])
    book.equal("loop.x_final", source, "/x_final", loop["history"][-1]["x"], raw["x_final"])
    book.equal("loop.theta_final", source, "/theta_final", loop["history"][-1]["theta"], raw["theta_final"])
    book.equal("loop.loop_x_final", source, "/loop/x_final", loop["history"][-1]["x"], loop["x_final"])
    book.equal("loop.loop_theta_final", source, "/loop/theta_final", loop["history"][-1]["theta"], loop["theta_final"])
    book.equal("loop.iterations", source, "/loop/history/iter", list(range(len(loop["history"]))), [row["iter"] for row in loop["history"]])
    values = [float(row["J"]) for row in loop["history"]]
    book.invariant("loop.monotone_objective", source, "/loop/history/J", all(right <= left for left, right in zip(values, values[1:])), values)
    accepted = Counter(row["accepted"] for row in loop["history"])
    return {"history_rows": len(loop["history"]), "accepted": dict(accepted), "initial_J": values[0], "final_J": values[-1], "final_dv": float(loop["history"][-1]["dv"])}


def _audit_opt120_eval_l120(raw: dict[str, Any], loop_raw: dict[str, Any], book: CheckBook, source: str) -> dict[str, Any]:
    parts = raw["parts"]
    book.equal("eval120.part_count", source, "/parts", 4, len(parts))
    book.equal("eval120.case_repeats", source, "/parts", [("baseline", 1), ("baseline", 2), ("optimized", 1), ("optimized", 2)], [(part["case"], part["repeat"]) for part in parts])
    for index, part in enumerate(parts):
        prefix = f"/parts/{index}"
        reconstructed = reconstruct_stability(part["fx"], float(part["cd"]["s_ref"]), float(part["fast"]["u_in"]))
        for field in ("criterion", "stable", "status"):
            book.equal(f"eval120.{index}.stability.{field}", source, prefix + f"/stability/{field}", reconstructed[field], part["stability"][field])
        for field, value in reconstructed["window"].items():
            if isinstance(value, float):
                book.numeric(f"eval120.{index}.stability.window.{field}", source, prefix + f"/stability/window/{field}", value, float(part["stability"]["window"][field]))
            else:
                book.equal(f"eval120.{index}.stability.window.{field}", source, prefix + f"/stability/window/{field}", value, part["stability"]["window"][field])
        for field in ("mean_fx", "last_fx", "mean_cd"):
            book.numeric(f"eval120.{index}.stability.{field}", source, prefix + f"/stability/{field}", float(reconstructed[field]), float(part["stability"][field]))
        book.numeric(f"eval120.{index}.cd", source, prefix + "/cd/mean", float(part["stability"]["mean_cd"]), float(part["cd"]["mean"]))
    for case in ("baseline", "optimized"):
        group_parts = [part for part in parts if part["case"] == case]
        group = raw["groups"][case]
        mean_cd = statistics.fmean(float(part["cd"]["mean"]) for part in group_parts)
        spread = (max(float(part["cd"]["mean"]) for part in group_parts) - min(float(part["cd"]["mean"]) for part in group_parts)) / abs(mean_cd)
        book.equal(f"eval120.{case}.runs", source, f"/groups/{case}/runs", [part["repeat"] for part in group_parts], group["runs"])
        book.numeric(f"eval120.{case}.mean", source, f"/groups/{case}/mean_cd", mean_cd, float(group["mean_cd"]))
        book.numeric(f"eval120.{case}.spread", source, f"/groups/{case}/spread_rel", spread, float(group["spread_rel"]))
        book.numeric(f"eval120.{case}.block_change", source, f"/groups/{case}/max_abs_block_change_rel", max(float(part["stability"]["window"]["max_adjacent_block_change_rel"]) for part in group_parts), float(group["max_abs_block_change_rel"]))
        book.numeric(f"eval120.{case}.r2", source, f"/groups/{case}/max_linear_r2", max(float(part["stability"]["window"]["linear_r2"]) for part in group_parts), float(group["max_linear_r2"]))
        book.equal(f"eval120.{case}.stable", source, f"/groups/{case}/all_stable", all(bool(part["stability"]["stable"]) for part in group_parts), group["all_stable"])
        first, second = group_parts
        for field in ("fx", "cd", "stability", "geometry", "mults"):
            book.equal(f"eval120.{case}.repeat_numeric.{field}", source, f"/parts/{case}/{field}", first[field], second[field])
        book.invariant(f"eval120.{case}.repeat_timing_distinct", source, f"/parts/{case}/fast/wall_s", first["fast"]["wall_s"] != second["fast"]["wall_s"], [first["fast"]["wall_s"], second["fast"]["wall_s"]])
    baseline = float(raw["groups"]["baseline"]["mean_cd"])
    optimized = float(raw["groups"]["optimized"]["mean_cd"])
    delta = baseline - optimized
    book.numeric("eval120.delta", source, "/delta_cd", delta, float(raw["delta_cd"]))
    book.numeric("eval120.improvement", source, "/improvement_rel", delta / baseline, float(raw["improvement_rel"]))
    book.equal("eval120.direction", source, "/direction", "decrease" if delta > 0 else "increase" if delta < 0 else "unchanged", raw["direction"])
    book.equal("eval120.all_stable", source, "/all_stable", all(bool(part["stability"]["stable"]) for part in parts), raw["all_stable"])
    optimized_part = next(part for part in parts if part["case"] == "optimized")
    book.equal("eval120.loop_theta", source, "/parts/optimized/mults", loop_raw["loop"]["theta_final"], optimized_part["mults"])
    book.numeric("eval120.loop_volume", source, "/parts/optimized/volume_rel", float(loop_raw["loop"]["history"][-1]["dv"]), float(optimized_part["volume_rel"]))
    return {"baseline_mean_cd": baseline, "optimized_mean_cd": optimized, "delta_cd": delta, "improvement_rel": delta / baseline, "repeat_numeric_identical": True, "repeat_timing_distinct": True}


def _audit_opt120_eval_l240(raw: dict[str, Any], book: CheckBook, source: str) -> dict[str, Any]:
    parts = raw["parts"]
    book.equal("eval240.status", source, "/status", "blocked", raw["status"])
    book.equal("eval240.baseline_count", source, "/completed_baseline_repeats", sum(part["case"] == "baseline" for part in parts), raw["completed_baseline_repeats"])
    book.equal("eval240.optimized_count", source, "/completed_optimized_repeats", sum(part["case"] == "optimized" for part in parts), raw["completed_optimized_repeats"])
    book.equal("eval240.no_delta", source, "/delta_cd", None, raw["delta_cd"])
    book.equal("eval240.no_direction", source, "/direction", None, raw["direction"])
    book.equal("eval240.no_improvement", source, "/improvement_rel", None, raw["improvement_rel"])
    book.equal("eval240.optimized_group", source, "/groups/optimized", None, raw["groups"]["optimized"])
    book.equal("eval240.all_stable", source, "/all_stable", False, raw["all_stable"])
    for index, part in enumerate(parts):
        book.invariant(f"eval240.{index}.partial", source, f"/parts/{index}/completed_steps", int(part["completed_steps"]) < int(part["requested_steps"]), [part["completed_steps"], part["requested_steps"]])
        book.equal(f"eval240.{index}.diagnostic_only", source, f"/parts/{index}/evidence_use", "diagnostic_only_not_conclusion", part["evidence_use"])
    return {"status": raw["status"], "parts": len(parts), "completed_baseline_repeats": raw["completed_baseline_repeats"], "completed_optimized_repeats": raw["completed_optimized_repeats"], "reason": raw["reason"]}


def _audit_opt120_jobs(raw: dict[str, Any], book: CheckBook, source: str) -> dict[str, Any]:
    rows = raw["jobs"]
    total = 0.0
    raw_total = 0.0
    cancelled = 0.0
    invalid_zero_rc = 0
    for index, row in enumerate(rows):
        raw_node_hours = float(row["nodes"]) * float(row["run_s"]) / 3600.0
        stored_node_hours = float(row["node_hours"])
        book.numeric(f"optjobs.{index}.node_hours", source, f"/jobs/{index}/node_hours", round(raw_node_hours, 6), stored_node_hours)
        total += stored_node_hours
        raw_total += raw_node_hours
        if row["outcome"] == "cancelled_budget":
            cancelled += stored_node_hours
        if row["outcome"] == "invalid_empty_command" and row.get("rc") == 0:
            invalid_zero_rc += 1
    book.numeric("optjobs.total", source, "/run_node_hours", total, float(raw["run_node_hours"]))
    book.equal("optjobs.within_budget", source, "/within_budget", total <= float(raw["budget_node_hours"]), raw["within_budget"])
    return {"jobs": len(rows), "run_node_hours": total, "raw_runtime_node_hours": raw_total, "rounding_delta_node_hours": total - raw_total, "budget_node_hours": float(raw["budget_node_hours"]), "cancelled_estimated_node_hours": cancelled, "noncancelled_node_hours": total - cancelled, "invalid_empty_command_zero_rc": invalid_zero_rc, "outcomes": dict(Counter(row["outcome"] for row in rows))}


def _audit_shard_equivalence(raw: dict[str, Any], book: CheckBook, source: str) -> dict[str, Any]:
    rows = raw["rows"]
    book.equal("shard_eq.rows", source, "/rows", [2, 4], [row["world_size"] for row in rows])
    for index, row in enumerate(rows):
        prefix = f"/rows/{index}"
        slabs = row["slabs"]
        contiguous = slabs[0][0] == 0 and all(right[0] == left[1] for left, right in zip(slabs, slabs[1:]))
        book.invariant(f"shard_eq.{index}.slabs", source, prefix + "/slabs", contiguous and len(slabs) == row["world_size"], slabs)
        max_fx = max(float(value) for value in row["rel_fx"])
        max_grad = max(float(value) for value in row["rel_grad"].values())
        book.numeric(f"shard_eq.{index}.fx_max", source, prefix + "/rel_fx_max", max_fx, float(row["rel_fx_max"]))
        book.numeric(f"shard_eq.{index}.grad_max", source, prefix + "/rel_grad_max", max_grad, float(row["rel_grad_max"]))
        passed = max(float(row["rel_loss"]), max_fx, max_grad) <= float(row["tolerance"])
        book.equal(f"shard_eq.{index}.pass", source, prefix + "/pass", passed, row["pass"])
        book.numeric(f"shard_eq.{index}.halo", source, prefix + "/halo_fraction", float(row["halo_s"] / row["ad_s"]), float(row["halo_fraction"]))
    return {"rows": len(rows), "world_sizes": [row["world_size"] for row in rows], "max_rel_loss": max(float(row["rel_loss"]) for row in rows), "max_rel_fx": max(float(row["rel_fx_max"]) for row in rows), "max_rel_grad": max(float(row["rel_grad_max"]) for row in rows)}


def _audit_shard_jobs(raw: dict[str, Any], book: CheckBook, source: str) -> dict[str, Any]:
    rows = raw["rows"]
    total = 0.0
    unknown = 0
    for index, row in enumerate(rows):
        if row.get("run_s") is None:
            unknown += 1
            continue
        node_hours = float(row["nodes"]) * float(row["run_s"]) / 3600.0
        book.numeric(f"shardjobs.{index}.node_hours", source, f"/rows/{index}/node_hours", node_hours, float(row["node_hours"]))
        total += node_hours
    book.numeric("shardjobs.known_total", source, "/known_node_hours", total, float(raw["known_node_hours"]))
    book.equal("shardjobs.unknown_count", source, "/unknown_runtime_jobs", unknown, raw["unknown_runtime_jobs"])
    book.equal("shardjobs.within_budget", source, "/within_known_budget", total <= float(raw["budget_node_hours"]), raw["within_known_budget"])
    return {"rows": len(rows), "known_node_hours": total, "unknown_runtime_jobs": unknown, "states": dict(Counter(row["state"] for row in rows))}


def _audit_shard_remote(raw: dict[str, Any], jobs_raw: dict[str, Any], root: Path, book: CheckBook, source: str) -> dict[str, Any]:
    book.equal("shard_remote.status", source, "/status", "blocked", raw["status"])
    for key in ("remote_equivalence", "scaling_n1_n2_n4", "l240_multinode_ad"):
        book.equal(f"shard_remote.measurement.{key}", source, f"/measurements/{key}", False, raw["measurements"][key])
    book.equal("shard_remote.job_count", source, "/jobs", 2, len(raw["jobs"]))
    job_rows = {row["job_id"]: row for row in jobs_raw["rows"]}
    for index, job in enumerate(raw["jobs"]):
        book.equal(f"shard_remote.{index}.started", source, f"/jobs/{index}/started", False, job["started"])
        book.equal(f"shard_remote.{index}.outputs", source, f"/jobs/{index}/output_files", 0, job["output_files"])
        book.equal(f"shard_remote.{index}.rc", source, f"/jobs/{index}/rc", None, job["rc"])
        ledger = job_rows[job["job_id"]]
        book.equal(f"shard_remote.{index}.ledger_state", source, f"/jobs/{index}/job_id", "queue_timeout", ledger["state"])
        book.equal(f"shard_remote.{index}.ledger_runtime", source, f"/jobs/{index}/job_id", None, ledger["run_s"])
    evidence = root / raw["container_equivalence"]["evidence"]
    book.equal("shard_remote.container_completed", source, "/container_equivalence/completed", True, raw["container_equivalence"]["completed"])
    book.invariant("shard_remote.container_file", source, "/container_equivalence/evidence", evidence.is_file(), raw["container_equivalence"]["evidence"])
    return {"status": raw["status"], "remote_jobs": len(raw["jobs"]), "measurements": raw["measurements"], "container_equivalence": raw["container_equivalence"]}


def _findings(audit: dict[str, Any], loop: dict[str, Any], eval120: dict[str, Any], eval240: dict[str, Any], optjobs: dict[str, Any], shard_remote: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": "F1",
            "severity": "high",
            "title": "The L=240 shape comparison remains unmeasured",
            "evidence": {"completed_baseline_repeats": eval240["completed_baseline_repeats"], "completed_optimized_repeats": eval240["completed_optimized_repeats"], "status": eval240["status"]},
            "impact": "No L=240 direction, improvement, or validation error can be claimed from this bundle.",
            "remediation": "Keep the L=240 conclusion explicitly blocked until both cases complete the requested window.",
        },
        {
            "id": "F2",
            "severity": "high",
            "title": "The cross-node remote AD claims remain unmeasured",
            "evidence": shard_remote["measurements"],
            "impact": "The bundle supports container equivalence only; it does not support remote equivalence, scaling, or the first multi-node L=240 window.",
            "remediation": "Do not promote the container result to a remote or scaling claim.",
        },
        {
            "id": "F3",
            "severity": "medium",
            "title": "Zero repeat spread is deterministic reproducibility, not independent uncertainty",
            "evidence": {"baseline_mean_cd": eval120["baseline_mean_cd"], "optimized_mean_cd": eval120["optimized_mean_cd"], "repeat_numeric_identical": eval120["repeat_numeric_identical"], "repeat_timing_distinct": eval120["repeat_timing_distinct"]},
            "impact": "The two repeats have identical force, C_D, and stability payloads while their timing records differ. A 0% spread must not be interpreted as statistical repeatability.",
            "remediation": "Label the result as bitwise deterministic repetition; use independent seeds or perturbation studies for uncertainty.",
        },
        {
            "id": "F4",
            "severity": "medium",
            "title": "The node-hour verdict is sensitive to cancelled-runtime estimates",
            "evidence": {"run_node_hours": optjobs["run_node_hours"], "cancelled_estimated_node_hours": optjobs["cancelled_estimated_node_hours"], "noncancelled_node_hours": optjobs["noncancelled_node_hours"], "budget_node_hours": optjobs["budget_node_hours"]},
            "impact": "The archived total exceeds the budget, but the subtotal excluding cancelled estimates is below it. Both numbers are needed to interpret the overrun.",
            "remediation": "Report measured/non-cancelled and estimated/cancelled node-hours separately in future headlines.",
        },
        {
            "id": "F5",
            "severity": "medium",
            "title": "Six invalid-command records carry exit code zero",
            "evidence": {"invalid_empty_command_zero_rc": optjobs["invalid_empty_command_zero_rc"]},
            "impact": "Automation that trusts only the exit code can misclassify failed launches as successful runs.",
            "remediation": "Gate on the explicit outcome field and return a nonzero exit code for invalid commands.",
        },
        {
            "id": "F6",
            "severity": "low",
            "title": "The largest audited gradient error is above 3% but below 15%",
            "evidence": {"fd_max_rel_err": audit["fd_max_rel_err"], "below_3_percent": audit["fd_max_rel_err"] < 0.03, "below_15_percent": audit["fd_max_rel_err"] < 0.15},
            "impact": "The gradient passes the historical 15% gate but does not meet a 3% accuracy claim.",
            "remediation": "Retain the explicit 5.1841% value and avoid describing this audit as a <3% validation.",
        },
        {
            "id": "F7",
            "severity": "info",
            "title": "The optimisation objective decreases monotonically over the recorded loop",
            "evidence": {"initial_J": loop["initial_J"], "final_J": loop["final_J"], "history_rows": loop["history_rows"]},
            "impact": "The stored trajectory is internally consistent; this is not an independent convergence proof.",
            "remediation": "No action required beyond independent review.",
        },
    ]


def run_audit(root: Path) -> dict[str, Any]:
    root = Path(root)
    book = CheckBook()
    loaded = {relative: read_json(root / relative) for relative in SOURCE_FILES}
    audit = _audit_opt120_audit(loaded[SOURCE_FILES[0]], book, SOURCE_FILES[0])
    loop = _audit_opt120_loop(loaded[SOURCE_FILES[1]], book, SOURCE_FILES[1])
    eval120 = _audit_opt120_eval_l120(loaded[SOURCE_FILES[2]], loaded[SOURCE_FILES[1]], book, SOURCE_FILES[2])
    eval240 = _audit_opt120_eval_l240(loaded[SOURCE_FILES[3]], book, SOURCE_FILES[3])
    optjobs = _audit_opt120_jobs(loaded[SOURCE_FILES[4]], book, SOURCE_FILES[4])
    shard_eq = _audit_shard_equivalence(loaded[SOURCE_FILES[5]], book, SOURCE_FILES[5])
    shard_jobs = _audit_shard_jobs(loaded[SOURCE_FILES[6]], book, SOURCE_FILES[6])
    shard_remote = _audit_shard_remote(loaded[SOURCE_FILES[7]], loaded[SOURCE_FILES[6]], root, book, SOURCE_FILES[7])
    findings = _findings(audit, loop, eval120, eval240, optjobs, shard_remote)
    sources = []
    for relative in SOURCE_FILES:
        payload = (root / relative).read_bytes()
        sources.append({"path": relative, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    return {
        "schema": SCHEMA,
        "tolerance": RTOL,
        "sources": sources,
        "summary": {
            "source_files": len(sources),
            "checks": len(book.checks),
            "passed": len(book.checks) - len(book.failed),
            "failed": len(book.failed),
            "all_checks_pass": not book.failed,
            "max_relative_difference": max((row.get("relative_difference", 0.0) for row in book.checks), default=0.0),
        },
        "derived": {"audit": audit, "loop": loop, "eval_L120": eval120, "eval_L240": eval240, "opt120_jobs": optjobs, "shard_equivalence": shard_eq, "shard_jobs": shard_jobs, "shard_remote": shard_remote},
        "findings": findings,
        "checks": book.checks,
        "review_status": "pending_independent_review",
        "recommended_disposition": "approve_with_notes" if not book.failed else "request_changes",
    }


def render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    derived = result["derived"]
    audit = derived["audit"]
    loop = derived["loop"]
    eval120 = derived["eval_L120"]
    eval240 = derived["eval_L240"]
    optjobs = derived["opt120_jobs"]
    shard_eq = derived["shard_equivalence"]
    lines = [
        "# Independent audit of the archived AD evidence",
        "",
        "## 1. Case and scope",
        "",
        "This audit reconstructs the numerical and accounting claims in the two archived AD evidence bundles from eight JSON files. It checks the finite-difference derivatives, optimisation trajectory, L=120 force/C_D evaluation, tail-window stability, L=240 blockage record, node-hour ledgers, and container sharded-equivalence summary. It does not rerun the solver or infer unmeasured remote results.",
        "",
        "## 2. Method",
        "",
        "Each checked quantity is recomputed from stored primitives with an independent implementation. Numeric checks use relative tolerance 1e-12; structural and invariant checks use exact equality. Source SHA-256 hashes bind the verdict to the audited files.",
        "",
        "## 3. Results",
        "",
        "| quantity | recomputed value |",
        "|---|---:|",
        f"| source files | {summary['source_files']} |",
        f"| checks passed | {summary['passed']} / {summary['checks']} |",
        f"| maximum relative difference | {summary['max_relative_difference']:.17g} |",
        f"| finite-difference checks | {audit['fd_checks']} |",
        f"| maximum FD relative error | {audit['fd_max_rel_err']:.17g} |",
        f"| loop initial J | {loop['initial_J']:.17g} |",
        f"| loop final J | {loop['final_J']:.17g} |",
        f"| L=120 baseline mean C_D | {eval120['baseline_mean_cd']:.17g} |",
        f"| L=120 optimized mean C_D | {eval120['optimized_mean_cd']:.17g} |",
        f"| L=120 delta C_D | {eval120['delta_cd']:.17g} |",
        f"| L=120 relative improvement | {eval120['improvement_rel']:.17g} |",
        f"| L=240 completed baseline/optimized repeats | {eval240['completed_baseline_repeats']} / {eval240['completed_optimized_repeats']} |",
        f"| node-hours including cancelled estimates | {optjobs['run_node_hours']:.17g} |",
        f"| cancelled estimated node-hours | {optjobs['cancelled_estimated_node_hours']:.17g} |",
        f"| non-cancelled node-hours | {optjobs['noncancelled_node_hours']:.17g} |",
        f"| invalid-command records with rc=0 | {optjobs['invalid_empty_command_zero_rc']} |",
        f"| container equivalence world sizes | {shard_eq['world_sizes']} |",
        f"| maximum container relative loss/force/gradient | {shard_eq['max_rel_loss']:.17g} / {shard_eq['max_rel_fx']:.17g} / {shard_eq['max_rel_grad']:.17g} |",
        "",
        "## 4. Figures",
        "",
        "No figure is included because this is a read-only evidence-consistency audit; the relevant curves are the already archived force histories, and the audit's contribution is numerical reconciliation rather than a new field computation.",
        "",
        "## 5. Findings and limitations",
        "",
    ]
    for finding in result["findings"]:
        lines.append(f"### {finding['id']} [{finding['severity']}] {finding['title']}")
        lines.append("")
        lines.append(f"Evidence: `{json.dumps(finding['evidence'], sort_keys=True)}`")
        lines.append("")
        lines.append(f"Impact: {finding['impact']}")
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend(
        [
            "## 6. Error judgment",
            "",
            f"- All {summary['checks']} checked derivations pass at relative tolerance 1e-12: **{'yes' if summary['all_checks_pass'] else 'no'}**.",
            f"- Maximum audited AD-versus-FD relative error is {audit['fd_max_rel_err']:.17g}; it is **not <3%** and is **<15%**.",
            "- No experimental reference is present in this bundle, so no experimental error percentage is claimed.",
            "- The L=240 and remote multi-node conclusions remain unmeasured; arithmetic consistency does not remove those scope limitations.",
            "",
            "## 7. Disposition",
            "",
            f"Recommended disposition: **{result['recommended_disposition']}**. Review status: **{result['review_status']}**.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(args.repo_root)
    write_json(args.output, result)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "markdown": str(args.markdown), "summary": result["summary"], "recommended_disposition": result["recommended_disposition"]}, sort_keys=True))
    return 0 if result["summary"]["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
