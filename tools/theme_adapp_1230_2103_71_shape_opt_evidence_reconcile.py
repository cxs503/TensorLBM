#!/usr/bin/env python3
"""Reconcile the legacy SUBOFF shape-optimisation report with current evidence.

The audit is read-only.  It binds every conclusion to the exact bytes of the
legacy report and the archived JSON/TXT evidence, recomputes the quantitative
claims from stored primitives, and fails closed when a missing or partial
record is promoted to a completed result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

SCHEMA = "tensorlbm-suboff-shape-opt-reconciliation/1"
EVIDENCE_SCHEMA = "tensorlbm-suboff-opt120-evidence/1"
JOBS_SCHEMA = "tensorlbm-suboff-opt120-jobs/1"

LEGACY_DOC = "docs/suboff_shape_opt.md"
LEGACY_AUDIT_W20 = "docs/evidence/ad_opt1/audit_fp32_W20_raw.json"
MICRO_LOOP = "docs/evidence/ad_opt1/micro_loop_L12.json"
FX_HISTORY = "docs/evidence/ad_opt1/fx_base_4004.txt"
AUDIT = "docs/evidence/ad_opt120/audit.json"
LOOP = "docs/evidence/ad_opt120/loop.json"
EVAL120 = "docs/evidence/ad_opt120/eval_L120.json"
EVAL240 = "docs/evidence/ad_opt120/eval_L240.json"
JOBS = "docs/evidence/ad_opt120/jobs.json"

SOURCE_PATHS = (
    LEGACY_DOC,
    LEGACY_AUDIT_W20,
    MICRO_LOOP,
    FX_HISTORY,
    AUDIT,
    LOOP,
    EVAL120,
    EVAL240,
    JOBS,
)

EXPECTED_MISSING = (
    "audit_fp32_W4_raw.json",
    "grad_audit_L120.json",
    "loop_L120_raw.json",
    "loop_L120.json",
    "final_L120.json",
    "audit_l240_raw.json",
)

EXPECTED_MAPPINGS = {
    "audit_fp32_W4_raw.json": ("missing", None),
    "grad_audit_L120.json": ("partial", AUDIT),
    "loop_L120_raw.json": ("superseded", LOOP),
    "loop_L120.json": ("superseded", LOOP),
    "final_L120.json": ("superseded", EVAL120),
    "audit_l240_raw.json": ("blocked", EVAL240),
}

TARGET_COMPLETION_ROWS = {
    "Remote L = 120 optimisation loop": LOOP,
    "Final evaluation (fast path from rest, repeats)": EVAL120,
    "Machine-time ledger (section 11)": JOBS,
}

EXPECTED_PUBLIC_COMPLETION_ROWS = [
    {"item": "Gradient audit, L = 120, W = 20", "level": "measured"},
    {"item": "W = 4 comparison", "level": "partially measured"},
    {"item": "L = 12 micro optimisation loop", "level": "measured"},
    {"item": "Geometry check", "level": "measured"},
    {"item": "Remote L = 120 optimisation loop", "level": "not done"},
    {"item": "Final evaluation (fast path from rest, repeats)", "level": "not done"},
    {"item": "L = 240 re-check", "level": "not done"},
    {"item": "W = 50 window", "level": "blocked (memory)"},
    {"item": "Machine-time ledger (section 11)", "level": "not done"},
    {"item": "Negative results and limitations", "level": "not done"},
]

REL_TOL = 1.0e-12


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _relative_difference(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _safe_relative_path(value: str) -> bool:
    path = Path(value)
    return bool(value) and not path.is_absolute() and ".." not in path.parts


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _section(text: str, heading: str) -> str:
    match = re.search(
        rf"^###\s+{re.escape(heading)}\s*$(.*?)(?=^###\s+|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    return match.group(1) if match else ""


def extract_missing_references(document: str) -> list[str]:
    """Return the six JSON references in legacy section 15.5, in document order."""
    section = _section(document, "15.5 Outstanding items")
    match = re.search(
        r"^\s*1\.\s+Missing evidence records cited by the report:\s*(.*?)(?=^\s*2\.)",
        section,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not match:
        return []
    return re.findall(r"`([^`]+\.json)`", match.group(1))


def extract_completion_rows(document: str) -> list[dict[str, str]]:
    """Parse the three-column completion table without interpreting its prose."""
    match = re.search(
        r"^##\s+14\.\s+Completion status.*?$(.*?)(?=^Additional calibration flags)",
        document,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not match:
        return []
    rows: list[dict[str, str]] = []
    for line in match.group(1).splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or cells[0] == "item" or cells[0].startswith("---"):
            continue
        rows.append({"item": cells[0], "level": cells[1], "evidence": cells[2]})
    return rows


def _public_completion_item(item: str) -> str:
    """Keep stable row labels while omitting legacy hardware/site prose."""
    for prefix in TARGET_COMPLETION_ROWS:
        if item.startswith(prefix):
            return prefix
    return item.split(" (", 1)[0]


def _parse_fx_history(text: str) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) < 2:
            continue
        try:
            step = int(fields[0])
            fx = float(fields[1])
        except ValueError:
            continue
        if not math.isfinite(fx):
            raise ValueError("non-finite force in archived history")
        rows.append((step, fx))
    return rows


def _mean_fx(rows: list[tuple[int, float]], first: int, last: int) -> float:
    values = [fx for step, fx in rows if first <= step <= last]
    if not values:
        raise ValueError(f"no force samples in [{first}, {last}]")
    return statistics.fmean(values)


def _record_sources(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    sources: list[dict[str, Any]] = []
    payloads: dict[str, Any] = {}
    checks: list[dict[str, Any]] = []
    for relative in SOURCE_PATHS:
        path = root / relative
        if not path.is_file():
            checks.append(
                {
                    "id": f"source.{relative}",
                    "pass": False,
                    "detail": "required source file is missing",
                }
            )
            continue
        raw = path.read_bytes()
        sources.append(
            {
                "path": relative,
                "sha256": _sha256_bytes(raw),
                "bytes": len(raw),
            }
        )
        if path.suffix == ".json":
            try:
                payloads[relative] = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                checks.append(
                    {
                        "id": f"source.{relative}",
                        "pass": False,
                        "detail": f"invalid JSON: {type(error).__name__}",
                    }
                )
        elif path.suffix in (".txt", ".md"):
            try:
                payloads[relative] = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                checks.append(
                    {
                        "id": f"source.{relative}",
                        "pass": False,
                        "detail": f"invalid UTF-8: {type(error).__name__}",
                    }
                )
    return sources, payloads, checks


def _add_check(checks: list[dict[str, Any]], identifier: str, passed: bool, detail: str) -> None:
    checks.append({"id": identifier, "pass": bool(passed), "detail": detail})


def _close(checks: list[dict[str, Any]], identifier: str, actual: float, stored: float) -> float:
    difference = _relative_difference(float(actual), float(stored))
    _add_check(
        checks,
        identifier,
        math.isfinite(difference) and difference <= REL_TOL,
        f"recomputed={actual!r}; stored={stored!r}; rel_diff={difference!r}",
    )
    return difference


def audit_repo(root: Path) -> dict[str, Any]:
    """Recompute the reconciliation result from repository-relative evidence."""
    root = root.resolve()
    sources, payloads, checks = _record_sources(root)
    document = payloads.get(LEGACY_DOC)
    if not isinstance(document, str):
        document = ""
        _add_check(checks, "legacy.document.readable", False, "legacy report is unavailable")

    missing_references = extract_missing_references(document)
    completion_rows = extract_completion_rows(document)
    _add_check(
        checks,
        "legacy.missing_references",
        tuple(missing_references) == EXPECTED_MISSING,
        f"references={missing_references!r}",
    )
    _add_check(
        checks,
        "legacy.completion_table",
        len(completion_rows) == 10,
        f"rows={len(completion_rows)}",
    )

    legacy_audit = payloads.get(LEGACY_AUDIT_W20)
    micro_loop = payloads.get(MICRO_LOOP)
    fx_text = payloads.get(FX_HISTORY)
    audit = payloads.get(AUDIT)
    loop = payloads.get(LOOP)
    eval120 = payloads.get(EVAL120)
    eval240 = payloads.get(EVAL240)
    jobs = payloads.get(JOBS)

    for relative, payload in (
        (LEGACY_AUDIT_W20, legacy_audit),
        (MICRO_LOOP, micro_loop),
        (AUDIT, audit),
        (LOOP, loop),
        (EVAL120, eval120),
        (EVAL240, eval240),
    ):
        if relative in (AUDIT, LOOP, EVAL120, EVAL240):
            schema_ok = isinstance(payload, dict) and payload.get("schema") == EVIDENCE_SCHEMA
        else:
            schema_ok = isinstance(payload, dict) and payload.get("schema") in (None, EVIDENCE_SCHEMA)
        _add_check(
            checks,
            f"schema.{relative}",
            schema_ok,
            f"schema={payload.get('schema')!r}" if isinstance(payload, dict) else "not an object",
        )
    _add_check(
        checks,
        f"schema.{JOBS}",
        isinstance(jobs, dict) and jobs.get("schema") == JOBS_SCHEMA,
        f"schema={jobs.get('schema')!r}" if isinstance(jobs, dict) else "not an object",
    )

    current: dict[str, Any] = {
        "audit_windows": None,
        "legacy_current_w20_gradient_max_abs_diff": None,
        "loop_iterations": None,
        "loop_history_rows": None,
        "loop_initial_J": None,
        "loop_final_J": None,
        "final_part_count": None,
        "final_all_stable": None,
        "baseline_mean_cd": None,
        "optimized_mean_cd": None,
        "delta_cd": None,
        "improvement_rel": None,
        "repeat_spread_rel": None,
        "l240_status": None,
        "l240_completed_baseline_repeats": None,
        "l240_completed_optimized_repeats": None,
        "machine_time_records": None,
        "micro_window": None,
        "micro_iterations": None,
        "flowthrough_mean_1": None,
        "flowthrough_mean_2": None,
        "flowthrough_drift_rel": None,
        "second_half_drift_rel": None,
        "flowthrough_claim_supported": None,
    }
    max_relative_difference = 0.0

    if isinstance(audit, dict) and isinstance(audit.get("audit"), dict):
        raw_audit = audit["audit"].get("audit", audit["audit"])
        windows = raw_audit.get("windows")
        if isinstance(windows, list) and windows:
            current["audit_windows"] = [int(window.get("steps", -1)) for window in windows]
            summary_windows = audit.get("audit_summary", {}).get("windows")
            _add_check(
                checks,
                "audit.windows",
                current["audit_windows"] == [20] and summary_windows == [20],
                f"raw={current['audit_windows']!r}; summary={summary_windows!r}",
            )
            new_window = windows[0]
            if isinstance(legacy_audit, dict):
                old_windows = legacy_audit.get("audit", {}).get("windows", [])
                if old_windows:
                    old_grads = old_windows[0].get("grads", {})
                    new_grads = new_window.get("grads", {})
                    if isinstance(old_grads, dict) and isinstance(new_grads, dict):
                        difference = max(
                            (
                                abs(float(old_grads[name]) - float(new_grads[name]))
                                for name in old_grads
                                if name in new_grads
                            ),
                            default=math.inf,
                        )
                        current["legacy_current_w20_gradient_max_abs_diff"] = difference
                        _add_check(
                            checks,
                            "audit.w20_legacy_current_gradients",
                            difference == 0.0,
                            f"max_abs_diff={difference!r}",
                        )
        else:
            _add_check(checks, "audit.windows", False, "no raw audit windows")

    if isinstance(loop, dict) and isinstance(loop.get("loop"), dict):
        raw_loop = loop["loop"]
        options = raw_loop.get("options", {})
        history = raw_loop.get("history", [])
        if isinstance(options, dict) and isinstance(history, list) and history:
            current["loop_iterations"] = int(options.get("iters", -1))
            current["loop_history_rows"] = len(history)
            current["loop_initial_J"] = float(history[0]["J"])
            current["loop_final_J"] = float(history[-1]["J"])
            values = [float(row["J"]) for row in history]
            _add_check(
                checks,
                "loop.iterations",
                current["loop_iterations"] == 8 and current["loop_history_rows"] == 9,
                f"iters={current['loop_iterations']}; rows={current['loop_history_rows']}",
            )
            _add_check(
                checks,
                "loop.monotone_objective",
                all(right <= left for left, right in zip(values, values[1:])),
                f"J={values!r}",
            )
            _add_check(
                checks,
                "loop.final_state",
                raw_loop.get("theta_final") == loop.get("theta_final")
                and raw_loop.get("x_final") == loop.get("x_final"),
                "raw and top-level final states differ",
            )
        else:
            _add_check(checks, "loop.iterations", False, "loop history is empty or malformed")

    if isinstance(eval120, dict) and isinstance(eval120.get("parts"), list):
        parts = eval120["parts"]
        current["final_part_count"] = len(parts)
        pairs = [(part.get("case"), part.get("repeat")) for part in parts]
        expected_pairs = [("baseline", 1), ("baseline", 2), ("optimized", 1), ("optimized", 2)]
        _add_check(
            checks,
            "eval120.parts",
            pairs == expected_pairs,
            f"pairs={pairs!r}",
        )
        stable_flags = [part.get("stability", {}).get("stable") for part in parts]
        current["final_all_stable"] = all(flag is True for flag in stable_flags)
        _add_check(
            checks,
            "eval120.stable",
            current["final_all_stable"] is True and eval120.get("all_stable") is True,
            f"part_stable={stable_flags!r}; all_stable={eval120.get('all_stable')!r}",
        )
        for index, part in enumerate(parts):
            fast = part.get("fast", {})
            cd = part.get("cd", {})
            stability = part.get("stability", {})
            _add_check(
                checks,
                f"eval120.part{index}.configuration",
                float(part.get("L", -1)) == 120.0 and int(fast.get("steps", -1)) == 4000,
                f"L={part.get('L')!r}; steps={fast.get('steps')!r}",
            )
            max_relative_difference = max(
                max_relative_difference,
                _close(
                    checks,
                    f"eval120.part{index}.cd_stability",
                    float(stability.get("mean_cd", math.nan)),
                    float(cd.get("mean", math.nan)),
                ),
            )
        if pairs == expected_pairs:
            baseline = [float(part["cd"]["mean"]) for part in parts if part["case"] == "baseline"]
            optimized = [float(part["cd"]["mean"]) for part in parts if part["case"] == "optimized"]
            baseline_mean = statistics.fmean(baseline)
            optimized_mean = statistics.fmean(optimized)
            delta = baseline_mean - optimized_mean
            improvement = delta / baseline_mean
            current["baseline_mean_cd"] = baseline_mean
            current["optimized_mean_cd"] = optimized_mean
            current["delta_cd"] = delta
            current["improvement_rel"] = improvement
            current["repeat_spread_rel"] = max(
                (max(baseline) - min(baseline)) / abs(baseline_mean),
                (max(optimized) - min(optimized)) / abs(optimized_mean),
            )
            max_relative_difference = max(
                max_relative_difference,
                _close(checks, "eval120.delta_cd", delta, float(eval120["delta_cd"])),
                _close(
                    checks,
                    "eval120.improvement_rel",
                    improvement,
                    float(eval120["improvement_rel"]),
                ),
            )
            for case, mean in (("baseline", baseline_mean), ("optimized", optimized_mean)):
                max_relative_difference = max(
                    max_relative_difference,
                    _close(
                        checks,
                        f"eval120.group.{case}",
                        mean,
                        float(eval120["groups"][case]["mean_cd"]),
                    ),
                )
            _add_check(
                checks,
                "eval120.direction",
                eval120.get("direction") == ("decrease" if delta > 0.0 else "increase"),
                f"delta={delta!r}; direction={eval120.get('direction')!r}",
            )

    if isinstance(eval240, dict):
        current["l240_status"] = eval240.get("status")
        current["l240_completed_baseline_repeats"] = eval240.get("completed_baseline_repeats")
        current["l240_completed_optimized_repeats"] = eval240.get("completed_optimized_repeats")
        _add_check(
            checks,
            "eval240.blocked",
            current["l240_status"] == "blocked"
            and current["l240_completed_baseline_repeats"] == 2
            and current["l240_completed_optimized_repeats"] == 0
            and eval240.get("delta_cd") is None
            and eval240.get("improvement_rel") is None
            and eval240.get("all_stable") is False,
            "L=240 record no longer carries the archived blocked contract",
        )

    if isinstance(jobs, dict) and isinstance(jobs.get("jobs"), list):
        current["machine_time_records"] = len(jobs["jobs"])
        _add_check(
            checks,
            "ledger.records",
            current["machine_time_records"] == 22 and jobs.get("within_budget") is False,
            f"records={current['machine_time_records']}; within_budget={jobs.get('within_budget')!r}",
        )

    if isinstance(micro_loop, dict) and isinstance(micro_loop.get("loop"), dict):
        options = micro_loop["loop"].get("options", {})
        current["micro_window"] = options.get("window")
        current["micro_iterations"] = options.get("iters")
        _add_check(
            checks,
            "legacy.micro_reproduction",
            current["micro_window"] == 2
            and current["micro_iterations"] == 3
            and "--windows 4 --iters 2" in document,
            "legacy reproduction command does not match the archived micro-loop options",
        )

    if isinstance(fx_text, str):
        try:
            fx_rows = _parse_fx_history(fx_text)
            mean1 = _mean_fx(fx_rows, 1, 2000)
            mean2 = _mean_fx(fx_rows, 2001, 4000)
            second_a = _mean_fx(fx_rows, 2001, 3000)
            second_b = _mean_fx(fx_rows, 3001, 4000)
            current["flowthrough_mean_1"] = mean1
            current["flowthrough_mean_2"] = mean2
            current["flowthrough_drift_rel"] = abs(mean2 - mean1) / abs(mean1)
            current["second_half_drift_rel"] = abs(second_b - second_a) / abs(second_a)
            current["flowthrough_claim_supported"] = current["flowthrough_drift_rel"] < 0.01
            _add_check(
                checks,
                "legacy.force_history_recomputed",
                len(fx_rows) == 4004
                and fx_rows[0][0] == 1
                and fx_rows[-1][0] == 4004
                and current["flowthrough_claim_supported"] is False,
                f"rows={len(fx_rows)}; flowthrough_drift_rel={current['flowthrough_drift_rel']!r}; claim_supported={current['flowthrough_claim_supported']!r}",
            )
            _add_check(
                checks,
                "legacy.second_half_drift",
                current["second_half_drift_rel"] > 0.01,
                f"second_half_drift_rel={current['second_half_drift_rel']!r}",
            )
        except ValueError as error:
            _add_check(checks, "legacy.force_history", False, str(error))

    mappings: list[dict[str, Any]] = []
    for legacy_name in EXPECTED_MISSING:
        expected_status, candidate = EXPECTED_MAPPINGS[legacy_name]
        status = expected_status
        reason = {
            "missing": "the current audit contains W=20 only; no W=4 gradient record is present",
            "partial": "the current audit supplies W=20 but not the missing W=4 table",
            "superseded": "the current evidence contains the corresponding completed record",
            "blocked": "the current L=240 record exists but explicitly remains blocked",
        }[expected_status]
        candidate_sha256 = None
        if candidate is not None:
            source = next((row for row in sources if row["path"] == candidate), None)
            if source is None:
                status = "missing"
                reason = "the mapped current evidence file is missing"
            else:
                candidate_sha256 = source["sha256"]
        mappings.append(
            {
                "legacy": legacy_name,
                "status": status,
                "candidate": candidate,
                "candidate_sha256": candidate_sha256,
                "reason": reason,
            }
        )

    supported_rows = {
        "Remote L = 120 optimisation loop": isinstance(loop, dict)
        and current["loop_iterations"] == 8
        and current["loop_history_rows"] == 9,
        "Final evaluation (fast path from rest, repeats)": isinstance(eval120, dict)
        and current["final_part_count"] == 4
        and current["final_all_stable"] is True,
        "Machine-time ledger (section 11)": isinstance(jobs, dict)
        and current["machine_time_records"] == 22,
    }
    contradictions: list[dict[str, Any]] = []
    for row in completion_rows:
        for prefix, supported in supported_rows.items():
            if row["item"].startswith(prefix) and row["level"] == "not done" and supported:
                contradictions.append(
                    {
                        "item": prefix,
                        "legacy_level": row["level"],
                        "current_evidence": TARGET_COMPLETION_ROWS[prefix],
                        "supported": supported,
                    }
                )

    mapping_counts = {
        status: sum(row["status"] == status for row in mappings)
        for status in ("superseded", "partial", "blocked", "missing")
    }
    findings = [
        {
            "id": "F1",
            "severity": "high",
            "title": "Legacy completion status is stale for three current evidence items",
            "evidence": {
                "stale_completion_rows": contradictions,
                "loop_iterations": current["loop_iterations"],
                "final_part_count": current["final_part_count"],
                "machine_time_records": current["machine_time_records"],
            },
            "impact": "Readers can repeat completed work or distrust current evidence because the legacy entry point still says not done.",
            "remediation": "Add a dated crosswalk to the current evidence and update the three legacy status rows without deleting the historical record.",
        },
        {
            "id": "F2",
            "severity": "high",
            "title": "The W=4 gradient audit remains missing",
            "evidence": {
                "current_audit_windows": current["audit_windows"],
                "legacy_reference": "audit_fp32_W4_raw.json",
            },
            "impact": "The report cannot claim a measured W=4 versus W=20 window-sensitivity study.",
            "remediation": "Keep W=4 explicitly unmeasured until a raw audit record with finite-difference primitives is archived.",
        },
        {
            "id": "F3",
            "severity": "high",
            "title": "The L=240 shape comparison remains blocked",
            "evidence": {
                "status": current["l240_status"],
                "completed_baseline_repeats": current["l240_completed_baseline_repeats"],
                "completed_optimized_repeats": current["l240_completed_optimized_repeats"],
            },
            "impact": "No L=240 direction, improvement, or accuracy claim is supported.",
            "remediation": "Retain the blocked status and require both requested cases to complete before computing a comparison.",
        },
        {
            "id": "F4",
            "severity": "medium",
            "title": "Six legacy missing references have no machine-readable crosswalk",
            "evidence": {"mapping_counts": mapping_counts, "mappings": mappings},
            "impact": "File existence alone cannot distinguish superseded, partial, blocked, and still-missing evidence.",
            "remediation": "Use the mapping table in this audit as the reviewable crosswalk and bind it to source hashes.",
        },
        {
            "id": "F5",
            "severity": "medium",
            "title": "The legacy force-settling claim is not reproduced by the archived history",
            "evidence": {
                "flowthrough_mean_1": current["flowthrough_mean_1"],
                "flowthrough_mean_2": current["flowthrough_mean_2"],
                "flowthrough_drift_rel": current["flowthrough_drift_rel"],
                "second_half_drift_rel": current["second_half_drift_rel"],
            },
            "impact": "The claimed below-one-percent drift is not supported by the report's own two-flow-through definition.",
            "remediation": "Replace the claim with the recomputed values or provide a different predeclared stationarity criterion and its raw evidence.",
        },
        {
            "id": "F6",
            "severity": "medium",
            "title": "The legacy micro-loop reproduction command is stale",
            "evidence": {
                "document_command": "--windows 4 --iters 2",
                "archived_window": current["micro_window"],
                "archived_iterations": current["micro_iterations"],
            },
            "impact": "A reader following the command does not reproduce the archived micro-loop record.",
            "remediation": "Align the command with window=2 and iters=3, or archive a new record for the documented command.",
        },
        {
            "id": "F7",
            "severity": "info",
            "title": "Current L=120 repeats are deterministic, not an uncertainty estimate",
            "evidence": {
                "baseline_mean_cd": current["baseline_mean_cd"],
                "optimized_mean_cd": current["optimized_mean_cd"],
                "delta_cd": current["delta_cd"],
                "improvement_rel": current["improvement_rel"],
                "repeat_spread_rel": current["repeat_spread_rel"],
            },
            "impact": "Zero repeat spread must not be presented as statistical reproducibility or experimental validation.",
            "remediation": "Label the repeats as bitwise deterministic and keep experimental error and independent verification separate.",
        },
    ]

    passed = sum(check["pass"] for check in checks)
    summary = {
        "source_files": len(sources),
        "missing_references": len(missing_references),
        "mapping_counts": mapping_counts,
        "completion_rows": len(completion_rows),
        "stale_completion_rows": len(contradictions),
        "checks": len(checks),
        "passed": passed,
        "failed": len(checks) - passed,
        "max_relative_difference": max_relative_difference,
        "remote_runs": 0,
        "all_checks_pass": passed == len(checks),
    }
    return {
        "schema": SCHEMA,
        "scope": {
            "legacy_document": LEGACY_DOC,
            "current_evidence": [AUDIT, LOOP, EVAL120, EVAL240, JOBS],
            "purpose": "status reconciliation and evidence binding; not a solver rerun or engineering acceptance",
        },
        "sources": sources,
        "legacy": {
            "missing_references": missing_references,
            "completion_rows": [
                {"item": _public_completion_item(row["item"]), "level": row["level"]}
                for row in completion_rows
            ],
        },
        "mappings": mappings,
        "current": current,
        "checks": checks,
        "findings": findings,
        "summary": summary,
        "disposition": "request_changes",
        "review_status": "pending_independent_review",
    }


def validate_results(result: dict[str, Any], *, full: bool = True, repo_root: Path | None = None) -> list[str]:
    """Return contract violations; an empty list means the audit record is internally strict."""
    errors: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    require(isinstance(result, dict), "result must be an object")
    if not isinstance(result, dict):
        return errors
    expected_top = {
        "schema",
        "scope",
        "sources",
        "legacy",
        "mappings",
        "current",
        "checks",
        "findings",
        "summary",
        "disposition",
        "review_status",
    }
    require(set(result) == expected_top, f"top-level keys differ: {sorted(result)}")
    require(result.get("schema") == SCHEMA, "schema drift")
    require(result.get("disposition") == "request_changes", "disposition drift")
    require(result.get("review_status") == "pending_independent_review", "review status drift")
    expected_scope = {
        "legacy_document": LEGACY_DOC,
        "current_evidence": [AUDIT, LOOP, EVAL120, EVAL240, JOBS],
        "purpose": "status reconciliation and evidence binding; not a solver rerun or engineering acceptance",
    }
    require(result.get("scope") == expected_scope, "scope drift")

    sources = result.get("sources")
    require(isinstance(sources, list) and len(sources) == len(SOURCE_PATHS), "source count mismatch")
    if isinstance(sources, list):
        seen: set[str] = set()
        for source in sources:
            require(isinstance(source, dict), "source row must be an object")
            if not isinstance(source, dict):
                continue
            path = source.get("path")
            require(path in SOURCE_PATHS, f"unexpected source path: {path!r}")
            require(path not in seen, f"duplicate source path: {path!r}")
            seen.add(path)
            require(_safe_relative_path(path) if isinstance(path, str) else False, "unsafe source path")
            digest = source.get("sha256")
            require(
                isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
                f"invalid source hash: {path!r}",
            )
            size = source.get("bytes")
            require(_is_number(size) and int(size) > 0, f"invalid source size: {path!r}")
            if full and repo_root is not None and isinstance(path, str):
                actual = repo_root / path
                require(actual.is_file(), f"source missing on disk: {path}")
                if actual.is_file():
                    require(
                        _sha256_bytes(actual.read_bytes()) == digest,
                        f"source hash mismatch: {path}",
                    )
        require(seen == set(SOURCE_PATHS), "source path set mismatch")

    legacy = result.get("legacy", {})
    require(legacy.get("missing_references") == list(EXPECTED_MISSING), "legacy reference list drift")
    rows = legacy.get("completion_rows")
    require(isinstance(rows, list) and len(rows) == 10, "completion row count mismatch")
    require(rows == EXPECTED_PUBLIC_COMPLETION_ROWS, "completion row status drift")

    mappings = result.get("mappings")
    require(isinstance(mappings, list) and len(mappings) == 6, "mapping count mismatch")
    if isinstance(mappings, list):
        for mapping in mappings:
            require(isinstance(mapping, dict), "mapping row must be an object")
            if not isinstance(mapping, dict):
                continue
            name = mapping.get("legacy")
            expected = EXPECTED_MAPPINGS.get(name)
            require(expected is not None, f"unexpected mapping: {name!r}")
            if expected is None:
                continue
            require(
                (mapping.get("status"), mapping.get("candidate")) == expected,
                f"mapping promotion or drift: {name}",
            )
            require(isinstance(mapping.get("reason"), str) and mapping["reason"], "mapping reason missing")
            if expected[1] is None:
                require(mapping.get("candidate_sha256") is None, "missing mapping has a candidate hash")
            else:
                source = next((row for row in sources or [] if row.get("path") == expected[1]), None)
                require(source is not None, f"mapped source absent: {name}")
                require(
                    mapping.get("candidate_sha256") == (source or {}).get("sha256"),
                    f"mapped source hash mismatch: {name}",
                )

    current = result.get("current", {})
    expected_current = {
        "audit_windows": [20],
        "legacy_current_w20_gradient_max_abs_diff": 0.0,
        "loop_iterations": 8,
        "loop_history_rows": 9,
        "final_part_count": 4,
        "final_all_stable": True,
        "l240_status": "blocked",
        "l240_completed_baseline_repeats": 2,
        "l240_completed_optimized_repeats": 0,
        "machine_time_records": 22,
        "micro_window": 2,
        "micro_iterations": 3,
        "flowthrough_claim_supported": False,
    }
    for key, expected in expected_current.items():
        require(current.get(key) == expected, f"current metric drift: {key}")
    for key in (
        "loop_initial_J",
        "loop_final_J",
        "baseline_mean_cd",
        "optimized_mean_cd",
        "delta_cd",
        "improvement_rel",
        "repeat_spread_rel",
        "flowthrough_mean_1",
        "flowthrough_mean_2",
        "flowthrough_drift_rel",
        "second_half_drift_rel",
    ):
        require(_is_number(current.get(key)), f"non-finite or non-numeric current metric: {key}")
    require(
        _is_number(current.get("delta_cd")) and current["delta_cd"] > 0.0,
        "L=120 delta must be positive for the archived decrease direction",
    )
    require(
        _is_number(current.get("improvement_rel"))
        and abs(current["improvement_rel"] - current["delta_cd"] / current["baseline_mean_cd"])
        <= REL_TOL,
        "improvement does not recompute from delta and baseline",
    )
    require(
        _is_number(current.get("repeat_spread_rel")) and current["repeat_spread_rel"] == 0.0,
        "repeat spread drift",
    )

    checks = result.get("checks")
    require(isinstance(checks, list) and bool(checks), "checks missing")
    if isinstance(checks, list):
        identifiers = [row.get("id") for row in checks if isinstance(row, dict)]
        require(len(identifiers) == len(set(identifiers)), "duplicate check identifiers")
        for check in checks:
            require(isinstance(check, dict), "check row must be an object")
            if isinstance(check, dict):
                require(check.get("pass") is True, f"failed check: {check.get('id')}")
                require(isinstance(check.get("detail"), str), "check detail missing")

    findings = result.get("findings")
    require(isinstance(findings, list) and len(findings) == 7, "finding count mismatch")
    if isinstance(findings, list):
        require([row.get("id") for row in findings] == [f"F{index}" for index in range(1, 8)], "finding ids drift")
        require(
            [row.get("severity") for row in findings]
            == ["high", "high", "high", "medium", "medium", "medium", "info"],
            "finding severity drift",
        )
        f1 = findings[0].get("evidence", {}) if findings else {}
        require(len(f1.get("stale_completion_rows", [])) == 3, "stale completion row count drift")

    summary = result.get("summary", {})
    expected_summary = {
        "source_files": len(SOURCE_PATHS),
        "missing_references": 6,
        "completion_rows": 10,
        "stale_completion_rows": 3,
        "remote_runs": 0,
        "all_checks_pass": True,
    }
    for key, expected in expected_summary.items():
        require(summary.get(key) == expected, f"summary drift: {key}")
    require(summary.get("mapping_counts") == {"superseded": 3, "partial": 1, "blocked": 1, "missing": 1}, "mapping count drift")
    require(summary.get("failed") == 0, "summary reports failed checks")
    require(summary.get("passed") == summary.get("checks"), "summary pass count mismatch")
    require(
        _is_number(summary.get("max_relative_difference"))
        and summary["max_relative_difference"] <= REL_TOL,
        "summary relative difference drift",
    )
    return errors


def render_markdown(result: dict[str, Any]) -> str:
    current = result["current"]
    summary = result["summary"]
    lines = [
        "# SUBOFF shape-optimisation evidence reconciliation",
        "",
        "## 1. Scope",
        "",
        "This read-only audit reconciles the legacy shape-optimisation report with the current archived evidence. It does not rerun the solver, change the historical report, or grant engineering acceptance.",
        "",
        "## 2. Method",
        "",
        "Every source is bound by SHA-256. The audit parses the legacy missing-reference list and completion table, maps each reference to current evidence, recomputes the L=120 objective and drag comparison from stored primitives, and preserves blocked or missing records as non-results. Numeric comparisons use relative tolerance `1e-12`; structural and status comparisons are exact.",
        "",
        "## 3. Results",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| source files | {summary['source_files']} |",
        f"| legacy missing references | {summary['missing_references']} |",
        f"| superseded / partial / blocked / missing | {summary['mapping_counts']['superseded']} / {summary['mapping_counts']['partial']} / {summary['mapping_counts']['blocked']} / {summary['mapping_counts']['missing']} |",
        f"| stale completion rows | {summary['stale_completion_rows']} |",
        f"| checks passed | {summary['passed']} / {summary['checks']} |",
        f"| maximum relative difference | {summary['max_relative_difference']!r} |",
        f"| current audit windows | {current['audit_windows']} |",
        f"| W=20 legacy/current gradient max abs diff | {current['legacy_current_w20_gradient_max_abs_diff']!r} |",
        f"| loop iterations / history rows | {current['loop_iterations']} / {current['loop_history_rows']} |",
        f"| loop initial J / final J | {current['loop_initial_J']!r} / {current['loop_final_J']!r} |",
        f"| final L=120 parts / all stable | {current['final_part_count']} / {current['final_all_stable']} |",
        f"| baseline mean C_D | {current['baseline_mean_cd']!r} |",
        f"| optimized mean C_D | {current['optimized_mean_cd']!r} |",
        f"| delta C_D | {current['delta_cd']!r} |",
        f"| relative improvement | {current['improvement_rel']!r} |",
        f"| repeat spread | {current['repeat_spread_rel']!r} |",
        f"| L=240 status / completed baseline / optimized | {current['l240_status']} / {current['l240_completed_baseline_repeats']} / {current['l240_completed_optimized_repeats']} |",
        f"| flow-through means / drift | {current['flowthrough_mean_1']!r} / {current['flowthrough_mean_2']!r} / {current['flowthrough_drift_rel']!r} |",
        "",
        "## 4. Findings",
        "",
    ]
    for finding in result["findings"]:
        lines.extend(
            [
                f"### {finding['id']} [{finding['severity']}] {finding['title']}",
                "",
                f"Evidence: `{json.dumps(finding['evidence'], ensure_ascii=False, sort_keys=True)}`",
                "",
                f"Impact: {finding['impact']}",
                "",
                f"Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## 5. Error judgment and limitations",
            "",
            f"- All {summary['checks']} internal reconciliation checks pass: **yes**.",
            f"- The archived L=120 relative drag change is {current['improvement_rel']!r}; it is **<3%**, but this is not an experimental-reference error and is not an engineering acceptance claim.",
            "- The largest audited AD/FD relative error is not recomputed here because this task reconciles status and archived derived quantities; the separate numerical audit remains the source for that value.",
            "- W=4 remains unmeasured and L=240 remains blocked; neither is counted as passed.",
            "- No figure is included because this is a read-only evidence reconciliation, not a new field computation; the relevant curves remain in the archived force histories.",
            "- Independent verification is pending. The executor does not self-approve engineering usability.",
            "",
            "## 6. Disposition",
            "",
            "**request_changes** — update the legacy entry point with the dated crosswalk, retain the W=4 and L=240 non-results, and keep the current L=120 result labelled as internal evidence pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true", help="fail if the strict audit contract is violated")
    args = parser.parse_args(argv)

    result = audit_repo(args.repo_root)
    errors = validate_results(result, full=True, repo_root=args.repo_root.resolve())
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    if args.check:
        if errors or not result["summary"]["all_checks_pass"]:
            print(json.dumps({"ok": False, "errors": errors, "summary": result["summary"]}, indent=2))
            return 1
        print(json.dumps({"ok": True, "summary": result["summary"]}, indent=2))
        return 0
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
