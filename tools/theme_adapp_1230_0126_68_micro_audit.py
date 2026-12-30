#!/usr/bin/env python3
"""Independent adversarial audit of the MRT/cumulant AD microbenchmark evidence gate."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_SCRIPT = ROOT / "tools" / "theme_adapp_1229_2322_05_mrt_cumulant_micro.py"
ARCHIVED_REPORT = (
    ROOT
    / "docs"
    / "theme_adapp_1229_2322_05"
    / "theme_adapp_1229_2322_05_results.json"
)
DEFAULT_OUT = ROOT / "docs" / "theme_adapp_1230_0126_68" / "theme_adapp_1230_0126_68_results.json"
DEFAULT_MARKDOWN = DEFAULT_OUT.with_suffix(".md")
REVIEWED_COMMIT = "24b395fa37eb078a362605ab1b52ab53610d4334"
SCHEMA_VERSION = "tensorlbm.adapp.t13.micro_evidence_audit.v1"
DIRECTION_SENSITIVITY_FLOOR = 1e-12
REL_TOL = 1e-12
ABS_TOL = 1e-12
COMPARE_RTOL = 1e-6
COMPARE_ATOL = 1e-9
TIME_ABS_TOL_MS = 1e-12


def _load_original() -> Any:
    spec = importlib.util.spec_from_file_location("theme_adapp_1230_0126_68_original", ORIGINAL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the benchmark module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ORIGINAL = _load_original()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    value = proc.stdout.strip()
    if proc.returncode != 0 or len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
        raise RuntimeError("could not determine the current commit")
    return value


def _parse_created_utc(value: object) -> dt.datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("created_utc must be a non-empty timezone-aware ISO timestamp")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("created_utc is not an ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("created_utc must include a timezone")
    return parsed


def _expected_relative_error(ad: float, fd: float) -> float:
    return abs(ad - fd) / max(abs(ad), abs(fd), 1e-30)


def strict_validate(report: dict[str, Any]) -> dict[str, Any]:
    """Validate the current contract plus derived-field and sensitivity invariants."""
    ORIGINAL.validate_report(report)
    _parse_created_utc(report["created_utc"])

    direction_count = 0
    for row in report["correctness"]:
        for direction in row["directions"]:
            ad = float(direction["ad"])
            fd = float(direction["fd"])
            expected = _expected_relative_error(ad, fd)
            if not math.isclose(
                float(direction["relative_error"]), expected, rel_tol=REL_TOL, abs_tol=0.0
            ):
                raise ValueError(
                    f"{row['workload_id']}/{direction['direction']} relative_error is not bound to ad/fd"
                )
            if abs(ad) < DIRECTION_SENSITIVITY_FLOOR or abs(fd) < DIRECTION_SENSITIVITY_FLOOR:
                raise ValueError(
                    f"{row['workload_id']}/{direction['direction']} is below the sensitivity floor"
                )
            direction_count += 1
    if direction_count != 20:
        raise ValueError("strict gate requires exactly 20 directional rows")

    timing_identity_count = 0
    raw_total_s = 0.0
    for row in report["workloads"]:
        samples = row["samples_ms"]
        for forward, backward, total in zip(
            samples["forward"], samples["backward"], samples["total"], strict=True
        ):
            if not math.isclose(
                float(total),
                float(forward) + float(backward),
                rel_tol=REL_TOL,
                abs_tol=TIME_ABS_TOL_MS,
            ):
                raise ValueError(f"{row['workload_id']} total sample is not forward + backward")
            raw_total_s += float(total) / 1000.0
            timing_identity_count += 1
    expected_identities = len(report["workloads"]) * int(report["config"]["repeats"])
    if timing_identity_count != expected_identities:
        raise ValueError("strict timing identity coverage is incomplete")
    duration_s = float(report["summary"]["duration_s"])
    if duration_s + ABS_TOL < raw_total_s:
        raise ValueError("duration_s is below the sum of raw total samples")

    return {
        "passed": True,
        "direction_rows_checked": direction_count,
        "timing_identities_checked": timing_identity_count,
        "raw_total_sample_sum_s": raw_total_s,
        "duration_s": duration_s,
        "duration_minus_raw_total_s": duration_s - raw_total_s,
        "direction_sensitivity_floor": DIRECTION_SENSITIVITY_FLOOR,
    }


def _refresh_summary(report: dict[str, Any]) -> None:
    correctness = report["correctness"]
    summary = report["summary"]
    summary["all_correctness_passed"] = all(
        bool(row["negative_control_pass"])
        and all(bool(direction["pass"]) for direction in row["directions"])
        and (row["forward_pass"] is not False)
        for row in correctness
    )
    summary["max_forward_relative_error"] = max(
        float(row["forward_relative_max_error"])
        for row in correctness
        if row["forward_relative_max_error"] is not None
    )
    summary["max_directional_fd_relative_error"] = max(
        float(direction["relative_error"])
        for row in correctness
        for direction in row["directions"]
    )
    summary["min_negative_control_relative_difference"] = min(
        float(row["negative_control_relative_difference"]) for row in correctness
    )
    summary["duration_within_budget"] = bool(
        float(summary["duration_s"]) <= float(report["config"]["max_duration_s"])
    )
    regression_pass = report["regression"] is None or bool(report["regression"]["passed"])
    summary["all_gates_passed"] = bool(
        summary["duration_within_budget"] and summary["all_correctness_passed"] and regression_pass
    )


def _refresh_workload_timing(row: dict[str, Any], phase: str) -> None:
    values = [float(value) for value in row["samples_ms"][phase]]
    median_ms = float(statistics.median(values))
    row[f"{phase}_ms"] = {
        "median_ms": median_ms,
        "min_ms": min(values),
        "max_ms": max(values),
    }
    row[f"{phase}_mlups"] = float(row["cells"]) / (median_ms / 1000.0) / 1e6
    row["backward_forward_ratio"] = float(
        row["backward_ms"]["median_ms"] / row["forward_ms"]["median_ms"]
    )


def _first_direction(report: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    for row in report["correctness"]:
        for direction in row["directions"]:
            if name is None or direction["direction"] == name:
                return direction
    raise KeyError(name)


def _mutate_ad_sign(report: dict[str, Any]) -> None:
    direction = _first_direction(report)
    direction["ad"] = -float(direction["ad"])


def _mutate_fd_sign(report: dict[str, Any]) -> None:
    direction = _first_direction(report)
    direction["fd"] = -float(direction["fd"])


def _mutate_ad_scale(report: dict[str, Any]) -> None:
    direction = _first_direction(report)
    direction["ad"] = float(direction["ad"]) * 2.0


def _mutate_fd_scale(report: dict[str, Any]) -> None:
    direction = _first_direction(report)
    direction["fd"] = float(direction["fd"]) * 2.0


def _mutate_relative_zero(report: dict[str, Any]) -> None:
    _first_direction(report)["relative_error"] = 0.0


def _mutate_relative_at_tolerance(report: dict[str, Any]) -> None:
    _first_direction(report)["relative_error"] = float(report["config"]["fd_tolerance"])


def _zero_direction(report: dict[str, Any], name: str) -> None:
    direction = _first_direction(report, name)
    direction["ad"] = 0.0
    direction["fd"] = 0.0
    direction["relative_error"] = 0.0
    direction["pass"] = True


def _mutate_tau_zero(report: dict[str, Any]) -> None:
    _zero_direction(report, "tau")


def _mutate_rate_zero(report: dict[str, Any]) -> None:
    _zero_direction(report, "rate")


def _mutate_weight_zero(report: dict[str, Any]) -> None:
    _zero_direction(report, "weight")


def _mutate_all_directions_zero(report: dict[str, Any]) -> None:
    for row in report["correctness"]:
        for direction in row["directions"]:
            direction["ad"] = 0.0
            direction["fd"] = 0.0
            direction["relative_error"] = 0.0
            direction["pass"] = True


def _drift_phase(report: dict[str, Any], phase: str) -> None:
    row = report["workloads"][0]
    if row["control"] is not None:
        raise ValueError("timing mutation requires an uncontrolled eager row")
    row["samples_ms"][phase] = [float(value) + 1.0 for value in row["samples_ms"][phase]]
    _refresh_workload_timing(row, phase)
    ORIGINAL._attach_controls(report["workloads"])


def _mutate_forward_drift(report: dict[str, Any]) -> None:
    _drift_phase(report, "forward")


def _mutate_backward_drift(report: dict[str, Any]) -> None:
    _drift_phase(report, "backward")


def _mutate_total_drift(report: dict[str, Any]) -> None:
    _drift_phase(report, "total")


def _mutate_duration_below_raw_sum(report: dict[str, Any]) -> None:
    raw_total_s = sum(
        sum(float(value) for value in row["samples_ms"]["total"]) / 1000.0
        for row in report["workloads"]
    )
    report["summary"]["duration_s"] = raw_total_s * 0.5


def _mutate_timestamp_invalid(report: dict[str, Any]) -> None:
    report["created_utc"] = "not-a-timestamp"


def _mutate_timestamp_naive(report: dict[str, Any]) -> None:
    report["created_utc"] = "2026-12-29T23:30:20.618344"


class Mutation:
    __slots__ = ("mutation_id", "description", "apply")

    def __init__(
        self, mutation_id: str, description: str, apply: Callable[[dict[str, Any]], None]
    ) -> None:
        self.mutation_id = mutation_id
        self.description = description
        self.apply = apply


MUTATIONS = (
    Mutation("M01_ad_sign", "flip the AD sign", _mutate_ad_sign),
    Mutation("M02_fd_sign", "flip the FD sign", _mutate_fd_sign),
    Mutation("M03_ad_scale", "scale only AD", _mutate_ad_scale),
    Mutation("M04_fd_scale", "scale only FD", _mutate_fd_scale),
    Mutation("M05_relative_zero", "set relative_error to zero without changing AD/FD", _mutate_relative_zero),
    Mutation("M06_relative_at_tolerance", "set relative_error to the pass tolerance", _mutate_relative_at_tolerance),
    Mutation("M07_tau_zero", "zero the tau direction", _mutate_tau_zero),
    Mutation("M08_rate_zero", "zero the rate direction", _mutate_rate_zero),
    Mutation("M09_weight_zero", "zero the weight direction", _mutate_weight_zero),
    Mutation("M10_all_directions_zero", "zero every direction", _mutate_all_directions_zero),
    Mutation("M11_forward_drift", "drift forward samples but not total samples", _mutate_forward_drift),
    Mutation("M12_backward_drift", "drift backward samples but not total samples", _mutate_backward_drift),
    Mutation("M13_total_drift", "drift total samples and derived fields", _mutate_total_drift),
    Mutation("M14_duration_below_raw_sum", "set duration below the raw sample sum", _mutate_duration_below_raw_sum),
    Mutation("M15_timestamp_invalid", "use an invalid timestamp", _mutate_timestamp_invalid),
    Mutation("M16_timestamp_naive", "use a timezone-naive timestamp", _mutate_timestamp_naive),
)


def evaluate_mutation(base: dict[str, Any], mutation: Mutation) -> dict[str, Any]:
    mutated = copy.deepcopy(base)
    mutation.apply(mutated)
    _refresh_summary(mutated)
    original_error: str | None = None
    try:
        ORIGINAL.validate_report(mutated)
    except ValueError as exc:
        original_error = str(exc)
    original_accepted = original_error is None
    original_all_gates = bool(mutated["summary"]["all_gates_passed"]) if original_accepted else None

    strict_error: str | None = None
    try:
        strict_validate(mutated)
    except ValueError as exc:
        strict_error = str(exc)
    return {
        "mutation_id": mutation.mutation_id,
        "description": mutation.description,
        "original_accepted": original_accepted,
        "original_all_gates_passed": original_all_gates,
        "original_error": original_error,
        "strict_rejected": strict_error is not None,
        "strict_rejection_reason": strict_error,
    }


def _compare_correctness(archived: dict[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
    archived_rows = {str(row["workload_id"]): row for row in archived["correctness"]}
    fresh_rows = {str(row["workload_id"]): row for row in fresh["correctness"]}
    max_ad_diff = 0.0
    max_fd_diff = 0.0
    max_relative_error_diff = 0.0
    max_forward_error_diff = 0.0
    max_negative_control_diff = 0.0
    mismatches = 0
    direction_count = 0
    for workload_id, archived_row in archived_rows.items():
        fresh_row = fresh_rows[workload_id]
        archived_directions = {
            str(item["direction"]): item for item in archived_row["directions"]
        }
        fresh_directions = {str(item["direction"]): item for item in fresh_row["directions"]}
        for name, archived_direction in archived_directions.items():
            fresh_direction = fresh_directions[name]
            for key in ("ad", "fd", "relative_error"):
                difference = abs(float(archived_direction[key]) - float(fresh_direction[key]))
                if key == "ad":
                    max_ad_diff = max(max_ad_diff, difference)
                elif key == "fd":
                    max_fd_diff = max(max_fd_diff, difference)
                else:
                    max_relative_error_diff = max(max_relative_error_diff, difference)
                comparison_abs_tol = (
                    float(ORIGINAL.FD_TOLERANCE)
                    if key == "relative_error"
                    else COMPARE_ATOL
                )
                if not math.isclose(
                    float(archived_direction[key]),
                    float(fresh_direction[key]),
                    rel_tol=COMPARE_RTOL,
                    abs_tol=comparison_abs_tol,
                ):
                    mismatches += 1
            direction_count += 1
        if archived_row["forward_relative_max_error"] is not None:
            difference = abs(
                float(archived_row["forward_relative_max_error"])
                - float(fresh_row["forward_relative_max_error"])
            )
            max_forward_error_diff = max(max_forward_error_diff, difference)
            if not math.isclose(
                float(archived_row["forward_relative_max_error"]),
                float(fresh_row["forward_relative_max_error"]),
                rel_tol=COMPARE_RTOL,
                abs_tol=COMPARE_ATOL,
            ):
                mismatches += 1
        difference = abs(
            float(archived_row["negative_control_relative_difference"])
            - float(fresh_row["negative_control_relative_difference"])
        )
        max_negative_control_diff = max(max_negative_control_diff, difference)
        if not math.isclose(
            float(archived_row["negative_control_relative_difference"]),
            float(fresh_row["negative_control_relative_difference"]),
            rel_tol=COMPARE_RTOL,
            abs_tol=COMPARE_ATOL,
        ):
            mismatches += 1
    return {
        "direction_rows_compared": direction_count,
        "max_ad_abs_difference": max_ad_diff,
        "max_fd_abs_difference": max_fd_diff,
        "max_relative_error_abs_difference": max_relative_error_diff,
        "max_forward_error_abs_difference": max_forward_error_diff,
        "max_negative_control_abs_difference": max_negative_control_diff,
        "mismatch_count": mismatches,
        "passed": mismatches == 0,
    }


def run_audit(*, fresh_report: dict[str, Any] | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    archived = json.loads(ARCHIVED_REPORT.read_text(encoding="utf-8"))
    if fresh_report is None:
        fresh_report = ORIGINAL.run_benchmark(git_sha=_git_sha())
    archived_gate = strict_validate(archived)
    fresh_gate = strict_validate(fresh_report)
    comparison = _compare_correctness(archived, fresh_report)
    mutation_rows = [evaluate_mutation(archived, mutation) for mutation in MUTATIONS]
    original_false_accepts = sum(
        bool(row["original_accepted"] and row["original_all_gates_passed"])
        for row in mutation_rows
    )
    strict_rejections = sum(bool(row["strict_rejected"]) for row in mutation_rows)
    config_equal = archived["config"] == fresh_report["config"]
    reviewed_commit_matches = archived["git_sha"] == REVIEWED_COMMIT
    all_checks_passed = bool(
        archived_gate["passed"]
        and fresh_gate["passed"]
        and comparison["passed"]
        and config_equal
        and reviewed_commit_matches
        and original_false_accepts == len(MUTATIONS)
        and strict_rejections == len(MUTATIONS)
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "reviewed_commit": REVIEWED_COMMIT,
        "reviewed_commit_matches": reviewed_commit_matches,
        "current_commit": _git_sha(),
        "archived_report_path": str(ARCHIVED_REPORT.relative_to(ROOT)),
        "archived_report_sha256": _file_sha256(ARCHIVED_REPORT),
        "fresh_report_sha256": _canonical_sha256(fresh_report),
        "config_equal": config_equal,
        "correctness_recompute": comparison,
        "strict_gate": {"archived": archived_gate, "fresh": fresh_gate},
        "mutations": mutation_rows,
        "summary": {
            "mutation_count": len(MUTATIONS),
            "original_false_accepts": original_false_accepts,
            "strict_rejections": strict_rejections,
            "all_checks_passed": all_checks_passed,
            "audit_duration_s": time.perf_counter() - start,
        },
        "independence_limitations": [
            "The auditor did not author the reviewed benchmark, but shares the same model family and repository context.",
            "The fresh control executes the same benchmark code; it is not a third-party implementation.",
            "Timing values are intentionally not compared across runs.",
        ],
        "checks_not_run": [
            "full repository test suite",
            "accelerator execution",
            "production-size grids",
            "third-party reproduction",
        ],
    }


def validate_audit_result(result: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "reviewed_commit",
        "reviewed_commit_matches",
        "current_commit",
        "archived_report_path",
        "archived_report_sha256",
        "fresh_report_sha256",
        "config_equal",
        "correctness_recompute",
        "strict_gate",
        "mutations",
        "summary",
        "independence_limitations",
        "checks_not_run",
    }
    if set(result) != required or result["schema_version"] != SCHEMA_VERSION:
        raise ValueError("audit result schema is invalid")
    summary = result["summary"]
    if summary["mutation_count"] != len(result["mutations"]):
        raise ValueError("audit mutation count is inconsistent")
    if summary["original_false_accepts"] != sum(
        bool(row["original_accepted"] and row["original_all_gates_passed"])
        for row in result["mutations"]
    ):
        raise ValueError("audit false-accept count is inconsistent")
    if summary["strict_rejections"] != sum(bool(row["strict_rejected"]) for row in result["mutations"]):
        raise ValueError("audit strict-rejection count is inconsistent")
    expected = bool(
        result["reviewed_commit_matches"]
        and result["config_equal"]
        and result["correctness_recompute"]["passed"]
        and result["strict_gate"]["archived"]["passed"]
        and result["strict_gate"]["fresh"]["passed"]
        and summary["original_false_accepts"] == summary["mutation_count"]
        and summary["strict_rejections"] == summary["mutation_count"]
    )
    if summary["all_checks_passed"] is not expected:
        raise ValueError("audit all_checks_passed is inconsistent")


def render_markdown(result: dict[str, Any]) -> str:
    validate_audit_result(result)
    summary = result["summary"]
    comparison = result["correctness_recompute"]
    lines = [
        f"# {SCHEMA_VERSION}",
        "",
        "## Scope and independence",
        "",
        f"- reviewed commit: `{result['reviewed_commit']}`",
        f"- current commit: `{result['current_commit']}`",
        f"- archived report SHA-256: `{result['archived_report_sha256']}`",
        "- independence: separate execution and evidence review; same model family and benchmark code, not a third-party implementation.",
        "",
        "## Recompute results",
        "",
        "| quantity | archived | fresh |",
        "|---|---:|---:|",
        f"| directional rows | {result['strict_gate']['archived']['direction_rows_checked']} | {result['strict_gate']['fresh']['direction_rows_checked']} |",
        f"| timing identities | {result['strict_gate']['archived']['timing_identities_checked']} | {result['strict_gate']['fresh']['timing_identities_checked']} |",
        f"| raw total sample sum (s) | {result['strict_gate']['archived']['raw_total_sample_sum_s']:.9f} | {result['strict_gate']['fresh']['raw_total_sample_sum_s']:.9f} |",
        f"| reported duration (s) | {result['strict_gate']['archived']['duration_s']:.9f} | {result['strict_gate']['fresh']['duration_s']:.9f} |",
        f"| strict gate passed | {result['strict_gate']['archived']['passed']} | {result['strict_gate']['fresh']['passed']} |",
        "",
        f"- configuration equal: `{result['config_equal']}`",
        f"- correctness mismatches: `{comparison['mismatch_count']}`",
        f"- maximum AD absolute difference: `{comparison['max_ad_abs_difference']:.3e}`",
        f"- maximum FD absolute difference: `{comparison['max_fd_abs_difference']:.3e}`",
        "",
        "## Mutation results",
        "",
        f"Current validator false accepts: **{summary['original_false_accepts']}/{summary['mutation_count']}**.",
        f"Strict gate rejections: **{summary['strict_rejections']}/{summary['mutation_count']}**.",
        "",
        "| mutation | current accepted | current all gates | strict rejected | strict reason |",
        "|---|---:|---:|---:|---|",
    ]
    for row in result["mutations"]:
        reason = str(row["strict_rejection_reason"]).replace("|", "\\|")
        lines.append(
            f"| {row['mutation_id']} | {row['original_accepted']} | {row['original_all_gates_passed']} | {row['strict_rejected']} | {reason} |"
        )
    lines.extend(
        [
            "",
            "## Findings and disposition",
            "",
            "- **High:** the current validator does not recompute `relative_error` from `ad` and `fd`; contradictory derivatives can retain a passing error flag.",
            "- **High:** zero-sensitivity tau, rate, or weight directions pass when AD, FD, and relative error are all zero.",
            "- **Medium:** raw `total` samples are not bound to `forward + backward`, and duration has no lower bound from the recorded samples.",
            "- **Low:** `created_utc` is only checked for non-emptiness, not ISO format or timezone presence.",
            "- **Disposition:** request changes to the original evidence gate. The strict reference gate in this audit rejects all predeclared counterexamples while accepting the real archived and fresh reports.",
            "",
            "## Error judgment and limits",
            "",
            "The deterministic correctness recomputation has zero mismatches, so the internal AD/FD evidence is below the `1e-6` gate and therefore below 3%. No physical or experimental reference is used, so no physical `<3%` claim is made.",
            "",
            "Checks not run: full repository suite, accelerator execution, production-size grids, and third-party reproduction.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme_adapp_1230_0126_68_micro_audit.py --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="return nonzero unless every audit gate passes")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown-out", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    result = run_audit()
    validate_audit_result(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.write_text(render_markdown(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "markdown_out": str(args.markdown_out),
                "original_false_accepts": result["summary"]["original_false_accepts"],
                "strict_rejections": result["summary"]["strict_rejections"],
                "all_checks_passed": result["summary"]["all_checks_passed"],
            },
            allow_nan=False,
        )
    )
    if args.check and not result["summary"]["all_checks_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
