"""Residual strict semantic gate for T14 retest evidence.

The existing T14 gate validates the counted rounds in isolation.  This wrapper
closes the remaining evidence contract: all eligible rounds must be counted,
excluded rounds must be declared, aggregate and cross-field identities must
hold, timestamps must be UTC, and a caller may pin the source bytes by SHA-256.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "siteadapt-t14-residual-gate/1"
TASK_KEY = "theme-siteadapt-1230-1806-44"
ROOT = Path(__file__).resolve().parents[1]
BASE_TOOL = ROOT / "tools" / "theme-siteadapt-1229-1820-70_retest_gate.py"

AGGREGATE_TOLERANCES = {
    "utilisation": (1e-3, "ratio"),
    "utilisation_steady_first_half": (1e-3, "ratio"),
    "effective_efficiency": (1e-3, "ratio"),
    "waste_pct_of_allocated": (1e-2, "percent"),
    "waste_domain_s": (0.15, "domain_s"),
    "idle_slot_fraction": (1e-3, "ratio"),
    "wall_s": (1e-2, "s"),
}
LEDGER_KEYS = set(AGGREGATE_TOLERANCES) | {
    "n_rounds_counted",
    "n_rounds_excluded",
    "excluded_rounds",
}
RATIO_FIELDS = (
    "utilisation",
    "utilisation_steady_first_half",
    "effective_efficiency",
    "idle_slot_fraction",
)


def _load_base() -> Any:
    spec = importlib.util.spec_from_file_location("t14_residual_base_gate", BASE_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load T14 base gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = _load_base()


def _finding(code: str, path: str, message: str) -> dict[str, str]:
    return {"severity": "ERROR", "code": code, "path": path, "message": message}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _int(value: Any) -> int | None:
    return value if type(value) is int else None


def _close(findings: list[dict[str, str]], code: str, path: str, got: Any, expected: float, tol: float) -> None:
    value = _number(got)
    if value is None:
        findings.append(_finding(code, path, "value must be a finite number"))
    elif abs(value - expected) > tol:
        findings.append(
            _finding(code, path, f"stored={value:.12g}, recomputed={expected:.12g}, tol={tol:.12g}")
        )


def _utc(value: Any) -> dt.datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise ValueError("timestamp must carry an explicit UTC offset")
    return parsed.astimezone(dt.timezone.utc)


def _aggregate_from_rounds(rounds: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [_number(round_.get(field)) for round_ in rounds]
    if any(value is None for value in values):
        raise ValueError(f"round field {field} is not finite")
    numeric = [float(value) for value in values if value is not None]
    return {
        "mean": sum(numeric) / len(numeric),
        "min": min(numeric),
        "max": max(numeric),
        "n": len(numeric),
    }


def _eligible(round_: dict[str, Any]) -> bool:
    n_items = _int(round_.get("n_items"))
    n_done = _int(round_.get("n_done"))
    n_not_run = _int(round_.get("n_not_run"))
    return (
        round_.get("budget_truncated") is False
        and n_items is not None
        and n_items > 0
        and n_done == n_items
        and n_not_run == 0
        and round_.get("classes_without_baseline") == []
    )


def _validate_round_set(data: dict[str, Any], findings: list[dict[str, str]]) -> list[dict[str, Any]]:
    all_rounds = data.get("rounds")
    counted = data.get("counted_rounds")
    if not isinstance(all_rounds, list) or not isinstance(counted, list):
        return counted if isinstance(counted, list) else []

    valid_rounds: list[dict[str, Any]] = []
    for index, round_ in enumerate(all_rounds):
        if isinstance(round_, dict) and type(round_.get("round")) is int and round_["round"] > 0:
            valid_rounds.append(round_)
        else:
            findings.append(
                _finding("invalid_round_identity", f"$.rounds[{index}].round", "round id must be a positive integer")
            )

    eligible_ids = [round_["round"] for round_ in valid_rounds if _eligible(round_)]
    counted_ids = [
        round_.get("round")
        for round_ in counted
        if isinstance(round_, dict) and type(round_.get("round")) is int
    ]
    if counted_ids != eligible_ids:
        findings.append(
            _finding(
                "counted_round_set_mismatch",
                "$.counted_rounds",
                f"counted={counted_ids}, eligible={eligible_ids}",
            )
        )

    excluded_ids = [round_["round"] for round_ in valid_rounds if not _eligible(round_)]
    ledger = data.get("ledger_counted")
    if not isinstance(ledger, dict):
        return counted
    n_excluded = _int(ledger.get("n_rounds_excluded"))
    if n_excluded is None:
        findings.append(
            _finding("invalid_excluded_count", "$.ledger_counted.n_rounds_excluded", "value must be an integer")
        )
    elif n_excluded != len(excluded_ids):
        findings.append(
            _finding(
                "excluded_count_mismatch",
                "$.ledger_counted.n_rounds_excluded",
                f"stored={n_excluded}, recomputed={len(excluded_ids)}",
            )
        )
    stored_excluded = ledger.get("excluded_rounds")
    if not isinstance(stored_excluded, list) or any(type(value) is not int or value <= 0 for value in stored_excluded):
        findings.append(
            _finding("invalid_excluded_rounds", "$.ledger_counted.excluded_rounds", "expected a list of positive integer round ids")
        )
    elif stored_excluded != excluded_ids:
        findings.append(
            _finding(
                "excluded_rounds_mismatch",
                "$.ledger_counted.excluded_rounds",
                f"stored={stored_excluded}, recomputed={excluded_ids}",
            )
        )
    return counted


def _validate_ledger(data: dict[str, Any], counted: list[dict[str, Any]], findings: list[dict[str, str]]) -> None:
    ledger = data.get("ledger_counted")
    if not isinstance(ledger, dict):
        return
    missing = sorted(LEDGER_KEYS - set(ledger))
    unknown = sorted(set(ledger) - LEDGER_KEYS)
    if missing:
        findings.append(_finding("missing_ledger_field", "$.ledger_counted", f"missing fields: {missing}"))
    if unknown:
        findings.append(_finding("unknown_ledger_field", "$.ledger_counted", f"unknown fields: {unknown}"))
    if not counted:
        return
    for field, (tol, _unit) in AGGREGATE_TOLERANCES.items():
        try:
            expected = _aggregate_from_rounds(counted, field)
        except ValueError as exc:
            findings.append(_finding("invalid_aggregate_source", f"$.ledger_counted.{field}", str(exc)))
            continue
        aggregate = ledger.get(field)
        if not isinstance(aggregate, dict):
            findings.append(_finding("invalid_aggregate", f"$.ledger_counted.{field}", "aggregate must be an object"))
            continue
        if set(aggregate) != {"mean", "min", "max", "n"}:
            findings.append(_finding("invalid_aggregate_keys", f"$.ledger_counted.{field}", "expected exactly mean/min/max/n"))
        for stat, value in expected.items():
            got = aggregate.get(stat)
            if stat == "n":
                if type(got) is not int or got != value:
                    findings.append(
                        _finding("aggregate_count_mismatch", f"$.ledger_counted.{field}.n", f"stored={got!r}, recomputed={value}")
                    )
            else:
                _close(
                    findings,
                    "aggregate_mismatch",
                    f"$.ledger_counted.{field}.{stat}",
                    got,
                    float(value),
                    tol,
                )


def _validate_plan_and_classes(data: dict[str, Any], counted: list[dict[str, Any]], findings: list[dict[str, str]]) -> None:
    plan = data.get("plan")
    if not isinstance(plan, dict):
        findings.append(_finding("invalid_plan", "$.plan", "plan must be an object"))
        return
    n_items = _int(plan.get("n_items"))
    classes = plan.get("classes")
    if n_items is None or n_items <= 0:
        findings.append(_finding("invalid_plan_count", "$.plan.n_items", "plan item count must be a positive integer"))
        n_items = None
    if not isinstance(classes, dict) or not classes:
        findings.append(_finding("invalid_plan_classes", "$.plan.classes", "plan classes must be a non-empty object"))
        classes = {}
    class_counts: dict[str, int] = {}
    for name, value in classes.items():
        count = _int(value)
        if not isinstance(name, str) or not name or count is None or count < 0:
            findings.append(_finding("invalid_plan_class_count", f"$.plan.classes.{name}", "class count must be a non-negative integer"))
        else:
            class_counts[name] = count
    if n_items is not None and class_counts and sum(class_counts.values()) != n_items:
        findings.append(
            _finding("plan_class_sum_mismatch", "$.plan.classes", f"sum={sum(class_counts.values())}, n_items={n_items}")
        )

    for index, round_ in enumerate(counted):
        if not isinstance(round_, dict):
            continue
        path = f"$.counted_rounds[{index}]"
        round_n = _int(round_.get("n_items"))
        if n_items is not None and round_n != n_items:
            findings.append(_finding("round_plan_count_mismatch", f"{path}.n_items", f"stored={round_n!r}, plan={n_items}"))
        per_class = round_.get("per_class")
        if not isinstance(per_class, dict):
            findings.append(_finding("invalid_per_class", f"{path}.per_class", "per_class must be an object"))
            continue
        if set(per_class) != set(class_counts):
            findings.append(_finding("per_class_keys_mismatch", f"{path}.per_class", "per_class keys must exactly match plan classes"))
        total = 0
        for name, expected in class_counts.items():
            record = per_class.get(name)
            if not isinstance(record, dict):
                findings.append(_finding("invalid_per_class_record", f"{path}.per_class.{name}", "class record must be an object"))
                continue
            got = _int(record.get("n"))
            if got != expected:
                findings.append(_finding("per_class_count_mismatch", f"{path}.per_class.{name}.n", f"stored={got!r}, plan={expected}"))
            if got is not None:
                total += got
        if round_n is not None and total != round_n:
            findings.append(_finding("per_class_total_mismatch", f"{path}.per_class", f"sum={total}, n_items={round_n}"))


def _validate_round_identities(data: dict[str, Any], counted: list[dict[str, Any]], findings: list[dict[str, str]]) -> None:
    node = data.get("node") if isinstance(data.get("node"), dict) else {}
    n_domains = _int(node.get("n_domains"))
    cores = _int(node.get("cores_per_domain"))
    affinity = _int(node.get("affinity"))
    threads = _int(node.get("threads_per_item"))
    if n_domains is not None and cores is not None and affinity is not None:
        expected = n_domains * cores
        if affinity != expected:
            findings.append(_finding("node_affinity_mismatch", "$.node.affinity", f"stored={affinity}, recomputed={expected}"))

    for index, round_ in enumerate(counted):
        if not isinstance(round_, dict):
            continue
        path = f"$.counted_rounds[{index}]"
        wall = _number(round_.get("wall_s"))
        serial = _number(round_.get("t_serial_list_s"))
        speedup = _number(round_.get("speedup_vs_single_domain"))
        if wall is not None and wall > 0 and serial is not None and speedup is not None:
            _close(findings, "speedup_identity_mismatch", f"{path}.speedup_vs_single_domain", speedup, serial / wall, 1e-3)

        alloc = _number(round_.get("allocated_domain_s"))
        busy = _number(round_.get("busy_domain_s"))
        components = round_.get("waste_components_domain_s")
        if not isinstance(components, dict):
            components = {}
        idle = _number(components.get("idle"))
        interference = _number(components.get("interference"))
        slack = _number(components.get("baseline_slack"))
        if alloc is not None and busy is not None and idle is not None:
            _close(findings, "idle_component_mismatch", f"{path}.waste_components_domain_s.idle", idle, alloc - busy, 0.15)
        if busy is not None and interference is not None:
            solo_domain = busy - interference
            if serial is not None and slack is not None:
                _close(
                    findings,
                    "slack_component_mismatch",
                    f"{path}.waste_components_domain_s.baseline_slack",
                    slack,
                    serial - solo_domain,
                    0.15,
                )

        for field in RATIO_FIELDS:
            value = _number(round_.get(field))
            if value is not None and not 0.0 <= value <= 1.0:
                findings.append(_finding("ratio_range", f"{path}.{field}", "ratio must be in [0, 1]"))
        waste_pct = _number(round_.get("waste_pct_of_allocated"))
        if waste_pct is not None and waste_pct > 100.0:
            findings.append(_finding("waste_pct_range", f"{path}.waste_pct_of_allocated", "waste percentage must be <= 100"))

        checks = round_.get("checks")
        if not isinstance(checks, dict):
            findings.append(_finding("invalid_checks", f"{path}.checks", "checks must be an object"))
            continue
        names = ("n_ad_items", "n_ad_ratios", "n_fwd_items", "n_fwd_finite")
        values = {name: _int(checks.get(name)) for name in names}
        if any(value is None or value < 0 for value in values.values()):
            findings.append(_finding("invalid_check_counts", f"{path}.checks", "check counts must be non-negative integers"))
            continue
        n_ad, n_ratios, n_fwd, n_finite = (values[name] for name in names)
        if n_ratios > n_ad or n_finite > n_fwd:
            findings.append(_finding("check_count_order", f"{path}.checks", "successful checks cannot exceed attempted checks"))
            continue
        dev = _number(checks.get("ad_over_fd_max_abs_dev"))
        if dev is None or dev < 0.0:
            findings.append(_finding("invalid_ad_deviation", f"{path}.checks.ad_over_fd_max_abs_dev", "deviation must be finite and non-negative"))
            continue
        n_items = _int(round_.get("n_items"))
        n_ok = _int(round_.get("n_ok"))
        if n_items is not None and n_ok is not None:
            missing = (n_ad - n_ratios) + (n_fwd - n_finite)
            failed = n_items - n_ok
            if failed < missing or (dev == 0.0 and failed != missing):
                findings.append(
                    _finding(
                        "ok_count_check_mismatch",
                        f"{path}.n_ok",
                        f"failed={failed}, missing_checks={missing}, ad_dev={dev}",
                    )
                )

        per_class = round_.get("per_class")
        if isinstance(per_class, dict) and threads is not None and threads > 0:
            for name, record in per_class.items():
                if not isinstance(record, dict):
                    continue
                wall_mean = _number(record.get("wall_mean_s"))
                solo_mean = _number(record.get("solo_wall_mean_s"))
                cpu_mean = _number(record.get("cpu_mean_s"))
                ratio = _number(record.get("conc_over_solo_wall"))
                efficiency = _number(record.get("core_efficiency"))
                if wall_mean is not None and wall_mean > 0 and solo_mean is not None and solo_mean > 0 and ratio is not None:
                    _close(findings, "per_class_ratio_mismatch", f"{path}.per_class.{name}.conc_over_solo_wall", ratio, wall_mean / solo_mean, 2e-4)
                if wall_mean is not None and wall_mean > 0 and cpu_mean is not None and efficiency is not None:
                    _close(findings, "per_class_efficiency_mismatch", f"{path}.per_class.{name}.core_efficiency", efficiency, cpu_mean / (wall_mean * threads), 2e-4)


def validate_metrics(data: Any, source: str = "<memory>") -> dict[str, Any]:
    """Run the base T14 gate plus the residual semantic contract."""
    base_result = BASE.validate_metrics(data, source)
    findings = copy.deepcopy(base_result.get("findings", []))
    if not isinstance(data, dict):
        return {**base_result, "schema": SCHEMA, "residual_findings": []}

    residual: list[dict[str, str]] = []
    if type(data.get("rc")) is not int:
        residual.append(_finding("rc_type", "$.rc", "rc must be an integer"))

    parsed: dict[str, dt.datetime] = {}
    for key in ("generated_utc", "batch_detected_utc"):
        try:
            parsed[key] = _utc(data.get(key))
        except (ValueError, TypeError):
            residual.append(_finding("non_utc_timestamp", f"$.{key}", "timestamp must be ISO-8601 with explicit UTC offset"))
    if len(parsed) == 2 and parsed["batch_detected_utc"] > parsed["generated_utc"]:
        residual.append(_finding("timestamp_order", "$.batch_detected_utc", "batch detection must not follow report generation"))

    counted = _validate_round_set(data, residual)
    _validate_ledger(data, counted, residual)
    _validate_plan_and_classes(data, counted, residual)
    _validate_round_identities(data, counted, residual)

    findings.extend(residual)
    errors = [finding for finding in findings if finding.get("severity") == "ERROR"]
    return {
        **base_result,
        "schema": SCHEMA,
        "passed": not errors,
        "findings": findings,
        "residual_findings": residual,
    }


def validate_file(path: str | Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Validate one metrics file and optionally pin its exact source bytes."""
    source_path = Path(path)
    source = source_path.as_posix()
    try:
        raw = source_path.read_bytes()
    except OSError as exc:
        result = BASE._invalid_json_result(source, exc)
        result["schema"] = SCHEMA
        result["source_sha256"] = None
        return result
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = BASE._load_json_strict(source_path)
    except (OSError, UnicodeError, ValueError) as exc:
        result = BASE._invalid_json_result(source, exc)
        result["schema"] = SCHEMA
        result["source_sha256"] = digest
        return result
    result = validate_metrics(data, source)
    result["source_sha256"] = digest
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or expected_sha256.lower() != digest:
            result["findings"].append(
                _finding("source_hash_mismatch", "$", f"expected={expected_sha256!r}, actual={digest}")
            )
            result["passed"] = False
    result["passed"] = not any(f.get("severity") == "ERROR" for f in result["findings"])
    return result


def _write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)


def _write_md(path: str | Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 residual strict evidence check",
        "",
        f"- Passed: `{report['passed']}`",
        f"- Source SHA-256: `{report.get('source_sha256', '')}`",
        f"- Error findings: {sum(1 for f in report['findings'] if f['severity'] == 'ERROR')}",
        "",
        "| severity | code | path | message |",
        "|---|---|---|---|",
    ]
    for finding in report["findings"]:
        message = finding["message"].replace("|", "\\|")
        lines.append(f"| {finding['severity']} | {finding['code']} | `{finding['path']}` | {message} |")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--metrics", required=True)
    check.add_argument("--expected-sha256")
    check.add_argument("--out", required=True)
    check.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = validate_file(args.metrics, args.expected_sha256)
    _write_json(args.out, report)
    _write_md(args.md, report)
    print(json.dumps({"passed": report["passed"], "n_errors": sum(1 for f in report["findings"] if f["severity"] == "ERROR")}, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
