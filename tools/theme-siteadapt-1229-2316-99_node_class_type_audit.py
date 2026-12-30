#!/usr/bin/env python3
"""Audit the numeric type contract of the generic node classifier.

The audit records the vulnerable behavior before remediation and validates the
fixed behavior afterwards.  It uses only deterministic API calls and harmless
CLI invocations; it does not submit or inspect computational work.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "siteadapt_node_class.py"
SCHEMA = "theme-siteadapt-1229-2316-99-node-class-type/v1"
VALID_MEMINFO = "MemTotal: 525000000 kB\n"


def _load_tool() -> Any:
    spec = importlib.util.spec_from_file_location("node_class_type_audit_subject", TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load node classifier")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(
    identifier: str,
    kind: str,
    value: Any,
    expected_error: str,
) -> dict[str, Any]:
    return {
        "id": identifier,
        "kind": kind,
        "value": value,
        "value_type": type(value).__name__,
        "value_repr": repr(value),
        "expected_error": expected_error,
    }


INVALID_CASES = (
    _case("mem_bool_true", "mem_total", True, "TypeError"),
    _case("mem_bool_false", "mem_total", False, "TypeError"),
    _case("mem_float_integral", "mem_total", 525_000_000.0, "TypeError"),
    _case("mem_float_fraction", "mem_total", 525_000_000.5, "TypeError"),
    _case("mem_nan", "mem_total", float("nan"), "TypeError"),
    _case("mem_pos_inf", "mem_total", float("inf"), "TypeError"),
    _case("mem_neg_inf", "mem_total", float("-inf"), "TypeError"),
    _case("mem_decimal", "mem_total", Decimal("525000000"), "TypeError"),
    _case("mem_fraction", "mem_total", Fraction(525_000_000, 1), "TypeError"),
    _case("mem_string", "mem_total", "525000000", "TypeError"),
    _case("mem_none", "mem_total", None, "TypeError"),
    _case("mem_negative_int", "mem_total", -1, "ValueError"),
    _case("threshold_bool_true", "threshold", True, "TypeError"),
    _case("threshold_bool_false", "threshold", False, "TypeError"),
    _case("threshold_float_integral", "threshold", 560_000_000.0, "TypeError"),
    _case("threshold_float_fraction", "threshold", 560_000_000.5, "TypeError"),
    _case("threshold_nan", "threshold", float("nan"), "TypeError"),
    _case("threshold_pos_inf", "threshold", float("inf"), "TypeError"),
    _case("threshold_neg_inf", "threshold", float("-inf"), "TypeError"),
    _case("threshold_decimal", "threshold", Decimal("560000000"), "TypeError"),
    _case("threshold_fraction", "threshold", Fraction(560_000_000, 1), "TypeError"),
    _case("threshold_string", "threshold", "560000000", "TypeError"),
    _case("threshold_none", "threshold", None, "TypeError"),
    _case("threshold_zero", "threshold", 0, "ValueError"),
    _case("threshold_negative", "threshold", -1, "ValueError"),
)

VALID_CASES = (
    {"id": "mem_zero", "mem_total": 0, "threshold": 560_000_000, "expected": "fast"},
    {"id": "mem_below", "mem_total": 559_999_999, "threshold": 560_000_000, "expected": "fast"},
    {"id": "mem_boundary", "mem_total": 560_000_000, "threshold": 560_000_000, "expected": "slow"},
    {"id": "mem_above", "mem_total": 560_000_001, "threshold": 560_000_000, "expected": "slow"},
    {"id": "custom_low", "mem_total": 500_000_000, "threshold": 490_000_000, "expected": "slow"},
    {"id": "custom_high", "mem_total": 500_000_000, "threshold": 510_000_000, "expected": "fast"},
    {"id": "large_integer", "mem_total": 10**30, "threshold": 560_000_000, "expected": "slow"},
)

CLI_INVALID_THRESHOLDS = ("0", "-1", "1.5", "nan", "inf", "true")


def _outcome(function: Callable[[], Any]) -> dict[str, Any]:
    try:
        value = function()
    except Exception as exc:
        return {
            "accepted": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {"accepted": True, "value_repr": repr(value), "error_type": None, "error": None}


def _subject_identity() -> dict[str, Any]:
    relative = TOOL.relative_to(ROOT).as_posix()
    completed = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", relative],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        "file": relative,
        "commit": completed.stdout.strip(),
        "sha256": hashlib.sha256(TOOL.read_bytes()).hexdigest(),
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _run_cli_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="node-class-type-audit-") as raw:
        meminfo = Path(raw) / "meminfo.txt"
        meminfo.write_text(VALID_MEMINFO, encoding="utf-8")
        for token in CLI_INVALID_THRESHOLDS:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(TOOL),
                    "--meminfo-file",
                    str(meminfo),
                    "--json",
                    "--threshold-kb",
                    token,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            rows.append(
                {
                    "threshold_token": token,
                    "returncode": completed.returncode,
                    "stdout_empty": completed.stdout == "",
                    "stderr_tail": completed.stderr[-240:],
                }
            )
    return rows


def run_audit() -> dict[str, Any]:
    module = _load_tool()
    invalid: list[dict[str, Any]] = []
    for raw_case in INVALID_CASES:
        value = raw_case["value"]
        case = {key: item for key, item in raw_case.items() if key != "value"}
        row = dict(case)
        if case["kind"] == "mem_total":
            row["classify"] = _outcome(lambda value=value: module.classify_node(value))
            row["record"] = None
        else:
            row["classify"] = _outcome(
                lambda value=value: module.classify_node(525_000_000, threshold_kb=value)
            )
            row["record"] = _outcome(
                lambda value=value: module.node_class_record(
                    meminfo_text=VALID_MEMINFO,
                    threshold_kb=value,
                    include_affinity=False,
                )
            )
        invalid.append(row)

    controls = []
    for case in VALID_CASES:
        outcome = _outcome(
            lambda case=case: module.classify_node(
                case["mem_total"], threshold_kb=case["threshold"]
            )
        )
        controls.append({**case, "outcome": outcome})

    cli = _run_cli_cases()
    false_accepts = [row["id"] for row in invalid if row["classify"]["accepted"]]
    record_false_accepts = [
        row["id"] for row in invalid if row["record"] is not None and row["record"]["accepted"]
    ]
    return {
        "schema": SCHEMA,
        "subject": _subject_identity(),
        "invalid_cases": invalid,
        "valid_controls": controls,
        "cli_invalid_thresholds": cli,
        "summary": {
            "invalid_case_count": len(invalid),
            "classify_false_accept_count": len(false_accepts),
            "classify_false_accepts": false_accepts,
            "record_false_accept_count": len(record_false_accepts),
            "record_false_accepts": record_false_accepts,
            "valid_control_count": len(controls),
            "valid_controls_passed": sum(
                row["outcome"]["accepted"] and row["outcome"]["value_repr"] == repr(row["expected"])
                for row in controls
            ),
            "cli_invalid_count": len(cli),
            "cli_fail_closed_count": sum(
                row["returncode"] != 0 and row["stdout_empty"] for row in cli
            ),
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _recompute_summary(evidence: dict[str, Any]) -> dict[str, Any]:
    invalid = evidence["invalid_cases"]
    controls = evidence["valid_controls"]
    cli = evidence["cli_invalid_thresholds"]
    false_accepts = [row["id"] for row in invalid if row["classify"]["accepted"]]
    record_false_accepts = [
        row["id"] for row in invalid if row["record"] is not None and row["record"]["accepted"]
    ]
    return {
        "invalid_case_count": len(invalid),
        "classify_false_accept_count": len(false_accepts),
        "classify_false_accepts": false_accepts,
        "record_false_accept_count": len(record_false_accepts),
        "record_false_accepts": record_false_accepts,
        "valid_control_count": len(controls),
        "valid_controls_passed": sum(
            row["outcome"]["accepted"] and row["outcome"]["value_repr"] == repr(row["expected"])
            for row in controls
        ),
        "cli_invalid_count": len(cli),
        "cli_fail_closed_count": sum(
            row["returncode"] != 0 and row["stdout_empty"] for row in cli
        ),
    }


def validate_evidence(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Validate the recorded vulnerable and fixed runs without executing code."""

    for name, evidence in (("before", before), ("after", after)):
        _require(type(evidence) is dict, f"{name} must be an object")
        _require(
            set(evidence)
            == {"schema", "subject", "invalid_cases", "valid_controls", "cli_invalid_thresholds", "summary"},
            f"{name} top-level fields",
        )
        _require(evidence.get("schema") == SCHEMA, f"{name}.schema")
        try:
            recomputed = _recompute_summary(evidence)
        except Exception as exc:
            raise ValueError(f"{name}.summary malformed") from exc
        _require(evidence.get("summary") == recomputed, f"{name}.summary drift")
        _require(
            len(evidence["invalid_cases"]) == len(INVALID_CASES),
            f"{name}.invalid case count",
        )
        for index, (row, case) in enumerate(zip(evidence["invalid_cases"], INVALID_CASES)):
            for key in ("id", "kind", "value_type", "value_repr", "expected_error"):
                _require(
                    row.get(key) == case[key],
                    f"{name}.invalid_cases[{index}].{key} metadata mismatch",
                )
        _require(
            len(evidence["valid_controls"]) == len(VALID_CASES),
            f"{name}.valid control count",
        )
        for index, (row, case) in enumerate(zip(evidence["valid_controls"], VALID_CASES)):
            for key in ("id", "mem_total", "threshold", "expected"):
                _require(
                    row.get(key) == case[key],
                    f"{name}.valid_controls[{index}].{key} metadata mismatch",
                )
        _require(
            [row.get("threshold_token") for row in evidence["cli_invalid_thresholds"]]
            == list(CLI_INVALID_THRESHOLDS),
            f"{name}.CLI case order",
        )

    _require(
        before["summary"]["classify_false_accept_count"] >= 12,
        "before evidence must reproduce at least 12 false accepts",
    )
    _require(
        before["summary"]["record_false_accept_count"] >= 5,
        "before evidence must reproduce node_class_record false accepts",
    )
    _require(
        before["subject"]["sha256"] != after["subject"]["sha256"],
        "before and after subject hashes must differ",
    )
    _require(
        before["subject"]["commit"] != after["subject"]["commit"],
        "before and after subject commits must differ",
    )

    for row in after["invalid_cases"]:
        outcome = row["classify"]
        _require(not outcome["accepted"], f"after.{row['id']} was accepted")
        _require(
            outcome["error_type"] == row["expected_error"],
            f"after.{row['id']} error type {outcome['error_type']} != {row['expected_error']}",
        )
        if row["record"] is not None:
            _require(not row["record"]["accepted"], f"after.{row['id']} record was accepted")
            _require(
                row["record"]["error_type"] == row["expected_error"],
                f"after.{row['id']} record error type mismatch",
            )

    for row in after["valid_controls"]:
        outcome = row["outcome"]
        _require(outcome["accepted"], f"after.{row['id']} valid control was rejected")
        _require(
            outcome["value_repr"] == repr(row["expected"]),
            f"after.{row['id']} valid control class mismatch",
        )
    for row in after["cli_invalid_thresholds"]:
        _require(
            row["returncode"] != 0 and row["stdout_empty"],
            f"after CLI threshold {row['threshold_token']} did not fail closed",
        )

    return {
        "ok": True,
        "before_false_accepts": before["summary"]["classify_false_accept_count"],
        "before_record_false_accepts": before["summary"]["record_false_accept_count"],
        "after_invalid_cases": after["summary"]["invalid_case_count"],
        "after_false_accepts": after["summary"]["classify_false_accept_count"],
        "after_record_false_accepts": after["summary"]["record_false_accept_count"],
        "valid_controls_passed": after["summary"]["valid_controls_passed"],
        "cli_fail_closed": after["summary"]["cli_fail_closed_count"],
    }


def write_markdown(path: Path, before: dict[str, Any], after: dict[str, Any], metrics: dict[str, Any]) -> None:
    lines = [
        "# Node-class numeric type contract audit",
        "",
        "## Scope",
        "",
        "The subject is the generic node classifier used to label benchmark evidence. "
        "The audit challenges boolean, floating-point, non-finite, decimal, fractional, "
        "string, null, and boundary inputs through both `classify_node` and "
        "`node_class_record`. CLI threshold parsing is checked as a separate control.",
        "",
        "## Results",
        "",
        "| metric | before | after |",
        "|---|---:|---:|",
        f"| invalid API cases | {before['summary']['invalid_case_count']} | {after['summary']['invalid_case_count']} |",
        f"| `classify_node` false accepts | {metrics['before_false_accepts']} | {metrics['after_false_accepts']} |",
        f"| `node_class_record` false accepts | {metrics['before_record_false_accepts']} | {metrics['after_record_false_accepts']} |",
        f"| valid integer controls passed | {before['summary']['valid_controls_passed']} | {metrics['valid_controls_passed']} |",
        f"| invalid CLI thresholds fail closed | {before['summary']['cli_fail_closed_count']} | {metrics['cli_fail_closed']} |",
        "",
        "## Reproduced false accepts",
        "",
    ]
    for identifier in before["summary"]["classify_false_accepts"]:
        lines.append(f"- `{identifier}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The vulnerable implementation compared values before establishing their type, "
            "so booleans and non-finite floats could silently produce a batch label. "
            "The fixed implementation rejects non-integer types with `TypeError` and "
            "invalid integer ranges with `ValueError`; valid integer boundaries are unchanged.",
            "",
            "Disposition: pending independent review.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="record the current behavior")
    parser.add_argument("--before", type=Path, help="before evidence for --check")
    parser.add_argument("--after", type=Path, help="after evidence for --check")
    parser.add_argument("--markdown", type=Path, help="Markdown output for --check")
    parser.add_argument("--check", action="store_true", help="validate before/after evidence")
    args = parser.parse_args(argv)

    if args.check:
        if args.before is None or args.after is None:
            parser.error("--check requires --before and --after")
        before = json.loads(args.before.read_text(encoding="utf-8"))
        after = json.loads(args.after.read_text(encoding="utf-8"))
        metrics = validate_evidence(before, after)
        if args.markdown is not None:
            write_markdown(args.markdown, before, after, metrics)
        print(json.dumps(metrics, sort_keys=True))
        return 0

    if args.output is None:
        parser.error("--output is required unless --check is used")
    evidence = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
