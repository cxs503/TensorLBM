#!/usr/bin/env python3
"""Reproduce and gate the generic node-class CLI contract.

The probe uses only synthetic meminfo snapshots.  It checks clean failure on
malformed input, the advertised class-only mode, and explicit unit conversion
from the kernel's kB (KiB) unit to bytes, GiB, and decimal GB.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "siteadapt_node_class.py"
SCHEMA = "theme-siteadapt-1230-1842-66-node-cli-units-v1"

INVALID_CASES = {
    "duplicate": "MemTotal: 525000000 kB\nMemTotal: 592000000 kB\n",
    "zero": "MemTotal: 0 kB\n",
    "negative": "MemTotal: -1 kB\n",
    "float": "MemTotal: 525000000.0 kB\n",
    "wrong_unit": "MemTotal: 525000000 KB\n",
    "extra_token": "MemTotal: 525000000 kB extra\n",
    "leading_whitespace": "  MemTotal: 525000000 kB\n",
    "missing_value": "MemTotal: kB\n",
    "missing_key": "MemFree: 1000 kB\n",
    "non_numeric": "MemTotal: not-a-number kB\n",
    "nul_suffix": "MemTotal: 525000000 kB\x00\n",
    "empty": "",
}

VALID_CLASS_CASES = {
    "fast": ("MemTotal: 525000000 kB\n", "fast"),
    "slow": ("MemTotal: 592000000 kB\n", "slow"),
}

UNIT_CASES = {
    "fast": 525_000_000,
    "slow": 592_000_000,
}


def _run(args: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return {
        "rc": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def _clean_fail(result: dict[str, Any]) -> bool:
    stderr = result["stderr"]
    return (
        result["rc"] == 2
        and result["stdout"] == ""
        and stderr.startswith("error:")
        and len(stderr.splitlines()) == 1
        and "Traceback" not in stderr
    )


def _relative_error(actual: float, expected: float) -> float:
    if expected == 0:
        return 0.0 if actual == 0 else math.inf
    return abs(actual - expected) / abs(expected)


def run_probe() -> dict[str, Any]:
    invalid: list[dict[str, Any]] = []
    class_only: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="node-cli-units-") as raw:
        directory = Path(raw)
        for name, text in INVALID_CASES.items():
            path = directory / f"{name}.meminfo"
            path.write_text(text, encoding="utf-8")
            result = _run(["--meminfo-file", str(path), "--json"])
            invalid.append(
                {
                    "name": name,
                    "result": result,
                    "clean_fail": _clean_fail(result),
                }
            )

        for name, (text, expected) in VALID_CLASS_CASES.items():
            path = directory / f"{name}.meminfo"
            path.write_text(text, encoding="utf-8")
            result = _run(["--meminfo-file", str(path), "--class-only"])
            class_only.append(
                {
                    "name": name,
                    "expected": expected,
                    "result": result,
                    "passed": result["rc"] == 0
                    and result["stdout"].strip() == expected
                    and result["stderr"] == "",
                }
            )

        for name, mem_total_kb in UNIT_CASES.items():
            path = directory / f"{name}.meminfo"
            path.write_text(f"MemTotal: {mem_total_kb} kB\n", encoding="utf-8")
            result = _run(["--meminfo-file", str(path), "--units"])
            parsed: dict[str, Any] | None = None
            parse_error: str | None = None
            if result["rc"] == 0 and result["stderr"] == "":
                try:
                    candidate = json.loads(result["stdout"])
                    if isinstance(candidate, dict):
                        parsed = candidate
                    else:
                        parse_error = "units output is not a JSON object"
                except json.JSONDecodeError as exc:
                    parse_error = type(exc).__name__
            expected = {
                "mem_total_bytes": mem_total_kb * 1024,
                "mem_total_gib": mem_total_kb / (1024.0 * 1024.0),
                "mem_total_gb": mem_total_kb * 1024.0 / 1_000_000_000.0,
            }
            errors: dict[str, float | None] = {}
            if parsed is not None:
                for key, value in expected.items():
                    actual = parsed.get(key)
                    errors[key] = (
                        _relative_error(float(actual), float(value))
                        if type(actual) in (int, float) and math.isfinite(float(actual))
                        else None
                    )
            passed = (
                parsed is not None
                and parsed.get("mem_total_kb") == mem_total_kb
                and all(error is not None and error <= 1e-12 for error in errors.values())
            )
            units.append(
                {
                    "name": name,
                    "mem_total_kb": mem_total_kb,
                    "expected": expected,
                    "result": result,
                    "parsed": parsed,
                    "parse_error": parse_error,
                    "relative_errors": errors,
                    "passed": passed,
                }
            )

    return {
        "schema": SCHEMA,
        "subject": "tools/siteadapt_node_class.py",
        "invalid_cases": invalid,
        "class_only_cases": class_only,
        "unit_cases": units,
        "summary": {
            "invalid_case_count": len(invalid),
            "clean_fail_count": sum(row["clean_fail"] for row in invalid),
            "traceback_count": sum(
                "Traceback" in row["result"]["stderr"] for row in invalid
            ),
            "class_only_case_count": len(class_only),
            "class_only_pass_count": sum(row["passed"] for row in class_only),
            "unit_case_count": len(units),
            "unit_pass_count": sum(row["passed"] for row in units),
        },
    }


def validate(data: dict[str, Any]) -> list[str]:
    findings: list[str] = []
    summary = data.get("summary", {})
    if data.get("schema") != SCHEMA:
        findings.append("unsupported schema")
    if summary.get("invalid_case_count") != len(INVALID_CASES):
        findings.append("invalid case count drift")
    if summary.get("clean_fail_count") != len(INVALID_CASES):
        findings.append("not all malformed inputs fail cleanly")
    if summary.get("traceback_count") != 0:
        findings.append("malformed input produced a traceback")
    if summary.get("class_only_case_count") != len(VALID_CLASS_CASES):
        findings.append("class-only case count drift")
    if summary.get("class_only_pass_count") != len(VALID_CLASS_CASES):
        findings.append("class-only mode is incomplete")
    if summary.get("unit_case_count") != len(UNIT_CASES):
        findings.append("unit case count drift")
    if summary.get("unit_pass_count") != len(UNIT_CASES):
        findings.append("unit conversion contract failed")
    return findings


def write_markdown(path: Path, data: dict[str, Any]) -> None:
    summary = data["summary"]
    lines = [
        "# Node-class CLI and unit probe",
        "",
        f"- Schema: `{data['schema']}`",
        f"- Malformed inputs failing cleanly: {summary['clean_fail_count']}/{summary['invalid_case_count']}",
        f"- Tracebacks: {summary['traceback_count']}",
        f"- Class-only controls: {summary['class_only_pass_count']}/{summary['class_only_case_count']}",
        f"- Unit controls: {summary['unit_pass_count']}/{summary['unit_case_count']}",
        "",
        "## Malformed inputs",
        "",
        "| Case | rc | stdout bytes | stderr lines | traceback | clean fail |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in data["invalid_cases"]:
        result = row["result"]
        lines.append(
            f"| {row['name']} | {result['rc']} | {len(result['stdout'])} | "
            f"{len(result['stderr'].splitlines())} | "
            f"{'yes' if 'Traceback' in result['stderr'] else 'no'} | "
            f"{'yes' if row['clean_fail'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Unit controls",
            "",
            "| MemTotal kB | bytes | GiB | GB | max relative error | passed |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in data["unit_cases"]:
        expected = row["expected"]
        errors = [value for value in row["relative_errors"].values() if value is not None]
        max_error = max(errors) if errors else None
        lines.append(
            f"| {row['mem_total_kb']} | {expected['mem_total_bytes']} | "
            f"{expected['mem_total_gib']:.12f} | {expected['mem_total_gb']:.12f} | "
            f"{max_error if max_error is not None else 'n/a'} | "
            f"{'yes' if row['passed'] else 'no'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    data = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(args.markdown, data)
    findings = validate(data) if args.check else []
    print(
        json.dumps(
            {
                "output": str(args.output),
                "summary": data["summary"],
                "findings": findings,
            },
            sort_keys=True,
        )
    )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
