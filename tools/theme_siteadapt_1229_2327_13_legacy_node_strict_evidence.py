#!/usr/bin/env python3
"""Replayable evidence for strict opt-in legacy node-class contracts."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

TASK_KEY = "theme-siteadapt-1229-2327-13"
BASELINE_COMMIT = "d523e8a68"
ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(ROOT))

from tools.theme_siteadapt_1229_1640_96_node_batch_classify import (  # noqa: E402
    classify_from_meminfo_text,
    classify_from_meminfo_text_strict,
)
from tools.t05_node_batch_detect import (  # noqa: E402
    detect_node_batch,
    detect_node_batch_strict,
)

T05_REL = Path("tools/t05_node_batch_detect.py")
THEME_REL = Path("tools/theme_siteadapt_1229_1640_96_node_batch_classify.py")
TEST_REL = Path("tests/test_theme_siteadapt_1229_2327_13_legacy_node_strict.py")
DEFAULT_OUTPUT = ROOT / "docs/theme_siteadapt_1229_2327_13_results.json"
DEFAULT_MARKDOWN = ROOT / "docs/theme_siteadapt_1229_2327_13_report.md"
PYTEST_LOG = ROOT / "docs/theme_siteadapt_1229_2327_13_pytest.txt"
PYTEST_EXITCODE = ROOT / "docs/theme_siteadapt_1229_2327_13_pytest.exitcode"

INVALID_CASES = {
    "duplicate": "MemTotal: 525000000 kB\nMemTotal: 592000000 kB\n",
    "duplicate_indented": "MemTotal: 525000000 kB\n  MemTotal: 592000000 kB\n",
    "zero": "MemTotal: 0 kB\n",
    "negative": "MemTotal: -1 kB\n",
    "non_integer_float": "MemTotal: 525000000.0 kB\n",
    "comma_value": "MemTotal: 525,000,000 kB\n",
    "unit_missing": "MemTotal: 525000000\n",
    "wrong_unit_case": "MemTotal: 525000000 KB\n",
    "extra_token": "MemTotal: 525000000 kB extra\n",
    "plus_sign": "MemTotal: +525000000 kB\n",
    "leading_whitespace": "  MemTotal: 525000000 kB\n",
    "missing_value": "MemTotal: kB\n",
    "missing_key": "MemFree: 1000 kB\n",
    "non_numeric": "MemTotal: not-a-number kB\n",
    "nul_suffix": "MemTotal: 525000000 kB\x00\n",
    "empty": "",
    "wrong_case_key": "Memtotal: 525000000 kB\n",
    "unicode_digit": "MemTotal: ٥٢٥٠٠٠٠٠٠ kB\n",
}

VALID_CASES = {
    "fast": ("MemTotal: 525000000 kB\n", "fast", "fast_batch"),
    "slow": ("MemTotal: 592000000 kB\n", "slow", "slow_batch"),
    "t05_slow_boundary": ("MemTotal: 580000000 kB\n", "slow", "slow_batch"),
    "t05_fast_boundary": ("MemTotal: 500000000 kB\n", "fast", "fast_batch"),
    "tab_separated": ("MemTotal:\t525000000\tkB\n", "fast", "fast_batch"),
    "crlf": ("MemTotal: 592000000 kB\r\n", "slow", "slow_batch"),
}


def _git(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip())
    return completed.stdout


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_source(source: str, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = name
    exec(compile(source, name, "exec"), module.__dict__)
    return module


def _api_outcome(function: Any, text: str) -> dict[str, Any]:
    try:
        record = function(text)
    except Exception as exc:  # noqa: BLE001 - evidence records the outcome
        return {"accepted": False, "exception_type": type(exc).__name__, "message": str(exc)}
    return {"accepted": True, "record": record}


def _legacy_t05_outcome(module: types.ModuleType, text: str) -> dict[str, Any]:
    try:
        with patch.object(module.Path, "read_text", return_value=text):
            record = module.detect_node_batch()
    except Exception as exc:  # noqa: BLE001
        return {"accepted": False, "exception_type": type(exc).__name__, "message": str(exc)}
    return {"accepted": True, "record": record}


def _cli_outcome(tool: Path, text: str, directory: Path, stem: str) -> dict[str, Any]:
    path = directory / f"{stem}.meminfo"
    path.write_text(text, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(tool), "--strict", "--meminfo-file", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    record = None
    if completed.stdout:
        try:
            record = json.loads(completed.stdout)
        except json.JSONDecodeError:
            record = None
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "record": record,
    }


def _pytest_outcome() -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        str(TEST_REL),
        "tests/test_t05_node_batch_detect.py",
        "tests/test_theme_siteadapt_1229_1640_96_node_batch.py",
        "tests/test_siteadapt_node_class.py",
        "tests/test_theme-siteadapt-1229-1931-28-node-class-contract.py",
        "--disable-warnings",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), str(ROOT), environment.get("PYTHONPATH", "")])
    )
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=110,
        check=False,
    )

    def count(label: str) -> int:
        match = re.search(rf"(\d+) {label}", completed.stdout)
        return int(match.group(1)) if match else 0

    return {
        "command": "python -m pytest -q " + " ".join(command[4:]),
        "returncode": completed.returncode,
        "passed": count("passed"),
        "failed": count("failed"),
        "skipped": count("skipped"),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def build_evidence() -> dict[str, Any]:
    baseline_t05_source = _git("show", f"{BASELINE_COMMIT}:{T05_REL.as_posix()}")
    baseline_theme_source = _git("show", f"{BASELINE_COMMIT}:{THEME_REL.as_posix()}")
    current_t05_source = (ROOT / T05_REL).read_text(encoding="utf-8")
    current_theme_source = (ROOT / THEME_REL).read_text(encoding="utf-8")
    baseline_t05 = _load_source(baseline_t05_source, "baseline_t05")
    baseline_theme = _load_source(baseline_theme_source, "baseline_theme")

    invalid_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="legacy_node_strict_") as temporary:
        directory = Path(temporary)
        for name, text in INVALID_CASES.items():
            row: dict[str, Any] = {"name": name, "meminfo": text}
            for tool in ("t05", "theme"):
                if tool == "t05":
                    baseline = _legacy_t05_outcome(baseline_t05, text)
                    legacy = _api_outcome(detect_node_batch, text)
                    strict = _api_outcome(detect_node_batch_strict, text)
                    cli = _cli_outcome(ROOT / T05_REL, text, directory, f"t05_{name}")
                else:
                    baseline = _api_outcome(baseline_theme.classify_from_meminfo_text, text)
                    legacy = _api_outcome(classify_from_meminfo_text, text)
                    strict = _api_outcome(classify_from_meminfo_text_strict, text)
                    cli = _cli_outcome(ROOT / THEME_REL, text, directory, f"theme_{name}")
                row[tool] = {
                    "baseline_legacy": baseline,
                    "current_legacy": legacy,
                    "current_strict": strict,
                    "current_strict_cli": cli,
                    "strict_valueerror": (
                        not strict["accepted"] and strict.get("exception_type") == "ValueError"
                    ),
                    "cli_fail_closed": (
                        cli["returncode"] != 0 and cli["stdout"] == ""
                    ),
                }
            invalid_rows.append(row)

        for name, (text, expected_t05, expected_theme) in VALID_CASES.items():
            row = {"name": name, "meminfo": text}
            for tool, legacy_function, strict_function, expected in (
                ("t05", detect_node_batch, detect_node_batch_strict, expected_t05),
                (
                    "theme",
                    classify_from_meminfo_text,
                    classify_from_meminfo_text_strict,
                    expected_theme,
                ),
            ):
                legacy = _api_outcome(legacy_function, text)
                strict = _api_outcome(strict_function, text)
                cli = _cli_outcome(ROOT / (T05_REL if tool == "t05" else THEME_REL), text, directory, f"{tool}_valid_{name}")
                legacy_record = legacy.get("record")
                strict_record = strict.get("record")
                row[tool] = {
                    "expected_node_class": expected,
                    "current_legacy": legacy,
                    "current_strict": strict,
                    "current_strict_cli": cli,
                    "strict_equals_legacy": (
                        legacy["accepted"]
                        and strict["accepted"]
                        and strict_record == legacy_record
                        and strict_record.get("node_class") == expected
                    ),
                    "cli_equals_legacy": (
                        cli["returncode"] == 0
                        and cli["record"] == legacy_record
                        and cli["record"].get("node_class") == expected
                    ),
                }
            valid_rows.append(row)

    pytest_outcome = _pytest_outcome()
    summary: dict[str, Any] = {}
    for tool in ("t05", "theme"):
        summary[f"{tool}_baseline_invalid_legacy_accepted"] = sum(
            row[tool]["baseline_legacy"]["accepted"] for row in invalid_rows
        )
        summary[f"{tool}_current_invalid_legacy_accepted"] = sum(
            row[tool]["current_legacy"]["accepted"] for row in invalid_rows
        )
        summary[f"{tool}_strict_invalid_valueerror"] = sum(
            row[tool]["strict_valueerror"] for row in invalid_rows
        )
        summary[f"{tool}_strict_cli_fail_closed"] = sum(
            row[tool]["cli_fail_closed"] for row in invalid_rows
        )
        summary[f"{tool}_valid_strict_equals_legacy"] = sum(
            row[tool]["strict_equals_legacy"] for row in valid_rows
        )
        summary[f"{tool}_valid_cli_equals_legacy"] = sum(
            row[tool]["cli_equals_legacy"] for row in valid_rows
        )
    summary.update(
        {
            "pytest_passed": pytest_outcome["passed"],
            "pytest_failed": pytest_outcome["failed"],
            "pytest_skipped": pytest_outcome["skipped"],
        }
    )
    accepted = (
        pytest_outcome["returncode"] == 0
        and pytest_outcome["failed"] == 0
        and all(
            summary[f"{tool}_{metric}"] == len(INVALID_CASES)
            for tool in ("t05", "theme")
            for metric in ("strict_invalid_valueerror", "strict_cli_fail_closed")
        )
        and all(
            summary[f"{tool}_{metric}"] == len(VALID_CASES)
            for tool in ("t05", "theme")
            for metric in ("valid_strict_equals_legacy", "valid_cli_equals_legacy")
        )
    )
    summary["accepted"] = accepted
    return {
        "task_key": TASK_KEY,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_commit": BASELINE_COMMIT,
        "current_commit": _git("rev-parse", "--short=12", "HEAD").strip(),
        "source": {
            "baseline_t05_sha256": _sha256(baseline_t05_source),
            "baseline_theme_sha256": _sha256(baseline_theme_source),
            "current_t05_sha256": _sha256(current_t05_source),
            "current_theme_sha256": _sha256(current_theme_source),
            "test_sha256": _sha256((ROOT / TEST_REL).read_text(encoding="utf-8")),
            "evidence_script_sha256": _sha256(Path(__file__).read_text(encoding="utf-8")),
        },
        "predeclared": {
            "invalid_cases": list(INVALID_CASES),
            "valid_cases": list(VALID_CASES),
            "required_invalid_cases": len(INVALID_CASES),
            "required_valid_cases": len(VALID_CASES),
            "required_tools": ["t05", "theme"],
        },
        "test_evidence": pytest_outcome,
        "summary": summary,
        "invalid": invalid_rows,
        "valid": valid_rows,
        "verdict": "PASS" if accepted else "FAIL",
    }


def _stable_projection(evidence: dict[str, Any]) -> dict[str, Any]:
    stable = copy.deepcopy(evidence)
    stable.pop("generated_at", None)
    stable.pop("current_commit", None)
    stable.get("test_evidence", {}).pop("stdout", None)
    stable.get("test_evidence", {}).pop("stderr", None)
    return stable


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# Strict opt-in contracts for legacy node classifiers",
        "",
        f"Task: `{evidence['task_key']}`",
        "",
        f"Baseline commit: `{evidence['baseline_commit']}`",
        "",
        f"Verdict: **{evidence['verdict']}**",
        "",
        "## 1. Case introduction",
        "",
        "Node-class labels separate performance measurements. Two legacy classifiers previously accepted malformed or ambiguous memory probes. The physical geometry and field parameters are not applicable to this parser task.",
        "",
        "## 2. Method",
        "",
        "The pre-change tools are loaded from the recorded baseline commit. Current legacy and strict APIs are exercised against the same 18 malformed and 6 valid meminfo documents. Strict CLI behavior is measured in fresh subprocesses. Existing tests are run without changing their assertions.",
        "",
        "## 3. Results",
        "",
        "| metric | t05 | theme | target |",
        "|---|---:|---:|---:|",
    ]
    for label, key, target in (
        ("baseline malformed legacy accepts", "baseline_invalid_legacy_accepted", "observed"),
        ("current malformed legacy accepts", "current_invalid_legacy_accepted", "same as baseline"),
        ("strict malformed API ValueErrors", "strict_invalid_valueerror", len(INVALID_CASES)),
        ("strict malformed CLI fail-closed", "strict_cli_fail_closed", len(INVALID_CASES)),
        ("valid strict/legacy equal", "valid_strict_equals_legacy", len(VALID_CASES)),
        ("valid CLI/legacy equal", "valid_cli_equals_legacy", len(VALID_CASES)),
    ):
        lines.append(
            f"| {label} | {summary[f't05_{key}']} | {summary[f'theme_{key}']} | {target} |"
        )
    lines.extend(
        [
            "",
            f"Pytest: **{summary['pytest_passed']} passed, {summary['pytest_failed']} failed, {summary['pytest_skipped']} skipped**; exit code {evidence['test_evidence']['returncode']}.",
            "",
            "Test command:",
            "",
            f"`{evidence['test_evidence']['command']}`",
            "",
            "Raw log: `docs/theme_siteadapt_1229_2327_13_pytest.txt`; exit code: `docs/theme_siteadapt_1229_2327_13_pytest.exitcode`.",
            "",
            "## 4. Figures",
            "",
            "No field plot is produced because this task validates a text-parser contract rather than a physical field. The numeric tables are the complete graphical evidence.",
            "",
            "## 5. Notes and limits",
            "",
            "Strict behavior is opt-in so existing callers retain their historical defaults. The evidence proves deterministic parser behavior only; it does not validate the empirical memory threshold or reproduce fleet performance. CLI failures emit a concise stderr message and no stdout.",
            "",
            "## 6. Error judgment",
            "",
            f"There is no physical reference value, so a percentage-error criterion is not applicable. Contract mismatches are {len(INVALID_CASES) - summary['t05_strict_invalid_valueerror']}/{len(INVALID_CASES)} for the t05 API, {len(INVALID_CASES) - summary['theme_strict_invalid_valueerror']}/{len(INVALID_CASES)} for the theme API, and {len(INVALID_CASES) - summary['t05_strict_cli_fail_closed']}/{len(INVALID_CASES)} plus {len(INVALID_CASES) - summary['theme_strict_cli_fail_closed']}/{len(INVALID_CASES)} for the two CLIs. Independent review is pending.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the committed evidence")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    evidence = build_evidence()
    if args.check:
        committed = json.loads(args.output.read_text(encoding="utf-8"))
        matches = _stable_projection(committed) == _stable_projection(evidence)
        print(json.dumps({"status": "PASS" if matches else "FAIL", "verdict": evidence["verdict"], "summary": evidence["summary"]}, sort_keys=True))
        return 0 if matches and evidence["verdict"] == "PASS" else 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
    PYTEST_LOG.write_text(evidence["test_evidence"]["stdout"] + evidence["test_evidence"]["stderr"], encoding="utf-8")
    PYTEST_EXITCODE.write_text(str(evidence["test_evidence"]["returncode"]) + "\n", encoding="utf-8")
    print(json.dumps({"status": "WROTE", "verdict": evidence["verdict"], "summary": evidence["summary"]}, sort_keys=True))
    return 0 if evidence["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
