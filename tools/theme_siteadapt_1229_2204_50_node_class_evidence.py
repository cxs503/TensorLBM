#!/usr/bin/env python3
"""Replayable evidence for the strict production MemTotal contract."""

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

TASK_KEY = "theme-siteadapt-1229-2204-50"
BASELINE_COMMIT = "7b0bc683dff"
ROOT = Path(__file__).resolve().parents[1]
TOOL_REL = Path("tools/siteadapt_node_class.py")
TOOL = ROOT / TOOL_REL
DEFAULT_OUTPUT = ROOT / "docs/theme_siteadapt_1229_2204_50_results.json"
DEFAULT_MARKDOWN = ROOT / "docs/theme_siteadapt_1229_2204_50_report.md"
PYTEST_LOG = ROOT / "docs/theme_siteadapt_1229_2204_50_pytest.txt"
PYTEST_EXITCODE = ROOT / "docs/theme_siteadapt_1229_2204_50_pytest.exitcode"

INVALID_CASES = {
    "duplicate": "MemTotal: 525000000 kB\nMemTotal: 592000000 kB\n",
    "zero": "MemTotal: 0 kB\n",
    "negative": "MemTotal: -1 kB\n",
    "non_integer": "MemTotal: 525000000.0 kB\n",
    "unit_missing": "MemTotal: 525000000\n",
    "wrong_unit": "MemTotal: 525000000 KB\n",
    "extra_token": "MemTotal: 525000000 kB extra\n",
    "plus_sign": "MemTotal: +525000000 kB\n",
    "leading_whitespace": "  MemTotal: 525000000 kB\n",
    "missing_value": "MemTotal: kB\n",
    "missing_key": "MemFree: 1000 kB\n",
    "non_numeric": "MemTotal: not-a-number kB\n",
    "indented_duplicate": (
        "MemTotal: 525000000 kB\n  MemTotal: 592000000 kB\n"
    ),
    "nul_suffix": "MemTotal: 525000000 kB\x00\n",
}

VALID_CASES = {
    "fast": ("MemTotal: 525000000 kB\n", 525_000_000, "fast"),
    "slow": ("MemTotal: 592000000 kB\n", 592_000_000, "slow"),
    "threshold": ("MemTotal: 560000000 kB\n", 560_000_000, "slow"),
    "below_threshold": ("MemTotal: 559999999 kB\n", 559_999_999, "fast"),
    "tab_separated": ("MemTotal:\t525000000\tkB\n", 525_000_000, "fast"),
    "crlf": ("MemTotal: 592000000 kB\r\n", 592_000_000, "slow"),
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
    module.__file__ = str(TOOL)
    exec(compile(source, str(TOOL), "exec"), module.__dict__)
    return module


def _load_current() -> types.ModuleType:
    return _load_source(TOOL.read_text(encoding="utf-8"), "node_class_current")


def _api_outcome(module: types.ModuleType, text: str) -> dict[str, Any]:
    try:
        record = module.node_class_record(
            meminfo_text=text, include_affinity=False
        )
    except Exception as exc:  # noqa: BLE001 - audit outcome
        return {
            "accepted": False,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    return {"accepted": True, "record": record}


def _cli_outcome(tool: Path, text: str, directory: Path, stem: str) -> dict[str, Any]:
    meminfo = directory / f"{stem}.meminfo"
    meminfo.write_text(text, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(tool), "--meminfo-file", str(meminfo), "--json"],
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
    stderr_lines = completed.stderr.strip().splitlines()
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr_summary": stderr_lines[-1] if stderr_lines else "",
        "record": record,
    }



def _pytest_outcome() -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/test_theme_siteadapt_1229_2204_50_node_class_strict.py",
        "tests/test_siteadapt_node_class.py",
        "tests/test_theme-siteadapt-1229-1931-28-node-class-contract.py",
        "tests/test_t05_node_batch_detect.py",
        "tests/test_theme_siteadapt_1229_1640_96_node_batch.py",
        "--disable-warnings",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), environment.get("PYTHONPATH", "")])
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
    baseline_source = _git("show", f"{BASELINE_COMMIT}:{TOOL_REL.as_posix()}")
    current_source = TOOL.read_text(encoding="utf-8")
    baseline = _load_source(baseline_source, "node_class_baseline")
    current = _load_current()

    invalid_rows = []
    valid_rows = []
    with tempfile.TemporaryDirectory(prefix="memtotal_contract_") as temporary:
        directory = Path(temporary)
        baseline_tool = directory / "baseline_node_class.py"
        baseline_tool.write_text(baseline_source, encoding="utf-8")

        for name, text in INVALID_CASES.items():
            baseline_api = _api_outcome(baseline, text)
            current_api = _api_outcome(current, text)
            baseline_cli = _cli_outcome(
                baseline_tool, text, directory, f"baseline_{name}"
            )
            current_cli = _cli_outcome(TOOL, text, directory, f"current_{name}")
            invalid_rows.append(
                {
                    "name": name,
                    "meminfo": text,
                    "baseline_api": baseline_api,
                    "current_api": current_api,
                    "baseline_cli": baseline_cli,
                    "current_cli": current_cli,
                    "current_api_valueerror": (
                        not current_api["accepted"]
                        and current_api.get("exception_type") == "ValueError"
                    ),
                    "current_cli_fail_closed": (
                        current_cli["returncode"] != 0
                        and current_cli["stdout"] == ""
                    ),
                }
            )

        for name, (text, expected_kb, expected_class) in VALID_CASES.items():
            baseline_api = _api_outcome(baseline, text)
            current_api = _api_outcome(current, text)
            baseline_cli = _cli_outcome(
                baseline_tool, text, directory, f"baseline_valid_{name}"
            )
            current_cli = _cli_outcome(TOOL, text, directory, f"current_valid_{name}")
            current_record = current_api.get("record", {})
            current_cli_record = current_cli.get("record") or {}
            valid_rows.append(
                {
                    "name": name,
                    "meminfo": text,
                    "expected_mem_total_kb": expected_kb,
                    "expected_node_class": expected_class,
                    "baseline_api": baseline_api,
                    "current_api": current_api,
                    "baseline_cli": baseline_cli,
                    "current_cli": current_cli,
                    "current_api_ok": (
                        current_api["accepted"]
                        and current_record.get("mem_total_kb") == expected_kb
                        and current_record.get("node_class") == expected_class
                    ),
                    "current_cli_ok": (
                        current_cli["returncode"] == 0
                        and current_cli_record.get("mem_total_kb") == expected_kb
                        and current_cli_record.get("node_class") == expected_class
                    ),
                }
            )

    invalid_api_rejected = sum(row["current_api_valueerror"] for row in invalid_rows)
    invalid_cli_rejected = sum(row["current_cli_fail_closed"] for row in invalid_rows)
    valid_api_passed = sum(row["current_api_ok"] for row in valid_rows)
    valid_cli_passed = sum(row["current_cli_ok"] for row in valid_rows)
    baseline_invalid_api_accepted = sum(
        row["baseline_api"]["accepted"] for row in invalid_rows
    )
    baseline_invalid_cli_accepted = sum(
        row["baseline_cli"]["returncode"] == 0 for row in invalid_rows
    )
    crashes = sum(
        row["current_api"].get("exception_type") not in (None, "ValueError")
        for row in invalid_rows
    )
    pytest_outcome = _pytest_outcome()
    accepted = (
        pytest_outcome["returncode"] == 0
        and pytest_outcome["failed"] == 0
        and invalid_api_rejected == len(INVALID_CASES)
        and invalid_cli_rejected == len(INVALID_CASES)
        and valid_api_passed == len(VALID_CASES)
        and valid_cli_passed == len(VALID_CASES)
        and crashes == 0
    )
    return {
        "task_key": TASK_KEY,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_commit": BASELINE_COMMIT,
        "current_commit": _git("rev-parse", "--short=12", "HEAD").strip(),
        "source": {
            "baseline_tool_sha256": _sha256(baseline_source),
            "current_tool_sha256": _sha256(current_source),
            "evidence_script_sha256": _sha256(Path(__file__).read_text(encoding="utf-8")),
        },
        "predeclared": {
            "invalid_cases": list(INVALID_CASES),
            "valid_cases": list(VALID_CASES),
            "required_invalid_api_rejections": len(INVALID_CASES),
            "required_invalid_cli_rejections": len(INVALID_CASES),
            "required_valid_api_passes": len(VALID_CASES),
            "required_valid_cli_passes": len(VALID_CASES),
            "allowed_unexpected_exceptions": 0,
        },
        "test_evidence": pytest_outcome,
        "summary": {
            "baseline_invalid_api_accepted": baseline_invalid_api_accepted,
            "baseline_invalid_cli_accepted": baseline_invalid_cli_accepted,
            "current_invalid_api_valueerror": invalid_api_rejected,
            "current_invalid_cli_fail_closed": invalid_cli_rejected,
            "current_valid_api_passed": valid_api_passed,
            "current_valid_cli_passed": valid_cli_passed,
            "unexpected_exceptions": crashes,
            "pytest_passed": pytest_outcome["passed"],
            "pytest_failed": pytest_outcome["failed"],
            "pytest_skipped": pytest_outcome["skipped"],
            "accepted": accepted,
        },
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
        "# Strict production MemTotal contract evidence",
        "",
        f"Task: `{evidence['task_key']}`",
        "",
        f"Baseline commit: `{evidence['baseline_commit']}`",
        "",
        f"Verdict: **{evidence['verdict']}**",
        "",
        "## 1. Case introduction",
        "",
        "Node-class labels are used to separate performance measurements. A malformed "
        "memory probe must therefore fail closed instead of producing a plausible label. "
        "The physical geometry and field parameters are not applicable to this parser task.",
        "",
        "## 2. Method",
        "",
        "The pre-change tool is loaded from the recorded baseline commit. The fixed tool "
        "is loaded from the worktree. Both are exercised through the Python API and a fresh "
        "CLI subprocess against the same 14 malformed and 6 valid meminfo documents. The "
        "lenient `parse_meminfo` helper is unchanged; only the production `mem_total_kb` "
        "path is strict.",
        "",
        "## 3. Results",
        "",
        "| metric | observed | required |",
        "|---|---:|---:|",
        f"| baseline malformed API accepts | {summary['baseline_invalid_api_accepted']} | >=7 reproduced |",
        f"| baseline malformed CLI accepts | {summary['baseline_invalid_cli_accepted']} | >=7 reproduced |",
        f"| fixed malformed API ValueErrors | {summary['current_invalid_api_valueerror']} | 14 |",
        f"| fixed malformed CLI fail-closed | {summary['current_invalid_cli_fail_closed']} | 14 |",
        f"| fixed valid API passes | {summary['current_valid_api_passed']} | 6 |",
        f"| fixed valid CLI passes | {summary['current_valid_cli_passed']} | 6 |",
        f"| unexpected exceptions | {summary['unexpected_exceptions']} | 0 |",
        f"| pytest passed | {summary['pytest_passed']} | 146 |",
        f"| pytest failed | {summary['pytest_failed']} | 0 |",
        f"| pytest skipped | {summary['pytest_skipped']} | 0 |",
        "",
        "Test command:",
        "",
        f"`{evidence['test_evidence']['command']}`",
        "",
        "Raw log: `docs/theme_siteadapt_1229_2204_50_pytest.txt`; "
        f"exit code: {evidence['test_evidence']['returncode']}.",
        "",
        "### Malformed inputs",
        "",
        "| case | baseline API | fixed API | baseline CLI rc | fixed CLI rc | fixed stdout empty |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in evidence["invalid"]:
        lines.append(
            f"| `{row['name']}` | {row['baseline_api']['accepted']} | "
            f"{row['current_api'].get('exception_type', 'accepted')} | "
            f"{row['baseline_cli']['returncode']} | {row['current_cli']['returncode']} | "
            f"{row['current_cli']['stdout'] == ''} |"
        )
    lines.extend(
        [
            "",
            "### Valid controls",
            "",
            "| case | expected kB | expected class | fixed API | fixed CLI |",
            "|---|---:|---|---|---|",
        ]
    )
    for row in evidence["valid"]:
        lines.append(
            f"| `{row['name']}` | {row['expected_mem_total_kb']} | "
            f"{row['expected_node_class']} | {row['current_api_ok']} | "
            f"{row['current_cli_ok']} |"
        )
    lines.extend(
        [
            "",
            "## 4. Figures",
            "",
            "No field plot is produced because this task validates a text-parser contract, "
            "not a physical field. The tables above are the complete graphical evidence.",
            "",
            "## 5. Notes and limits",
            "",
            "The audit proves deterministic parser behavior only. It does not validate the "
            "empirical choice of memory threshold or reproduce fleet performance. CLI failures "
            "currently surface as a Python `ValueError` traceback on stderr; stdout remains empty.",
            "",
            "## 6. Error judgment",
            "",
            "There is no physical reference value, so a percentage-error criterion is not "
            "applicable. The relevant contract mismatch count is "
            f"{14 - summary['current_invalid_api_valueerror']}/14 for API rejection and "
            f"{14 - summary['current_invalid_cli_fail_closed']}/14 for CLI rejection. "
            "Independent review is pending.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    evidence = build_evidence()
    if args.check:
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        matches = _stable_projection(saved) == _stable_projection(evidence)
        passed = matches and evidence["verdict"] == "PASS"
        print(
            json.dumps(
                {
                    "verdict": evidence["verdict"],
                    "replay_matches": matches,
                    "accepted": evidence["summary"]["accepted"],
                },
                sort_keys=True,
            )
        )
        return 0 if passed else 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
    PYTEST_LOG.write_text(evidence["test_evidence"]["stdout"], encoding="utf-8")
    PYTEST_EXITCODE.write_text(
        str(evidence["test_evidence"]["returncode"]) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "verdict": evidence["verdict"],
                "output": str(args.output.relative_to(ROOT)),
                "markdown": str(args.markdown.relative_to(ROOT)),
                "summary": evidence["summary"],
            },
            sort_keys=True,
        )
    )
    return 0 if evidence["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
