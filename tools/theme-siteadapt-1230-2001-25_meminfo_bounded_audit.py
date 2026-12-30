#!/usr/bin/env python3
"""Replay the bounded-meminfo fix against a recorded baseline commit."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
TOOL_FILES = {
    "siteadapt": "siteadapt_node_class.py",
    "t05": "t05_node_batch_detect.py",
    "theme": "theme_siteadapt_1229_1640_96_node_batch_classify.py",
}
LIMIT_BYTES = 1024 * 1024
VALID_SLOW = b"MemTotal: 592000000 kB\n"
VALID_FAST = b"MemTotal: 525000000 kB\n"


@contextmanager
def _count_reads() -> Any:
    counts = {"path_read_text_bytes": 0, "os_read_bytes": 0}
    original_path_read = Path.read_text
    original_os_read = os.read

    def counted_path_read(self: Path, *args: Any, **kwargs: Any) -> str:
        text = original_path_read(self, *args, **kwargs)
        counts["path_read_text_bytes"] += len(text.encode("utf-8"))
        return text

    def counted_os_read(fd: int, count: int) -> bytes:
        data = original_os_read(fd, count)
        counts["os_read_bytes"] += len(data)
        return data

    Path.read_text = counted_path_read
    os.read = counted_os_read
    try:
        yield counts
    finally:
        Path.read_text = original_path_read
        os.read = original_os_read


def _load_baseline(commit: str, temp: Path) -> dict[str, Any]:
    package = temp / f"baseline_{commit[:12]}"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    for filename in TOOL_FILES.values():
        completed = subprocess.run(
            ["git", "show", f"{commit}:tools/{filename}"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"cannot load baseline file {filename}")
        (package / filename).write_bytes(completed.stdout)
    sys.path.insert(0, str(temp))
    return {
        name: importlib.import_module(f"{package.name}.{filename[:-3]}")
        for name, filename in TOOL_FILES.items()
    }


def _load_current() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    return {
        name: importlib.import_module(f"tools.{filename[:-3]}")
        for name, filename in TOOL_FILES.items()
    }


def _readers(modules: dict[str, Any]) -> dict[str, Callable[[Path], dict]]:
    return {
        "siteadapt": lambda path: modules["siteadapt"].node_class_record(
            meminfo_path=str(path), include_affinity=False
        ),
        "t05": lambda path: modules["t05"].detect_node_batch_strict(
            meminfo_path=str(path)
        ),
        "theme": lambda path: modules["theme"].node_batch_classify_strict(str(path)),
    }


def _invoke(reader: Callable[[Path], dict], path: Path) -> dict[str, Any]:
    with _count_reads() as counts:
        try:
            record = reader(path)
        except Exception as exc:  # evidence recorder: preserve the exact type
            return {
                "accepted": False,
                "error_type": type(exc).__name__,
                **counts,
            }
    return {"accepted": True, "record": record, **counts}


def _cases(temp: Path) -> list[dict[str, Any]]:
    exact = VALID_SLOW + b"x" * (LIMIT_BYTES - len(VALID_SLOW))
    oversized = VALID_SLOW + b"x" * (2 * LIMIT_BYTES - len(VALID_SLOW))
    payloads = {
        "oversized_regular": oversized,
        "invalid_utf8": VALID_SLOW + b"\xff",
        "valid_fast": VALID_FAST,
        "valid_slow": VALID_SLOW,
        "exact_limit": exact,
    }
    cases: list[dict[str, Any]] = []
    for case_id, data in payloads.items():
        path = temp / case_id
        path.write_bytes(data)
        cases.append({"id": case_id, "kind": "file", "size_bytes": len(data), "path": path})
    cases.append({"id": "missing", "kind": "missing", "path": temp / "missing"})
    cases.append({"id": "directory", "kind": "directory", "path": temp})
    return cases


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(baseline_commit: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as raw_temp:
        temp = Path(raw_temp)
        before_modules = _load_baseline(baseline_commit, temp)
        after_modules = _load_current()
        before_readers = _readers(before_modules)
        after_readers = _readers(after_modules)
        cases = []
        for case in _cases(temp):
            row = {
                "id": case["id"],
                "kind": case["kind"],
                "size_bytes": case.get("size_bytes"),
                "before": {
                    name: _invoke(reader, case["path"])
                    for name, reader in before_readers.items()
                },
                "after": {
                    name: _invoke(reader, case["path"])
                    for name, reader in after_readers.items()
                },
            }
            cases.append(row)

    by_id = {case["id"]: case for case in cases}
    oversized = by_id["oversized_regular"]
    invalid_utf8 = by_id["invalid_utf8"]
    summary = {
        "baseline_oversized_accepts": sum(
            item["accepted"] for item in oversized["before"].values()
        ),
        "baseline_oversized_path_read_bytes": {
            name: item["path_read_text_bytes"]
            for name, item in oversized["before"].items()
        },
        "current_oversized_rejects": sum(
            not item["accepted"] for item in oversized["after"].values()
        ),
        "current_oversized_os_read_bytes": {
            name: item["os_read_bytes"] for name, item in oversized["after"].items()
        },
        "baseline_invalid_utf8_accepts": sum(
            item["accepted"] for item in invalid_utf8["before"].values()
        ),
        "current_invalid_utf8_rejects": sum(
            not item["accepted"] for item in invalid_utf8["after"].values()
        ),
        "current_invalid_utf8_os_read_bytes": {
            name: item["os_read_bytes"] for name, item in invalid_utf8["after"].items()
        },
        "valid_control_labels_preserved": all(
            by_id[case_id]["before"][name]["record"]["node_class"]
            == by_id[case_id]["after"][name]["record"]["node_class"]
            for case_id in ("valid_fast", "valid_slow", "exact_limit")
            for name in TOOL_FILES
        ),
        "missing_and_directory_rejected": all(
            not by_id[case_id][phase][name]["accepted"]
            for case_id in ("missing", "directory")
            for phase in ("before", "after")
            for name in TOOL_FILES
        ),
    }
    return {
        "schema_version": 1,
        "baseline_commit": baseline_commit,
        "limit_bytes": LIMIT_BYTES,
        "subject": {
            name: {
                "file": f"tools/{filename}",
                "sha256": _sha256(ROOT / "tools" / filename),
            }
            for name, filename in TOOL_FILES.items()
        },
        "cases": cases,
        "summary": summary,
    }


def check(result: dict[str, Any]) -> list[str]:
    summary = result["summary"]
    failures: list[str] = []
    if summary["baseline_oversized_accepts"] != 3:
        failures.append("baseline did not accept all three oversized controls")
    if set(summary["baseline_oversized_path_read_bytes"].values()) != {2 * LIMIT_BYTES}:
        failures.append("baseline did not read each oversized file in full")
    if summary["current_oversized_rejects"] != 3:
        failures.append("current strict readers did not reject all oversized files")
    if set(summary["current_oversized_os_read_bytes"].values()) != {0}:
        failures.append("current oversized regular files were read before rejection")
    if summary["baseline_invalid_utf8_accepts"] != 3:
        failures.append("baseline invalid-UTF-8 behavior was not reproduced")
    if summary["current_invalid_utf8_rejects"] != 3:
        failures.append("current strict readers did not reject invalid UTF-8")
    if set(summary["current_invalid_utf8_os_read_bytes"].values()) != {len(VALID_SLOW) + 1}:
        failures.append("current invalid-UTF-8 read count is not exact")
    if not summary["valid_control_labels_preserved"]:
        failures.append("valid control labels changed")
    if not summary["missing_and_directory_rejected"]:
        failures.append("missing or directory input was accepted")
    return failures


def write_markdown(path: Path, result: dict[str, Any]) -> None:
    summary = result["summary"]
    lines = [
        "# Bounded meminfo evidence",
        "",
        f"Baseline commit: `{result['baseline_commit']}`",
        "",
        "| metric | observed |",
        "|---|---:|",
        f"| baseline oversized accepts | {summary['baseline_oversized_accepts']} |",
        f"| current oversized rejects | {summary['current_oversized_rejects']} |",
        f"| current oversized bytes read | {sum(summary['current_oversized_os_read_bytes'].values())} |",
        f"| baseline invalid-UTF-8 accepts | {summary['baseline_invalid_utf8_accepts']} |",
        f"| current invalid-UTF-8 rejects | {summary['current_invalid_utf8_rejects']} |",
        f"| valid labels preserved | {summary['valid_control_labels_preserved']} |",
        f"| missing/directory rejected | {summary['missing_and_directory_rejected']} |",
        "",
        "No physical reference value applies; this is a file-input contract audit.",
        "Independent verification is pending.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-commit", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    result = run(args.before_commit)
    failures = check(result) if args.check else []
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(args.markdown, result)
    if args.check:
        print(json.dumps({"ok": not failures, "failures": failures, "summary": result["summary"]}, sort_keys=True))
        return 1 if failures else 0
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
