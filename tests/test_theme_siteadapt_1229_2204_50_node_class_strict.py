"""Strict production MemTotal contract tests for theme-siteadapt-1229-2204-50."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

from siteadapt_node_class import (  # noqa: E402
    DEFAULT_THRESHOLD_KB,
    mem_total_kb,
    node_class_record,
    parse_meminfo,
    parse_mem_total_strict,
)

TOOL = TOOLS / "siteadapt_node_class.py"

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
    "threshold": (
        f"MemTotal: {DEFAULT_THRESHOLD_KB} kB\n",
        DEFAULT_THRESHOLD_KB,
        "slow",
    ),
    "below_threshold": (
        f"MemTotal: {DEFAULT_THRESHOLD_KB - 1} kB\n",
        DEFAULT_THRESHOLD_KB - 1,
        "fast",
    ),
    "tab_separated": ("MemTotal:\t525000000\tkB\n", 525_000_000, "fast"),
    "crlf": ("MemTotal: 592000000 kB\r\n", 592_000_000, "slow"),
}


def _run_cli(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), "--meminfo-file", str(path), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize("name", INVALID_CASES)
def test_invalid_memtotal_is_rejected_by_all_api_entry_points(name: str) -> None:
    text = INVALID_CASES[name]
    with pytest.raises(ValueError):
        parse_mem_total_strict(text)
    with pytest.raises(ValueError):
        mem_total_kb(text)
    with pytest.raises(ValueError):
        node_class_record(meminfo_text=text, include_affinity=False)


@pytest.mark.parametrize("name", INVALID_CASES)
def test_invalid_memtotal_cli_fails_closed(name: str, tmp_path: Path) -> None:
    path = tmp_path / f"{name}.meminfo"
    path.write_text(INVALID_CASES[name], encoding="utf-8")
    completed = _run_cli(path)
    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "ValueError" in completed.stderr


@pytest.mark.parametrize("name", VALID_CASES)
def test_valid_memtotal_is_accepted_by_all_api_entry_points(name: str) -> None:
    text, expected_kb, expected_class = VALID_CASES[name]
    assert parse_mem_total_strict(text) == expected_kb
    assert mem_total_kb(text) == expected_kb
    record = node_class_record(meminfo_text=text, include_affinity=False)
    assert record["mem_total_kb"] == expected_kb
    assert record["node_class"] == expected_class


@pytest.mark.parametrize("name", VALID_CASES)
def test_valid_memtotal_cli_emits_expected_record(name: str, tmp_path: Path) -> None:
    text, expected_kb, expected_class = VALID_CASES[name]
    path = tmp_path / f"{name}.meminfo"
    path.write_text(text, encoding="utf-8")
    completed = _run_cli(path)
    assert completed.returncode == 0, completed.stderr
    record = json.loads(completed.stdout)
    assert record["mem_total_kb"] == expected_kb
    assert record["node_class"] == expected_class


def test_lenient_parse_meminfo_api_remains_compatible() -> None:
    text = (
        "MemTotal: not-a-number kB\n"
        "MemTotal: 525000000 kB\n"
        "MemTotal: 592000000 kB\n"
        "MemFree: 1000 kB\n"
    )
    assert parse_meminfo(text) == {"MemTotal": 592_000_000, "MemFree": 1000}


def test_strict_parser_rejects_non_text_input() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        parse_mem_total_strict(None)  # type: ignore[arg-type]
