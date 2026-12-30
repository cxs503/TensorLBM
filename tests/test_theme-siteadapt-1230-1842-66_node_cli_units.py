"""Regression tests for the generic node-class CLI and explicit unit output."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import siteadapt_node_class as subject  # noqa: E402

TOOL = TOOLS / "siteadapt_node_class.py"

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


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def _write_meminfo(tmp_path: Path, text: str, name: str = "meminfo.txt") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _assert_clean_fail(completed: subprocess.CompletedProcess[str]) -> None:
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert completed.stderr.startswith("error:")
    assert len(completed.stderr.splitlines()) == 1
    assert "Traceback" not in completed.stderr


@pytest.mark.parametrize("name", INVALID_CASES)
def test_invalid_meminfo_fails_cleanly(name: str, tmp_path: Path) -> None:
    path = _write_meminfo(tmp_path, INVALID_CASES[name])
    completed = _run("--meminfo-file", str(path), "--json")
    _assert_clean_fail(completed)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("MemTotal: 525000000 kB\n", "fast"),
        ("MemTotal: 592000000 kB\n", "slow"),
    ],
)
def test_class_only_outputs_label(text: str, expected: str, tmp_path: Path) -> None:
    path = _write_meminfo(tmp_path, text)
    completed = _run("--meminfo-file", str(path), "--class-only")
    assert completed.returncode == 0
    assert completed.stdout.strip() == expected
    assert completed.stderr == ""


@pytest.mark.parametrize("mem_total_kb", [525_000_000, 592_000_000])
def test_units_outputs_exact_conversion(mem_total_kb: int, tmp_path: Path) -> None:
    path = _write_meminfo(tmp_path, f"MemTotal: {mem_total_kb} kB\n")
    completed = _run("--meminfo-file", str(path), "--units")
    assert completed.returncode == 0
    assert completed.stderr == ""
    record = json.loads(completed.stdout)
    assert record["mem_total_kb"] == mem_total_kb
    assert record["mem_total_bytes"] == mem_total_kb * 1024
    assert record["mem_total_gib"] == pytest.approx(
        mem_total_kb / (1024.0 * 1024.0), rel=1e-15
    )
    assert record["mem_total_gb"] == pytest.approx(
        mem_total_kb * 1024.0 / 1_000_000_000.0, rel=1e-15
    )


@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_memory_units_rejects_non_integer(value: object) -> None:
    with pytest.raises(TypeError):
        subject.memory_units(value)  # type: ignore[arg-type]


def test_memory_units_rejects_negative() -> None:
    with pytest.raises(ValueError):
        subject.memory_units(-1)


def test_memory_units_accepts_zero() -> None:
    assert subject.memory_units(0) == {
        "mem_total_kb": 0,
        "mem_total_bytes": 0,
        "mem_total_gib": 0.0,
        "mem_total_gb": 0.0,
    }


def test_default_output_is_class_label(tmp_path: Path) -> None:
    path = _write_meminfo(tmp_path, "MemTotal: 525000000 kB\n")
    completed = _run("--meminfo-file", str(path))
    assert completed.returncode == 0
    assert completed.stdout.strip() == "fast"
    assert completed.stderr == ""


def test_json_output_preserves_legacy_schema(tmp_path: Path) -> None:
    path = _write_meminfo(tmp_path, "MemTotal: 525000000 kB\n")
    completed = _run("--meminfo-file", str(path), "--json")
    assert completed.returncode == 0
    record = json.loads(completed.stdout)
    assert record["mem_total_kb"] == 525_000_000
    assert record["mem_total_gb_decimal"] == pytest.approx(525.0)
    assert "mem_total_bytes" not in record
    assert "mem_total_gib" not in record
    assert "mem_total_gb" not in record


def test_output_modes_are_mutually_exclusive(tmp_path: Path) -> None:
    path = _write_meminfo(tmp_path, "MemTotal: 525000000 kB\n")
    completed = _run("--meminfo-file", str(path), "--json", "--units")
    assert completed.returncode == 2
    assert completed.stdout == ""


def test_missing_file_fails_cleanly(tmp_path: Path) -> None:
    completed = _run("--meminfo-file", str(tmp_path / "missing.meminfo"), "--json")
    _assert_clean_fail(completed)


def test_missing_file_with_newline_path_fails_on_one_line(tmp_path: Path) -> None:
    path = tmp_path / "missing\nname.meminfo"
    completed = _run("--meminfo-file", str(path), "--json")
    _assert_clean_fail(completed)


def test_invalid_threshold_fails_cleanly(tmp_path: Path) -> None:
    path = _write_meminfo(tmp_path, "MemTotal: 525000000 kB\n")
    completed = _run("--meminfo-file", str(path), "--threshold-kb", "0", "--json")
    _assert_clean_fail(completed)
