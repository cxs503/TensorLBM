"""Strict opt-in contracts for the two legacy node-class classifiers.

Task key: theme-siteadapt-1229-2327-13.  Legacy defaults remain lenient for
compatibility; the new strict entry points must fail closed on malformed or
ambiguous memory probes while preserving the legacy schema on valid input.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(ROOT))

from tools.theme_siteadapt_1229_1640_96_node_batch_classify import (  # noqa: E402
    classify_from_meminfo_text,
    classify_from_meminfo_text_strict,
    node_batch_classify_strict,
)
from tools.t05_node_batch_detect import (  # noqa: E402
    detect_node_batch,
    detect_node_batch_strict,
)

T05_TOOL = TOOLS / "t05_node_batch_detect.py"
THEME_TOOL = TOOLS / "theme_siteadapt_1229_1640_96_node_batch_classify.py"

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

STRICT_APIS = {
    "t05": detect_node_batch_strict,
    "theme": classify_from_meminfo_text_strict,
}
LEGACY_APIS = {
    "t05": detect_node_batch,
    "theme": classify_from_meminfo_text,
}
CLI_TOOLS = {"t05": T05_TOOL, "theme": THEME_TOOL}


def _run_cli(tool: Path, text: str, directory: Path, stem: str) -> subprocess.CompletedProcess[str]:
    path = directory / f"{stem}.meminfo"
    path.write_text(text, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(tool), "--strict", "--meminfo-file", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize("name", INVALID_CASES)
@pytest.mark.parametrize("tool", ["t05", "theme"])
def test_strict_api_rejects_invalid_memtotal(name: str, tool: str) -> None:
    with pytest.raises(ValueError):
        STRICT_APIS[tool](INVALID_CASES[name])


@pytest.mark.parametrize("name", INVALID_CASES)
@pytest.mark.parametrize("tool", ["t05", "theme"])
def test_strict_cli_fails_closed(name: str, tool: str, tmp_path: Path) -> None:
    completed = _run_cli(CLI_TOOLS[tool], INVALID_CASES[name], tmp_path, name)
    assert completed.returncode != 0
    assert completed.stdout == ""
    assert completed.stderr.startswith("error:")


@pytest.mark.parametrize("name", VALID_CASES)
@pytest.mark.parametrize("tool", ["t05", "theme"])
def test_strict_api_preserves_legacy_record(name: str, tool: str) -> None:
    text, expected_t05, expected_theme = VALID_CASES[name]
    legacy = LEGACY_APIS[tool](text)
    strict = STRICT_APIS[tool](text)
    assert strict == legacy
    assert strict["node_class"] == (expected_t05 if tool == "t05" else expected_theme)


@pytest.mark.parametrize("name", VALID_CASES)
@pytest.mark.parametrize("tool", ["t05", "theme"])
def test_strict_cli_preserves_legacy_record(name: str, tool: str, tmp_path: Path) -> None:
    text, expected_t05, expected_theme = VALID_CASES[name]
    completed = _run_cli(CLI_TOOLS[tool], text, tmp_path, name)
    assert completed.returncode == 0, completed.stderr
    record = json.loads(completed.stdout)
    assert record == LEGACY_APIS[tool](text)
    assert record["node_class"] == (expected_t05 if tool == "t05" else expected_theme)


def test_t05_legacy_default_still_uses_first_duplicate() -> None:
    record = detect_node_batch(INVALID_CASES["duplicate"])
    assert record["mem_total_kb"] == 525_000_000
    assert record["node_class"] == "fast"


def test_theme_legacy_default_still_uses_first_duplicate() -> None:
    record = classify_from_meminfo_text(INVALID_CASES["duplicate"])
    assert record["node_class"] == "fast_batch"


def test_t05_legacy_default_still_raises_on_non_numeric_value() -> None:
    with pytest.raises(ValueError):
        detect_node_batch(INVALID_CASES["non_numeric"])


def test_t05_legacy_default_still_raises_on_missing_value() -> None:
    with pytest.raises(ValueError):
        detect_node_batch(INVALID_CASES["missing_value"])


def test_strict_file_apis_match_text_apis(tmp_path: Path) -> None:
    path = tmp_path / "meminfo.txt"
    path.write_text(VALID_CASES["slow"][0], encoding="utf-8")
    assert node_batch_classify_strict(str(path)) == classify_from_meminfo_text_strict(
        VALID_CASES["slow"][0]
    )
    assert detect_node_batch_strict(meminfo_path=str(path)) == detect_node_batch_strict(
        VALID_CASES["slow"][0]
    )


@pytest.mark.parametrize("tool", ["t05", "theme"])
def test_strict_api_rejects_non_text_input(tool: str) -> None:
    with pytest.raises(ValueError):
        STRICT_APIS[tool](123)  # type: ignore[arg-type]
