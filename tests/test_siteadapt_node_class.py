"""Tests for tools/siteadapt_node_class.py (generic node-class self-determination).

All tests run in the container CPU with injected synthetic meminfo
documents; nothing here depends on the local /proc or on any specific
fleet.  The CLI is exercised through a subprocess so the exact job-script
entry point is covered.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

from siteadapt_node_class import (  # noqa: E402
    DEFAULT_THRESHOLD_KB,
    GENERIC_CLASSES,
    classify_node,
    mem_total_kb,
    node_class_record,
    parse_meminfo,
)

TOOL = TOOLS / "siteadapt_node_class.py"

# The two observed batches, expressed in the kernel's native kB unit
# (decimal GB convention: 1 GB = 1_000_000 kB).
SLOW_MEMINFO = (
    "MemTotal:        592000000 kB\n"
    "MemFree:          12345678 kB\n"
    "MemAvailable:    580000000 kB\n"
    "Buffers:            100000 kB\n"
)
FAST_MEMINFO = (
    "MemTotal:        525000000 kB\n"
    "MemFree:           9876543 kB\n"
    "MemAvailable:    512000000 kB\n"
)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(ROOT),
    )


class TestParseMeminfo:
    def test_parses_all_known_keys(self):
        fields = parse_meminfo(SLOW_MEMINFO)
        assert fields == {
            "MemTotal": 592_000_000,
            "MemFree": 12_345_678,
            "MemAvailable": 580_000_000,
        }

    def test_partial_document_yields_usable_fields(self):
        fields = parse_meminfo("MemTotal:        525000000 kB\n")
        assert fields == {"MemTotal": 525_000_000}

    def test_malformed_value_is_skipped_not_raised(self):
        fields = parse_meminfo(
            "MemTotal:        notanumber kB\n"
            "MemFree:           1000 kB\n"
        )
        assert fields == {"MemFree": 1000}

    def test_empty_document(self):
        assert parse_meminfo("") == {}

    def test_unknown_keys_ignored(self):
        fields = parse_meminfo("SwapTotal:       1000 kB\nCmaFree:        2000 kB\n")
        assert fields == {}


class TestMemTotalKb:
    def test_returns_mem_total(self):
        assert mem_total_kb(FAST_MEMINFO) == 525_000_000

    def test_missing_mem_total_raises(self):
        with pytest.raises(ValueError, match="MemTotal"):
            mem_total_kb("MemFree: 1000 kB\n")


class TestClassifyNode:
    def test_slow_batch(self):
        assert classify_node(592_000_000) == "slow"

    def test_fast_batch(self):
        assert classify_node(525_000_000) == "fast"

    def test_boundary_at_threshold_is_slow(self):
        assert classify_node(DEFAULT_THRESHOLD_KB) == "slow"

    def test_boundary_below_threshold_is_fast(self):
        assert classify_node(DEFAULT_THRESHOLD_KB - 1) == "fast"

    def test_custom_threshold(self):
        assert classify_node(500_000_000, threshold_kb=510_000_000) == "fast"
        assert classify_node(500_000_000, threshold_kb=490_000_000) == "slow"

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            classify_node(-1)
        with pytest.raises(ValueError):
            classify_node(1000, threshold_kb=0)


class TestNodeClassRecord:
    def test_slow_batch_record(self):
        rec = node_class_record(meminfo_text=SLOW_MEMINFO, include_affinity=False)
        assert rec["node_class"] == "slow"
        assert rec["mem_total_kb"] == 592_000_000
        assert rec["mem_total_gb_decimal"] == pytest.approx(592.0)
        assert rec["threshold_kb"] == DEFAULT_THRESHOLD_KB

    def test_fast_batch_record(self):
        rec = node_class_record(meminfo_text=FAST_MEMINFO, include_affinity=False)
        assert rec["node_class"] == "fast"
        assert rec["mem_total_gb_decimal"] == pytest.approx(525.0)

    def test_record_always_has_node_class_with_generic_label(self):
        for text in (SLOW_MEMINFO, FAST_MEMINFO):
            rec = node_class_record(meminfo_text=text)
            assert "node_class" in rec
            assert rec["node_class"] in GENERIC_CLASSES

    def test_record_is_site_free(self):
        rec = node_class_record(meminfo_text=SLOW_MEMINFO)
        allowed_keys = {
            "node_class",
            "mem_total_kb",
            "mem_total_gb_decimal",
            "threshold_kb",
            "rule",
            "affinity_cpus",
        }
        assert set(rec) <= allowed_keys
        # The rule string must stay a generic threshold statement.
        assert rec["rule"] == (
            f"MemTotal_kb >= {DEFAULT_THRESHOLD_KB} -> slow; otherwise fast"
        )
        blob = json.dumps(rec)
        # Structural site-freedom: no path separators, no dotted-quad IPs,
        # no host-like tokens; only the generic rule statement may carry
        # punctuation.
        assert "/" not in blob
        assert not re.search(r"\d+\.\d+\.\d+\.\d+", blob)
        assert "node0" not in blob

    def test_custom_threshold_flips_class(self):
        rec = node_class_record(
            meminfo_text=SLOW_MEMINFO, threshold_kb=600_000_000, include_affinity=False
        )
        assert rec["node_class"] == "fast"
        assert rec["threshold_kb"] == 600_000_000

    def test_missing_mem_total_raises(self):
        with pytest.raises(ValueError, match="MemTotal"):
            node_class_record(meminfo_text="MemFree: 1000 kB\n")

    def test_reads_meminfo_file_when_text_not_given(self, tmp_path):
        p = tmp_path / "meminfo.txt"
        p.write_text(FAST_MEMINFO, encoding="utf-8")
        rec = node_class_record(meminfo_path=str(p), include_affinity=False)
        assert rec["node_class"] == "fast"


class TestCli:
    def test_json_output_with_injected_meminfo(self, tmp_path):
        p = tmp_path / "meminfo.txt"
        p.write_text(SLOW_MEMINFO, encoding="utf-8")
        proc = _run_cli("--meminfo-file", str(p), "--json")
        assert proc.returncode == 0, proc.stderr
        rec = json.loads(proc.stdout)
        assert rec["node_class"] == "slow"
        assert rec["mem_total_kb"] == 592_000_000

    def test_default_output_is_class_label_only(self, tmp_path):
        p = tmp_path / "meminfo.txt"
        p.write_text(FAST_MEMINFO, encoding="utf-8")
        proc = _run_cli("--meminfo-file", str(p))
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "fast"

    def test_cli_threshold_flag(self, tmp_path):
        p = tmp_path / "meminfo.txt"
        p.write_text(SLOW_MEMINFO, encoding="utf-8")
        proc = _run_cli(
            "--meminfo-file", str(p), "--json", "--threshold-kb", "600000000"
        )
        assert proc.returncode == 0, proc.stderr
        rec = json.loads(proc.stdout)
        assert rec["node_class"] == "fast"
        assert rec["threshold_kb"] == 600_000_000

    def test_cli_on_real_proc_meminfo_is_valid(self):
        # The container itself is a node of some class; the record must be
        # well-formed regardless of which class it lands in.
        proc = _run_cli("--json")
        assert proc.returncode == 0, proc.stderr
        rec = json.loads(proc.stdout)
        assert rec["node_class"] in GENERIC_CLASSES
        assert rec["mem_total_kb"] > 0
