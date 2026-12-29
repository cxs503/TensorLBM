"""Tests for node batch classification (SITE_ADAPT T05).

task_key: theme-siteadapt-1229-1640-96
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from tools.theme_siteadapt_1229_1640_96_node_batch_classify import (
    _THRESHOLD_GB,
    _parse_meminfo_text,
    classify_from_meminfo_text,
    node_batch_classify,
)


# ---------------------------------------------------------------------------
# _parse_meminfo_text
# ---------------------------------------------------------------------------

class TestParseMeminfoText:
    """Unit tests for the raw MemTotal parser."""

    def test_normal_memtotal(self):
        text = "MemTotal:       525000000 kB\nMemFree:        100000000 kB\n"
        assert _parse_meminfo_text(text) == 525000000

    def test_normal_memtotal_large(self):
        text = "MemTotal:       592000000 kB\n"
        assert _parse_meminfo_text(text) == 592000000

    def test_extra_whitespace(self):
        text = "  MemTotal:    480000000   kB  \n"
        assert _parse_meminfo_text(text) == 480000000

    def test_no_memtotal(self):
        text = "MemFree:        100000000 kB\n"
        assert _parse_meminfo_text(text) is None

    def test_empty_string(self):
        assert _parse_meminfo_text("") is None

    def test_memtotal_with_commas_in_other_field(self):
        """MemTotal line should not be confused by commas elsewhere."""
        text = "MemTotal:       640000000 kB\nSwapTotal:    1,000,000 kB\n"
        assert _parse_meminfo_text(text) == 640000000

    def test_memtotal_zero(self):
        text = "MemTotal:       0 kB\n"
        assert _parse_meminfo_text(text) == 0


# ---------------------------------------------------------------------------
# classify_from_meminfo_text
# ---------------------------------------------------------------------------

class TestClassifyFromMeminfoText:
    """Unit tests for the classification logic."""

    def test_fast_batch_525gb(self):
        text = "MemTotal:       525000000 kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "fast_batch"
        assert result["mem_total_gb"] == pytest.approx(500.0, rel=1e-2)
        assert result["threshold_gb"] == _THRESHOLD_GB

    def test_slow_batch_592gb(self):
        text = "MemTotal:       592000000 kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "slow_batch"
        assert result["mem_total_gb"] == pytest.approx(564.45, rel=1e-2)
        assert result["threshold_gb"] == _THRESHOLD_GB

    def test_slow_batch_640gb(self):
        text = "MemTotal:       640000000 kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "slow_batch"

    def test_fast_batch_480gb(self):
        text = "MemTotal:       480000000 kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "fast_batch"

    def test_unknown_no_memtotal(self):
        text = "MemFree:        100000000 kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "unknown"
        assert result["mem_total_gb"] is None

    def test_unknown_empty(self):
        result = classify_from_meminfo_text("")
        assert result["node_class"] == "unknown"

    def test_zero_memtotal(self):
        text = "MemTotal:       0 kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "fast_batch"
        assert result["mem_total_gb"] == 0.0

    def test_threshold_boundary(self):
        """Exactly at threshold → slow_batch."""
        # 550 GB = 550 * 1024 * 1024 kB
        mem_kb = int(550.0 * 1024 * 1024)
        text = f"MemTotal:       {mem_kb} kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "slow_batch"

    def test_just_below_threshold(self):
        """Just below threshold → fast_batch."""
        mem_kb = int(549.9 * 1024 * 1024)
        text = f"MemTotal:       {mem_kb} kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "fast_batch"

    def test_json_serializable(self):
        """Result dict must be JSON-serializable."""
        text = "MemTotal:       525000000 kB\n"
        result = classify_from_meminfo_text(text)
        json.dumps(result)  # raises if not serializable

    def test_synthetic_tampered_memtotal(self):
        """Tampered MemTotal with non-numeric value → unknown."""
        text = "MemTotal:       abc kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "unknown"

    def test_multiple_memtotal_lines(self):
        """Only the first MemTotal line should be used (standard behavior)."""
        text = "MemTotal:       525000000 kB\nMemTotal:       592000000 kB\n"
        result = classify_from_meminfo_text(text)
        assert result["node_class"] == "fast_batch"


# ---------------------------------------------------------------------------
# node_batch_classify (file-based)
# ---------------------------------------------------------------------------

class TestNodeBatchClassify:
    """Integration tests reading from actual files."""

    def test_real_proc_meminfo(self):
        """Classify the current container node."""
        result = node_batch_classify("/proc/meminfo")
        assert result["node_class"] in ("fast_batch", "slow_batch", "unknown")
        assert result["mem_total_gb"] is not None
        assert result["threshold_gb"] == _THRESHOLD_GB

    def test_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            node_batch_classify("/tmp/no_such_file_meminfo")

    def test_custom_meminfo_file(self):
        """Classify from a synthetic meminfo file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".meminfo", delete=False) as f:
            f.write("MemTotal:       525000000 kB\nMemFree:        100000000 kB\n")
            f.flush()
            fname = f.name
        try:
            result = node_batch_classify(fname)
            assert result["node_class"] == "fast_batch"
        finally:
            os.unlink(fname)

    def test_custom_meminfo_slow(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".meminfo", delete=False) as f:
            f.write("MemTotal:       592000000 kB\n")
            f.flush()
            fname = f.name
        try:
            result = node_batch_classify(fname)
            assert result["node_class"] == "slow_batch"
        finally:
            os.unlink(fname)
