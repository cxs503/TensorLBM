"""Tests for the node batch detection tool (T05)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.t05_node_batch_detect import detect_node_batch


class TestDetectNodeBatch:
    """Test node batch detection logic."""

    def test_slow_batch_detection(self, tmp_path: Path) -> None:
        """Test detection of slow batch (>= 580,000,000 KB)."""
        meminfo_content = "MemTotal:       592000000 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo_content):
            result = detect_node_batch()
        assert result["node_class"] == "slow"
        assert result["mem_total_kb"] == 592_000_000

    def test_fast_batch_detection(self, tmp_path: Path) -> None:
        """Test detection of fast batch (>= 500,000,000 KB)."""
        meminfo_content = "MemTotal:       525000000 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo_content):
            result = detect_node_batch()
        assert result["node_class"] == "fast"
        assert result["mem_total_kb"] == 525_000_000

    def test_other_batch_detection(self, tmp_path: Path) -> None:
        """Test detection of other batch (< 500,000,000 KB)."""
        meminfo_content = "MemTotal:       256000000 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo_content):
            result = detect_node_batch()
        assert result["node_class"] == "other"
        assert result["mem_total_kb"] == 256_000_000

    def test_unknown_batch_detection(self, tmp_path: Path) -> None:
        """Test detection when /proc/meminfo is inaccessible."""
        with patch.object(Path, "read_text", side_effect=OSError("Permission denied")):
            result = detect_node_batch()
        assert result["node_class"] == "unknown"
        assert result["mem_total_kb"] is None

    def test_boundary_values(self, tmp_path: Path) -> None:
        """Test boundary values for batch classification."""
        # Exactly 580,000,000 KB -> slow
        meminfo_content = "MemTotal:       580000000 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo_content):
            result = detect_node_batch()
        assert result["node_class"] == "slow"

        # Exactly 500,000,000 KB -> fast
        meminfo_content = "MemTotal:       500000000 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo_content):
            result = detect_node_batch()
        assert result["node_class"] == "fast"

        # 499,999,999 KB -> other
        meminfo_content = "MemTotal:       499999999 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo_content):
            result = detect_node_batch()
        assert result["node_class"] == "other"

    def test_output_json_structure(self, tmp_path: Path) -> None:
        """Test that output JSON has required fields."""
        meminfo_content = "MemTotal:       525000000 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo_content):
            result = detect_node_batch()
        assert "node_class" in result
        assert "mem_total_kb" in result
        assert "affinity_cpus" in result
        assert isinstance(result["affinity_cpus"], int)
