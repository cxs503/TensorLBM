"""Tests for the node batch classifier utility.

Tests the ``node_batch_classify`` function in ``tools/node_batch_classify.py``:
- Correct classification for fast (~525 GB) and slow (~592 GB) batches.
- Unknown classification for out-of-range memory values.
- Edge cases: zero, negative, None, boundary values.
- Real /proc/meminfo classification consistency.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"

# Load the module directly from file
SPEC = importlib.util.spec_from_file_location(
    "node_batch_classify", TOOLS_DIR / "node_batch_classify.py"
)
NBC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NBC)

node_batch_classify = NBC.node_batch_classify
_read_memtotal = NBC._read_memtotal
_FAST_LOWER = NBC._FAST_LOWER
_FAST_UPPER = NBC._FAST_UPPER
_SLOW_LOWER = NBC._SLOW_LOWER
_SLOW_UPPER = NBC._SLOW_UPPER


class TestReadMemtotal:
    """Test _read_memtotal helper."""

    def test_reads_valid_meminfo(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        meminfo.write_text(
            "MemTotal:       550502548 kB\nMemFree:        12345678 kB\n", encoding="utf-8"
        )
        result = _read_memtotal(str(meminfo))
        assert result == 550502548 * 1024  # kB → bytes

    def test_returns_none_on_missing_file(self) -> None:
        assert _read_memtotal("/nonexistent/path/meminfo") is None

    def test_returns_none_on_missing_key(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        meminfo.write_text("MemFree:        12345678 kB\n", encoding="utf-8")
        assert _read_memtotal(str(meminfo)) is None

    def test_returns_none_on_malformed(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        meminfo.write_text("MemTotal: not_a_number kB\n", encoding="utf-8")
        assert _read_memtotal(str(meminfo)) is None


class TestNodeBatchClassify:
    """Test node_batch_classify public API."""

    def test_fast_batch_525gb(self) -> None:
        """525 GB node → fast."""
        mem = int(525 * 1024**3)
        result = node_batch_classify(mem)
        assert result["node_class"] == "fast"
        assert result["memtotal_gb"] == pytest.approx(525.0, rel=1e-3)

    def test_slow_batch_592gb(self) -> None:
        """592 GB node → slow."""
        mem = int(592 * 1024**3)
        result = node_batch_classify(mem)
        assert result["node_class"] == "slow"
        assert result["memtotal_gb"] == pytest.approx(592.0, rel=1e-3)

    def test_fast_lower_boundary(self) -> None:
        """Exactly at fast lower threshold → fast."""
        result = node_batch_classify(_FAST_LOWER)
        assert result["node_class"] == "fast"

    def test_fast_upper_boundary(self) -> None:
        """Exactly at fast upper threshold → fast."""
        result = node_batch_classify(_FAST_UPPER)
        assert result["node_class"] == "fast"

    def test_slow_lower_boundary(self) -> None:
        """Exactly at slow lower threshold → slow."""
        result = node_batch_classify(_SLOW_LOWER)
        assert result["node_class"] == "slow"

    def test_slow_upper_boundary(self) -> None:
        """Exactly at slow upper threshold → slow."""
        result = node_batch_classify(_SLOW_UPPER)
        assert result["node_class"] == "slow"

    def test_unknown_below_fast(self) -> None:
        """Very small memory → unknown."""
        result = node_batch_classify(16 * 1024**3)
        assert result["node_class"] == "unknown"

    def test_unknown_above_slow(self) -> None:
        """Very large memory → unknown."""
        result = node_batch_classify(1024 * 1024**3)
        assert result["node_class"] == "unknown"

    def test_unknown_in_gap(self) -> None:
        """Memory between fast and slow thresholds → unknown."""
        gap_mem = int((_FAST_UPPER + _SLOW_LOWER) / 2)
        result = node_batch_classify(gap_mem)
        assert result["node_class"] == "unknown"

    def test_none_memtotal(self, tmp_path: Path) -> None:
        """None memtotal with unreadable proc_path → unknown with 0.0 GB."""
        fake = tmp_path / "no_meminfo"
        result = node_batch_classify(None, proc_path=str(fake))
        assert result["node_class"] == "unknown"
        assert result["memtotal_gb"] == 0.0

    def test_returns_dict_with_expected_keys(self) -> None:
        """Result dict has exactly the expected keys."""
        result = node_batch_classify(525 * 1024**3)
        assert set(result.keys()) == {"node_class", "memtotal_gb"}

    def test_node_class_is_str(self) -> None:
        """node_class is always a string."""
        for mem in [16 * 1024**3, 525 * 1024**3, 592 * 1024**3, 1024 * 1024**3]:
            result = node_batch_classify(mem)
            assert isinstance(result["node_class"], str)
            assert result["node_class"] in ("fast", "slow", "unknown")

    def test_memtotal_gb_is_float(self) -> None:
        """memtotal_gb is always a float."""
        result = node_batch_classify(525 * 1024**3)
        assert isinstance(result["memtotal_gb"], float)

    def test_zero_memtotal(self) -> None:
        """Zero memory → unknown."""
        result = node_batch_classify(0)
        assert result["node_class"] == "unknown"

    def test_negative_memtotal(self) -> None:
        """Negative memory → unknown (edge case)."""
        result = node_batch_classify(-1)
        assert result["node_class"] == "unknown"


class TestRealProcMeminfo:
    """Test against actual /proc/meminfo if available."""

    def test_classifies_real_node(self) -> None:
        """On a real system, classify the actual node."""
        result = node_batch_classify()
        assert result["node_class"] in ("fast", "slow", "unknown")
        assert result["memtotal_gb"] > 0.0

    def test_consistent_with_explicit_value(self) -> None:
        """Explicit memtotal matches what _read_memtotal would return."""
        explicit = _read_memtotal()
        if explicit is not None:
            result_explicit = node_batch_classify(explicit)
            result_auto = node_batch_classify()
            assert result_explicit["node_class"] == result_auto["node_class"]
            assert result_explicit["memtotal_gb"] == result_auto["memtotal_gb"]
