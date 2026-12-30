"""Tests for X200 archive stationarity review."""

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from tools.suboff_accuracy.x200_archive_stationarity import (
    estimate_steps_needed,
    audit_archive,
    REPO_ROOT,
    SOLVER_RUNS_DIR,
    MIN_FTT_BLOCKS,
)


class TestEstimateStepsNeeded:
    def test_already_stationary(self):
        result = {"n_complete_ftt_blocks": 10}
        assert estimate_steps_needed(result, 100.0) == 0

    def test_needs_extension(self):
        result = {"n_complete_ftt_blocks": 5}
        # Needs 3 more blocks * 100 steps/block = 300
        assert estimate_steps_needed(result, 100.0) == 300

    def test_exact_threshold(self):
        result = {"n_complete_ftt_blocks": 8}
        assert estimate_steps_needed(result, 100.0) == 0


class TestAuditArchive:
    def test_missing_series(self, tmp_path):
        json_file = tmp_path / "test.json"
        json_file.write_text(json.dumps({"benchmark_meta": {"run_id": "T1"}}))
        result = audit_archive(json_file)
        assert result["run_id"] == "T1"
        assert "error" in result

    def test_valid_archive(self, tmp_path):
        json_file = tmp_path / "test.json"
        data = {
            "benchmark_meta": {
                "run_id": "T2",
                "grid_shape": [100, 50, 50],
                "total_steps": 2000,
                "warmup_steps": 1000,
            },
            "configuration": {"lattice_speed": 0.05},
            "ct_time_series": [{"step": i, "ct_cv": 0.1} for i in range(1, 2001)],
        }
        json_file.write_text(json.dumps(data))
        result = audit_archive(json_file)
        assert result["run_id"] == "T2"
        assert result["total_steps"] == 2000
        assert result["flow_through_steps"] == 2000.0
        assert result["n_complete_ftt_blocks"] == 0  # 1000 post-warmup / 2000 FTT = 0.5 blocks
        assert result["estimated_steps_to_stationary"] > 0


class TestIntegration:
    def test_real_archives_exist(self):
        """Verify that the expected solver runs are present."""
        paths = sorted(SOLVER_RUNS_DIR.glob("*.json"))
        assert len(paths) >= 4, f"Expected >= 4 solver runs, found {len(paths)}"
        run_ids = {p.stem for p in paths}
        assert "S0-A1" in run_ids
        assert "S0-A3" in run_ids
        assert "S0-A5" in run_ids
        assert "S0-A1-G0" in run_ids

    def test_output_file_generated(self):
        """Verify that X200 output file exists and is valid JSON."""
        out_path = REPO_ROOT / "docs" / "suboff_accuracy" / "X200_archive_stationarity.json"
        assert out_path.exists(), f"Output file not found: {out_path}"
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert len(data) == 4
        for item in data:
            assert "run_id" in item
            assert "stationary" in item
            assert "estimated_steps_to_stationary" in item
            assert "can_save" in item
