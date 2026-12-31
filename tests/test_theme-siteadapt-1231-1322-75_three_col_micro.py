"""Tests for the container micro three-column ledger (T09 residual).

Covers:
1. Arithmetic-core invariants (ledger_violations fail-closed flags).
2. End-to-end micro runner (L=20/Re=1000/50 steps) producing the three columns.
3. Result json schema (required fields + unit-interval bounds).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "benchmarks"))

import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location(
    "tc_micro", str(_REPO_ROOT / "benchmarks" / "theme-siteadapt-1231-1322-75_three_col_micro.py")
)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SCHEMA = _mod.SCHEMA
TASK_KEY = _mod.TASK_KEY
ledger_violations = _mod.ledger_violations
run_micro = _mod.run_micro


class TestLedgerViolations:
    """Arithmetic-core invariants: fail-closed flags."""

    def test_consistent_ledger_no_violations(self) -> None:
        v = ledger_violations(
            utilization=0.8,
            effective_efficiency=0.6,
            waste=0.4,
            sres_wall_s=10.0,
            sres_setup_s=2.0,
        )
        assert v == []

    def test_efficiency_above_one_flagged(self) -> None:
        v = ledger_violations(
            utilization=0.8,
            effective_efficiency=1.2,
            waste=-0.2,
            sres_wall_s=10.0,
            sres_setup_s=2.0,
        )
        assert "EFFECTIVE_EFFICIENCY_OUT_OF_UNIT_INTERVAL" in v
        assert "WASTE_OUT_OF_UNIT_INTERVAL" in v
        # 1.2 + (-0.2) = 1.0, so closure is intact; CLOSURE_BROKEN must NOT fire.
        assert "CLOSURE_BROKEN" not in v

    def test_closure_broken_flagged(self) -> None:
        v = ledger_violations(
            utilization=0.8,
            effective_efficiency=0.6,
            waste=0.3,  # 0.6 + 0.3 = 0.9 != 1.0
            sres_wall_s=10.0,
            sres_setup_s=2.0,
        )
        assert "CLOSURE_BROKEN" in v

    def test_negative_useful_window_flagged(self) -> None:
        v = ledger_violations(
            utilization=0.0,
            effective_efficiency=0.5,
            waste=0.5,
            sres_wall_s=10.0,
            sres_setup_s=12.0,  # setup > wall
        )
        assert "NEGATIVE_USEFUL_WINDOW" in v

    def test_non_positive_wall_flagged(self) -> None:
        v = ledger_violations(
            utilization=0.0,
            effective_efficiency=0.5,
            waste=0.5,
            sres_wall_s=0.0,
            sres_setup_s=0.0,
        )
        assert "NON_POSITIVE_SOLVER_WALL" in v


class TestMicroRunner:
    """End-to-end micro runner: L=20/Re=1000/50 steps."""

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> dict:
        return run_micro(L=20, re=1000.0, steps=50, warm=5)

    def test_required_fields_present(self, result: dict) -> None:
        for key in (
            "schema",
            "task_key",
            "L",
            "re",
            "steps",
            "utilization",
            "effective_efficiency",
            "waste",
            "ledger_violations",
            "wall_external_s",
            "cpu_s",
            "sres_wall_s",
            "sres_setup_s",
            "useful_s",
            "finite",
        ):
            assert key in result, f"missing field: {key}"

    def test_schema_and_task_key(self, result: dict) -> None:
        assert result["schema"] == SCHEMA
        assert result["task_key"] == TASK_KEY

    def test_unit_interval_bounds(self, result: dict) -> None:
        assert 0.0 <= result["utilization"] <= 1.0
        assert 0.0 <= result["effective_efficiency"] <= 1.0
        assert result["waste"] >= 0.0

    def test_closure(self, result: dict) -> None:
        assert abs(result["effective_efficiency"] + result["waste"] - 1.0) < 2e-4

    def test_no_violations(self, result: dict) -> None:
        assert result["ledger_violations"] == [], (
            f"ledger violations: {result['ledger_violations']}"
        )

    def test_finite(self, result: dict) -> None:
        assert result["finite"] is True

    def test_positive_wall(self, result: dict) -> None:
        assert result["wall_external_s"] > 0.0
        assert result["sres_wall_s"] > 0.0
        assert result["useful_s"] >= 0.0


class TestResultSchema:
    """Result json schema: write to disk and re-parse."""

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> dict:
        return run_micro(L=20, re=1000.0, steps=50, warm=5)

    def test_json_roundtrip(self, result: dict, tmp_path: Path) -> None:
        out = tmp_path / "results.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        loaded = json.loads(out.read_text())
        assert loaded["schema"] == SCHEMA
        assert loaded["utilization"] == result["utilization"]
        assert loaded["effective_efficiency"] == result["effective_efficiency"]
        assert loaded["waste"] == result["waste"]
