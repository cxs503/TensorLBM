#!/usr/bin/env python3
"""Tests for the X94 robust multi-objective SUBOFF phase audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x94_phase_minimax as x94

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/suboff_accuracy/X94_phase_minimax.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X94_phase_minimax.md"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def archive() -> dict:
    return json.loads((ROOT / x94.X01_JSON).read_text(encoding="utf-8"))


def _phase(row: dict) -> tuple[float, float]:
    return float(row["offset_y"]), float(row["offset_z"])


def test_source_identity_is_pinned(evidence) -> None:
    assert evidence["source"]["x01_sha256"] == x94._sha256(ROOT / x94.X01_JSON)
    assert evidence["source"]["x91_sha256"] == x94._sha256(ROOT / x94.X91_JSON)


def test_x91_reproduction_is_exact(evidence) -> None:
    assert len(evidence["reproduction_differences"]) == 128 * len(x94.ALL_METRICS)
    assert evidence["max_x91_relative_difference"] == 0.0
    assert evidence["gates"]["x91_reproduction"] is True


def test_phase_grids_are_complete(evidence) -> None:
    assert set(evidence["phase_grids"]) == {f"L{int(length)}" for length in x94.LENGTHS}
    expected = {(oy, oz) for oy in x94.PHASES for oz in x94.PHASES}
    for rows in evidence["phase_grids"].values():
        assert len(rows) == 64
        assert {_phase(row) for row in rows} == expected
    assert sum(len(rows) for rows in evidence["phase_grids"].values()) == 320


def test_all_grid_metrics_are_finite(evidence) -> None:
    for rows in evidence["phase_grids"].values():
        for row in rows:
            for metric in x94.ALL_METRICS:
                assert math.isfinite(float(row[metric]))


def test_baseline_phase_occurs_once_per_length(evidence) -> None:
    for rows in evidence["phase_grids"].values():
        assert sum(_phase(row) == x94.BASELINE_PHASE for row in rows) == 1


def test_minimax_best_matches_brute_force(evidence) -> None:
    for summary in evidence["summaries"]:
        rows = evidence["phase_grids"][f"L{int(summary['length_lu'])}"]
        best = min(rows, key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), _phase(row)))
        assert summary["best_phase"] == list(_phase(best))
        assert summary["best_worst_error"] == best["worst_error"]


def test_improvement_arithmetic(evidence) -> None:
    for summary in evidence["summaries"]:
        assert summary["improvement"] == pytest.approx(
            summary["baseline_worst_error"] - summary["best_worst_error"], rel=0.0, abs=1e-15
        )
        assert summary["improvement_percentage_points"] == pytest.approx(
            100.0 * summary["improvement"], rel=0.0, abs=1e-13
        )


def test_counterexample_gate_is_met(evidence) -> None:
    assert evidence["counterexample_lengths"] == [40.0, 120.0, 180.0, 240.0]
    assert evidence["gates"]["counterexample_length_count"] is True


def test_magnitude_gate_is_met(evidence) -> None:
    assert evidence["magnitude_lengths"] == [40.0, 180.0, 240.0]
    assert evidence["gates"]["magnitude_length_count"] is True


def test_L60_quarter_cell_is_minimax_optimal(evidence) -> None:
    summary = next(row for row in evidence["summaries"] if row["length_lu"] == 60.0)
    assert summary["best_phase"] == [0.25, 0.25]
    assert summary["improvement"] == 0.0
    assert summary["counterexample"] is False


def test_low_resolution_joint_prediction_is_falsified(evidence) -> None:
    by_length = {row["length_lu"]: row for row in evidence["summaries"]}
    assert by_length[40.0]["joint_pass_count"] == 0
    assert by_length[60.0]["joint_pass_count"] == 20
    assert evidence["gates"]["no_joint_pass_L40_L60"] is False
    assert evidence["hypothesis_supported"] is False
    assert evidence["acceptance_supported"] is True


def test_pareto_frontier_is_exact_and_complete(evidence) -> None:
    for summary in evidence["summaries"]:
        rows = evidence["phase_grids"][f"L{int(summary['length_lu'])}"]
        frontier = x94.pareto_frontier(rows)
        assert summary["pareto_count"] == len(frontier)
        assert summary["pareto_phases"] == [list(_phase(row)) for row in frontier]
        frontier_phases = {_phase(row) for row in frontier}
        for row in rows:
            if _phase(row) not in frontier_phases:
                assert any(x94._dominates(other, row) for other in rows)


def test_yz_swap_symmetry(evidence) -> None:
    for rows in evidence["phase_grids"].values():
        lookup = {_phase(row): row for row in rows}
        for (oy, oz), row in lookup.items():
            swapped = lookup[(oz, oy)]
            for metric in x94.ALL_METRICS:
                assert row[metric] == pytest.approx(swapped[metric], rel=0.0, abs=1e-14)


def test_cross_length_robust_phase_matches_brute_force(evidence) -> None:
    robust = evidence["robust_phase"]
    candidates = robust["candidates"]
    best_absolute = min(
        candidates,
        key=lambda row: (row["worst_error_across_lengths"], row["mean_worst_error"], row["phase"]),
    )
    best_regret = min(
        candidates,
        key=lambda row: (row["max_regret"], row["mean_worst_error"], row["phase"]),
    )
    assert robust["best_by_absolute_worst_error"] == best_absolute
    assert robust["best_by_max_regret"] == best_regret
    assert robust["baseline_rank_absolute_worst_error"] == 13
    assert robust["baseline_rank_max_regret"] == 9


def test_independent_measurement_reproduces_one_x91_row(archive) -> None:
    ref = next(row for row in archive["voxel_ladder"] if row["length_lu"] == 40.0)
    measured = x94.measure_phase(
        40.0,
        0.25,
        0.25,
        analytic_volume=ref["volume_analytic_lu3"],
        analytic_area=ref["area_analytic_lu2"],
    )
    x91 = json.loads((ROOT / x94.X91_JSON).read_text(encoding="utf-8"))
    reference = next(
        row
        for row in x91["phase_grids"]["L40"]
        if row["offset_y"] == 0.25 and row["offset_z"] == 0.25
    )
    for metric in x94.ALL_METRICS:
        assert measured[metric] == pytest.approx(reference[metric], rel=0.0, abs=1e-14)


@pytest.mark.parametrize("length", [0.0, -1.0, math.nan, math.inf])
def test_invalid_length_is_rejected(length) -> None:
    with pytest.raises(ValueError):
        x94.measure_phase(length, 0.0, 0.0, analytic_volume=1.0, analytic_area=1.0)


@pytest.mark.parametrize("phase", [math.nan, math.inf, -math.inf])
def test_invalid_phase_is_rejected(phase) -> None:
    with pytest.raises(ValueError):
        x94.measure_phase(40.0, phase, 0.0, analytic_volume=1.0, analytic_area=1.0)


@pytest.mark.parametrize(
    "volume,area",
    [(0.0, 1.0), (-1.0, 1.0), (math.nan, 1.0), (1.0, 0.0), (1.0, math.inf)],
)
def test_invalid_analytic_reference_is_rejected(volume, area) -> None:
    with pytest.raises(ValueError):
        x94.measure_phase(40.0, 0.0, 0.0, analytic_volume=volume, analytic_area=area)


def test_markdown_records_falsification_and_limits() -> None:
    text = MARKDOWN.read_text(encoding="utf-8")
    assert "failed `no_joint_pass_L40_L60` prediction" in text
    assert "No solver step" in text
    assert "not proven to be the continuous global optimum" in text
    assert "pending independent review" in text


def main() -> int:
    raise SystemExit(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    main()
