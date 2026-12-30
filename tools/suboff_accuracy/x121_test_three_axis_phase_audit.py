"""Tests for the X121 three-axis phase completeness audit."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x121_three_axis_phase_audit as x121

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / x121.DEFAULT_OUT
MARKDOWN = ROOT / x121.DEFAULT_MD


@pytest.fixture(scope="session")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _rows(evidence: dict, length: float, axes: int) -> list[dict]:
    key = f"L{int(length)}"
    return evidence["two_axis_grids" if axes == 2 else "three_axis_grids"][key]


def test_schema_and_source_hashes(evidence: dict) -> None:
    assert evidence["schema"] == "suboff-acc/x121-three-axis-phase-audit/v1"
    assert evidence["lane"] == "X121"
    for name in ("x01", "x94", "x04"):
        path = ROOT / evidence["source"][f"{name}_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence["source"][f"{name}_sha256"]


def test_x94_reproduction_is_within_gate(evidence: dict) -> None:
    replay = evidence["reproduction"]
    assert replay["row_count"] == 128
    assert replay["metric_count"] == 512
    assert replay["max_relative_difference"] <= 1.0e-12
    assert evidence["gates"]["x94_reproduction"] is True


def test_x04_three_axis_reproduction_is_within_gate(evidence: dict) -> None:
    replay = evidence["x04_reproduction"]
    assert replay["row_count"] == 512
    assert replay["metric_count"] == 1536
    assert replay["max_relative_difference"] <= 1.0e-12
    assert evidence["gates"]["x04_reproduction"] is True


def test_grid_completeness(evidence: dict) -> None:
    assert sum(len(rows) for rows in evidence["two_axis_grids"].values()) == 128
    assert sum(len(rows) for rows in evidence["three_axis_grids"].values()) == 1024
    for length in x121.LENGTHS:
        rows = _rows(evidence, length, 3)
        assert len(rows) == 512
        assert len({x121._phase3(row) for row in rows}) == 512
    assert evidence["gates"]["grid_completeness"] is True


def test_all_metrics_are_finite(evidence: dict) -> None:
    for rows in evidence["three_axis_grids"].values():
        for row in rows:
            for metric in x121.ALL_METRICS:
                assert math.isfinite(float(row[metric]))
            assert math.isfinite(float(row["worst_error"]))
    assert evidence["gates"]["all_finite"] is True


def test_two_axis_grid_is_exact_x_zero_slice(evidence: dict) -> None:
    for length in x121.LENGTHS:
        rows_two = _rows(evidence, length, 2)
        rows_three = _rows(evidence, length, 3)
        assert rows_two == [row for row in rows_three if row["offset_x"] == 0.0]


def test_per_length_minimax_matches_brute_force(evidence: dict) -> None:
    for summary in evidence["summaries"]:
        length = summary["length_lu"]
        rows_two = _rows(evidence, length, 2)
        rows_three = _rows(evidence, length, 3)
        best_two = min(rows_two, key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), x121._phase2(row)))
        best_three = min(rows_three, key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), x121._phase3(row)))
        assert summary["two_axis_best_phase"] == [0.0, *x121._phase2(best_two)]
        assert summary["two_axis_best_worst_error"] == best_two["worst_error"]
        assert summary["three_axis_best_phase"] == list(x121._phase3(best_three))
        assert summary["three_axis_best_worst_error"] == best_three["worst_error"]


def test_improvement_arithmetic(evidence: dict) -> None:
    for summary in evidence["summaries"]:
        expected = summary["two_axis_best_worst_error"] - summary["three_axis_best_worst_error"]
        assert summary["improvement_from_two_axis"] == pytest.approx(expected, rel=0.0, abs=1.0e-15)
        assert summary["improvement_percentage_points"] == pytest.approx(100.0 * expected, rel=0.0, abs=1.0e-13)


def test_predeclared_l60_magnitude_failure_is_recorded(evidence: dict) -> None:
    result = evidence["predeclared_result"]
    assert result["lengths_with_improvement"] == [40.0, 60.0]
    assert result["lengths_meeting_magnitude"] == [40.0]
    assert result["lengths_missing_magnitude"] == [60.0]
    assert result["all_lengths_changed_phase"] is True
    assert result["robust_phase_supported"] is True
    assert evidence["gates"]["two_length_improvement"] is False
    assert evidence["acceptance_supported"] is False
    assert evidence["hypothesis_supported"] is False


def test_both_lengths_change_minimax_phase(evidence: dict) -> None:
    assert all(row["phase_changed"] for row in evidence["summaries"])
    assert evidence["gates"]["two_length_phase_change"] is True


def test_robust_absolute_winner_matches_brute_force(evidence: dict) -> None:
    robust = evidence["robust_phase"]
    best = min(
        robust["candidates"],
        key=lambda row: (row["worst_error_across_lengths"], row["mean_worst_error"], row["phase"]),
    )
    assert robust["best_by_absolute_worst_error"] == best


def test_robust_regret_winner_matches_brute_force(evidence: dict) -> None:
    robust = evidence["robust_phase"]
    best = min(
        robust["candidates"],
        key=lambda row: (row["max_regret"], row["mean_worst_error"], row["phase"]),
    )
    assert robust["best_by_max_regret"] == best


def test_robust_improvement_arithmetic_and_rank(evidence: dict) -> None:
    robust = evidence["robust_phase"]
    expected = robust["x94_reference_candidate"]["worst_error_across_lengths"] - robust["best_by_absolute_worst_error"]["worst_error_across_lengths"]
    assert robust["improvement_vs_x94"] == pytest.approx(expected, rel=0.0, abs=1.0e-15)
    assert robust["improvement_vs_x94"] >= 0.001
    assert robust["phase_changed_from_x94"] is True
    assert robust["x94_reference_rank_absolute_worst_error"] == 35
    assert evidence["gates"]["robust_phase_change"] is True
    assert evidence["gates"]["robust_improvement"] is True


def test_x94_reference_candidate_matches_archived_worst(evidence: dict) -> None:
    archived = json.loads((ROOT / x121.X94_JSON).read_text(encoding="utf-8"))
    reference = evidence["robust_phase"]["x94_reference_candidate"]
    assert reference["worst_error_across_lengths"] == pytest.approx(
        archived["robust_phase"]["best_by_absolute_worst_error"]["worst_error_across_lengths"],
        rel=0.0,
        abs=1.0e-12,
    )


def test_yz_swap_symmetry(evidence: dict) -> None:
    for rows in evidence["three_axis_grids"].values():
        lookup = {x121._phase3(row): row for row in rows}
        for (ox, oy, oz), row in lookup.items():
            swapped = lookup[(ox, oz, oy)]
            for metric in x121.ALL_METRICS:
                assert row[metric] == pytest.approx(swapped[metric], rel=0.0, abs=1.0e-14)


def test_markdown_records_partial_support_and_limits() -> None:
    text = MARKDOWN.read_text(encoding="utf-8")
    assert "Lengths missing that gate: [60.0]" in text
    assert "no threshold was changed after inspection" in text
    assert "No solver step" in text
    assert "not proven to be the continuous global optimum" in text
    assert "pending independent review" in text


def test_no_solver_or_remote_work_is_claimed(evidence: dict) -> None:
    assert evidence["solver_steps"] == 0
    assert evidence["remote_jobs"] == 0


def test_regenerated_evidence_matches_stored_payload(evidence: dict) -> None:
    regenerated = x121.run_audit()
    comparison = x121.compare_evidence(regenerated, EVIDENCE)
    assert comparison["passed"] is True
    assert comparison["same_keys"] is True
    assert x121._scientific_payload(regenerated) == x121._scientific_payload(evidence)


@pytest.mark.parametrize("length", [0.0, -1.0, math.nan, math.inf, -math.inf, True, "40"])
def test_invalid_length_is_rejected(length) -> None:
    with pytest.raises(ValueError):
        x121.measure_phase(length, 0.0, 0.0, 0.0, analytic_volume=1.0, analytic_area=1.0)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("phase", [-0.125, 1.0, math.nan, math.inf, True, "0.25"])
def test_invalid_phase_is_rejected(axis: int, phase) -> None:
    phases = [0.0, 0.0, 0.0]
    phases[axis] = phase
    with pytest.raises(ValueError):
        x121.measure_phase(40.0, *phases, analytic_volume=1.0, analytic_area=1.0)


@pytest.mark.parametrize(
    "volume,area",
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (math.nan, 1.0),
        (math.inf, 1.0),
        (True, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, math.nan),
        (1.0, math.inf),
        (1.0, True),
    ],
)
def test_invalid_analytic_reference_is_rejected(volume, area) -> None:
    with pytest.raises(ValueError):
        x121.measure_phase(40.0, 0.0, 0.0, 0.0, analytic_volume=volume, analytic_area=area)


def test_duplicate_phase_grid_is_rejected(evidence: dict) -> None:
    rows = copy.deepcopy(_rows(evidence, 40.0, 3))
    rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match="duplicate"):
        x121.summarize_length([row for row in rows if row["offset_x"] == 0.0], rows)


def test_mixed_length_grid_is_rejected(evidence: dict) -> None:
    rows = copy.deepcopy(_rows(evidence, 40.0, 3))
    rows[0]["length_lu"] = 60.0
    with pytest.raises(ValueError, match="mixes lengths"):
        x121.summarize_length([row for row in rows if row["offset_x"] == 0.0], rows)


def test_nonfinite_metric_grid_is_rejected(evidence: dict) -> None:
    rows = copy.deepcopy(_rows(evidence, 40.0, 3))
    rows[0]["volume_ratio"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        x121.summarize_length([row for row in rows if row["offset_x"] == 0.0], rows)


def test_two_axis_slice_mismatch_is_rejected(evidence: dict) -> None:
    rows_two = copy.deepcopy(_rows(evidence, 40.0, 2))
    rows_three = copy.deepcopy(_rows(evidence, 40.0, 3))
    rows_two.pop()
    with pytest.raises(ValueError, match="x=0 slice"):
        x121.summarize_length(rows_two, rows_three)


def test_robust_summary_rejects_missing_phase(evidence: dict) -> None:
    grids = {key: copy.deepcopy(rows) for key, rows in evidence["three_axis_grids"].items()}
    grids["L60"].pop()
    with pytest.raises(ValueError, match="same three-axis phase set"):
        x121.robust_phase_summary(grids)
