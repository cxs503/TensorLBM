#!/usr/bin/env python3
"""Tests for the X91 two-dimensional SUBOFF axis-phase audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x91_phase_audit as x91

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/suboff_accuracy/X91_phase_audit.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X91_phase_audit.md"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def archive() -> dict:
    return json.loads((ROOT / x91.X01_JSON).read_text(encoding="utf-8"))


def test_source_identity_is_pinned(evidence) -> None:
    assert evidence["reviewed_x01_commit"] == x91.REVIEWED_X01_COMMIT
    assert evidence["source"]["sha256"] == x91._sha256(ROOT / x91.X01_JSON)
    assert evidence["source"]["tool_sha256"] == x91._sha256(ROOT / x91.X01_TOOL)


def test_archive_replay_is_exact(evidence) -> None:
    assert evidence["max_archive_relative_difference"] == 0.0
    assert len(evidence["archive_replay"]) == 12
    assert all(row["relative_difference"] == 0.0 for row in evidence["archive_replay_differences"])


def test_phase_grids_are_complete(evidence) -> None:
    assert set(evidence["phase_grids"]) == {"L40", "L120"}
    for rows in evidence["phase_grids"].values():
        assert len(rows) == 64
        assert {(r["offset_y"], r["offset_z"]) for r in rows} == {
            (oy, oz) for oy in x91.PHASES for oz in x91.PHASES
        }


def test_baseline_phase_is_present(evidence) -> None:
    for rows in evidence["phase_grids"].values():
        baseline = [r for r in rows if (r["offset_y"], r["offset_z"]) == x91.BASELINE_PHASE]
        assert len(baseline) == 1


def test_counterexample_gate_is_met(evidence) -> None:
    assert evidence["counterexample_count"] >= x91.COUNTEREXAMPLE_MIN_COUNT
    assert evidence["gates"]["counterexample_count"] is True


def test_predicted_magnitude_gate_is_met(evidence) -> None:
    assert evidence["magnitude_gate_count"] >= x91.COUNTEREXAMPLE_MIN_COUNT
    assert evidence["gates"]["predicted_magnitude"] is True


def test_summary_best_matches_brute_force(evidence) -> None:
    for summary in evidence["summaries"]:
        rows = evidence["phase_grids"][f"L{int(summary['length_lu'])}"]
        metric = summary["metric"]
        best = min(rows, key=lambda r: (abs(r[metric] - 1.0), r["offset_y"], r["offset_z"]))
        assert summary["best_phase"] == [best["offset_y"], best["offset_z"]]
        assert summary["best_value"] == best[metric]
        assert summary["best_abs_error"] == abs(best[metric] - 1.0)


def test_summary_baseline_matches_grid(evidence) -> None:
    for summary in evidence["summaries"]:
        rows = evidence["phase_grids"][f"L{int(summary['length_lu'])}"]
        baseline = next(
            r for r in rows if (r["offset_y"], r["offset_z"]) == x91.BASELINE_PHASE
        )
        assert summary["baseline_value"] == baseline[summary["metric"]]
        assert summary["baseline_abs_error"] == abs(baseline[summary["metric"]] - 1.0)


def test_yz_swap_symmetry(evidence) -> None:
    for rows in evidence["phase_grids"].values():
        lookup = {(r["offset_y"], r["offset_z"]): r for r in rows}
        for (oy, oz), row in lookup.items():
            swapped = lookup[(oz, oy)]
            for metric in x91.METRICS:
                assert row[metric] == pytest.approx(swapped[metric], rel=0.0, abs=1e-14)


def test_all_grid_metrics_are_finite(evidence) -> None:
    for rows in evidence["phase_grids"].values():
        for row in rows:
            for metric in x91.METRICS:
                assert math.isfinite(row[metric])


def test_volume_counterexamples_exist_at_both_lengths(evidence) -> None:
    rows = [r for r in evidence["summaries"] if r["metric"] == "volume_ratio"]
    assert {r["length_lu"] for r in rows if r["counterexample"]} == {40.0, 120.0}


def test_area_projection_counterexamples_exist_at_both_lengths(evidence) -> None:
    rows = [r for r in evidence["summaries"] if r["metric"] == "area_proj_ratio"]
    assert {r["length_lu"] for r in rows if r["counterexample"]} == {40.0, 120.0}


def test_independent_face_walk_reproduces_one_archived_row(archive) -> None:
    ref = next(r for r in archive["voxel_ladder"] if r["length_lu"] == 40.0)
    archived = next(r for r in archive["phase_scan"]["L40"] if r["phase_offset"] == 0.25)
    measured = x91.phase_metrics(
        40.0,
        0.25,
        0.25,
        analytic_volume=ref["volume_analytic_lu3"],
        analytic_area=ref["area_analytic_lu2"],
    )
    for metric in x91.ARCHIVE_METRICS:
        assert measured[metric] == pytest.approx(archived[metric], rel=0.0, abs=1e-14)


def test_face_weight_tip_limit() -> None:
    azimuth = np.array([1.0, 1.2])
    assert np.array_equal(x91._face_weight(math.inf, azimuth), np.ones_like(azimuth))


def test_azimuth_on_axis_limit() -> None:
    value = x91._azimuth_factor(np.array([0.0]), np.array([0.0]))[0]
    assert value == pytest.approx(4.0 / math.pi, rel=0.0, abs=1e-15)


@pytest.mark.parametrize("length", [0.0, -1.0])
def test_invalid_length_is_rejected(length) -> None:
    with pytest.raises(ValueError):
        x91.phase_metrics(length, 0.0, 0.0, analytic_volume=1.0, analytic_area=1.0)


@pytest.mark.parametrize("phase", [math.nan, math.inf, -math.inf])
def test_invalid_phase_is_rejected(phase) -> None:
    with pytest.raises(ValueError):
        x91.phase_metrics(40.0, phase, 0.0, analytic_volume=1.0, analytic_area=1.0)


def test_disposition_requests_changes(evidence) -> None:
    assert evidence["disposition"] == "request changes to the X01 phase recommendation"


def test_markdown_contains_result_and_limitations() -> None:
    text = MARKDOWN.read_text(encoding="utf-8")
    assert "6" in text
    assert "request changes to the X01 phase recommendation" in text
    assert "No solver" in text
    assert "pending independent review" in text


def main() -> int:
    raise SystemExit(pytest.main([__file__, "-q"]))


if __name__ == "__main__":
    main()
