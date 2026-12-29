"""Tests for the X04 longitudinal lattice-phase audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x04_longitudinal_phase_audit as x04


@pytest.fixture(scope="session")
def result() -> dict:
    return x04.run_audit()


@pytest.fixture(scope="session")
def references() -> tuple[float, float]:
    archive = json.loads(x04.X01_JSON.read_text(encoding="utf-8"))
    row = next(row for row in archive["voxel_ladder"] if row["length_lu"] == 40.0)
    return float(row["volume_analytic_lu3"]), float(row["area_analytic_lu2"])


def test_replays_six_archived_baseline_rows(result: dict) -> None:
    assert len(result["replay"]) == 6
    assert [row["length_lu"] for row in result["replay"]] == list(x04.REPLAY_LENGTHS)


def test_archive_reproduction_is_exact(result: dict) -> None:
    assert result["max_replay_relative_difference"] == 0.0
    assert result["gates"]["archive_reproduction"] is True


def test_full_grid_has_512_rows(result: dict) -> None:
    assert len(result["full_grid_L40"]) == 512
    assert result["gates"]["full_grid_completeness"] is True


def test_full_grid_phases_are_unique_and_complete(result: dict) -> None:
    phases = {(row["offset_x"], row["offset_y"], row["offset_z"]) for row in result["full_grid_L40"]}
    expected = {(x, y, z) for x in x04.PHASES for y in x04.PHASES for z in x04.PHASES}
    assert phases == expected


def test_x_sweep_has_eight_rows(result: dict) -> None:
    assert len(result["x_sweep_L60"]) == 8
    assert [row["offset_x"] for row in result["x_sweep_L60"]] == list(x04.PHASES)
    assert result["gates"]["x_sweep_completeness"] is True


def test_x_sweep_baseline_matches_replay(result: dict) -> None:
    replay = next(row for row in result["replay"] if row["length_lu"] == 60.0)
    baseline = result["x_sweep_L60"][0]
    for metric in x04.ARCHIVE_METRICS:
        assert baseline[metric] == replay[metric]


def test_all_reported_metrics_are_finite(result: dict) -> None:
    rows = result["replay"] + result["full_grid_L40"] + result["x_sweep_L60"]
    for row in rows:
        for metric in x04.METRICS + ("cells", "faces_lateral", "faces_axial"):
            assert math.isfinite(float(row[metric]))


def test_volume_ratio_identity(result: dict) -> None:
    archive = json.loads(x04.X01_JSON.read_text(encoding="utf-8"))
    volumes = {float(row["length_lu"]): float(row["volume_analytic_lu3"]) for row in archive["voxel_ladder"]}
    for row in result["replay"] + result["full_grid_L40"] + result["x_sweep_L60"]:
        assert row["volume_ratio"] == pytest.approx(row["cells"] / volumes[row["length_lu"]], rel=0.0, abs=0.0)


def test_face_area_ratio_identity(result: dict) -> None:
    archive = json.loads(x04.X01_JSON.read_text(encoding="utf-8"))
    areas = {float(row["length_lu"]): float(row["area_analytic_lu2"]) for row in archive["voxel_ladder"]}
    for row in result["replay"] + result["full_grid_L40"] + result["x_sweep_L60"]:
        assert row["area_face_ratio"] == pytest.approx(
            (row["faces_lateral"] + row["faces_axial"]) / areas[row["length_lu"]],
            rel=0.0,
            abs=0.0,
        )


def test_projected_area_is_positive(result: dict) -> None:
    assert all(row["area_proj_ratio"] > 0.0 for row in result["full_grid_L40"] + result["x_sweep_L60"])


def test_best_phase_is_sampled_minimum(result: dict) -> None:
    groups = (
        (result["full_grid_L40"], result["full_grid_L40_summaries"]),
        (result["x_sweep_L60"], result["x_sweep_L60_summaries"]),
    )
    for rows, summaries in groups:
        for summary in summaries:
            metric = summary["metric"]
            best_error = min(abs(row[metric] - 1.0) for row in rows)
            assert summary["best_abs_error"] == pytest.approx(best_error, rel=0.0, abs=1.0e-15)


def test_improvement_arithmetic(result: dict) -> None:
    summaries = result["full_grid_L40_summaries"] + result["x_sweep_L60_summaries"]
    for row in summaries:
        assert row["improvement"] == pytest.approx(
            row["baseline_abs_error"] - row["best_abs_error"], rel=0.0, abs=1.0e-15
        )


def test_counterexample_flag_matches_improvement(result: dict) -> None:
    summaries = result["full_grid_L40_summaries"] + result["x_sweep_L60_summaries"]
    for row in summaries:
        assert row["counterexample"] is (row["improvement"] > x04.REPRO_TOL)
        assert row["magnitude_gate"] is (row["improvement"] >= x04.IMPROVEMENT_MIN)


def test_at_least_three_magnitude_counterexamples(result: dict) -> None:
    assert len(result["counterexamples"]) >= 3
    assert result["gates"]["counterexample_count"] is True


def test_longitudinal_slice_has_three_counterexamples(result: dict) -> None:
    assert len(result["full_grid_L40_x_only_summaries"]) == 3
    assert all(row["magnitude_gate"] for row in result["full_grid_L40_x_only_summaries"])


def test_l60_x_sweep_has_three_counterexamples(result: dict) -> None:
    assert len(result["x_sweep_L60_summaries"]) == 3
    assert all(row["magnitude_gate"] for row in result["x_sweep_L60_summaries"])


def test_all_gates_pass(result: dict) -> None:
    assert result["gates"] == {
        "archive_reproduction": True,
        "full_grid_completeness": True,
        "x_sweep_completeness": True,
        "counterexample_count": True,
        "finite_metrics": True,
    }
    assert result["verdict"] == "PASS"


def test_source_hashes_are_sha256(result: dict) -> None:
    assert set(result["source_hashes"]) == {
        "x01_geometry_fidelity_json",
        "x01_geometry_fidelity_py",
        "suboff_cad_py",
    }
    assert all(len(value) == 64 for value in result["source_hashes"].values())


def test_markdown_contains_key_numbers(result: dict) -> None:
    text = x04._markdown(result)
    assert "512" in text
    assert "0.000e+00" in text
    assert "pending independent review" in text


@pytest.mark.parametrize("length", [0.0, -1.0, float("nan"), float("inf"), True, "40"])
def test_rejects_invalid_length(length, references: tuple[float, float]) -> None:
    volume, area = references
    with pytest.raises(ValueError):
        x04.phase_metrics(length, 0.0, 0.0, 0.0, analytic_volume=volume, analytic_area=area)


@pytest.mark.parametrize("phase", [-0.01, 1.0, float("nan"), float("inf"), True, "0.25"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_rejects_invalid_phase(phase, axis: int, references: tuple[float, float]) -> None:
    volume, area = references
    phases = [0.0, 0.0, 0.0]
    phases[axis] = phase
    with pytest.raises(ValueError):
        x04.phase_metrics(40.0, *phases, analytic_volume=volume, analytic_area=area)


@pytest.mark.parametrize("reference", [0.0, -1.0, float("nan"), float("inf"), True, "1"])
@pytest.mark.parametrize("name", ["analytic_volume", "analytic_area"])
def test_rejects_invalid_analytic_reference(reference, name: str, references: tuple[float, float]) -> None:
    volume, area = references
    kwargs = {"analytic_volume": volume, "analytic_area": area}
    kwargs[name] = reference
    with pytest.raises(ValueError):
        x04.phase_metrics(40.0, 0.0, 0.0, 0.0, **kwargs)


def test_rejects_too_small_length(references: tuple[float, float]) -> None:
    volume, area = references
    with pytest.raises(ValueError, match="too small"):
        x04.phase_metrics(1.0, 0.0, 0.0, 0.0, analytic_volume=volume, analytic_area=area)


def test_evidence_file_is_below_size_limit() -> None:
    assert Path("docs/suboff_accuracy/X04_longitudinal_phase_audit.json").stat().st_size < 5_000_000
