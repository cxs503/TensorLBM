#!/usr/bin/env python3
"""Tests for the independent CH-H7 recomputation helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import chh7_recompute as ch

ROOT = Path(__file__).resolve().parents[2]


def _flat_series(total_steps: int, value: float = 0.003142) -> list[float]:
    return [value] * total_steps


def test_stationary_sequence_passes_strict_protocol() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    values = [0.003142 + (1e-7 if i % 2 else -1e-7) for i in range(total)]
    result = ch.stationarity_triad(
        values,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is True
    assert result["status_zh"] == "定常"
    assert result["n_blocks"] == 8
    assert result["sample_fraction"] == pytest.approx(0.8)


def test_ramp_is_not_stationary() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    values = [0.003142 + 1e-6 * i for i in range(total)]
    result = ch.stationarity_triad(
        values,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is False
    assert result["status_zh"] == "未定常"
    assert "half_window_diff_gt_threshold" in result["reasons"]
    assert "trend_gt_threshold" in result["reasons"]


def test_oscillation_is_not_stationary() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    values = [0.003142 + 1e-4 * math.sin(i / 200.0) for i in range(total)]
    result = ch.stationarity_triad(
        values,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is False


def test_short_sampling_window_is_not_stationary() -> None:
    steps_per_flow = 100
    total = 20 * steps_per_flow
    result = ch.stationarity_triad(
        _flat_series(total),
        total_steps=total,
        warmup_steps=19 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is False
    assert "sample_window_lt_20pct" in result["reasons"]
    assert "insufficient_flow_through_blocks" in result["reasons"]


def test_fewer_than_eight_blocks_is_not_stationary_even_at_five_percent_ci() -> None:
    steps_per_flow = 100
    total = 5 * steps_per_flow
    for gate in (1.0, 5.0):
        result = ch.stationarity_triad(
            _flat_series(total),
            total_steps=total,
            warmup_steps=2 * steps_per_flow,
            steps_per_flow_through=steps_per_flow,
            ci_gate_pct=gate,
        )
        assert result["n_blocks"] == 3
        assert result["ci95_pct"] is None
        assert result["stationary"] is False
        assert "insufficient_flow_through_blocks" in result["reasons"]


def test_nonfinite_series_is_not_stationary() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    values = _flat_series(total)
    values[-1] = math.nan
    result = ch.stationarity_triad(
        values,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is False
    assert "nonfinite_values" in result["reasons"]


def test_area_two_routes_agree() -> None:
    direct = ch.analytic_wetted_area_lu2(90.0)
    from_ft = ch.analytic_wetted_area_lu2_from_physical(90.0)
    assert direct == pytest.approx(2557.68, rel=2e-5)
    assert from_ft == pytest.approx(direct, rel=1e-6)


def test_voxel_area_reproduces_h7_normalization_counterexample() -> None:
    account = ch.geometry_account(90.0, ch.L90_SHAPE)
    assert account["cells"] == 832_320
    assert account["solid_cells"] == 6307
    assert account["voxel_area_lu2"] == 3510.0
    assert account["h7_recorded_analytic_area_lu2"] == 2557.68
    assert account["voxel_area_excess_pct"] == pytest.approx(37.23374307966596)


def test_geometry_and_flow_through_conventions() -> None:
    assert ch.grid_cells(ch.L90_SHAPE) == 832_320
    assert ch.grid_cells(ch.L40_SHAPE) == 72_000
    assert ch.flow_through_steps(90.0) == 3000
    assert ch.flow_through_steps(40.0) == 1333


def test_throughput_round_trip() -> None:
    cells = 832_320
    seconds = 0.532
    assert ch.seconds_per_step(cells, ch.mlups(cells, seconds)) == pytest.approx(seconds)
    assert ch.wall_hours(3000, seconds) == pytest.approx(3000 * seconds / 3600.0)


def test_normalization_rescaling_changes_ct_by_area_ratio() -> None:
    ct = 0.01675
    analytic = 2557.68
    voxel = 3510.0
    assert ch.rescale_ct(ct, analytic, voxel) == pytest.approx(ct * analytic / voxel)
    assert ch.ct_error_pct(ct) == pytest.approx(433.0999363462763)


def test_h7_summary_separates_divergence_from_no_result() -> None:
    rows = ch.load_h7_results(ROOT / "docs/suboff_accuracy/H7_collision_closure_results.json")
    summary = ch.summarize_h7(rows)
    assert summary["stationary"] == 0
    assert summary["by_operator"]["D3Q19 BGK"]["diverged"] == 3
    assert summary["by_operator"]["D3Q19 MRT"]["diverged"] == 2
    assert summary["by_operator"]["D3Q27 cumulant"]["measured"] == 0
    assert summary["raw_series_present"] is False


def test_h7_stationarity_source_defects_are_detected_without_import() -> None:
    result = ch.inspect_h7_stationarity_source(ROOT / "tools/suboff_accuracy/h7_collision_closure.py")
    assert result["half_difference_uses_friction_only"] is True
    assert result["block_means_use_friction_only"] is True
    assert result["normal_approximation_196_present"] is True
    assert result["warmup_gate_present"] is False
    assert result["sample_window_gate_present"] is False


def test_benchmark_raw_series_recompute_x46() -> None:
    expected = json.loads((ROOT / "docs/suboff_accuracy/X46_bench_stationarity.json").read_text())
    for run_id, row in expected["runs"].items():
        run = ch.load_benchmark_run(ROOT / f"benchmarks/LBM-SUBOFF-BENCH/solver_runs/{run_id}.json")
        got = ch.assess_benchmark_run(run)
        assert got["stationary"] is False
        assert got["half_window_mean_diff_pct"] == pytest.approx(row["half_mean_drift_pct"], rel=1e-12)
        assert got["trend_pct"] == pytest.approx(row["trend_pct"], rel=1e-12)
        assert got["post_warmup_mean"] == pytest.approx(row["post_warmup_mean"], rel=1e-12)
        assert got["n_blocks"] == row["n_ftt_blocks"]
        assert got["ci95_pct"] is None


def test_benchmark_window_sensitivity_never_passes() -> None:
    run = ch.load_benchmark_run(ROOT / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json")
    rows = ch.benchmark_window_sensitivity(run)
    assert [row["warmup_steps"] for row in rows] == [0, 300, 600, 900]
    assert all(row["stationary"] is False for row in rows)
    assert all(row["n_blocks"] == 0 for row in rows)


def test_closure_arithmetic_and_cancellation() -> None:
    audit = ch.closure_audit(ROOT / "docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json")
    assert audit["recorded_relative_closure_pct"] == pytest.approx(0.011972471478647845)
    assert audit["v35_component_cancellation_amplification"] == pytest.approx(92.37359595126284)
    assert audit["v36_component_cancellation_amplification"] == pytest.approx(26280.946367002936)
    assert audit["physical_validation"] is False


def test_sgs_ratio_recomputed_from_tau() -> None:
    audit = ch.sgs_audit(ROOT / "docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json")
    level1 = audit["levels"][1]
    assert level1["mean_ratio_recomputed"] == pytest.approx(3.0615304389953013)
    assert level1["mean_ratio_relative_difference"] == pytest.approx(0.0, abs=1e-15)
    assert level1["maximum_ratio_recorded"] == pytest.approx(50.02746280623214)
    assert level1["effective_to_molecular_mean_ratio"] == pytest.approx(4.0615304389953013)


def test_sgs_sensitivity_order() -> None:
    audit = ch.sgs_sensitivity(ROOT / "docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json")
    assert [row["cs"] for row in audit["candidates"]] == [0.1, 0.15, 0.2]
    assert audit["candidates"][0]["level_ratios"][1] == pytest.approx(2.024037350707279)
    assert audit["level1_ratio_total_increase_pct"] == pytest.approx(51.25859401386445)


def test_voxel_mask_simple_block_face_count() -> None:
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    assert ch.voxel_exposed_face_area(mask) == 6.0
