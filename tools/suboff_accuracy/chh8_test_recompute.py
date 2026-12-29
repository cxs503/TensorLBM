"""Tests for the independent H8 challenge recomputation helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy.chh8_recompute import (
    cells_for_L,
    flow_through_steps,
    grid_area,
    inspect_fast_path,
    leave_one_out,
    load_bench_l2401,
    load_fast_reference,
    load_h8_jobs,
    load_two_node_p16,
    mlups,
    protocol_minimum_flow_throughs,
    rectangle_area,
    relative_difference,
    shoelace_area,
    stationarity_triad,
    step_seconds,
    summarize_bench,
)

ROOT = Path(__file__).resolve().parents[2]


def test_area_two_routes_agree_for_rectangle() -> None:
    width, height = 3.0, 4.0
    by_product = rectangle_area(width, height)
    by_polygon = shoelace_area([(0, 0), (width, 0), (width, height), (0, height)])
    by_grid = grid_area(3, 4, 1.0, 1.0)
    assert by_product == by_polygon == by_grid == 12.0


def test_area_two_routes_agree_for_rotated_rectangle() -> None:
    points = [(1, 1), (4, 2), (3, 5), (0, 4)]
    assert shoelace_area(points) == pytest.approx(10.0)
    assert rectangle_area(math.sqrt(10.0), math.sqrt(10.0)) == pytest.approx(10.0)


def test_geometry_and_flow_through_conventions() -> None:
    assert cells_for_L(240.0) == 365_783_040
    assert flow_through_steps(240.0) == 24_000
    assert flow_through_steps(120.0) == 12_000


def test_throughput_round_trip() -> None:
    cells = 365_783_040
    s = 0.615219
    assert step_seconds(cells, mlups(cells, s)) == pytest.approx(s)
    assert relative_difference(10.0, 8.0) == pytest.approx(0.25)


def test_stationary_sequence_passes_strict_protocol() -> None:
    steps_per_flow = 100
    total_steps = 10 * steps_per_flow
    values = [0.003 + (1e-6 if i % 2 else -1e-6) for i in range(total_steps)]
    result = stationarity_triad(values, total_steps, 2, steps_per_flow)
    assert result["stationary"] is True
    assert result["status_zh"] == "定常"
    assert result["n_blocks"] == 8
    assert result["sample_fraction"] == pytest.approx(0.8)


def test_nonstationary_drift_is_rejected() -> None:
    steps_per_flow = 100
    total_steps = 10 * steps_per_flow
    values = [0.003 + 1e-6 * i for i in range(total_steps)]
    result = stationarity_triad(values, total_steps, 2, steps_per_flow)
    assert result["stationary"] is False
    assert result["status_zh"] == "未定常"
    assert "half_window_diff_gt_threshold" in result["reasons"]
    assert "trend_gt_threshold" in result["reasons"]


def test_five_total_flow_throughs_cannot_satisfy_eight_block_rule() -> None:
    steps_per_flow = 100
    total_steps = 5 * steps_per_flow
    values = [0.003] * total_steps
    strict = stationarity_triad(values, total_steps, 2, steps_per_flow, ci_threshold_pct=1.0)
    loose = stationarity_triad(values, total_steps, 2, steps_per_flow, ci_threshold_pct=5.0)
    assert strict["n_blocks"] == 3
    assert loose["n_blocks"] == 3
    assert strict["stationary"] is False
    assert loose["stationary"] is False
    assert "insufficient_flow_through_blocks" in strict["reasons"]
    assert "insufficient_flow_through_blocks" in loose["reasons"]
    assert protocol_minimum_flow_throughs() == 10


def test_insufficient_warmup_is_rejected() -> None:
    steps_per_flow = 100
    total_steps = 10 * steps_per_flow
    result = stationarity_triad([0.003] * total_steps, total_steps, 1, steps_per_flow)
    assert result["stationary"] is False
    assert "warmup_lt_2_flow_throughs" in result["reasons"]


def test_production_fast_path_has_two_direct_mm_and_no_dispatch() -> None:
    result = inspect_fast_path(ROOT / "src/tensorlbm/suboff_fast_cpu.py")
    assert result["step_definitions"] == 1
    assert len(result["direct_torch_mm_calls"]) == 2
    assert result["gemm_dispatch_mm_calls"] == []
    assert result["env_switch_occurrences"] == {
        "TENSORLBM_GEMM_MM": 0,
        "TENSORLBM_SME_F64_GEMM": 0,
    }


def test_bench_summary_exposes_range_normalization_defect() -> None:
    rows = load_bench_l2401(ROOT)
    summary = summarize_bench(rows)
    assert summary["n"] == 6
    assert summary["s_per_step_mean"] == pytest.approx(0.615219)
    assert summary["repeat_range_pct"] == pytest.approx(10.3275418997)
    assert summary["mixed_range_pct"] == pytest.approx(14.8797420106)
    assert summary["mlups_mean_of_ratios"] == pytest.approx(595.6881666667)
    assert summary["mlups_ratio_of_means"] == pytest.approx(594.5574502738)


def test_leave_one_out_recomputes_stale_report_rows() -> None:
    rows = load_bench_l2401(ROOT)
    result = leave_one_out(rows, holdout="run")
    assert [r["predicted_wall_s"] for r in result] == pytest.approx(
        [1274.3074, 1272.6888, 1297.7358, 1298.588, 1288.9796, 1269.1974]
    )
    assert max(abs(r["rel_err_pct"]) for r in result) == pytest.approx(7.4494624581)


def test_leave_one_evidence_set_out_remains_inside_prereg_band() -> None:
    rows = load_bench_l2401(ROOT)
    result = leave_one_out(rows, holdout="evidence_set")
    assert max(abs(r["rel_err_pct"]) for r in result) == pytest.approx(9.2236857674)
    assert max(abs(r["rel_err_pct"]) for r in result) < 15.0


def test_repository_contains_measured_two_node_p16_counterexample() -> None:
    result = load_two_node_p16(ROOT)
    assert result["nodes"] == 2
    assert result["P"] == 32
    assert result["p_local"] == 16
    assert result["steps_done"] == 2000
    assert result["s_per_step"] == pytest.approx(0.38483)
    assert result["mlups"] == pytest.approx(950.5)
    inferred = 0.9
    assert (inferred - result["s_per_step"]) / result["s_per_step"] > 1.33


def test_fast_reference_is_carried_over_failed_probe_not_primary_run() -> None:
    result = load_fast_reference(ROOT)
    assert result["reference_s_per_step"] == pytest.approx(0.244847)
    assert result["rc"] == 255
    assert result["completed_runs"] == 0
    assert result["carried_over"] is True


def test_named_site_jobs_have_no_throughput_fields(tmp_path: Path) -> None:
    doc = {
        "jobs": [
            {"job_id": "sah8_l240_a2", "cores": "296", "exclusive": False, "waited_s": 1482.5},
            {"job_id": "sah8_l120_3", "cores": "592", "exclusive": False, "waited_s": 1486.5},
            {"job_id": "sah8_l240_b2", "cores": "592", "exclusive": False, "waited_s": 1481.2},
        ]
    }
    path = tmp_path / "docs/suboff_accuracy/H8_jobs.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    jobs = load_h8_jobs(tmp_path)
    assert len(jobs) == 3
    assert all(j["exclusive"] is False for j in jobs)
    assert all("s_per_step" not in j and "mlups" not in j and "batch" not in j for j in jobs)


def test_stationarity_rejects_nonfinite_series() -> None:
    steps_per_flow = 100
    total_steps = 10 * steps_per_flow
    values = [0.003] * total_steps
    values[-1] = math.nan
    result = stationarity_triad(values, total_steps, 2, steps_per_flow)
    assert result["stationary"] is False
    assert result["status_zh"] == "未定常"
