#!/usr/bin/env python3
"""Tests for the clean-room CH-H6 challenge recomputation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import chh6_recompute as ch


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def claims() -> dict[str, object]:
    return ch.build_claims(ROOT)


def _raw_run(run_id: str) -> dict[str, object]:
    path = ROOT / "benchmarks/LBM-SUBOFF-BENCH/solver_runs" / f"{run_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_area_two_routes_agree_for_rectangle_and_cone() -> None:
    rectangle = ch.rectangle_area(3.0, 4.0)
    polygon = ch.shoelace_area([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (0.0, 4.0)])
    assert rectangle == polygon == 12.0

    closed_form = ch.cone_area_closed_form(2.0, 5.0)
    quadrature = ch.cone_area_frustum_sum(2.0, 5.0, segments=2000)
    assert quadrature == pytest.approx(closed_form, rel=1e-12)


def test_suboff_area_two_quadratures_agree() -> None:
    result = ch.suboff_wetted_area_two_routes(samples=5001)
    assert result["trapezoid_lu2"] == pytest.approx(505.22308527684277, rel=1e-12)
    assert result["frustum_lu2"] == pytest.approx(505.2233513545578, rel=1e-12)
    assert result["relative_difference_pct"] < 1e-3


def test_grid_count_and_throughput_round_trip() -> None:
    assert ch.grid_cells((30, 30, 60)) == 54000
    assert ch.grid_cells((40, 40, 80)) == 128000
    rate = ch.mlups(128000, 1200, 2.0)
    assert rate == pytest.approx(76.8)
    assert ch.seconds_per_step(128000, rate) == pytest.approx(2.0 / 1200)


def test_protocol_flow_through_uses_domain_length() -> None:
    raw = _raw_run("S0-A1")
    config = raw["configuration"]
    domain_ftt = ch.flow_through_steps(config["shape_zyx"][-1], config["lattice_speed"])
    hull_ftt = ch.flow_through_steps(config["hull_length"], config["lattice_speed"])
    assert domain_ftt == pytest.approx(1333.3333333333333)
    assert hull_ftt == pytest.approx(666.6666666666666)
    assert domain_ftt / hull_ftt == pytest.approx(2.0)


def test_stationary_sequence_passes_strict_protocol() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    values = [0.003142 + (1e-7 if index % 2 else -1e-7) for index in range(total)]
    result = ch.stationarity_triad(
        values,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is True
    assert result["complete_flow_through_blocks"] == 8
    assert result["ci95_half_width_pct"] is not None
    assert result["ci95_full_width_pct"] == pytest.approx(2.0 * result["ci95_half_width_pct"])


def test_nonstationary_ramp_is_rejected() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    values = [0.003142 + 1e-5 * index for index in range(total)]
    result = ch.stationarity_triad(
        values,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is False
    assert result["half_pass"] is False
    assert result["trend_pass"] is False


def test_nonstationary_oscillation_is_rejected() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    values = [0.003142 + 0.0002 * math.sin(2.0 * math.pi * index / 200.0) for index in range(total)]
    result = ch.stationarity_triad(
        values,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["stationary"] is False
    assert result["ci95_pass"] is False


def test_insufficient_blocks_fail_closed_even_for_flat_series() -> None:
    steps_per_flow = 100
    total = 7 * steps_per_flow
    result = ch.stationarity_triad(
        [0.003142] * total,
        total_steps=total,
        warmup_steps=2 * steps_per_flow,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["complete_flow_through_blocks"] == 5
    assert result["ci95_half_width_pct"] is None
    assert result["stationary"] is False
    assert "fewer_than_eight_complete_flow_through_blocks" in result["reasons"]


def test_missing_warmup_fails_closed() -> None:
    steps_per_flow = 100
    total = 10 * steps_per_flow
    result = ch.stationarity_triad(
        [0.003142] * total,
        total_steps=total,
        warmup_steps=0,
        steps_per_flow_through=steps_per_flow,
    )
    assert result["warmup_pass"] is False
    assert result["stationary"] is False


def test_legacy_h6_replay_matches_saved_analysis(claims: dict[str, object]) -> None:
    runs = claims["runs"]
    for run_id in ch.RUN_IDS:
        assert runs[run_id]["h6_replay_relative_difference_pct"] == pytest.approx(0.0, abs=1e-10)


def test_all_archived_runs_are_nonstationary_under_protocol(claims: dict[str, object]) -> None:
    for run_id in ch.RUN_IDS:
        protocol = claims["runs"][run_id]["protocol"]
        assert protocol["stationary"] is False
        assert protocol["ci95_half_width_pct"] is None
        assert protocol["warmup_pass"] is False
        assert protocol["complete_flow_through_blocks"] < 8


def test_relaxed_gates_do_not_rescue_archived_runs(claims: dict[str, object]) -> None:
    for run_id in ch.RUN_IDS:
        run = claims["runs"][run_id]
        assert run["h6_replayed_best"]["ci95_pct"] > 10.0
        raw = _raw_run(run_id)
        values = [float(row["ct_cv"]) for row in raw["ct_time_series"]]
        config = raw["configuration"]
        relaxed = ch.stationarity_triad(
            values,
            total_steps=len(values),
            warmup_steps=int(config.get("warmup_steps", 0)),
            steps_per_flow_through=ch.flow_through_steps(config["shape_zyx"][-1], config["lattice_speed"]),
            ci_gate_pct=10.0,
            half_gate_pct=10.0,
            trend_gate_pct=10.0,
        )
        assert relaxed["stationary"] is False
        assert relaxed["ci95_half_width_pct"] is None


def test_long_run_positive_controls_recompute(claims: dict[str, object]) -> None:
    controls = claims["long_run_controls"]
    for filename in ch.H5R2_CONTROLS:
        assert controls[filename]["recomputed"]["stationary"] is True
        assert controls[filename]["recomputed"]["block_count"] == 8
        assert controls[filename]["relative_differences_pct"]["ci95_half_width"] < 1e-6


def test_partial_control_refutes_five_flow_through_sufficiency(claims: dict[str, object]) -> None:
    control = claims["long_run_controls"][ch.H5R2_COUNTEREXAMPLE]
    assert control["actual_sampled_flow_throughs"] > 5.0
    assert control["recomputed"]["ci95_half_width_pct"] < 1.0
    assert control["recomputed"]["block_count"] == 5
    assert control["recomputed"]["stationary"] is False


def test_no_single_swing_metric_reproduces_claim(claims: dict[str, object]) -> None:
    errors = claims["summary"]["single_metric_max_relative_difference_pct"]
    assert errors
    assert min(errors.values()) > 5.0


def test_error_budget_fails_closed_without_protocol_ci() -> None:
    result = ch.error_budget(None, gate_pct=5.0)
    assert result["admissible"] is False
    assert result["statistical_share_of_gate_pct"] is None
    available = ch.error_budget(0.0005, gate_pct=5.0)
    assert available["admissible"] is True
    assert available["statistical_share_of_gate_pct"] == pytest.approx(0.01)


def test_report_generator_renders_machine_readable_claims(claims: dict[str, object]) -> None:
    from tools.suboff_accuracy.chh6_make_report import build_report

    case = json.loads((ROOT / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text(encoding="utf-8"))
    report = build_report(claims, case, None)
    assert "H6-C1" in report
    assert "**REFUTED**" in report
    assert "**UNVERIFIABLE**" in report
    assert "Protocol CI95 available" in report
    assert "pending separate review" in report
