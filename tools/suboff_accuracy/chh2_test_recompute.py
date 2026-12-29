"""Tests for the CH-H2 independent recomputation tools.

The suite covers the frozen stationarity implementation (including the
counter-examples required by the task: a non-stationary series must be
classified as non-stationary), the independent wetted-area quadratures, and the
arithmetic re-derivation of the audited lane's archived records.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chh2_recompute as m  # noqa: E402


def _series(
    *,
    n_blocks: int = 40,
    samples_per_block: int = 2,
    flow_steps: float = 1000.0,
    level: float = 0.02,
    rel_noise: float = 1.0e-6,
    drift: float = 0.0,
    seed: int = 7,
    start_step: float = 2000.0,
):
    """Synthetic post-warm-up history; the default start satisfies the 2-flow warm-up rule."""
    rng = np.random.default_rng(seed)
    n = n_blocks * samples_per_block
    steps = start_step + (np.arange(n) + 1) * flow_steps / samples_per_block
    ramp = (steps - steps[0]) / (steps[-1] - steps[0])
    values = level * (1.0 + drift * ramp) + rng.normal(0.0, rel_noise * level, n)
    return steps, values


# ---------------------------------------------------------------------------
# Student-t implementation
# ---------------------------------------------------------------------------


def test_student_t_ppf_matches_reference_values():
    assert m.student_t_ppf(0.975, 29) == pytest.approx(2.0452296421327034, rel=1e-9)
    assert m.student_t_ppf(0.975, 16) == pytest.approx(2.1199052992210112, rel=1e-9)
    assert m.student_t_ppf(0.975, 1) == pytest.approx(12.706204736432095, rel=1e-7)
    assert m.student_t_cdf(0.0, 5) == pytest.approx(0.5, abs=1e-12)


def test_student_t_ppf_matches_scipy_when_available():
    scipy_stats = pytest.importorskip("scipy.stats")
    for df in (3, 8, 17, 29, 60):
        assert m.student_t_ppf(0.975, df) == pytest.approx(
            float(scipy_stats.t.ppf(0.975, df)), rel=1e-8
        )


# ---------------------------------------------------------------------------
# stationarity implementation
# ---------------------------------------------------------------------------


def test_stationary_series_is_stationary():
    steps, values = _series()
    out = m.stationarity(steps, values, flow_steps=1000.0, warm_steps=2000, total_steps=42000)
    assert out["stationary"] is True
    assert out["block_count"] == 40
    assert out["ci95_pct"] < 1.0
    assert all(out["checks"].values())


def test_drifting_series_is_not_stationary():
    steps, values = _series(drift=0.10)
    out = m.stationarity(steps, values, flow_steps=1000.0, warm_steps=2000, total_steps=42000)
    assert out["stationary"] is False
    assert out["checks"]["trend_within_tolerance"] is False
    assert out["checks"]["warmup_at_least_min_flow"] is True
    assert out["checks"]["at_least_min_blocks"] is True


def test_oscillating_series_is_not_stationary():
    steps, values = _series(rel_noise=0.0)
    values = values * (1.0 + 0.10 * np.sin(2.0 * math.pi * steps / 2000.0))
    out = m.stationarity(steps, values, flow_steps=1000.0, warm_steps=2000, total_steps=42000)
    assert out["stationary"] is False
    assert out["checks"]["ci95_within_tolerance"] is False
    assert out["checks"]["warmup_at_least_min_flow"] is True
    assert out["trend_pct"] < 1.0


def test_series_with_fewer_than_eight_blocks_is_not_stationary():
    steps, values = _series(n_blocks=6)
    out = m.stationarity(steps, values, flow_steps=1000.0, warm_steps=2000, total_steps=8000)
    assert out["stationary"] is False
    assert out["checks"]["at_least_min_blocks"] is False
    assert out["checks"]["warmup_at_least_min_flow"] is True


def test_short_window_fraction_is_not_stationary():
    steps, values = _series()
    out = m.stationarity(steps, values, flow_steps=1000.0, warm_steps=2000, total_steps=1000000)
    assert out["stationary"] is False
    assert out["checks"]["window_at_least_min_fraction"] is False
    assert out["checks"]["warmup_at_least_min_flow"] is True


def test_warmup_transient_is_excluded_only_when_requested():
    steps, values = _series(n_blocks=40, rel_noise=1.0e-6, start_step=500.0)
    transient = 0.5 * np.exp(-steps / 2500.0)
    contaminated = values * (1.0 + transient)
    warm_steps = 10000
    with_exclusion = m.stationarity(
        steps,
        contaminated,
        flow_steps=1000.0,
        warm_steps=warm_steps,
        total_steps=40500,
        exclude_warmup=True,
    )
    without_exclusion = m.stationarity(
        steps,
        contaminated,
        flow_steps=1000.0,
        warm_steps=warm_steps,
        total_steps=40500,
        exclude_warmup=False,
    )
    assert with_exclusion["stationary"] is True
    assert without_exclusion["stationary"] is False
    assert with_exclusion["n_samples"] < without_exclusion["n_samples"]


def test_block_alignment_is_configurable():
    steps, values = _series(n_blocks=20, samples_per_block=2)
    window = m.stationarity(
        steps, values, flow_steps=1000.0, warm_steps=2000, block_align="window"
    )
    absolute = m.stationarity(
        steps, values, flow_steps=1000.0, warm_steps=2000, block_align="absolute"
    )
    assert window["block_align"] == "window"
    assert absolute["block_align"] == "absolute"
    assert window["block_count"] >= 1 and absolute["block_count"] >= 1


def test_verdict_from_reported_reproduces_audited_flags():
    audited = m.load_audited()
    for record in audited["archived_reanalysis"]["records"]:
        verdict = m.verdict_from_reported(
            split_pct=record["split_half_pct"],
            trend_pct=record["trend_pct"],
            ci_pct=record["ci95_pct"],
            blocks=record["block_count"],
            warm_flow=record["warmup_flow_throughs"],
            window_fraction=record["sample_window_fraction"],
        )
        assert verdict["stationary"] is bool(record["stationary"])


# ---------------------------------------------------------------------------
# wetted area
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def area60():
    return m.area_report(60.0)


def test_area_routes_agree(area60):
    routes = area60["routes_lu2"]
    assert area60["route_spread_pct"] < 0.01
    for value in routes.values():
        assert value == pytest.approx(routes["simpson"], rel=1e-4)


def test_area_scales_with_length_squared(area60):
    area120 = m.area_report(120.0)
    ratio = area120["routes_lu2"]["simpson"] / area60["routes_lu2"]["simpson"]
    assert ratio == pytest.approx(4.0, rel=1e-5)


def test_voxel_staircase_area_exceeds_analytic(area60):
    for factor in area60["voxel_over_analytic"]:
        assert 1.0 < factor < 2.0


def test_archived_area_matches_independent_quadrature(area60):
    assert 1136.75 == pytest.approx(area60["routes_lu2"]["simpson"], rel=1e-5)


# ---------------------------------------------------------------------------
# archived records and claim document
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def claims_doc():
    return m.build_claims()


def test_claims_document_is_well_formed(claims_doc):
    assert claims_doc["schema"] == m.SCHEMA
    assert claims_doc["remote_runs"] == 0
    verdicts = {"CONFIRMED", "REFUTED", "UNVERIFIABLE"}
    assert claims_doc["assertions"]
    for item in claims_doc["assertions"]:
        assert item["verdict"] in verdicts
        for key in ("id", "headline", "assertion", "method", "evidence", "evidence_grade"):
            assert key in item
    assert {item["id"] for item in claims_doc["assertions"]} == {
        f"A{i}" for i in range(1, 15)
    }


def test_implied_inlet_speed_is_common_to_all_records(claims_doc):
    speeds = [r["implied_u_in"] for r in claims_doc["records"]]
    assert max(speeds) - min(speeds) < 1e-9
    assert speeds[0] == pytest.approx(0.06, rel=1e-4)


def test_archived_arithmetic_reproduces(claims_doc):
    audited = m.load_audited()
    for record, recomputed in zip(
        audited["archived_reanalysis"]["records"], claims_doc["records"]
    ):
        assert recomputed["rel_err_recomputed"] == pytest.approx(
            record["rel_err"], rel=1e-12
        )
        assert recomputed["closure_residual_recomputed"] == pytest.approx(
            record["force_means"]["closure_residual_x"], abs=1e-12
        )


def test_ratio_recomputation(claims_doc):
    audited = m.load_audited()["archived_reanalysis"]
    by_id = {r["run_id"]: r for r in audited["records"]}
    nf1, nf5 = by_id["wm60_re12e6"], by_id["wm60_re12e6_nf5"]
    total_ratio = nf5["C_T"] / nf1["C_T"]
    tang_ratio = (
        nf5["force_means"]["momentum_exchange_tangential_x"]
        / nf1["force_means"]["momentum_exchange_tangential_x"]
    )
    assert total_ratio == pytest.approx(
        audited["comparisons"]["total_C_T_ratio_nf05_over_nf1"], rel=1e-12
    )
    assert tang_ratio == pytest.approx(
        audited["comparisons"]["momentum_exchange_tangential_ratio"], rel=1e-12
    )


def test_tail_versus_full_window_refutes_the_artefact_reading(claims_doc):
    tail = claims_doc["tail_vs_full"]
    assert tail["ratio_tail_over_tail"] == pytest.approx(19.3376, rel=1e-4)
    assert tail["ratio_full_over_full"] == pytest.approx(18.6035, rel=1e-4)
    assert abs(tail["convention_mixing_effect_pct"]) < 0.1
    assert 3.0 < tail["window_choice_effect_pct"] < 5.0


def test_threshold_sweeps_are_robust(claims_doc):
    sweeps = claims_doc["threshold_sweeps"]
    assert sweeps["wm60_re12e6"]["tightest_scale_stationary"] == 0.05
    assert sweeps["wm60_re12e6_nf5"]["loosest_scale_non_stationary"] == 10.0
    assert sweeps["wm120_re12e6_archived_partial"]["loosest_scale_non_stationary"] == 10.0


def test_warmup_window_dichotomy_fails_the_block_rule(claims_doc):
    warm = claims_doc["warmup_window_consistency"]
    for entry in warm.values():
        assert entry["branch_a_file_starts_at_step_zero"]["meets_frozen_min_blocks"] is False
        assert entry["audited_tool_filters_warmup"] is False


def test_swing_ratio_is_invariant_to_constant_area_normalisations(claims_doc):
    ratios = claims_doc["normalisation_variants"]["swing_ratio_by_normalisation"]
    assert ratios["C_T_wetted_area"] == pytest.approx(
        ratios["C_T_length_squared"], rel=1e-12
    )
    assert ratios["C_T_over_ittc_at_effective_re"] != pytest.approx(
        ratios["C_T_wetted_area"], rel=1e-3
    )


def test_repository_scan_finds_no_archived_force_history(claims_doc):
    scan = claims_doc["repository_evidence_scan"]
    assert scan["audited_artifacts_documenting_fx_source"] == []
    assert scan["sp0_inventory"]["with_viscosity_floor"] == 0
    for path in scan["fx_like_files"]:
        assert "re12e6" not in path
        assert "wm60" not in path
        assert "wm120" not in path


def test_reference_recomputed_from_repository(claims_doc):
    ref = claims_doc["reference"]
    assert ref["ct_exp_recomputed"] == pytest.approx(0.003142, rel=1e-4)
    assert ref["form_factor_at_anchor"] == pytest.approx(1.075, rel=1e-3)


def test_module_does_not_import_the_audited_tools():
    source = Path(m.__file__).read_text(encoding="utf-8")
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            assert "h2_" not in stripped
