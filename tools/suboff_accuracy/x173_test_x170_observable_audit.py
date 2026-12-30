"""Invariant and mutation tests for the X173 audit of X170."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x170_fixed_re_ma_sensitivity as x170
from tools.suboff_accuracy import x173_x170_observable_audit as x173

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def payload() -> dict:
    return json.loads((ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json").read_text())


@pytest.fixture(scope="session")
def arms(payload: dict) -> list[dict]:
    return x173.recompute_arms(payload)


@pytest.fixture(scope="session")
def comparisons(payload: dict) -> list[dict]:
    return x173.recompute_comparisons(payload)


@pytest.fixture(scope="session")
def campaign(payload: dict) -> list[dict]:
    return x173.run_mutation_campaign(payload)


@pytest.fixture(scope="session")
def evidence(payload: dict, campaign: list[dict]) -> dict:
    return x173.build_evidence(
        payload,
        created_at="2026-12-30T10:30:00+00:00",
        target_sha256=x173.EXPECTED_TARGET_SHA256,
        x170_tool_sha256=x173.EXPECTED_X170_TOOL_SHA256,
        prereg_sha256=x173.EXPECTED_PREREG_SHA256,
        mutation_campaign=campaign,
    )


def _rehash(run: dict) -> None:
    run["artifact_sha256"] = x173._canonical_sha256(run["artifact"])


def test_original_payload_passes_strict_binding(payload: dict) -> None:
    x173.validate_semantic_binding(payload)


def test_recompute_twelve_arms_zero_delta(arms: list[dict]) -> None:
    assert len(arms) == 12
    assert max(row["ct_recompute_abs_delta"] for row in arms) == 0.0


def test_six_repeat_pairs_are_retained(payload: dict, arms: list[dict]) -> None:
    assert len(payload["repeat_checks"]) == 6
    assert sum(row["repeat"] for row in arms) == 6


def test_slope_sign_disagreement_two_of_two(comparisons: list[dict]) -> None:
    assert len(comparisons) == 2
    assert all(row["slope_sign_disagreement"] for row in comparisons)
    assert sum(row["slope_sign_disagreement"] for row in comparisons) == 2


def test_cv_slopes_reproduce_x170(comparisons: list[dict], payload: dict) -> None:
    expected = {row["L"]: row["fit_C_T_vs_Ma"]["slope"] for row in payload["comparisons"]}
    for row in comparisons:
        assert row["ct_cv"]["fit"]["slope"] == expected[row["L"]]


def test_wall_total_slopes_are_positive(comparisons: list[dict]) -> None:
    assert all(row["ct_wall_total"]["fit"]["slope"] > 0.0 for row in comparisons)


def test_observer_difference_range(arms: list[dict]) -> None:
    values = [row["same_window_observer_difference_pct"] for row in arms if not row["repeat"]]
    assert min(values) == pytest.approx(16.061553085635566, rel=0.0, abs=1.0e-12)
    assert max(values) == pytest.approx(258.1159267202975, rel=0.0, abs=1.0e-12)


def test_every_base_arm_exceeds_observer_threshold(arms: list[dict]) -> None:
    assert all(
        row["same_window_observer_difference_pct"] > x173.OBSERVER_DIFFERENCE_THRESHOLD_PCT
        for row in arms
        if not row["repeat"]
    )


def test_all_history_observer_matches_reported(arms: list[dict]) -> None:
    for row in arms:
        assert row["all_history_observer_difference_pct"] == pytest.approx(
            row["x170_reported_observer_difference_pct"], rel=0.0, abs=1.0e-12
        )


def test_same_window_and_all_history_are_distinct(arms: list[dict]) -> None:
    assert any(
        not math.isclose(
            row["same_window_observer_difference_pct"],
            row["all_history_observer_difference_pct"],
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        for row in arms
    )


def test_cv_classifications_remain_detected(comparisons: list[dict]) -> None:
    assert [row["ct_cv"]["classification"] for row in comparisons] == [
        "DETECTED_MICRO",
        "DETECTED_MICRO",
    ]


def test_wall_classifications_are_not_identical(comparisons: list[dict]) -> None:
    assert [row["ct_wall_total"]["classification"] for row in comparisons] == [
        "DETECTED_MICRO",
        "INCONCLUSIVE_MICRO",
    ]


def test_all_arms_remain_nonstationary(arms: list[dict]) -> None:
    assert all(row["stationary"] is False for row in arms)


def test_ols_known_line() -> None:
    fit = x173._ols([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
    assert fit["slope"] == pytest.approx(2.0)
    assert fit["intercept"] == pytest.approx(1.0)
    assert fit["r2"] == pytest.approx(1.0)


def test_ols_rejects_identical_abscissae() -> None:
    with pytest.raises(x173.AuditError, match="distinct abscissae"):
        x173._ols([1.0, 1.0], [2.0, 3.0])


def test_span_known_value() -> None:
    assert x173._span_pct([1.0, 2.0, 3.0]) == pytest.approx(100.0)


def test_mutation_campaign_passed(campaign: list[dict]) -> None:
    assert x173._campaign_passed(campaign)
    assert len(campaign) == 4


@pytest.mark.parametrize("name", x173.MUTATION_CLASSES)
def test_x170_accepts_predeclared_mutation(name: str, campaign: list[dict]) -> None:
    row = next(item for item in campaign if item["mutation"] == name)
    assert row["x170_check_rc"] == 0
    assert row["x170_check_accepted"] is True


@pytest.mark.parametrize("name", x173.MUTATION_CLASSES)
def test_x173_rejects_predeclared_mutation(name: str, campaign: list[dict]) -> None:
    row = next(item for item in campaign if item["mutation"] == name)
    assert row["x173_strict_accepted"] is False
    assert row["x173_rejection_reason"]


def test_source_commit_mutator_changes_all_bindings(payload: dict) -> None:
    mutated = x173._mutate_source_commit(payload)
    assert mutated["source_commit"] == "b" * 40
    assert mutated["audit"]["reviewed_source_commit"] == "b" * 40
    assert all(run["source_commit"] == "b" * 40 for run in mutated["runs"])
    assert payload["source_commit"] == x173.EXPECTED_SOURCE_COMMIT


def test_configuration_mutator_rehashes_artifact(payload: dict) -> None:
    mutated = x173._mutate_artifact_configuration(payload)
    run = mutated["runs"][0]
    assert run["artifact"]["configuration"]["lattice_speed"] == 0.12
    assert run["artifact_sha256"] == x173._canonical_sha256(run["artifact"])


def test_result_area_mutator_rehashes_artifact(payload: dict) -> None:
    mutated = x173._mutate_artifact_result_reference_area(payload)
    run = mutated["runs"][0]
    assert run["artifact"]["result"]["reference_area"] == 2.0 * payload["runs"][0]["reference_area"]
    assert run["artifact_sha256"] == x173._canonical_sha256(run["artifact"])


def test_stationarity_mutator_keeps_false_flag(payload: dict) -> None:
    mutated = x173._mutate_stationarity_metrics(payload)
    stationarity = mutated["runs"][0]["stationarity"]
    assert stationarity["stationary"] is False
    assert stationarity["half_mean_drift_pct"] == 0.0
    assert stationarity["trend_pct"] == 0.0
    assert stationarity["reasons"] == []


def test_design_threshold_mutation_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["design"]["detected_max_rel_span_pct"] = 1000.0
    with pytest.raises(x173.AuditError, match="design contract drift"):
        x173.validate_semantic_binding(mutated)


def test_run_order_mutation_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["runs"][0], mutated["runs"][1] = mutated["runs"][1], mutated["runs"][0]
    with pytest.raises(x173.AuditError, match="X170 base validation failed"):
        x173.validate_semantic_binding(mutated)


def test_run_source_commit_only_mutation_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["runs"][0]["source_commit"] = "b" * 40
    with pytest.raises(x173.AuditError, match="run source commit"):
        x173.validate_semantic_binding(mutated)


def test_force_normalization_label_mutation_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["runs"][0]["ct_normalization"] = "forged"
    with pytest.raises(x173.AuditError, match="normalization label"):
        x173.validate_semantic_binding(mutated)


def test_run_reference_area_mutation_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["runs"][0]["reference_area"] *= 2.0
    with pytest.raises(x173.AuditError):
        x173.validate_semantic_binding(mutated)


def test_geometry_record_mutation_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["runs"][0]["geometry"]["gates"]["Cb"]["value"] = 0.99
    with pytest.raises(x173.AuditError, match="geometry record"):
        x173.validate_semantic_binding(mutated)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lattice_speed", 0.12),
        ("reynolds", 2000.0),
        ("resolved_reynolds", 2000.0),
        ("tau", 0.51),
        ("wall_nu", 0.002),
        ("collision_nu", 0.002),
        ("collision_kernel", "bgk"),
        ("ramp_steps", 1),
        ("warmup_steps", 1),
        ("shape_zyx", [21, 20, 40]),
        ("hull_length", 21.0),
        ("wall_law", "log"),
        ("wall_mode", "stationary"),
    ],
)
def test_raw_configuration_fields_are_bound(payload: dict, field: str, value: object) -> None:
    mutated = copy.deepcopy(payload)
    run = mutated["runs"][0]
    run["artifact"]["configuration"][field] = value
    _rehash(run)
    with pytest.raises(x173.AuditError, match="raw configuration"):
        x173.validate_semantic_binding(mutated)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reference_area", 1.0),
        ("Ct_cv", 1.0),
        ("Ct_wall_total", 1.0),
        ("Ct_fric", 1.0),
        ("observer_difference_pct", 1.0),
        ("steps_completed", 1),
        ("finite", False),
    ],
)
def test_raw_result_fields_are_bound(payload: dict, field: str, value: object) -> None:
    mutated = copy.deepcopy(payload)
    run = mutated["runs"][0]
    run["artifact"]["result"][field] = value
    _rehash(run)
    with pytest.raises(x173.AuditError, match="raw"):
        x173.validate_semantic_binding(mutated)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("half_mean_drift_pct", 0.0),
        ("trend_pct", 0.0),
        ("precondition_warmup_ge_2ftt", True),
        ("item2_split_half_le_2pct_and_trend_le_1pct", True),
        ("item3_ci95_ftt_le_1pct", True),
        ("reasons", []),
    ],
)
def test_stationarity_fields_are_recomputed(payload: dict, field: str, value: object) -> None:
    mutated = copy.deepcopy(payload)
    mutated["runs"][0]["stationarity"][field] = value
    with pytest.raises(x173.AuditError, match="stationarity record"):
        x173.validate_semantic_binding(mutated)


def test_evidence_schema_and_severity_ranking(evidence: dict) -> None:
    assert evidence["schema"] == x173.SCHEMA
    assert [row["severity"] for row in evidence["findings"]] == [
        "BLOCKING",
        "HIGH",
        "HIGH",
        "MEDIUM",
        "LOW",
    ]
    assert evidence["disposition"] == (
        "REQUEST_CHANGES_TO_OBSERVABLE_QUALIFICATION_AND_EVIDENCE_BINDING"
    )


def test_evidence_summary_is_machine_readable(evidence: dict) -> None:
    summary = evidence["summary"]
    assert summary["arms_recomputed"] == 12
    assert summary["repeat_pairs"] == 6
    assert summary["max_ct_recompute_abs_delta"] == 0.0
    assert summary["slope_sign_disagreement_count"] == 2
    assert summary["x170_mutations_accepted"] == 4
    assert summary["x173_mutations_rejected"] == 4
    assert summary["mutation_campaign_passed"] is True


def test_markdown_contains_decision_numbers_and_limitations(evidence: dict) -> None:
    text = x173.render_markdown(evidence)
    assert "16.06155309%–258.11592672%" in text
    assert "2/2" in text
    assert "4/4" not in text or "false" in text.lower()
    assert "no `<3%` accuracy statement" in text
    assert "待独立复核" in text


def test_markdown_avoids_self_approval(evidence: dict) -> None:
    text = x173.render_markdown(evidence)
    assert "验证通过" not in text
    assert "engineering-ready" not in text.lower()


def test_committed_target_hash_matches() -> None:
    assert x173._sha256_file(x173.TARGET_PATH) == x173.EXPECTED_TARGET_SHA256


def test_committed_x170_tool_hash_matches() -> None:
    assert x173._sha256_file(x173.X170_TOOL) == x173.EXPECTED_X170_TOOL_SHA256


def test_committed_evidence_is_reproducible() -> None:
    evidence = x173.check_evidence(x173.DEFAULT_OUTPUT, x173.DEFAULT_MARKDOWN)
    assert evidence["summary"]["mutation_campaign_passed"] is True


def test_mutators_do_not_mutate_original(payload: dict) -> None:
    before = copy.deepcopy(payload)
    for mutator in x173.MUTATORS.values():
        mutator(payload)
    assert payload == before


def test_recompute_comparisons_are_deterministic(payload: dict) -> None:
    assert x173.recompute_comparisons(payload) == x173.recompute_comparisons(payload)


def test_bad_source_commit_format_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["source_commit"] = "not-a-commit"
    mutated["audit"]["reviewed_source_commit"] = "not-a-commit"
    for run in mutated["runs"]:
        run["source_commit"] = "not-a-commit"
    with pytest.raises(x173.AuditError, match="source commit"):
        x173.validate_semantic_binding(mutated)


def test_nonfinite_force_history_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["runs"][0]["artifact"]["ct_time_series"][0]["ct_cv"] = math.nan
    with pytest.raises(x173.AuditError):
        x173.validate_semantic_binding(mutated)


def test_x170_base_validator_still_passes_original(payload: dict) -> None:
    x170.validate_payload(payload)
