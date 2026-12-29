"""Tests for the X112 split-sample CI95 gate and its honest negative result."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x112_split_sample_ci95.py"
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X112_split_sample_ci95.json"
MARKDOWN_PATH = ROOT / "docs/suboff_accuracy/X112_split_sample_ci95.md"
PREREG_PATH = ROOT / "docs/suboff_accuracy/X112_prereg.json"

spec = importlib.util.spec_from_file_location("x112_under_test", TOOL_PATH)
x112 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(x112)


@pytest.fixture(scope="session")
def evidence() -> dict:
    return json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def gate():
    return x112.load_gate()


def _reseal(payload: dict) -> None:
    payload["evidence_core_sha256"] = x112.sha256_bytes(
        x112.canonical_bytes({k: v for k, v in payload.items() if k != "evidence_core_sha256"})
    )


def _reseal_row(row: dict) -> None:
    row["row_sha256"] = x112.row_hash(row)


def test_schema_scope_and_no_solver_claim(evidence) -> None:
    assert evidence["schema"] == x112.SCHEMA
    assert evidence["lane"] == "X112"
    assert evidence["scope"]["solver_steps"] == 0
    assert evidence["scope"]["remote_jobs"] == 0
    assert evidence["scope"]["physical_C_T_claim"] is False


def test_source_hashes_match_repository(evidence) -> None:
    for source in evidence["sources"].values():
        assert x112.file_sha256(ROOT / source["path"]) == source["sha256"]


def test_prereg_snapshot_is_hash_bound(evidence) -> None:
    snapshot = evidence["prereg_snapshot"]
    assert snapshot == json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    assert x112.sha256_bytes(x112.canonical_bytes(snapshot)) == evidence["prereg_snapshot_sha256"]
    assert snapshot["hypothesis"]
    assert snapshot["falsification_condition"]


def test_baseline_reproduces_all_x107_cells_exactly(evidence) -> None:
    comparison = evidence["baseline_comparison"]
    assert comparison["n_cells"] == 24
    assert comparison["n_reproduced"] == 24
    assert comparison["max_abs_diff"] == 0.0
    assert all(cell["all_within_tolerance"] for cell in comparison["cells"])


def test_registered_grid_has_six_oracle_cells(evidence) -> None:
    assert evidence["summary"]["oracle_cells"] == 6
    assert sum(row["true_neff_ge9"] for row in evidence["stationary"]) == 6


def test_honest_result_has_three_coverage_failures(evidence) -> None:
    assert evidence["summary"]["oracle_coverage_failure_cells"] == 3
    assert evidence["summary"]["oracle_min_split_coverage"] == pytest.approx(0.8604876299749014)
    assert evidence["verdict"]["oracle_coverage_holds"] is False
    assert evidence["verdict"]["disposition"] == "request_changes"


def test_selection_deficit_is_small_despite_interval_undercoverage(evidence) -> None:
    assert evidence["summary"]["max_abs_split_selection_deficit"] <= x112.DEFICIT_GATE
    assert evidence["summary"]["max_abs_split_selection_deficit"] == pytest.approx(0.0019676953110334683)
    assert evidence["verdict"]["selection_deficit_holds"] is True


def test_x107_failure_cells_are_ineligible_after_split(evidence) -> None:
    assert evidence["summary"]["x107_failure_cells"] == 0
    assert evidence["summary"]["x107_failure_cells_restored"] == 0
    lookup = {(r["n_blocks"], r["phi"]): r for r in evidence["stationary"]}
    for key in ((16, 0.25), (32, 0.5), (64, 0.75)):
        assert lookup[key]["true_neff_ge9"] is False


def test_drift_guard_passes(evidence) -> None:
    assert evidence["summary"]["drift8_acceptance_failure_cells"] == 0
    assert evidence["summary"]["drift8_max_acceptance"] <= x112.DRIFT_ACCEPTANCE_GATE
    assert evidence["verdict"]["drift_rejection_holds"] is True


def test_markdown_contains_key_numbers(evidence) -> None:
    text = MARKDOWN_PATH.read_text(encoding="utf-8")
    assert "24/24" in text
    assert "0.860488" in text
    assert "0.001968" in text
    assert "0.000125" in text
    assert "request_changes" in text


def test_validator_accepts_committed_evidence(evidence) -> None:
    assert x112.validate_payload(evidence) == []


def test_deep_check_recomputes_all_evidence(evidence) -> None:
    assert x112.deep_check(evidence) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trials": 0, "n": 16, "phi": 0.5, "sigma_rel": 0.01},
        {"trials": 10, "n": 1, "phi": 0.5, "sigma_rel": 0.01},
        {"trials": 10, "n": 16, "phi": 1.0, "sigma_rel": 0.01},
        {"trials": 10, "n": 16, "phi": 0.5, "sigma_rel": -0.1},
        {"trials": 10, "n": 16, "phi": 0.5, "sigma_rel": 0.01, "drift_pct": math.nan},
    ],
)
def test_invalid_simulation_arguments_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        x112.simulate_ar1(1, **kwargs)


def test_ar1_generator_recovers_requested_autocorrelation(gate) -> None:
    means = x112.simulate_ar1(77, 4000, 64, 0.5)
    rho = x112.lag1_autocorrelation(means)
    assert abs(float(np.mean(rho)) - 0.5) < 0.08


@pytest.mark.parametrize("n,expected", [(12, (4, 8)), (16, (4, 12)), (32, (8, 24)), (64, (16, 48))])
def test_split_sizes(n, expected) -> None:
    assert x112.split_sizes(n) == expected


def test_too_short_split_is_rejected() -> None:
    with pytest.raises(ValueError):
        x112.split_sizes(11)


def test_hac_variance_matches_manual_bartlett_calculation() -> None:
    values = np.array([[1.0, 2.0, 4.0, 3.0, 5.0]], dtype=np.float64)
    bandwidth = 2
    centred = values - values.mean(axis=1, keepdims=True)
    m = values.shape[1]
    expected = float((centred * centred).sum() / m)
    for lag in range(1, bandwidth + 1):
        gamma = float((centred[:, :-lag] * centred[:, lag:]).sum() / m)
        expected += 2.0 * (1.0 - lag / (bandwidth + 1.0)) * gamma
    assert float(x112.hac_variance(values, bandwidth)[0]) == pytest.approx(expected, rel=0.0, abs=1.0e-15)


@pytest.mark.parametrize("bandwidth", [0, 5, -1])
def test_invalid_hac_bandwidth_is_rejected(bandwidth) -> None:
    with pytest.raises(ValueError):
        x112.hac_variance(np.ones((2, 5)), bandwidth)


def test_constant_series_is_stationary() -> None:
    result = x112.assess_split_sample_blocks([1.0] * 32)
    assert result["stationary"] is True
    assert result["ci95_pct"] == 0.0
    assert result["reasons"] == []


def test_linear_drift_is_rejected() -> None:
    values = [1.0 + 0.002 * index for index in range(32)]
    result = x112.assess_split_sample_blocks(values)
    assert result["stationary"] is False
    assert "trend_exceeds_threshold" in result["reasons"]


@pytest.mark.parametrize(
    "values",
    [
        [1.0] * 11,
        [1.0, math.nan] * 16,
        [1.0, math.inf] * 16,
        [1.0, 0.0] * 16,
        [1.0, -1.0] * 16,
        np.ones((16, 2)),
    ],
)
def test_invalid_block_series_are_rejected(values) -> None:
    with pytest.raises(ValueError):
        x112.assess_split_sample_blocks(values)


def test_split_metrics_are_deterministic(gate) -> None:
    means = x112.simulate_ar1(1234, 256, 32, 0.5)
    assert x112.split_sample_metrics(means, gate) == x112.split_sample_metrics(means, gate)


def test_split_metrics_use_disjoint_segments(gate) -> None:
    means = x112.simulate_ar1(1234, 256, 32, 0.5)
    metrics = x112.split_sample_metrics(means, gate)
    assert metrics["n_calibration_blocks"] == 8
    assert metrics["n_evaluation_blocks"] == 24
    assert metrics["hac_bandwidth"] == 2


def _mutate_schema(d):
    d["schema"] = "broken"


def _mutate_lane(d):
    d["lane"] = "X107"


def _mutate_source_hash(d):
    d["sources"]["x107_evidence"]["sha256"] = "0" * 64


def _mutate_baseline_count(d):
    d["summary"]["baseline_cells"] = 14


def _mutate_oracle_count(d):
    d["summary"]["oracle_cells"] = 99


def _mutate_summary_coverage(d):
    d["summary"]["oracle_min_split_coverage"] = 0.99


def _mutate_disposition(d):
    d["verdict"]["disposition"] = "approve"


def _mutate_verdict_boolean(d):
    d["verdict"]["oracle_coverage_holds"] = True


def _mutate_prereg(d):
    d["prereg_snapshot"]["hypothesis"] = "tampered"


def _mutate_nonfinite(d):
    d["summary"]["oracle_min_split_coverage"] = math.nan


def _mutate_remove_row(d):
    d["stationary_seed_rows"].pop()


def _mutate_duplicate_row(d):
    d["stationary_seed_rows"].append(copy.deepcopy(d["stationary_seed_rows"][0]))


def _mutate_selected_count(d):
    d["stationary"][0]["split_selected_count"] += 1


MUTATIONS = [
    ("schema", _mutate_schema),
    ("lane", _mutate_lane),
    ("source_hash", _mutate_source_hash),
    ("baseline_count", _mutate_baseline_count),
    ("oracle_count", _mutate_oracle_count),
    ("summary_coverage", _mutate_summary_coverage),
    ("disposition", _mutate_disposition),
    ("verdict_boolean", _mutate_verdict_boolean),
    ("prereg", _mutate_prereg),
    ("nonfinite", _mutate_nonfinite),
    ("remove_row", _mutate_remove_row),
    ("duplicate_row", _mutate_duplicate_row),
    ("selected_count", _mutate_selected_count),
]


@pytest.mark.parametrize("name,mutator", MUTATIONS, ids=[name for name, _ in MUTATIONS])
def test_direct_evidence_mutations_are_rejected(evidence, name, mutator) -> None:
    mutated = copy.deepcopy(evidence)
    mutator(mutated)
    assert x112.validate_payload(mutated), name


def test_resealed_summary_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["summary"]["baseline_cells"] = 14
    _reseal(mutated)
    assert "baseline count mismatch" in x112.validate_payload(mutated)


def test_resealed_oracle_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["summary"]["oracle_cells"] = 99
    _reseal(mutated)
    assert "oracle count mismatch" in x112.validate_payload(mutated)


def test_resealed_source_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["sources"]["x107_evidence"]["sha256"] = "0" * 64
    _reseal(mutated)
    assert any("source hash mismatch" in error for error in x112.validate_payload(mutated))


def test_resealed_row_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["stationary_seed_rows"][0]["trials"] += 1
    _reseal_row(mutated["stationary_seed_rows"][0])
    _reseal(mutated)
    assert x112.validate_payload(mutated) == []
    assert "stationary seed rows do not reproduce" in x112.deep_check(mutated)


def test_resealed_prereg_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["prereg_snapshot"]["hypothesis"] = "tampered"
    _reseal(mutated)
    assert "prereg snapshot hash mismatch" in x112.validate_payload(mutated)


def test_resealed_disposition_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["verdict"]["disposition"] = "approve"
    _reseal(mutated)
    assert "disposition mismatch" in x112.validate_payload(mutated)


def test_selftest_cli_returns_zero(capsys) -> None:
    assert x112.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero(capsys) -> None:
    assert x112.main(["--check"]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
