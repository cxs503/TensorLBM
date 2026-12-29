"""Tests for the X107 independent audit of the X100 corrected CI95."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x107_x100_ci95_audit.py"
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X107_x100_ci95_audit.json"
MARKDOWN_PATH = ROOT / "docs/suboff_accuracy/X107_x100_ci95_audit.md"

spec = importlib.util.spec_from_file_location("x107_under_test", TOOL_PATH)
x107 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(x107)


@pytest.fixture(scope="session")
def evidence() -> dict:
    return json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def gate():
    return x107.load_gate()


def test_schema_scope_and_no_solver_claim(evidence) -> None:
    assert evidence["schema"] == x107.SCHEMA
    assert evidence["lane"] == "X107"
    assert evidence["scope"]["solver_steps"] == 0
    assert evidence["scope"]["remote_jobs"] == 0
    assert evidence["scope"]["physical_C_T_claim"] is False


def test_source_hashes_match_repository(evidence) -> None:
    for source in evidence["sources"].values():
        assert x107.file_sha256(ROOT / source["path"]) == source["sha256"]


def test_baseline_reproduces_all_x100_cells_exactly(evidence) -> None:
    comparison = evidence["baseline_comparison"]
    assert comparison["n_cells"] == 15
    assert comparison["n_exact"] == 15
    assert comparison["max_abs_diff"] == 0.0
    assert all(cell["all_exact"] for cell in comparison["cells"])


def test_baseline_rows_have_expected_keys(evidence) -> None:
    required = {
        "coverage_naive_ci95",
        "coverage_corrected_ci95",
        "coverage_corrected_given_raw_ge9",
        "coverage_corrected_given_bc_ge9",
        "effective_blocks_theory",
        "row_sha256",
    }
    assert all(required <= set(row) for row in evidence["baseline"])


def test_archive_replay_matches_x100_and_x59(evidence) -> None:
    archive = evidence["archive"]
    assert archive["n_runs"] == 4
    assert archive["n_x100_agreements"] == 4
    assert archive["n_x59_agreements"] == 4
    assert archive["max_abs_diff"] == 0.0
    assert archive["n_stationary"] == 0


def test_archive_rows_are_hash_bound(evidence) -> None:
    for row in evidence["archive"]["runs"]:
        assert x107.file_sha256(ROOT / row["source_path"]) == row["source_sha256"]


def test_extended_grid_is_complete(evidence) -> None:
    expected = {(n, phi) for n in x107.EXT_N for phi in x107.EXT_PHI}
    assert {(r["n_blocks"], r["phi"]) for r in evidence["extended"]} == expected
    assert len(evidence["extended"]) == 24


def test_extended_grid_has_three_seed_rows_per_cell(evidence) -> None:
    assert len(evidence["extended_seed_rows"]) == 72
    for n in x107.EXT_N:
        for phi in x107.EXT_PHI:
            rows = [r for r in evidence["extended_seed_rows"] if r["n_blocks"] == n and r["phi"] == phi]
            assert sorted(r["replicate"] for r in rows) == [0, 1, 2]
            assert len({r["seed"] for r in rows}) == 3


def test_extended_aggregate_counts_are_consistent(evidence) -> None:
    for cell in evidence["extended"]:
        assert cell["replicates"] == 3
        assert cell["trials"] == 3 * x107.EXT_TRIALS
        assert 0.0 <= cell["coverage_corrected_ci95"] <= 1.0
        assert 0.0 <= cell["selected_raw_ge9_fraction"] <= 1.0
        assert 0.0 <= cell["selected_bc_ge9_fraction"] <= 1.0


def test_oracle_cells_retain_unconditional_coverage(evidence) -> None:
    oracle = [r for r in evidence["extended"] if r["true_neff_ge9"]]
    assert len(oracle) == 13
    assert min(r["coverage_corrected_ci95"] for r in oracle) >= 0.90
    assert evidence["summary"]["oracle_min_corrected_coverage"] == 0.9185


def test_raw_estimated_gate_has_one_failure(evidence) -> None:
    failures = evidence["summary"]["raw_failure_cells"]
    assert failures == [{"n_blocks": 64, "phi": 0.75, "coverage": 0.8862593003007757}]


def test_bc_estimated_gate_has_three_failures(evidence) -> None:
    failures = evidence["summary"]["bc_failure_cells"]
    assert [(r["n_blocks"], r["phi"]) for r in failures] == [(16, 0.25), (32, 0.5), (64, 0.75)]
    assert all(r["coverage"] < 0.90 for r in failures)


def test_gating_deficits_match_summary(evidence) -> None:
    assert evidence["summary"]["max_raw_gating_deficit"] == pytest.approx(0.03224069969922427)
    assert evidence["summary"]["max_bc_gating_deficit"] == pytest.approx(0.06792137508509188)


def test_x100_own_grid_contains_bc_gate_failure(evidence) -> None:
    row = next(r for r in evidence["baseline"] if r["n_blocks"] == 16 and r["phi"] == 0.25)
    assert row["effective_blocks_theory"] >= 9.0
    assert row["coverage_corrected_ci95"] >= 0.91
    assert row["coverage_corrected_given_bc_ge9"] < 0.90


def test_x100_own_grid_contains_second_bc_gate_failure(evidence) -> None:
    row = next(r for r in evidence["baseline"] if r["n_blocks"] == 32 and r["phi"] == 0.5)
    assert row["effective_blocks_theory"] >= 9.0
    assert row["coverage_corrected_ci95"] >= 0.91
    assert row["coverage_corrected_given_bc_ge9"] < 0.90


def test_negative_phi_control_is_conservative(evidence) -> None:
    rows = [r for r in evidence["extended"] if r["phi"] == -0.5]
    assert all(r["coverage_corrected_ci95"] > 0.99 for r in rows)


def test_high_phi_selection_is_not_degenerate(evidence) -> None:
    row = next(r for r in evidence["extended"] if r["n_blocks"] == 64 and r["phi"] == 0.75)
    assert 0.0 < row["selected_raw_ge9_fraction"] < 1.0
    assert 0.0 < row["selected_bc_ge9_fraction"] < 1.0


def test_cell_is_deterministic(gate) -> None:
    first = x107.coverage_cell(gate, 16, 0.25, 123456, 800)
    second = x107.coverage_cell(gate, 16, 0.25, 123456, 800)
    assert first == second


def test_different_seed_changes_cell(gate) -> None:
    first = x107.coverage_cell(gate, 16, 0.25, 123456, 800)
    second = x107.coverage_cell(gate, 16, 0.25, 123457, 800)
    assert first["coverage_corrected_ci95"] != second["coverage_corrected_ci95"]


@pytest.mark.parametrize("args", [(0, 8, 0.5, 0.01), (10, 1, 0.5, 0.01), (10, 8, 1.0, 0.01), (10, 8, float("nan"), 0.01), (10, 8, 0.5, -0.01)])
def test_invalid_simulation_arguments_are_rejected(args) -> None:
    with pytest.raises(ValueError):
        x107.simulate_ar1(1, *args)


def test_ar1_generator_recovers_requested_autocorrelation() -> None:
    means = x107.simulate_ar1(77, 4000, 64, 0.5)
    centred = means - means.mean(axis=1, keepdims=True)
    rho = float(np.mean((centred[:, :-1] * centred[:, 1:]).sum(axis=1) / (centred * centred).sum(axis=1)))
    assert abs(rho - 0.5) < 0.08


def test_tool_does_not_import_x100() -> None:
    source = TOOL_PATH.read_text(encoding="utf-8")
    assert "import x100" not in source
    assert "from x100" not in source
    assert "x100_stationarity_calibration import" not in source


def test_validator_accepts_committed_evidence(evidence) -> None:
    assert x107.validate_payload(evidence) == []


def test_deep_check_recomputes_all_evidence(evidence) -> None:
    assert x107.deep_check(evidence) == []


def test_markdown_contains_key_numbers(evidence) -> None:
    text = MARKDOWN_PATH.read_text(encoding="utf-8")
    assert "15/15" in text
    assert "4/4" in text
    assert "0.067921" in text
    assert "0.032241" in text
    assert "0.886259" in text
    assert "0.850579" in text


def test_prereg_snapshot_is_hash_bound(evidence) -> None:
    snapshot = evidence["prereg_snapshot"]
    assert snapshot is not None
    assert x107.sha256_bytes(x107.canonical_bytes(snapshot)) == evidence["prereg_snapshot_sha256"]
    assert snapshot["hypothesis"]


def test_verdict_is_request_changes(evidence) -> None:
    assert evidence["verdict"]["baseline_reproduced"] is True
    assert evidence["verdict"]["archive_reproduced"] is True
    assert evidence["verdict"]["oracle_claim_holds"] is True
    assert evidence["verdict"]["estimated_gate_claim_holds"] is False
    assert evidence["verdict"]["disposition"].startswith("request_changes")


def _mutate_schema(d):
    d["schema"] = "broken"


def _mutate_lane(d):
    d["lane"] = "X100"


def _mutate_source_hash(d):
    d["sources"]["x100_tool"]["sha256"] = "0" * 64


def _mutate_baseline_coverage(d):
    d["baseline"][0]["coverage_corrected_ci95"] += 0.01


def _mutate_baseline_seed(d):
    d["baseline"][0]["seed"] += 1


def _mutate_extended_phi(d):
    d["extended"][0]["phi"] = 0.123


def _mutate_extended_trials(d):
    d["extended"][0]["trials"] += 1


def _mutate_extended_coverage(d):
    d["extended"][0]["coverage_corrected_ci95"] = 0.0


def _mutate_selected_count(d):
    d["extended_seed_rows"][0]["selected_raw_ge9_count"] += 1


def _mutate_summary_failure_count(d):
    d["summary"]["bc_estimated_gate_failure_cells"] = 0


def _mutate_disposition(d):
    d["verdict"]["disposition"] = "approve"


def _mutate_archive_agreement(d):
    d["archive"]["n_x100_agreements"] = 3


def _mutate_remove_row(d):
    d["baseline"].pop()


def _mutate_duplicate_row(d):
    d["extended_seed_rows"].append(copy.deepcopy(d["extended_seed_rows"][0]))


def _mutate_nonfinite(d):
    d["summary"]["oracle_min_corrected_coverage"] = float("nan")


def _mutate_prereg(d):
    d["prereg_snapshot"]["hypothesis"] = "tampered"


MUTATIONS = [
    ("schema", _mutate_schema),
    ("lane", _mutate_lane),
    ("source_hash", _mutate_source_hash),
    ("baseline_coverage", _mutate_baseline_coverage),
    ("baseline_seed", _mutate_baseline_seed),
    ("extended_phi", _mutate_extended_phi),
    ("extended_trials", _mutate_extended_trials),
    ("extended_coverage", _mutate_extended_coverage),
    ("selected_count", _mutate_selected_count),
    ("summary_failure_count", _mutate_summary_failure_count),
    ("disposition", _mutate_disposition),
    ("archive_agreement", _mutate_archive_agreement),
    ("remove_row", _mutate_remove_row),
    ("duplicate_row", _mutate_duplicate_row),
    ("nonfinite", _mutate_nonfinite),
    ("prereg", _mutate_prereg),
]


@pytest.mark.parametrize("name,mutator", MUTATIONS, ids=[name for name, _ in MUTATIONS])
def test_evidence_mutations_are_rejected(evidence, name, mutator) -> None:
    mutated = copy.deepcopy(evidence)
    mutator(mutated)
    assert x107.validate_payload(mutated), name


def _reseal(d):
    d["evidence_core_sha256"] = x107.sha256_bytes(x107.canonical_bytes({k: v for k, v in d.items() if k != "evidence_core_sha256"}))


def test_resealed_summary_count_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["summary"]["baseline_cells"] = 14
    _reseal(mutated)
    assert "baseline count mismatch" in x107.validate_payload(mutated)


def test_resealed_disposition_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["verdict"]["disposition"] = "approve"
    _reseal(mutated)
    assert "disposition mismatch" in x107.validate_payload(mutated)


def test_resealed_source_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["sources"]["x59_gate"]["sha256"] = "0" * 64
    _reseal(mutated)
    assert any("source hash mismatch" in e for e in x107.validate_payload(mutated))


def test_resealed_row_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["baseline"][0]["coverage_corrected_ci95"] += 0.01
    _reseal(mutated)
    assert any("row hash mismatch" in e for e in x107.validate_payload(mutated))


def test_resealed_prereg_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["prereg_snapshot"]["hypothesis"] = "tampered"
    _reseal(mutated)
    assert "prereg snapshot hash mismatch" in x107.validate_payload(mutated)


def test_resealed_nonfinite_mutation_is_rejected(evidence) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["summary"]["oracle_min_corrected_coverage"] = math.inf
    _reseal(mutated)
    assert "nonfinite value" in x107.validate_payload(mutated)
