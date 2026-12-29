from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest
import torch

from tensorlbm.control_volume_force import observe_control_volume_force
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools.suboff_accuracy import x109_control_volume_force_audit as audit


@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit.run_audit()


def test_d3q19_reference_ordering_is_explicit() -> None:
    velocities = audit._velocities(19)
    assert velocities[8] == (-1, -1, 0)
    assert velocities[9] == (1, -1, 0)
    assert velocities[10] == (-1, 1, 0)
    assert velocities[12] == (-1, 0, -1)
    assert velocities[13] == (1, 0, -1)
    assert velocities[14] == (-1, 0, 1)


def test_scalar_reference_single_population_crossing() -> None:
    shape = (8, 9, 11)
    cv = audit._box_mask(shape, (2, 8, 2, 7, 2, 6))
    f = torch.zeros((19, *shape), dtype=torch.float64)
    f[1, 3, 4, 1] = 0.2
    reference = audit.scalar_force_reference(f, f, f, cv)
    assert reference["momentum_import"] == [0.2, 0.0, 0.0]
    assert reference["fluid_momentum_change"] == [0.0, 0.0, 0.0]
    assert reference["force_on_body"] == [0.2, 0.0, 0.0]


def test_scalar_reference_internal_source_sign() -> None:
    shape = (8, 9, 11)
    cv = audit._box_mask(shape, (2, 8, 2, 7, 2, 6))
    old = torch.zeros((19, *shape), dtype=torch.float64)
    new = old.clone()
    new[1, 3, 4, 5] += 0.0125
    new[2, 3, 4, 5] -= 0.0125
    reference = audit.scalar_force_reference(old, new, old, cv)
    assert reference["momentum_import"] == [0.0, 0.0, 0.0]
    assert reference["fluid_momentum_change"] == [0.025, 0.0, 0.0]
    assert reference["force_on_body"] == [-0.025, 0.0, 0.0]


def test_valid_matrix_covers_required_factorial(evidence: dict) -> None:
    summary = evidence["valid_matrix"]["summary"]
    assert summary["n_cases"] == 128
    assert summary["n_pass"] == 128
    assert summary["n_ledger_pass"] == 128
    assert summary["max_abs_error_float64"] <= 1.0e-12
    assert summary["max_abs_error_float32"] <= 1.0e-6
    assert summary["max_ledger_residual"] == 0.0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_valid_matrix_dtype_coverage(evidence: dict, dtype: str) -> None:
    rows = [row for row in evidence["valid_matrix"]["rows"] if row["dtype"] == dtype]
    assert len(rows) == 64
    assert {row["q"] for row in rows} == {19, 27}
    assert len({tuple(row["periodic_axes"]) for row in rows}) == 8


def test_streaming_ledger_closes_all_cases(evidence: dict) -> None:
    summary = evidence["streaming_ledger"]["summary"]
    assert summary["n_cases"] == 64
    assert summary["n_pass"] == 64
    assert summary["max_abs_force_float64"] <= 1.0e-12
    assert summary["max_abs_force_float32"] <= 1.0e-6


def test_contract_probe_summary(evidence: dict) -> None:
    summary = evidence["contract_probes"]["summary"]
    assert summary["n_probes"] == 32
    assert summary["n_expectation_met"] == 32
    assert summary["n_rejected"] == 14
    assert summary["n_accepted"] == 18
    assert summary["n_contract_gaps"] == 13


@pytest.mark.parametrize(
    "row",
    audit.run_contract_probes()["rows"],
    ids=lambda row: row["name"],
)
def test_each_contract_probe_matches_predeclared_outcome(row: dict) -> None:
    assert row["observed_outcome"] == row["expected_outcome"]
    assert row["expectation_met"] is True
    if row["contract_gap"]:
        assert row["observed_outcome"] == "accepted"


def test_nonfinite_probe_is_accepted_and_nonfinite(evidence: dict) -> None:
    row = next(item for item in evidence["contract_probes"]["rows"] if item["name"] == "old_nan")
    assert row["observed_outcome"] == "accepted"
    assert row["finite"] is False
    assert row["contract_gap"] is True


def test_mixed_dtype_probe_is_accepted(evidence: dict) -> None:
    row = next(item for item in evidence["contract_probes"]["rows"] if item["name"] == "new_dtype_mismatch")
    assert row["observed_outcome"] == "accepted"
    assert row["contract_gap"] is True


def test_archived_suboff_ledger_binding(evidence: dict) -> None:
    summary = evidence["archived_suboff_binding"]["summary"]
    assert summary["n_runs"] == 4
    assert summary["n_ledger_pass"] == 4
    assert summary["max_abs_ledger_residual"] <= 1.0e-12
    assert summary["n_artifact_mean_match"] == 0


def test_archived_suboff_rows_are_complete(evidence: dict) -> None:
    rows = evidence["archived_suboff_binding"]["rows"]
    assert {row["run_id"] for row in rows} == {"S0-A1", "S0-A1-G0", "S0-A3", "S0-A5"}
    assert all(row["n_samples"] == 1200 for row in rows)
    assert all(math.isfinite(row["artifact_minus_series_mean"]) for row in rows)


def test_top_level_summary_is_consistent(evidence: dict) -> None:
    summary = evidence["summary"]
    assert summary["valid_cases"] == 128
    assert summary["valid_pass"] == 128
    assert summary["streaming_cases"] == 64
    assert summary["streaming_pass"] == 64
    assert summary["contract_probes"] == 32
    assert summary["contract_gaps"] == 13
    assert summary["archived_runs"] == 4
    assert summary["archived_ledger_pass"] == 4


def test_markdown_contains_raw_result_numbers(evidence: dict) -> None:
    markdown = audit.render_markdown(evidence)
    assert "128/128 passed" in markdown
    assert "64/64 passed" in markdown
    assert "13 accepted inputs" in markdown
    assert "4/4 archived runs" in markdown


def test_production_and_reference_agree_on_random_d3q27_case() -> None:
    shape = (5, 6, 7)
    cv = audit._box_mask(shape, (1, 5, 1, 4, 1, 3))
    old, new, post = audit._random_populations(27, shape, torch.float64, seed=109777)
    result = observe_control_volume_force(old, new, post, cv)
    reference = audit.scalar_force_reference(old, new, post, cv)
    assert audit._max_abs_error(audit._tensor_values(result), reference) <= 1.0e-12


def test_evidence_json_is_present_and_valid() -> None:
    path = pathlib.Path("docs/suboff_accuracy/X109_control_volume_force_audit.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == audit.SCHEMA
    assert data["summary"]["valid_all_pass"] is True
    assert data["summary"]["streaming_all_pass"] is True
