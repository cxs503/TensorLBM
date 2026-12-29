"""Tests for the X114 X10 normalization and stationarity audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location(
    "x114_test_module", HERE / "x114_x10_normalization_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
EVIDENCE_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X114_x10_normalization_audit.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit.load_json_strict(EVIDENCE_PATH)


def test_committed_evidence_passes_full_replay(evidence: dict) -> None:
    assert audit.validate_evidence(evidence) == []


def test_six_runs_and_all_not_stationary(evidence: dict) -> None:
    assert evidence["summary"]["n_runs"] == 6
    assert evidence["summary"]["n_stationary"] == 0
    assert evidence["summary"]["n_not_stationary"] == 6
    assert all(run["stationarity"]["stationary"] is False for run in evidence["runs"])
    assert all(run["stationarity"]["n_complete_ftt_blocks"] == 0 for run in evidence["runs"])
    assert all(run["stationarity"]["ci95_pct_ftt_blocks"] is None for run in evidence["runs"])


def test_no_valid_or_physical_ct_claim(evidence: dict) -> None:
    assert evidence["scope"]["physical_accuracy_claim"] is False
    assert evidence["scope"]["valid_ct_claim"] is False
    assert evidence["summary"]["all_valid_ct_claims_false"] is True
    assert all(run["valid_ct_claim"] is False for run in evidence["runs"])


def test_tail_sampler_has_four_samples_for_audit_runs(evidence: dict) -> None:
    assert all(run["solver"]["n_logged_samples"] == 40 for run in evidence["runs"])
    assert all(run["solver"]["tail_samples"] == 4 for run in evidence["runs"])


def test_x10_report_sampler_probe_has_one_tail_sample(evidence: dict) -> None:
    probe = evidence["sampler_probe"]["x10_report_smoke"]
    assert probe["logged_steps"] == [1, 10, 20, 30, 40, 50]
    assert probe["n_logged_samples"] == 6
    assert probe["tail_samples"] == 1


@pytest.mark.parametrize("length", [40.0, 60.0])
@pytest.mark.parametrize("u_in,rho0", [(0.06, 1.0), (0.03, 1.0), (0.06, 2.0)])
def test_x10_bias_is_dynamic_pressure_times_length_squared(
    length: float, u_in: float, rho0: float
) -> None:
    result = audit.coefficient_audit(
        0.1,
        length=length,
        r_over_l=1.0 / 17.14,
        u_in=u_in,
        rho0=rho0,
        area_ratio=audit.X10.ANALYTICAL_AREA_RATIO,
    )
    expected = 0.5 * rho0 * u_in * u_in * length * length
    assert result["x10_over_correct_analytic"] == pytest.approx(expected, rel=1e-14)
    assert result["x10_over_correct_pidl"] == pytest.approx(expected, rel=1e-14)
    assert result["analytic_ratio_rel_error"] < 1e-14
    assert result["pidl_ratio_rel_error"] < 1e-14


def test_production_pidl_helper_matches_independent_formula() -> None:
    result = audit.coefficient_audit(
        0.1,
        length=40.0,
        r_over_l=1.0 / 17.14,
        u_in=0.06,
        rho0=1.0,
        area_ratio=audit.X10.ANALYTICAL_AREA_RATIO,
    )
    assert result["production_pidl_rel_error"] == 0.0
    assert result["production_cd_pidl"] == result["correct_ct_pidl"]


def test_area_ratio_recomputed_from_cad(evidence: dict) -> None:
    geometry = evidence["geometry"]
    assert geometry["area_ratio_rel_error"] < 1e-9
    assert geometry["analytic_area_ratio_recomputed"] == pytest.approx(
        audit.X10.ANALYTICAL_AREA_RATIO, rel=1e-9
    )


def test_source_hashes_match_reviewed_files(evidence: dict) -> None:
    assert evidence["sources"] == audit.source_hashes()


def test_prereg_snapshot_is_bound(evidence: dict) -> None:
    expected = audit.load_json_strict(audit.PREREG_SNAPSHOT)
    assert evidence["prereg"]["object"] == expected
    assert evidence["prereg"]["canonical_sha256"] == audit.canonical_sha256(expected)
    assert len(expected["updates"]) >= 2


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_predeclared_mutation_is_rejected(evidence: dict, name: str) -> None:
    mutated = audit.apply_mutation(evidence, name)
    errors = audit.validate_evidence(mutated)
    assert errors, f"mutation {name} was accepted"


def test_mutation_campaign_is_complete(evidence: dict) -> None:
    campaign = evidence["mutation_campaign"]
    assert len(campaign) == 25
    assert all(item["rejected"] for item in campaign)
    assert all(item["error_count"] >= 1 for item in campaign)


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.load_json_strict(path)


def test_strict_json_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.load_json_strict(path)


def test_validator_rejects_nonfinite_tree_without_crashing(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["runs"][0]["force_history"][0]["fx"] = float("inf")
    errors = audit.validate_evidence(mutated)
    assert any("non-finite" in item for item in errors)


def test_markdown_contains_key_numbers() -> None:
    text = (REPO_ROOT / "docs" / "suboff_accuracy" / "X114_x10_normalization_audit.md").read_text(
        encoding="utf-8"
    )
    assert "2.88" in text
    assert "6.48" in text
    assert "25/25" in text
    assert "not stationary" in text
