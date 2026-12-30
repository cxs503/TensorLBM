"""Tests for the X133 independent audit of X120."""
from __future__ import annotations

import copy
import json

import pytest

from tools.suboff_accuracy import x133_x120_adversarial_audit as x

PAYLOAD = x.strict_json_load(x.TARGET_JSON)
CORRECTED = x.corrected_payload(PAYLOAD)
EVIDENCE = x.strict_json_load(x.DEFAULT_OUT)


def test_target_identity_is_frozen() -> None:
    identity = x.verify_target_identity()
    assert identity["commit"] == x.REVIEWED_COMMIT
    assert len(identity["files"]) == 4
    assert all(row["match"] for row in identity["files"])


def test_independent_reproduction_counts_and_zero_difference() -> None:
    result = x.reproduce_target(PAYLOAD)
    assert result["runs_reproduced"] == 12
    assert result["ct_samples_reproduced"] == 720
    assert result["force_samples_reproduced"] == 720
    assert result["pairwise_rows_reproduced"] == 20
    assert result["baseline_repeats_reproduced"] == 2
    assert result["synthetic_rows_reproduced"] == 5
    assert result["max_relative_or_absolute_difference"] == 0.0


@pytest.mark.parametrize("run", PAYLOAD["runs"], ids=[run["run_id"] for run in PAYLOAD["runs"]])
def test_each_run_series_is_independently_reproduced(run: dict) -> None:
    metrics = x._series_metrics(run, domain_ftt=False)
    assert metrics["C_T"] == pytest.approx(run["C_T"], rel=0.0, abs=1.0e-15)
    assert metrics["force_mean"] == pytest.approx(run["force_mean"], rel=0.0, abs=1.0e-15)
    assert metrics["force_series"] == pytest.approx(run["force_series"], rel=1.0e-14, abs=1.0e-15)
    assert metrics["ct_series_sha256"] == run["ct_series_sha256"]
    assert metrics["flow_through_steps"] == pytest.approx(run["flow_through_steps"], rel=1.0e-12)


@pytest.mark.parametrize("L", x.DEFAULT_LS)
def test_geometry_is_independently_reproduced(L: int) -> None:
    run = next(r for r in PAYLOAD["runs"] if r["L"] == L and r["variant"] == "baseline" and not r["repeat"])
    assert x.independent_geometry(L) == run["geometry"]


@pytest.mark.parametrize("row", x.independent_synthetic_probe()["rows"], ids=[row["variant"] for row in x.independent_synthetic_probe()["rows"]])
def test_synthetic_rows_are_independently_reproduced(row: dict) -> None:
    target = next(item for item in PAYLOAD["synthetic_probe"]["rows"] if item["variant"] == row["variant"])
    assert row["variant"] == target["variant"]
    assert row["max_abs_population_delta"] == pytest.approx(target["max_abs_population_delta"], rel=1.0e-12, abs=1.0e-15)
    assert row["changed_populations"] == target["changed_populations"]
    assert row["active"] is target["active"]
    assert row["contract_pass"] is target["contract_pass"]


def test_corrected_baseline_passes_strict_gate() -> None:
    result = x.strict_validate_payload(CORRECTED, x.TARGET_MD.read_text(encoding="utf-8"))
    assert result["accepted"] is True
    assert result["max_difference"] == 0.0


def test_real_x120_fails_strict_gate_on_domain_flow_through() -> None:
    with pytest.raises(x.StrictValidationError, match="flow_through_steps"):
        x.strict_validate_payload(PAYLOAD, x.TARGET_MD.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mutation", x.payload_mutations(), ids=[row["id"] for row in x.payload_mutations()])
def test_x120_accepts_predeclared_payload_mutation(mutation: dict) -> None:
    mutated = copy.deepcopy(CORRECTED)
    x._set_path(mutated, mutation["path"], mutation["value"])
    accepted, error = x._target_accepts_payload(mutated)
    assert accepted is True, error


@pytest.mark.parametrize("mutation", x.payload_mutations(), ids=[row["id"] for row in x.payload_mutations()])
def test_strict_gate_rejects_predeclared_payload_mutation(mutation: dict) -> None:
    mutated = copy.deepcopy(CORRECTED)
    x._set_path(mutated, mutation["path"], mutation["value"])
    accepted, error = x._strict_accepts_payload(mutated)
    assert accepted is False, error


def test_duplicate_key_probe_target_accepts_and_strict_rejects() -> None:
    result = x.duplicate_key_probe()
    assert result["target_accepted"] is True
    assert result["target_rc"] == 0
    assert result["strict_accepted"] is False


def test_markdown_drift_probe_target_accepts_and_strict_rejects() -> None:
    result = x.markdown_drift_probe()
    assert result["target_accepted"] is True
    assert result["target_rc"] == 0
    assert result["strict_accepted"] is False


def test_free_slip_counterexample() -> None:
    result = x.free_slip_counterexample()
    assert result["target_contract_pass"] is True
    assert result["target_reported_active"] is True
    assert result["x120_state_exact_operator_changed_populations"] == 0
    assert result["x120_state_exact_operator_max_delta_vs_x_only"] == 0.0
    assert result["strict_specular_contract_pass"] is False
    assert result["wrong_operator_mass_delta_vs_exact"] == 0.0
    assert result["wrong_operator_max_abs_difference_vs_exact"] > 0.1


def test_domain_flow_through_is_exactly_twice_x120() -> None:
    rows = x._domain_ftt_rows(PAYLOAD)
    assert [row["L"] for row in rows] == [20, 30]
    assert all(row["ratio_correct_over_x120"] == 2.0 for row in rows)
    assert all(row["classification_unchanged"] for row in rows)


def test_strict_json_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(x.StrictValidationError, match="duplicate JSON key"):
        x.strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_loader_rejects_nonstandard_constants() -> None:
    with pytest.raises(x.StrictValidationError, match="non-standard JSON"):
        x.strict_json_loads('{"a": NaN}')


def test_target_markdown_matches_renderer() -> None:
    assert x.TARGET_MD.read_text(encoding="utf-8") == x.x120.render_markdown(PAYLOAD)


def test_checked_in_audit_evidence_is_consistent() -> None:
    assert EVIDENCE["target_false_accepts"] == 18
    assert EVIDENCE["strict_rejections"] == 18
    assert EVIDENCE["hypothesis_supported"] is True
    assert EVIDENCE["real_x120_strict_check"]["accepted"] is False
    assert EVIDENCE["corrected_baseline_strict_check"]["accepted"] is True
    assert EVIDENCE["resource"]["remote_node_hours"] == 0.0
    assert EVIDENCE["resource"]["gpu_hours"] == 0.0


def test_checked_in_markdown_matches_renderer() -> None:
    assert x.DEFAULT_MD.read_text(encoding="utf-8") == x.render_markdown(EVIDENCE)


def test_findings_are_severity_ranked_and_actionable() -> None:
    findings = EVIDENCE["findings"]
    assert len(findings) == 6
    assert all(finding["severity"] in {"high_blocking", "medium_blocking"} for finding in findings)
    assert all(finding["evidence"] and finding["remediation"] for finding in findings)
    assert EVIDENCE["disposition"] == "REQUEST_CHANGES"


def test_no_remote_or_physical_accuracy_claim() -> None:
    assert EVIDENCE["scope"]["remote_jobs"] == 0
    assert EVIDENCE["scope"]["gpu_jobs"] == 0
    assert EVIDENCE["scope"]["solver_steps"] == 0
    assert "No archived C_T is claimed stationary or experimentally accurate." in EVIDENCE["overstated_claims_avoided"]
