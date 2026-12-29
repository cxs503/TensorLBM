from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = Path(__file__).with_name("x115_sensitivity_admissibility.py")
SPEC = importlib.util.spec_from_file_location("x115_under_test", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError("cannot load X115 module")
x115 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x115)


@pytest.fixture(scope="module")
def source():
    return x115.load_source()


@pytest.fixture(scope="module")
def assessed(source):
    return x115.assess_source(source)


@pytest.fixture(scope="module")
def evidence():
    return json.loads(x115.DEFAULT_OUT.read_text(encoding="utf-8"))


def test_baseline_has_100_runs_and_126_elasticities(assessed):
    assert len(assessed["runs"]) == 100
    assert len(assessed["elasticities"]) == 126
    assert len(assessed["rankings"]) == 18


def test_all_runs_are_independently_nonstationary(assessed):
    assert all(not row["stationary"] for row in assessed["runs"].values())
    assert all(row["stationarity_verdict"] == "not_stationary" for row in assessed["runs"].values())


def test_all_elasticities_are_withheld(assessed):
    assert all(row["status"] == "WITHHELD" for row in assessed["elasticities"])
    assert all(row["reasons"] for row in assessed["elasticities"])


def test_each_elasticity_requires_three_stationary_components(assessed):
    for row in assessed["elasticities"]:
        assert len(row["component_tags"]) == 3
        assert len(row["component_stationarity"]) == 3
        assert not any(row["component_stationarity"].values())


def test_all_rankings_are_withheld(assessed):
    assert all(row["status"] == "WITHHELD" for row in assessed["rankings"])
    assert all(row["reasons"] == ["one_or_more_component_sensitivities_withheld"] for row in assessed["rankings"])


def test_eps_rank_is_recomputed_not_trusted(assessed):
    assert all(row["eps_rank"] == 1 for row in assessed["rankings"])
    assert all(row["ranking"][0] == "eps" for row in assessed["rankings"])


def test_normalization_lineage_is_tight(assessed, evidence):
    assert evidence["summary"]["max_run_scale_relative_difference"] < 1.0e-12
    assert evidence["summary"]["max_run_ct_relative_difference"] < 1.0e-12
    assert assessed["max_elasticity_relative_difference"] == 0.0


def test_source_hash_is_recorded(evidence):
    import hashlib

    expected = hashlib.sha256(x115.DEFAULT_SOURCE.read_bytes()).hexdigest()
    assert evidence["source"]["sha256"] == expected


def test_scope_has_no_solver_or_remote_work(evidence):
    assert evidence["method"]["solver_steps"] == 0
    assert evidence["method"]["remote_jobs"] == 0
    assert evidence["method"]["gpu_jobs"] == 0
    assert evidence["scope"]["physical_C_T_claim"] is False


def test_hypothesis_checks_all_pass(evidence):
    assert evidence["hypothesis_checks"] == {
        "H1_all_100_runs_nonstationary": True,
        "H2_all_126_elasticities_withheld": True,
        "H3_all_18_rankings_withheld": True,
        "H4_all_12_mutations_rejected": True,
    }
    assert evidence["claim_acceptance_met"] is True


def test_check_evidence_passes():
    result = x115.check_evidence()
    assert result["pass"] is True
    assert result["problems"] == []
    assert result["claim_acceptance_met"] is True


def test_stable_payload_ignores_only_time_fields(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["generated_at"] = "changed"
    mutated["wall_s"] = -1.0
    assert x115._stable_payload(mutated) == x115._stable_payload(evidence)


def test_markdown_contains_required_numeric_sections(evidence):
    text = x115.render_markdown(evidence)
    assert "100/100" in text
    assert "126/126" in text
    assert "18/18" in text
    assert "12/12" in text
    assert "WITHHELD" in text


@pytest.mark.parametrize("name", x115.MUTATIONS)
def test_predeclared_mutation_is_rejected(source, name):
    mutated = x115.mutate_source(source, name)
    with pytest.raises(x115.GateError):
        x115.assess_source(mutated)


def test_mutation_audit_rejects_all_12(source):
    results = x115.audit_mutations(source)
    assert len(results) == 12
    assert all(row["rejected"] for row in results)
    assert all(row["error"] for row in results)


def test_mutate_source_does_not_mutate_original(source):
    before = copy.deepcopy(source)
    x115.mutate_source(source, "wrong_area")
    assert source == before


def test_unknown_mutation_is_rejected(source):
    with pytest.raises(x115.GateError, match="unknown mutation"):
        x115.mutate_source(source, "not_predeclared")


def test_wrong_source_schema_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["schema"] = "wrong"
    with pytest.raises(x115.GateError, match="schema"):
        x115.assess_source(mutated)


def test_missing_run_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["runs"].pop("L12_base_start")
    with pytest.raises(x115.GateError, match="missing component run"):
        x115.assess_source(mutated)


def test_wrong_design_is_rejected_by_loader(tmp_path):
    payload = copy.deepcopy(x115.load_source())
    payload["design"]["steps"] = 61
    path = tmp_path / "source.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(x115.GateError, match="steps"):
        x115.load_source(path)


def test_check_evidence_detects_summary_mutation(tmp_path, evidence):
    mutated = copy.deepcopy(evidence)
    mutated["summary"]["withheld_elasticity_count"] = 125
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    result = x115.check_evidence(path)
    assert result["pass"] is False
    assert "summary" in result["problems"]


def test_valid_nonstationary_input_is_withheld_not_raised(source):
    result = x115.assess_source(source)
    assert result["elasticities"][0]["status"] == "WITHHELD"
    assert result["rankings"][0]["status"] == "WITHHELD"
