"""Regression tests for the T10 GEMM evidence-gate adversarial audit."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme-siteadapt-1230-0716-11_gemm_gate_audit.py"
EVIDENCE = ROOT / "docs" / "theme_siteadapt_1230_0003_31" / "results.json"
AUDIT = ROOT / "docs" / "theme-siteadapt-1230-0716-11" / "results.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _load_module("theme_siteadapt_1230_0716_11_gemm_gate_audit", SCRIPT)
legacy = gate.legacy

LEGACY_FALSE_ACCEPTS = {
    "duplicate_all_pass_raw",
    "extra_root_claim",
    "case_steps_float",
    "case_rho0_bool",
    "probe_summary_drift",
    "probe_shape_float",
}


@pytest.fixture(scope="module")
def base() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def audit() -> dict:
    return gate.run_audit()



def test_predeclared_catalogue_is_complete_and_unique() -> None:
    names = [row[0] for row in gate.MUTATIONS]
    assert len(names) == len(set(names)) == 12
    assert gate.OLD_FALSE_ACCEPT_MIN == 5
    assert gate.LEGAL_CONTROL_COUNT == 4
    assert gate.PROBE_REPEATS == 3


def test_real_evidence_is_accepted_by_strict_gate(base) -> None:
    summary = gate.verify_strict_evidence(base)
    assert summary["check"] == "PASS"
    assert summary["probe_recomputed"] is True
    assert summary["probe_exact_match"] is True
    assert summary["runtime_bound"] is True


@pytest.mark.parametrize("name,kind,mutate", gate.MUTATIONS, ids=[row[0] for row in gate.MUTATIONS])
def test_every_predeclared_mutation_is_rejected_without_crash(base, name, kind, mutate) -> None:
    text = json.dumps(base, indent=2, allow_nan=False)
    result = gate._evaluate_strict(base, text, kind, mutate)
    assert result["accepted"] is False, name
    assert result["crash"] is False, name
    assert result["error_type"] is not None, name


@pytest.mark.parametrize("name,kind,mutate", gate.MUTATIONS, ids=[row[0] for row in gate.MUTATIONS])
def test_legacy_result_matches_predeclared_baseline(base, name, kind, mutate) -> None:
    text = json.dumps(base, indent=2, allow_nan=False)
    result = gate._evaluate_old(base, text, kind, mutate)
    assert result["accepted"] is (name in LEGACY_FALSE_ACCEPTS), name
    assert result["crash"] is False, name


def test_audit_reproduces_six_legacy_false_accepts(audit) -> None:
    assert audit["old_false_accept_count"] == 6
    assert set(audit["old_false_accepts"]) == LEGACY_FALSE_ACCEPTS
    assert audit["old_crash_count"] == 0


def test_strict_gate_rejects_all_twelve_mutations(audit) -> None:
    assert audit["mutation_count"] == 12
    assert audit["strict_accepted_mutations"] == []
    assert audit["strict_crash_count"] == 0
    assert audit["all_mutations_rejected_by_strict"] is True


@pytest.mark.parametrize(
    "control",
    ["archived", "json_roundtrip", "reordered_root", "explicit_sources"],
)
def test_legal_controls_are_accepted(audit, control) -> None:
    row = next(item for item in audit["legal_controls"] if item["name"] == control)
    assert row["accepted"] is True
    assert audit["legal_controls_accepted"] == 4


def test_probe_recomputation_is_exact_and_stable(audit) -> None:
    assert audit["probe_repeat"] == {
        "repeats": 3,
        "unique_results": 1,
        "bitwise_stable": True,
        "matches_archive": True,
    }


def test_strict_loader_rejects_duplicate_keys(base) -> None:
    text = json.dumps(base, indent=2)
    duplicated = gate._raw_duplicate_all_pass(text)
    with pytest.raises(gate.StrictJSONError, match="duplicate JSON key"):
        gate.loads_strict_json(duplicated)


def test_strict_loader_rejects_nonfinite_constants(base) -> None:
    text = json.dumps(base, indent=2)
    nonfinite = gate._raw_nonfinite_threshold(text)
    with pytest.raises(gate.StrictJSONError, match="non-finite JSON constant"):
        gate.loads_strict_json(nonfinite)


def test_legacy_cli_reproduces_duplicate_key_false_accept(base, tmp_path, capsys) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(gate._raw_duplicate_all_pass(json.dumps(base, indent=2)), encoding="utf-8")
    assert legacy.main(["--check", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["check"] == "PASS"


def test_strict_cli_accepts_real_evidence(capsys) -> None:
    assert gate.main(["--check", str(EVIDENCE)]) == 0
    assert json.loads(capsys.readouterr().out)["check"] == "PASS"


def test_strict_cli_rejects_duplicate_key_file(base, tmp_path, capsys) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(gate._raw_duplicate_all_pass(json.dumps(base, indent=2)), encoding="utf-8")
    assert gate.main(["--check", str(path)]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["check"] == "FAIL"
    assert output["error_type"] == "StrictJSONError"


def test_strict_gate_rejects_extra_root_claim(base) -> None:
    corrupted = copy.deepcopy(base)
    corrupted["engineering_acceptance"] = "PASS"
    with pytest.raises(legacy.EvidenceError, match="root has invalid or extra keys"):
        gate.verify_strict_evidence(corrupted)


def test_strict_gate_rejects_case_type_coercion(base) -> None:
    for field, value in (("steps", 20.0), ("rho0", True)):
        corrupted = copy.deepcopy(base)
        corrupted["case"][field] = value
        with pytest.raises(legacy.EvidenceError, match="frozen FP64 case types"):
            gate.verify_strict_evidence(corrupted)


def test_strict_gate_rejects_probe_summary_drift(base) -> None:
    corrupted = copy.deepcopy(base)
    gate._probe_summary_drift(corrupted)
    assert legacy.verify_evidence(corrupted)["check"] == "PASS"
    with pytest.raises(legacy.EvidenceError, match="independent recomputation"):
        gate.verify_strict_evidence(corrupted)


def test_strict_gate_rejects_probe_shape_type_coercion(base) -> None:
    corrupted = copy.deepcopy(base)
    gate._probe_shape_float(corrupted)
    assert legacy.verify_evidence(corrupted)["check"] == "PASS"
    with pytest.raises(legacy.EvidenceError, match="shape has invalid types"):
        gate.verify_strict_evidence(corrupted)


def test_strict_gate_binds_runtime_versions(base) -> None:
    corrupted = copy.deepcopy(base)
    corrupted["torch_version"] = "0.0.0"
    with pytest.raises(legacy.EvidenceError, match="torch_version does not match"):
        gate.verify_strict_evidence(corrupted)


def test_audit_artifact_verifies(audit) -> None:
    summary = gate.verify_audit(audit)
    assert summary["check"] == "PASS"
    assert summary["mutation_count"] == 12
    assert summary["old_false_accept_count"] == 6
    assert summary["strict_rejected_count"] == 12


def test_archived_audit_artifact_verifies() -> None:
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert gate.verify_audit(data)["check"] == "PASS"


def test_audit_verifier_rejects_summary_tampering(audit) -> None:
    corrupted = copy.deepcopy(audit)
    corrupted["old_false_accept_count"] = 5
    with pytest.raises(legacy.EvidenceError, match="false-accept count is inconsistent"):
        gate.verify_audit(corrupted)


def test_audit_verifier_rejects_strict_acceptance_tampering(audit) -> None:
    corrupted = copy.deepcopy(audit)
    corrupted["mutations"][0]["strict"]["accepted"] = True
    with pytest.raises(legacy.EvidenceError, match="strict gate accepted"):
        gate.verify_audit(corrupted)


def test_audit_cli_check_accepts_real_artifact(audit, tmp_path, capsys) -> None:
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    assert gate.main(["--verify-audit", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["check"] == "PASS"
