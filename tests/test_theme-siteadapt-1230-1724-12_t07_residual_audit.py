"""Residual adversarial tests for the T07 stability evidence auditor."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/theme-siteadapt-1230-1724-12_t07_residual_audit.py"
EVIDENCE = ROOT / "docs/evidence/theme-siteadapt-1230-1724-12/recomputed_baseline.json"
ARCHIVED_EVIDENCE = ROOT / "docs/evidence/theme-siteadapt-1230-1438-31/results.json"

SPEC = importlib.util.spec_from_file_location("t07_residual_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


@pytest.fixture(scope="module")
def payload():
    return MOD.load_evidence(EVIDENCE)


@pytest.fixture(scope="module")
def report():
    return MOD.build_report()


def test_canonical_bundle_passes_strict_auditor(payload):
    MOD.validate_payload(payload, check_sources=True)


def test_canonical_bundle_passes_original_gate(payload):
    MOD._baseline().validate_payload(payload, check_sources=True)


def test_trusted_script_sources_and_evidence_are_pinned():
    MOD._verify_trusted_sources()
    assert MOD._sha256_file(ROOT / MOD.BASELINE_SCRIPT) == MOD.TRUSTED_BASELINE_SCRIPT_SHA256
    assert MOD._sha256_file(ROOT / MOD.BASELINE_EVIDENCE) == MOD.TRUSTED_BASELINE_EVIDENCE_SHA256
    for rel, digest in MOD.TRUSTED_SOURCE_SHA256.items():
        assert MOD._sha256_file(ROOT / rel) == digest


def test_archived_bundle_staleness_is_recorded():
    archived = MOD.load_evidence(ARCHIVED_EVIDENCE)
    archived_hash = archived["run_identity"]["source_sha256"]["src/tensorlbm/gemm_collision.py"]
    assert archived_hash == MOD.ARCHIVED_GEMM_SOURCE_SHA256
    assert archived_hash != MOD.TRUSTED_SOURCE_SHA256["src/tensorlbm/gemm_collision.py"]


def test_mutation_catalogue_has_predeclared_size():
    assert len(MOD.MUTATIONS) == MOD.EXPECTED_MUTATIONS == 17


@pytest.mark.parametrize("name,mutator", MOD.MUTATIONS, ids=[name for name, _ in MOD.MUTATIONS])
def test_each_residual_mutation_is_accepted_by_old_gate_and_rejected_by_strict_gate(
    payload, name, mutator
):
    broken = copy.deepcopy(payload)
    mutator(broken)
    MOD._baseline().validate_payload(broken, check_sources=True)
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken, check_sources=True)


def test_mutation_report_is_complete_and_clean(report):
    mutations = report["mutations"]
    assert mutations["total"] == 17
    assert mutations["old_gate_accepted"] == 17
    assert mutations["strict_gate_rejected"] == 17
    assert mutations["strict_gate_crashes"] == 0
    assert all(row["old_gate_accepted"] for row in mutations["rows"])
    assert all(row["strict_gate_rejected"] for row in mutations["rows"])


def test_report_preserves_measured_negative_result(report):
    metrics = report["canonical_metrics"]
    assert metrics["cases"] == 2
    assert metrics["routes_per_case"] == 4
    assert metrics["steps_per_route"] == [500, 300]
    assert metrics["conservative_op_rel_err_max"] < 2.0e-2
    assert metrics["conservative_mass_drift_rel_max"] < 1.0e-6
    assert metrics["plain_amplitude_ratio"][0] > 1.0
    assert metrics["plain_amplitude_ratio"][1] > 1.0


def test_report_does_not_promote_engineering_acceptance(report):
    assert report["engineering_acceptance"] == MOD.ENGINEERING_ACCEPTANCE
    assert report["independent_verification"] == "pending"
    assert report["remote_jobs"] == 0


def test_strict_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(MOD.AuditError, match="duplicate JSON key"):
        MOD.load_evidence(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_loader_rejects_nonfinite_json(tmp_path, constant):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": %s}' % constant, encoding="utf-8")
    with pytest.raises(MOD.AuditError, match="non-finite JSON constant"):
        MOD.load_evidence(path)


def test_top_level_list_is_cleanly_rejected():
    with pytest.raises(MOD.AuditError, match="top-level"):
        MOD.validate_payload([])


def test_malformed_run_identity_is_cleanly_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["run_identity"] = []
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken)


def test_malformed_history_row_is_cleanly_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["cases"][0]["routes"]["reference_fp64"]["history"][0] = []
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken)


def test_malformed_observations_are_cleanly_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["observations"] = []
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken)


def test_source_hash_mutation_is_rejected_even_without_source_check(payload):
    broken = copy.deepcopy(payload)
    broken["run_identity"]["source_sha256"]["src/tensorlbm/gemm_collision.py"] = "0" * 64
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken, check_sources=False)


def test_script_hash_mutation_is_rejected_even_without_source_check(payload):
    broken = copy.deepcopy(payload)
    broken["run_identity"]["script_sha256"] = "0" * 64
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken, check_sources=False)


def test_runtime_identity_mutation_is_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["run_identity"]["threads"] = 7
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken)


def test_engineering_pass_promotion_is_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["engineering_acceptance"] = "passed"
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken)


def test_bound_widening_is_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["predeclared_bounds"]["single_step_op_rel_err"] = 1.0
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken)


def test_cli_check_accepts_canonical_bundle(capsys):
    assert MOD.main(["--check", str(EVIDENCE)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["engineering_acceptance"] == MOD.ENGINEERING_ACCEPTANCE


def test_cli_check_rejects_mutated_bundle(tmp_path, payload, capsys):
    broken = copy.deepcopy(payload)
    MOD._zero_reference_history(broken)
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken, allow_nan=False), encoding="utf-8")
    assert MOD.main(["--check", str(path)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "error"


def test_bundle_is_strict_json_serializable(payload):
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True)
    assert json.loads(encoded)["task_key"] == MOD.BASELINE_TASK_KEY


def test_synchronized_source_and_payload_tamper_is_blocked(payload, monkeypatch):
    broken = copy.deepcopy(payload)
    rel = "src/tensorlbm/gemm_collision.py"
    broken["run_identity"]["source_sha256"][rel] = "0" * 64
    real_sha256_file = MOD._sha256_file

    def forged_sha256_file(path):
        if Path(path) == ROOT / rel:
            return "0" * 64
        return real_sha256_file(path)

    monkeypatch.setattr(MOD, "_sha256_file", forged_sha256_file)
    with pytest.raises(MOD.AuditError, match="trusted artifact hash mismatch"):
        MOD.validate_payload(broken, check_sources=False)


def test_conservative_raw_history_tamper_is_recomputed(payload):
    broken = copy.deepcopy(payload)
    history = broken["cases"][1]["routes"]["mixed_bf16_conservative"]["history"]
    history[100]["mass"] += 1.0e-5
    MOD._refresh_derived(broken, case_index=1)
    MOD._baseline().validate_payload(broken, check_sources=True)
    with pytest.raises(MOD.AuditError):
        MOD.validate_payload(broken, check_sources=True)
