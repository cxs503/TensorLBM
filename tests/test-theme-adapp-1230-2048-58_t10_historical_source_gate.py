"""Tests for the T10 historical-source provenance gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "theme-adapp-1230-2048-58_t10_historical_source_gate.py"
SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1230_2048_58_historical_source_gate", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GATE
SPEC.loader.exec_module(GATE)


@pytest.fixture(scope="module")
def bundle() -> dict:
    return GATE.build_bundle()


@pytest.fixture(scope="module")
def audit_result() -> dict:
    return GATE.run_audit()


def test_canonical_bundle_is_accepted_for_integrity_only(bundle):
    result = GATE.validate_bundle(bundle)
    assert result["integrity_pass"] is True
    assert result["engineering_eligible"] is False
    assert result["review_status"] == "pending_independent_review"


def test_source_commit_is_full_and_pinned(bundle):
    result = GATE.validate_bundle(bundle)
    assert result["source_commit"] == GATE.PINNED_SOURCE_COMMIT
    assert len(result["source_commit"]) == 40
    assert GATE._git_object_type(result["source_commit"]) == "commit"


def test_all_historical_source_hashes_match(bundle):
    records = GATE.verify_historical_sources()
    assert len(records) == 17
    assert {row["path"] for row in records} == set(GATE.PINNED_SOURCE_SHA256)
    assert all(row["sha256"] == GATE.PINNED_SOURCE_SHA256[row["path"]] for row in records)


def test_current_tree_drift_is_diagnostic_not_fatal(bundle):
    result = GATE.validate_bundle(bundle)
    assert result["integrity_pass"] is True
    assert result["current_tree_source_matches"] == 14
    assert result["current_tree_source_total"] == 17
    assert result["current_tree_source_drift_count"] == 3
    assert {row["path"] for row in result["current_tree_source_drift"]} == {
        "src/tensorlbm/suboff_ad.py",
        "src/tensorlbm/gemm_step.py",
        "src/tensorlbm/suboff_fast_cpu.py",
    }


def test_old_current_tree_gate_rejects_canonical(bundle, audit_result):
    old = audit_result["old_gate"]
    assert old["accepted"] is False
    assert "source hash mismatch" in old["detail"]
    assert "src/tensorlbm/suboff_ad.py" in old["detail"]


def test_payload_file_hash_is_pinned(bundle):
    provenance = bundle["provenance"]
    assert provenance["payload_file_sha256"] == GATE.PINNED_PAYLOAD_FILE_SHA256
    assert GATE._sha256_file(GATE.PAYLOAD_FILE) == GATE.PINNED_PAYLOAD_FILE_SHA256


def test_payload_object_hash_is_pinned(bundle):
    provenance = bundle["provenance"]
    assert provenance["payload_object_sha256"] == GATE.PINNED_PAYLOAD_OBJECT_SHA256
    assert GATE._canonical_object_sha256(bundle["payload"]) == GATE.PINNED_PAYLOAD_OBJECT_SHA256


def test_source_map_is_exact(bundle):
    assert bundle["provenance"]["source_sha256"] == GATE.PINNED_SOURCE_SHA256
    assert len(GATE.PINNED_SOURCE_SHA256) == 17


def test_environment_sidecar_is_pinned(bundle):
    provenance = bundle["provenance"]
    assert provenance["audit_environment_file_sha256"] == GATE.PINNED_ENVIRONMENT_SHA256
    assert GATE._sha256_file(GATE.ENV_PATH) == GATE.PINNED_ENVIRONMENT_SHA256
    assert bundle["audit_environment"] == GATE.strict_json_loads(
        GATE.ENV_PATH.read_text(encoding="utf-8")
    )


def test_fd_raw_losses_remain_explicitly_withheld(bundle):
    assert bundle["provenance"]["fd_raw_losses"] == GATE.EXPECTED_FD_RAW_LOSSES
    assert bundle["provenance"]["fd_raw_losses"]["archived_records"] == 0


def test_reference_qualification_is_explicit(bundle):
    assert bundle["provenance"]["reference_qualification"] == GATE.EXPECTED_REFERENCE_QUALIFICATION
    assert bundle["provenance"]["reference_qualification"]["experimental_reference"] == "none"


def test_engineering_acceptance_remains_false(bundle):
    assert bundle["provenance"]["engineering_acceptance"] is False
    result = GATE.validate_bundle(bundle)
    assert result["engineering_eligible"] is False
    assert len(result["eligibility_reasons"]) == 2


def test_arithmetic_gate_accepts_canonical_payload(bundle):
    old = GATE.PREVIOUS._load_old_gate()
    result = old.verify_payload(copy.deepcopy(bundle["payload"]))
    assert result["pass"] is True
    assert all(result["recomputed_gates"].values())


def test_independent_metrics_match_archived_values(bundle):
    result = GATE.PREVIOUS.recompute_metrics(bundle["payload"])
    assert result["comparisons"] == 6
    assert result["max_abs_difference"] <= GATE.METRIC_TOLERANCE
    assert all(result["gates"].values())


def test_canonical_metric_values_are_finite(bundle):
    result = GATE.validate_bundle(bundle)
    for row in result["recomputed_rows"]:
        for key in ("rel_fp32", "rel_bf16", "rel_fd"):
            assert row[key] >= 0.0
            assert row[key] < float("inf")


def test_audit_pass_and_summary_counts(audit_result):
    assert audit_result["pass"] is True
    summary = audit_result["summary"]
    assert summary["mutation_total"] == 12
    assert summary["mutation_rejections"] == 12
    assert summary["mutation_false_accepts"] == 0
    assert summary["legal_control_total"] == 4
    assert summary["legal_control_acceptances"] == 4
    assert summary["historical_source_matches"] == 17
    assert summary["current_tree_source_drift_count"] == 3
    assert summary["independent_recompute_comparisons"] == 6
    assert summary["engineering_eligible"] is False
    assert summary["remote_jobs"] == 0


def test_audit_criteria_are_all_true(audit_result):
    assert audit_result["pass"] is True
    assert all(audit_result["criteria"].values())


def test_audit_is_deterministic(audit_result):
    assert GATE.run_audit() == audit_result


def test_audit_records_checks_not_run(audit_result):
    checks = "\n".join(audit_result["checks_not_run"])
    assert "new solver rollout" in checks
    assert "FD raw perturbed-loss reproduction" in checks
    assert "experimental SUBOFF C_T comparison" in checks
    assert "independent-model engineering verification" in checks


def test_audit_records_independence_limitation(audit_result):
    limitation = audit_result["independence_limitation"]
    assert "same executor" in limitation
    assert "not independent-model" in limitation
    assert "unrecorded software environment" in limitation


def test_audit_has_no_remote_jobs(audit_result):
    assert audit_result["summary"]["remote_jobs"] == 0


def test_render_markdown_contains_raw_counts_and_disposition(audit_result, bundle):
    markdown = GATE.render_markdown(audit_result, bundle)
    assert "17/17" in markdown
    assert "14/17" in markdown
    assert "12/12" in markdown
    assert "4/4" in markdown
    assert "request_changes_for_current_tree_binding" in markdown
    assert "engineering eligibility remains closed" in markdown.lower()
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_figure_is_written(audit_result, tmp_path):
    path = tmp_path / "audit.png"
    GATE.write_figure(audit_result, path)
    assert path.is_file()
    assert path.stat().st_size > 10_000


def test_source_snapshot_is_written(audit_result, tmp_path):
    path = tmp_path / "source_snapshot.json"
    GATE.write_source_snapshot(audit_result, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == f"{GATE.TASK_KEY}/source-snapshot/v1"
    assert payload["source_commit"] == GATE.PINNED_SOURCE_COMMIT
    assert payload["historical_matches"] == 17
    assert payload["current_tree_matches"] == 14
    assert payload["current_tree_drift_count"] == 3
    assert payload["engineering_eligible"] is False


def test_cli_check_accepts_canonical_bundle(bundle, tmp_path):
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["pass"] is True
    assert result["historical_source_matches"] == 17
    assert result["current_tree_source_drift_count"] == 3
    assert result["engineering_eligible"] is False


def test_cli_check_rejects_source_map_mutation(bundle, tmp_path):
    path = tmp_path / "mutated.json"
    path.write_text(
        json.dumps(GATE.apply_mutation(bundle, "source_map_hash_drift")),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    result = json.loads(proc.stdout)
    assert result["pass"] is False
    assert "source provenance map mismatch" in result["error"]


def test_cli_audit_writes_reproducible_artifacts(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--audit", "--output-dir", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "results.json").is_file()
    assert (tmp_path / "REPORT.md").is_file()
    assert (tmp_path / "source_snapshot.json").is_file()
    assert (tmp_path / "audit.png").is_file()
    summary = json.loads(proc.stdout)
    assert summary["mutation_rejections"] == 12
    assert summary["legal_control_acceptances"] == 4


def test_duplicate_json_keys_are_rejected():
    with pytest.raises(GATE.EvidenceError, match="duplicate JSON key"):
        GATE.strict_json_loads('{"pass": false, "pass": true}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constants_are_rejected(constant):
    with pytest.raises(GATE.EvidenceError, match="non-finite JSON constant"):
        GATE.strict_json_loads('{"value": ' + constant + "}")


def test_extra_bundle_field_is_rejected(bundle):
    candidate = copy.deepcopy(bundle)
    candidate["extension"] = {"claim": "trusted"}
    with pytest.raises(GATE.EvidenceError, match="keys mismatch"):
        GATE.validate_bundle(candidate)


def test_boolean_engineering_acceptance_is_rejected(bundle):
    candidate = copy.deepcopy(bundle)
    candidate["provenance"]["engineering_acceptance"] = 0
    with pytest.raises(GATE.EvidenceError, match="engineering acceptance"):
        GATE.validate_bundle(candidate)


@pytest.mark.parametrize("name", GATE.MUTATIONS)
def test_all_predeclared_mutations_are_rejected(bundle, name):
    if name in {"historical_blob_drift", "source_commit_substitution"}:
        candidate = bundle
    else:
        candidate = GATE.apply_mutation(bundle, name)
    accepted, detail = GATE._new_accepts_bundle(candidate, name)
    assert accepted is False
    assert detail.startswith("EvidenceError")


@pytest.mark.parametrize("name", GATE.CONTROLS)
def test_all_legal_controls_are_accepted(bundle, name):
    candidate = GATE.strict_json_loads(GATE.control_text(bundle, name))
    assert GATE.validate_bundle(candidate)["integrity_pass"] is True


def test_legal_controls_preserve_payload_object_hash(bundle):
    expected = GATE._canonical_object_sha256(bundle["payload"])
    for name in GATE.CONTROLS:
        candidate = GATE.strict_json_loads(GATE.control_text(bundle, name))
        assert GATE._canonical_object_sha256(candidate["payload"]) == expected


def test_historical_blob_drift_probe_is_rejected(bundle):
    accepted, detail = GATE._new_accepts_bundle(bundle, "historical_blob_drift")
    assert accepted is False
    assert "historical source hash mismatch" in detail


def test_source_commit_substitution_is_rejected(bundle):
    accepted, detail = GATE._new_accepts_bundle(bundle, "source_commit_substitution")
    assert accepted is False
    assert "source commit is not pinned" in detail


def test_runtime_probe_mutations_are_not_bundle_mutations(bundle):
    for name in ("historical_blob_drift", "source_commit_substitution"):
        with pytest.raises(GATE.EvidenceError, match="controlled runtime probe"):
            GATE.apply_mutation(bundle, name)
