from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "theme-adapp-1230-1734-23_t10_provenance_gate.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1734_23_gate", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GATE
SPEC.loader.exec_module(GATE)


@pytest.fixture(scope="module")
def bundle() -> dict:
    return GATE.build_bundle(historical_source=True)


@pytest.fixture(scope="module")
def audit_result() -> dict:
    return GATE.run_audit(historical_source=True)


def test_canonical_bundle_is_accepted_for_integrity_only(bundle):
    result = GATE.validate_bundle(bundle, historical_source=True)
    assert result["integrity_pass"] is True
    assert result["source_revision"] == GATE.HISTORICAL_SOURCE_COMMIT
    assert result["engineering_eligible"] is False
    assert result["fd_raw_losses_status"] == "withheld"
    assert result["review_status"] == "pending_independent_review"


def test_canonical_engineering_eligibility_reasons_are_explicit(bundle):
    result = GATE.validate_bundle(bundle, historical_source=True)
    assert result["eligibility_reasons"] == [
        "FD raw perturbed losses are not archived",
        "no independent-model engineering verification is recorded",
    ]


def test_payload_file_hash_is_pinned(bundle):
    assert bundle["provenance"]["payload_file_sha256"] == GATE.PINNED_PAYLOAD_FILE_SHA256
    assert GATE._sha256_file(GATE.PAYLOAD_FILE) == GATE.PINNED_PAYLOAD_FILE_SHA256


def test_payload_object_hash_is_pinned(bundle):
    assert bundle["provenance"]["payload_object_sha256"] == GATE.PINNED_PAYLOAD_OBJECT_SHA256
    assert GATE._canonical_object_sha256(bundle["payload"]) == GATE.PINNED_PAYLOAD_OBJECT_SHA256


def test_source_map_covers_direct_numerical_chain(bundle):
    assert bundle["provenance"]["source_sha256"] == GATE.PINNED_SOURCE_SHA256
    assert len(GATE.PINNED_SOURCE_SHA256) == 17
    assert "src/tensorlbm/gemm_step.py" in GATE.PINNED_SOURCE_SHA256
    assert "src/tensorlbm/solver3d.py" in GATE.PINNED_SOURCE_SHA256
    assert "src/tensorlbm/_collision_primitives.py" in GATE.PINNED_SOURCE_SHA256


def test_all_pinned_source_files_exist():
    for relative in GATE.PINNED_SOURCE_SHA256:
        assert (ROOT / relative).is_file()


def test_environment_sidecar_is_pinned(bundle):
    assert bundle["provenance"]["audit_environment_file_sha256"] == GATE.PINNED_ENVIRONMENT_SHA256
    assert GATE._sha256_file(GATE.ENV_PATH) == GATE.PINNED_ENVIRONMENT_SHA256
    assert bundle["audit_environment"] == GATE.strict_json_loads(GATE.ENV_PATH.read_text())


def test_fd_raw_losses_are_explicitly_withheld(bundle):
    assert bundle["provenance"]["fd_raw_losses"] == GATE.EXPECTED_FD_RAW_LOSSES
    assert bundle["provenance"]["fd_raw_losses"]["archived_records"] == 0


def test_reference_qualification_is_explicit(bundle):
    assert bundle["provenance"]["reference_qualification"] == GATE.EXPECTED_REFERENCE_QUALIFICATION
    assert bundle["provenance"]["reference_qualification"]["experimental_reference"] == "none"


def test_old_strict_gate_accepts_canonical_payload(bundle):
    old = GATE._load_old_gate()
    result = old.verify_payload(copy.deepcopy(bundle["payload"]))
    assert result["pass"] is True
    assert all(result["recomputed_gates"].values())


def test_independent_metrics_match_archived_values(bundle):
    result = GATE.recompute_metrics(bundle["payload"])
    assert result["comparisons"] == 6
    assert result["max_abs_difference"] <= GATE.METRIC_TOLERANCE
    assert all(result["gates"].values())


def test_independent_metrics_are_finite(bundle):
    result = GATE.recompute_metrics(bundle["payload"])
    for row in result["rows"]:
        for key in ("rel_fp32", "rel_bf16", "rel_fd"):
            assert math.isfinite(row[key])


@pytest.mark.parametrize("name", GATE.SEMANTIC_MUTATIONS)
def test_old_gate_accepts_each_semantic_mutation(bundle, name):
    candidate = GATE.apply_mutation(bundle, name)
    assert GATE._old_accepts_payload(candidate["payload"])[0] is True


@pytest.mark.parametrize("name", GATE.MUTATIONS)
def test_cumulative_gate_rejects_each_predeclared_mutation(bundle, name):
    candidate = GATE.apply_mutation(bundle, name)
    accepted, detail = GATE._new_accepts_bundle(candidate, historical_source=True)
    assert accepted is False
    assert detail.startswith("EvidenceError")


@pytest.mark.parametrize("name", GATE.CONTROLS)
def test_cumulative_gate_accepts_each_legal_control(bundle, name):
    candidate = GATE.strict_json_loads(GATE.control_text(bundle, name))
    assert GATE.validate_bundle(candidate, historical_source=True)["integrity_pass"] is True


def test_legal_controls_preserve_payload_object_hash(bundle):
    expected = GATE._canonical_object_sha256(bundle["payload"])
    for name in GATE.CONTROLS:
        candidate = GATE.strict_json_loads(GATE.control_text(bundle, name))
        assert GATE._canonical_object_sha256(candidate["payload"]) == expected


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
        GATE.validate_bundle(candidate, historical_source=True)


def test_boolean_engineering_acceptance_is_rejected(bundle):
    candidate = copy.deepcopy(bundle)
    candidate["provenance"]["engineering_acceptance"] = 0
    with pytest.raises(GATE.EvidenceError, match="engineering acceptance"):
        GATE.validate_bundle(candidate, historical_source=True)


@pytest.fixture
def scratch_gate(tmp_path):
    git_dir = subprocess.check_output(
        ["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT, text=True
    ).strip()
    (tmp_path / ".git").write_text(f"gitdir: {git_dir}\n", encoding="utf-8")
    for source in (MODULE_PATH, GATE.PAYLOAD_FILE, GATE.ENV_PATH):
        target = tmp_path / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    path = tmp_path / MODULE_PATH.relative_to(ROOT)
    spec = importlib.util.spec_from_file_location("scratch_t10_gate", path)
    assert spec is not None and spec.loader is not None
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate


def test_source_file_drift_is_detected(bundle, scratch_gate):
    for relative in scratch_gate.PINNED_SOURCE_SHA256:
        path = scratch_gate.ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        contents = subprocess.check_output(
            ["git", "show", f"{scratch_gate.HISTORICAL_SOURCE_COMMIT}:{relative}"], cwd=ROOT
        )
        path.write_bytes(contents)
    changed = scratch_gate.ROOT / "src/tensorlbm/suboff_ad.py"
    changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(
        scratch_gate.EvidenceError, match="source hash mismatch: src/tensorlbm/suboff_ad.py"
    ):
        scratch_gate.validate_bundle(bundle)


def test_payload_file_drift_is_detected(bundle, scratch_gate):
    scratch_gate.PAYLOAD_FILE.write_bytes(scratch_gate.PAYLOAD_FILE.read_bytes() + b"\n")
    with pytest.raises(scratch_gate.EvidenceError, match="archived payload file changed"):
        scratch_gate.validate_bundle(bundle, historical_source=True)


def test_environment_file_drift_is_detected(bundle, scratch_gate):
    scratch_gate.ENV_PATH.write_bytes(scratch_gate.ENV_PATH.read_bytes() + b"\n")
    with pytest.raises(scratch_gate.EvidenceError, match="audit environment file changed"):
        scratch_gate.validate_bundle(bundle, historical_source=True)


def test_audit_summary_matches_predeclared_counts(audit_result):
    summary = audit_result["summary"]
    assert summary["old_semantic_false_accepts"] == 8
    assert summary["old_total_false_accepts"] == 12
    assert summary["new_mutation_rejections"] == 12
    assert summary["new_false_accepts"] == 0
    assert summary["legal_control_acceptances"] == 4
    assert summary["engineering_eligible"] is False


def test_audit_criteria_are_all_true(audit_result):
    assert audit_result["pass"] is True
    assert all(audit_result["criteria"].values())


def test_audit_is_deterministic(audit_result):
    assert GATE.run_audit(historical_source=True) == audit_result


def test_audit_identity_binds_gate_payload_and_environment(audit_result):
    identity = audit_result["identity"]
    assert identity["gate_source_sha256"] == GATE._sha256_file(MODULE_PATH)
    assert identity["old_gate_source_sha256"] == GATE._sha256_file(GATE.OLD_STRICT_TOOL)
    assert identity["payload_file_sha256"] == GATE.PINNED_PAYLOAD_FILE_SHA256
    assert identity["payload_object_sha256"] == GATE.PINNED_PAYLOAD_OBJECT_SHA256
    assert identity["environment_file_sha256"] == GATE.PINNED_ENVIRONMENT_SHA256


def test_audit_records_checks_not_run(audit_result):
    checks = "\n".join(audit_result["checks_not_run"])
    assert "FD raw perturbed-loss reproduction" in checks
    assert "experimental SUBOFF C_T comparison" in checks
    assert "independent-model engineering verification" in checks


def test_audit_records_independence_limitation(audit_result):
    assert "same executor" in audit_result["independence_limitation"]
    assert "not independent-model" in audit_result["independence_limitation"]


def test_audit_has_no_remote_jobs(audit_result):
    assert audit_result["remote_jobs"] == []


def test_render_markdown_contains_raw_counts_and_disposition(audit_result, bundle):
    markdown = GATE.render_markdown(audit_result, bundle)
    assert "8/8" in markdown
    assert "12/12" in markdown
    assert "4/4" in markdown
    assert "engineering eligibility remains closed" in markdown
    assert "raw losses withheld" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_figure_is_written(audit_result, bundle, tmp_path):
    path = tmp_path / "audit.png"
    GATE.write_figure(audit_result, bundle, path)
    assert path.is_file()
    assert path.stat().st_size > 10_000


def test_cli_check_accepts_canonical_bundle(bundle, tmp_path):
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--historical-source", "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["pass"] is True
    assert result["engineering_eligible"] is False


def test_cli_check_rejects_semantic_mutation(bundle, tmp_path):
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(GATE.apply_mutation(bundle, "all_gradient_scale")), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--historical-source", "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    result = json.loads(proc.stdout)
    assert result["pass"] is False
    assert "payload object hash mismatch" in result["error"]


def test_cli_audit_writes_reproducible_artifacts(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "--historical-source",
            "--audit",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "bundle.json").is_file()
    assert (tmp_path / "results.json").is_file()
    assert (tmp_path / "REPORT.md").is_file()
    assert (tmp_path / "audit.png").is_file()
    summary = json.loads(proc.stdout)
    assert summary["new_mutation_rejections"] == 12


def test_cli_write_bundle_is_accepted(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "--historical-source",
            "--write-bundle",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    bundle = json.loads((tmp_path / "bundle.json").read_text(encoding="utf-8"))
    assert GATE.validate_bundle(bundle, historical_source=True)["integrity_pass"] is True
