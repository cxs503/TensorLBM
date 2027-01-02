"""Tests for the T10 mixed-precision AD evidence-integrity audit."""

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
MODULE_PATH = ROOT / "tools" / "theme-adapp-1230-0732-17_t10_evidence_audit.py"
SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1230_0732_17_t10_evidence_audit", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(AUDIT.EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def audit_result() -> dict:
    return AUDIT.run_audit()


def test_real_evidence_passes_strict_recomputation(payload):
    result = AUDIT.verify_payload(payload)
    assert result["pass"] is True
    assert result["max_metric_difference"] <= AUDIT.METRIC_TOLERANCE
    assert result["max_loss_difference"] == 0.0
    assert result["review_status"] == "pending_independent_review"


def test_real_evidence_passes_legacy_check(payload):
    legacy = AUDIT.legacy_check_text(json.dumps(payload))
    assert legacy == {"accepted": True, "error": None}


def test_recomputed_metrics_match_archived_values(payload):
    result = AUDIT.verify_payload(payload)
    archived = {row["steps"]: row for row in payload["rows"]}
    for row in result["recomputed_rows"]:
        expected = archived[row["steps"]]
        assert row["rel_fp32"] == pytest.approx(expected["rel_fp32"], rel=0.0, abs=1.0e-15)
        assert row["rel_bf16"] == pytest.approx(expected["rel_bf16"], rel=0.0, abs=1.0e-15)
        assert row["rel_fd"] == pytest.approx(expected["rel_fd"], rel=0.0, abs=1.0e-15)


def test_all_eight_gates_are_recomputed(payload):
    result = AUDIT.verify_payload(payload)
    assert set(result["recomputed_gates"]) == AUDIT.GATE_FLAGS
    assert result["recomputed_gates"] == payload["gates_passed"]
    assert all(result["recomputed_gates"].values())


def test_audit_summary_meets_predeclared_counts(audit_result):
    assert audit_result["pass"] is True
    assert audit_result["summary"] == {
        "legacy_false_accepts": 20,
        "legacy_crashes": 0,
        "strict_rejections": 20,
        "strict_control_acceptances": 4,
    }


def test_audit_binds_evidence_and_source_hashes(audit_result):
    assert audit_result["schema"] == "tensorlbm.t10-ad-evidence-audit/v1"
    assert audit_result["evidence"]["sha256"] == AUDIT._sha256(AUDIT.EVIDENCE)
    assert audit_result["source_sha256"][
        AUDIT.ORIGINAL_TOOL.relative_to(ROOT).as_posix()
    ] == AUDIT._sha256(AUDIT.ORIGINAL_TOOL)
    assert audit_result["source_sha256"][MODULE_PATH.relative_to(ROOT).as_posix()] == AUDIT._sha256(
        MODULE_PATH
    )


def test_audit_records_independence_limitations(audit_result):
    limitations = "\n".join(audit_result["limitations"])
    assert "does not embed a source hash" in limitations
    assert "FD derivative provenance is not independently recomputed" in limitations
    assert "not an independent-model engineering verification" in limitations
    assert "No new solver rollout was run" in limitations


def test_audit_is_deterministic(audit_result):
    assert AUDIT.run_audit() == audit_result


@pytest.mark.parametrize("name", AUDIT.MUTATIONS)
def test_legacy_checker_accepts_each_predeclared_mutation(payload, name):
    text = AUDIT.mutation_text(payload, name)
    assert AUDIT.legacy_check_text(text) == {"accepted": True, "error": None}


@pytest.mark.parametrize("name", AUDIT.MUTATIONS)
def test_strict_checker_rejects_each_predeclared_mutation(payload, name):
    text = AUDIT.mutation_text(payload, name)
    with pytest.raises(AUDIT.EvidenceError):
        AUDIT.verify_payload(AUDIT.strict_json_loads(text))


@pytest.mark.parametrize("name", AUDIT.CONTROLS)
def test_strict_checker_accepts_semantically_equivalent_controls(payload, name):
    text = AUDIT.control_text(payload, name)
    assert AUDIT.verify_payload(AUDIT.strict_json_loads(text))["pass"] is True


def test_duplicate_json_keys_are_rejected():
    with pytest.raises(AUDIT.EvidenceError, match="duplicate JSON key"):
        AUDIT.strict_json_loads('{"pass": false, "pass": true}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constants_are_rejected(constant):
    with pytest.raises(AUDIT.EvidenceError, match="non-finite JSON constant"):
        AUDIT.strict_json_loads('{"value": ' + constant + "}")


def test_boolean_is_not_accepted_as_a_number(payload):
    mutated = copy.deepcopy(payload)
    mutated["rows"][0]["rel_fp32"] = True
    with pytest.raises(AUDIT.EvidenceError, match="must be a number"):
        AUDIT.verify_payload(mutated)


def test_boolean_is_not_accepted_as_a_gate_flag(payload):
    mutated = copy.deepcopy(payload)
    mutated["gates_passed"]["fp32_20"] = 1
    with pytest.raises(AUDIT.EvidenceError, match="must be a boolean"):
        AUDIT.verify_payload(mutated)


def test_metric_tolerance_is_not_silently_relaxed(payload):
    mutated = copy.deepcopy(payload)
    mutated["rows"][0]["rel_bf16"] += 2.0e-12
    with pytest.raises(AUDIT.EvidenceError, match="does not match raw gradients"):
        AUDIT.verify_payload(mutated)


def test_extra_root_fields_are_rejected(payload):
    mutated = copy.deepcopy(payload)
    mutated["extension"] = {"claim": "trusted"}
    with pytest.raises(AUDIT.EvidenceError, match="keys mismatch"):
        AUDIT.verify_payload(mutated)


def test_missing_rows_are_rejected(payload):
    mutated = copy.deepcopy(payload)
    mutated["rows"].pop()
    with pytest.raises(AUDIT.EvidenceError, match="exactly the 20-step and 40-step"):
        AUDIT.verify_payload(mutated)


def test_duplicate_rows_are_rejected(payload):
    mutated = copy.deepcopy(payload)
    mutated["rows"][1] = copy.deepcopy(mutated["rows"][0])
    with pytest.raises(AUDIT.EvidenceError, match="row steps"):
        AUDIT.verify_payload(mutated)


def test_forward_loss_mismatch_is_rejected(payload):
    mutated = copy.deepcopy(payload)
    mutated["rows"][0]["loss_bf16"] += 1.0e-6
    with pytest.raises(AUDIT.EvidenceError, match="differs from the FP64 forward loss"):
        AUDIT.verify_payload(mutated)


def test_relative_l2_zero_reference_semantics():
    assert AUDIT._relative_l2([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert math.isinf(AUDIT._relative_l2([1.0, 0.0], [0.0, 0.0]))


def test_render_markdown_contains_raw_counts_and_disposition(audit_result):
    markdown = AUDIT.render_markdown(audit_result)
    assert "20/20" in markdown
    assert "4/4" in markdown
    assert "Request changes" in markdown
    assert "independent-model engineering verification" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_cli_check_accepts_real_evidence():
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--check", str(AUDIT.EVIDENCE)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["pass"] is True
    assert result["max_metric_difference"] == 0.0


def test_cli_check_rejects_duplicate_pass_key(tmp_path):
    payload = json.loads(AUDIT.EVIDENCE.read_text(encoding="utf-8"))
    candidate = tmp_path / "duplicate_pass.json"
    candidate.write_text(
        AUDIT.mutation_text(payload, "duplicate_pass_key") + "\n", encoding="utf-8"
    )
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--check", str(candidate)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    result = json.loads(proc.stdout)
    assert result["pass"] is False
    assert result["error"] == "EvidenceError"
    assert "duplicate JSON key" in result["detail"]


def test_cli_emit_mutation_writes_reproducible_artifact(tmp_path, payload):
    out = tmp_path / "mutation.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "--evidence",
            str(AUDIT.EVIDENCE),
            "--emit-mutation",
            "bf16_gradient_drift",
            "--mutation-out",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        out.read_text(encoding="utf-8")
        == AUDIT.mutation_text(payload, "bf16_gradient_drift") + "\n"
    )
