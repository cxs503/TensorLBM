from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.suboff_accuracy import x235_x231_output_binding_audit as audit


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X235_x231_output_binding_audit.json"
EVIDENCE = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
INPUTS = EVIDENCE["inputs"]
BASE = audit._safe_merge(INPUTS["previous"], INPUTS["raw_current"])


@pytest.mark.parametrize(
    "case", EVIDENCE["mutation_campaign"], ids=lambda case: case["name"]
)
def test_predeclared_output_mutation_is_rejected(case):
    assert case["x231_false_accept"] is True
    assert case["x231_errors"] == []
    assert case["x235_rejected"] is True
    assert case["x235_errors"]
    diagnostic_path = case["changed_path"].replace(".0.", "[0].")
    assert diagnostic_path in " ".join(case["x235_errors"])


@pytest.mark.parametrize(
    "case", EVIDENCE["legal_controls"], ids=lambda case: case["name"]
)
def test_legal_control_remains_accepted(case):
    assert case["x231_accepted"] is True
    assert case["x231_errors"] == []
    assert case["x235_accepted"] is True
    assert case["x235_errors"] == []
    assert case["n_samples"] == 4


def test_campaign_summary_is_exact():
    assert EVIDENCE["summary"] == {
        "mutation_total": 12,
        "x231_false_accepts": 12,
        "x235_mutation_rejections": 12,
        "legal_control_total": 6,
        "x231_legal_accepts": 6,
        "x235_legal_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_identity_is_bound():
    assert EVIDENCE["target"]["commit"] == audit.TARGET_COMMIT
    assert EVIDENCE["target"]["module"] == "tools.suboff_accuracy.x231_resume_merge_guard"
    assert EVIDENCE["target"]["source_sha256"] == audit._sha256(
        ROOT / "tools/suboff_accuracy/x231_resume_merge_guard.py"
    )


def test_preregistration_hash_is_bound():
    assert EVIDENCE["prereg_sha256"] == audit._sha256(ROOT / audit.PREREG)


def test_all_source_hashes_match_repository():
    assert set(EVIDENCE["source_sha256"]) == set(audit.SOURCE_FILES)
    for relative, digest in EVIDENCE["source_sha256"].items():
        assert audit._sha256(ROOT / relative) == digest


def test_validate_evidence_accepts_canonical():
    assert audit.validate_evidence(EVIDENCE) == []


def test_validate_evidence_rejects_summary_mutation():
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x231_false_accepts"] = 11
    assert audit.validate_evidence(changed)


def test_validate_evidence_rejects_source_hash_mutation():
    changed = copy.deepcopy(EVIDENCE)
    changed["source_sha256"]["tools/suboff_accuracy/x231_resume_merge_guard.py"] = "0" * 64
    assert audit.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key():
    changed = copy.deepcopy(EVIDENCE)
    changed["unbound_claim"] = "PASS"
    assert audit.validate_evidence(changed)


def test_strict_gate_rejects_missing_current_schema_even_though_x231_accepts():
    current = copy.deepcopy(INPUTS["raw_current"])
    del current["schema"]
    merged = audit._safe_merge(INPUTS["previous"], current)
    assert audit.x231.validate_merged_artifact(INPUTS["previous"], current, merged) == []
    errors = audit.strict_validate_merged_artifact(INPUTS["previous"], current, merged)
    assert "current.schema: missing" in errors


def test_strict_gate_rejects_missing_current_wall_scheme():
    current = copy.deepcopy(INPUTS["raw_current"])
    del current["wall_traction_source_scheme"]
    merged = audit._safe_merge(INPUTS["previous"], current)
    assert audit.x231.validate_merged_artifact(INPUTS["previous"], current, merged) == []
    errors = audit.strict_validate_merged_artifact(INPUTS["previous"], current, merged)
    assert "current.wall_traction_source_scheme: missing" in errors


def test_strict_gate_rejects_nonpositive_reference_area():
    merged = copy.deepcopy(BASE)
    merged["result"]["reference_area"] = 0.0
    errors = audit.strict_validate_merged_artifact(
        INPUTS["previous"], INPUTS["raw_current"], merged
    )
    assert "merged.result.reference_area: must be positive and finite" in errors


def test_strict_gate_rejects_boolean_warmup():
    merged = copy.deepcopy(BASE)
    merged["configuration"]["warmup_steps"] = False
    errors = audit.strict_validate_merged_artifact(
        INPUTS["previous"], INPUTS["raw_current"], merged
    )
    assert any("warmup_steps" in error for error in errors)


def test_strict_gate_rejects_unbound_top_level_claim():
    merged = copy.deepcopy(BASE)
    merged["independent_verdict"] = "PASS"
    errors = audit.strict_validate_merged_artifact(
        INPUTS["previous"], INPUTS["raw_current"], merged
    )
    assert "merged.independent_verdict: unbound extra key" in errors


def test_strict_gate_accepts_json_roundtrip_control():
    merged = json.loads(json.dumps(BASE))
    assert audit.strict_validate_merged_artifact(
        INPUTS["previous"], INPUTS["raw_current"], merged
    ) == []


def test_one_click_check_accepts_canonical_evidence():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/suboff_accuracy/x235_x231_output_binding_audit.py"),
            "--check",
            str(EVIDENCE_PATH),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True


def test_one_click_check_rejects_tampered_evidence(tmp_path):
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x235_mutation_rejections"] = 11
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/suboff_accuracy/x235_x231_output_binding_audit.py"),
            "--check",
            str(path),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is False
