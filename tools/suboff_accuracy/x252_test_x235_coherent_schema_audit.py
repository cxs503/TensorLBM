from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x252_x235_coherent_schema_audit as audit

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X252_x235_coherent_schema_audit.json"
EVIDENCE = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
INPUTS = EVIDENCE["inputs"]
PREVIOUS = INPUTS["previous"]
RAW_CURRENT = INPUTS["raw_current"]
MUTATION_NAMES = list(audit.MUTATION_NAMES)
CONTROL_NAMES = list(audit.CONTROL_NAMES)


def _mutation(name: str) -> dict:
    return next(row for row in EVIDENCE["mutation_campaign"] if row["name"] == name)


def _control(name: str) -> dict:
    return next(row for row in EVIDENCE["legal_controls"] if row["name"] == name)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/suboff_accuracy/x252_x235_coherent_schema_audit.py"), *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )


def test_preregistration_hash_is_bound() -> None:
    assert EVIDENCE["prereg_sha256"] == audit._sha256(audit.PREREG)


def test_target_hashes_match_repository() -> None:
    assert EVIDENCE["target"]["source_sha256"] == audit.TARGET_SHA256
    for relative, expected in audit.TARGET_SHA256.items():
        assert audit._sha256(ROOT / relative) == expected


def test_mutation_names_are_exactly_predeclared() -> None:
    prereg = json.loads(audit.PREREG.read_text(encoding="utf-8"))
    assert [row["name"] for row in EVIDENCE["mutation_campaign"]] == prereg["mutations"]
    assert MUTATION_NAMES == prereg["mutations"]


def test_control_names_are_exactly_predeclared() -> None:
    prereg = json.loads(audit.PREREG.read_text(encoding="utf-8"))
    assert [row["name"] for row in EVIDENCE["legal_controls"]] == prereg["controls"]
    assert CONTROL_NAMES == prereg["controls"]


def test_summary_matches_preregistered_magnitude() -> None:
    assert EVIDENCE["summary"] == {
        "mutation_total": 8,
        "x235_false_accepts": 8,
        "x235_persisted_output_mutations": 8,
        "x252_mutation_rejections": 8,
        "legal_control_total": 6,
        "x235_legal_accepts": 6,
        "x252_legal_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_x235_false_accepts_and_x252_rejects_each_coherent_mutation(name: str) -> None:
    row = _mutation(name)
    assert row["x235_errors"] == []
    assert row["x235_accepted"] is True
    assert row["x252_rejected"] is True
    assert row["persisted_in_merged"] is True
    assert any("extra=" in error for error in row["x252_errors"])


@pytest.mark.parametrize("name", CONTROL_NAMES)
def test_both_gates_accept_each_legal_control(name: str) -> None:
    row = _control(name)
    assert row["x235_accepted"] is True
    assert row["x252_accepted"] is True
    assert row["x252_errors"] == []
    assert row["n_samples"] == 4


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_strict_gate_rejects_direct_coherent_replay(name: str) -> None:
    current, _, _ = audit._mutate_current(RAW_CURRENT, name)
    merged = audit._safe_merge(PREVIOUS, current)
    errors = audit.strict_validate_coherent_schema(PREVIOUS, current, merged)
    assert errors
    assert any("extra=" in error for error in errors)


def test_strict_gate_accepts_canonical_direct_replay() -> None:
    merged = audit._safe_merge(PREVIOUS, RAW_CURRENT)
    assert audit.strict_validate_coherent_schema(PREVIOUS, RAW_CURRENT, merged) == []


def test_strict_gate_preserves_benign_meta_note_control() -> None:
    _, previous, current, merged = next(
        case for case in audit._control_cases(INPUTS) if case[0] == "benign_audit_note"
    )
    assert current["benchmark_meta"]["audit_note"] == "legal non-physics metadata"
    assert audit.strict_validate_coherent_schema(previous, current, merged) == []


def test_strict_gate_does_not_mutate_inputs() -> None:
    current, _, _ = audit._mutate_current(RAW_CURRENT, MUTATION_NAMES[0])
    merged = audit._safe_merge(PREVIOUS, current)
    before = copy.deepcopy((PREVIOUS, current, merged))
    audit.strict_validate_coherent_schema(PREVIOUS, current, merged)
    assert (PREVIOUS, current, merged) == before


def test_build_is_deterministic() -> None:
    assert audit.build_evidence(INPUTS) == EVIDENCE


def test_validate_evidence_accepts_canonical() -> None:
    assert audit.validate_evidence(EVIDENCE) == []


def test_validate_evidence_accepts_json_roundtrip() -> None:
    assert audit.validate_evidence(json.loads(json.dumps(EVIDENCE))) == []


def test_validate_evidence_rejects_summary_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x235_false_accepts"] = 7
    assert audit.validate_evidence(changed)


def test_validate_evidence_rejects_input_series_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["inputs"]["raw_current"]["ct_time_series"][0]["ct_cv"] += 1.0
    assert audit.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["engineering_acceptance"] = "PASS"
    assert audit.validate_evidence(changed)


def test_target_hash_mismatch_fails_closed(monkeypatch) -> None:
    monkeypatch.setitem(
        audit.TARGET_SHA256,
        "tools/suboff_accuracy/x235_x231_output_binding_audit.py",
        "0" * 64,
    )
    with pytest.raises(ValueError, match="target source hash mismatch"):
        audit.verify_target_sources()


def test_one_click_check_accepts_canonical_evidence() -> None:
    result = _run_cli("--check")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True


def test_one_click_check_rejects_tampered_evidence(tmp_path) -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x252_mutation_rejections"] = 7
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    result = _run_cli("--check", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is False


def test_markdown_is_generated_from_evidence() -> None:
    rendered = audit.render_markdown(EVIDENCE)
    assert "X235 协同变异假接受：**8/8**" in rendered
    assert "X252 拒绝：**8/8**" in rendered
    assert "合法控件：X235 **6/6**，X252 **6/6**" in rendered
    assert "REQUEST_CHANGES_TO_X235_CANONICAL_SCHEMA" in rendered


def test_no_remote_or_solver_resources_were_used() -> None:
    summary = EVIDENCE["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_repository_paths_are_relative() -> None:
    assert all(not Path(path).is_absolute() for path in audit.TARGET_SHA256)
