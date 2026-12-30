"""Tests for the X256 X252 residual benchmark_meta schema audit."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x256_x252_meta_schema_audit as audit

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = json.loads(audit.DEFAULT_JSON.read_text(encoding="utf-8"))
INPUTS = audit._load_inputs()
MUTATION_NAMES = audit.MUTATION_NAMES
CONTROL_NAMES = audit.CONTROL_NAMES


@pytest.fixture(scope="module")
def bundle() -> dict:
    return EVIDENCE


def _mutation(name: str) -> dict:
    return next(row for row in EVIDENCE["mutation_audit"] if row["name"] == name)


def _control(name: str) -> dict:
    return next(row for row in EVIDENCE["legal_controls"] if row["name"] == name)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(Path(audit.__file__)), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_preregistration_hash_is_bound() -> None:
    assert EVIDENCE["prereg_sha256"] == audit._sha256(audit.PREREG)


def test_target_hashes_match_repository() -> None:
    assert EVIDENCE["reviewed_target_commit"] == audit.REVIEWED_X252_COMMIT
    for relative, expected in audit.TARGET_SHA256.items():
        assert audit._sha256(ROOT / relative) == expected


def test_mutation_names_are_exactly_predeclared() -> None:
    prereg = json.loads(audit.PREREG.read_text(encoding="utf-8"))
    assert [row["name"] for row in EVIDENCE["mutation_audit"]] == list(MUTATION_NAMES)
    assert list(MUTATION_NAMES) == prereg["mutations"]


def test_control_names_are_exactly_predeclared() -> None:
    prereg = json.loads(audit.PREREG.read_text(encoding="utf-8"))
    assert [row["name"] for row in EVIDENCE["legal_controls"]] == list(CONTROL_NAMES)
    assert list(CONTROL_NAMES) == prereg["controls"]


def test_summary_matches_preregistered_magnitude(bundle: dict) -> None:
    assert bundle["summary"] == {
        "mutation_total": 4,
        "x235_false_accepts": 4,
        "x252_false_accepts": 4,
        "persisted_output_mutations": 4,
        "x256_strict_rejections": 4,
        "legal_control_total": 6,
        "x235_legal_accepts": 6,
        "x252_legal_accepts": 6,
        "x256_strict_legal_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_target_gates_false_accept_and_strict_gate_rejects_each_mutation(name: str) -> None:
    row = _mutation(name)
    assert row["x235_errors"] == []
    assert row["x235_accepted"] is True
    assert row["x252_errors"] == []
    assert row["x252_accepted"] is True
    assert row["persisted_in_merged"] is True
    assert row["strict_rejected"] is True
    assert any("benchmark_meta." in error and "unbound extra key" in error for error in row["strict_errors"])


@pytest.mark.parametrize("name", CONTROL_NAMES)
def test_all_gates_accept_each_legal_control(name: str) -> None:
    row = _control(name)
    assert row["x235_accepted"] is True
    assert row["x252_accepted"] is True
    assert row["strict_accepted"] is True
    assert row["strict_errors"] == []
    assert row["n_samples"] == 4


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_strict_gate_rejects_direct_coherent_replay(name: str) -> None:
    current, _, _ = audit._mutate_current(INPUTS["raw_current"], name)
    merged = audit._safe_merge(INPUTS["previous"], current)
    errors = audit.strict_validate_residual_meta(INPUTS["previous"], current, merged)
    assert errors
    assert any("unbound extra key" in error for error in errors)


def test_strict_gate_accepts_canonical_direct_replay() -> None:
    merged = audit._safe_merge(INPUTS["previous"], INPUTS["raw_current"])
    assert audit.strict_validate_residual_meta(INPUTS["previous"], INPUTS["raw_current"], merged) == []


def test_strict_gate_preserves_benign_meta_note_control() -> None:
    _, previous, current, merged = next(
        case for case in audit.x252._control_cases(INPUTS) if case[0] == "benign_audit_note"
    )
    assert current["benchmark_meta"]["audit_note"] == "legal non-physics metadata"
    assert audit.strict_validate_residual_meta(previous, current, merged) == []


def test_strict_gate_rejects_missing_canonical_meta_key() -> None:
    artifact = copy.deepcopy(INPUTS["raw_current"])
    artifact["benchmark_meta"].pop("anchor")
    errors = audit._meta_key_errors(artifact, "current")
    assert "current.benchmark_meta.anchor: missing" in errors


def test_strict_gate_rejects_arbitrary_extra_meta_key() -> None:
    current = copy.deepcopy(INPUTS["raw_current"])
    current["benchmark_meta"]["unreviewed_extension"] = {"value": 1}
    merged = audit._safe_merge(INPUTS["previous"], current)
    errors = audit.strict_validate_residual_meta(INPUTS["previous"], current, merged)
    assert any("benchmark_meta.unreviewed_extension: unbound extra key" in error for error in errors)


def test_strict_gate_does_not_mutate_inputs() -> None:
    current, _, _ = audit._mutate_current(INPUTS["raw_current"], MUTATION_NAMES[0])
    merged = audit._safe_merge(INPUTS["previous"], current)
    before = copy.deepcopy((INPUTS["previous"], current, merged))
    audit.strict_validate_residual_meta(INPUTS["previous"], current, merged)
    assert (INPUTS["previous"], current, merged) == before


def test_build_is_deterministic() -> None:
    assert audit.build_evidence(INPUTS) == EVIDENCE


def test_validate_evidence_accepts_canonical() -> None:
    assert audit.validate_evidence(EVIDENCE) == []


def test_validate_evidence_accepts_json_roundtrip() -> None:
    assert audit.validate_evidence(json.loads(json.dumps(EVIDENCE))) == []


def test_validate_evidence_rejects_summary_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x252_false_accepts"] = 3
    assert audit.validate_evidence(changed)


def test_validate_evidence_rejects_input_series_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["mutation_audit"][0]["value"] = "TAMPERED"
    assert audit.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["engineering_acceptance"] = "PASS"
    assert audit.validate_evidence(changed)


def test_target_hash_mismatch_fails_closed(monkeypatch) -> None:
    monkeypatch.setitem(
        audit.TARGET_SHA256,
        "tools/suboff_accuracy/x252_x235_coherent_schema_audit.py",
        "0" * 64,
    )
    with pytest.raises(ValueError, match="target source hash mismatch"):
        audit.verify_target_sources()


def test_one_click_check_accepts_canonical_evidence() -> None:
    result = _run_cli("--check")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True


def test_one_click_check_rejects_tampered_evidence(tmp_path: Path) -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x256_strict_rejections"] = 3
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    result = _run_cli("--check", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is False


def test_markdown_is_generated_from_evidence() -> None:
    rendered = audit.render_markdown(EVIDENCE)
    assert "X235 false accepts: **4/4**" in rendered
    assert "X252 false accepts: **4/4**" in rendered
    assert "X256 strict rejections: **4/4**" in rendered
    assert "合法控件" not in rendered or "6/6" in rendered
    assert "REQUEST_CHANGES" in rendered


def test_no_remote_or_solver_resources_were_used() -> None:
    summary = EVIDENCE["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_repository_paths_are_relative() -> None:
    assert all(not Path(path).is_absolute() for path in audit.TARGET_SHA256)
