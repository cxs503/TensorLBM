from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x160_x157_strict_gate_audit as x160  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def payload() -> dict:
    return x160.build_payload()


@pytest.fixture(scope="module")
def base_context() -> tuple[dict, dict, dict]:
    return x160._base_context(with_conversion_factor=True)


def test_target_artifact_hashes_are_pinned(payload: dict) -> None:
    assert payload["target"]["commit"] == x160.TARGET_COMMIT
    for rel, digest in payload["target"]["artifact_sha256"].items():
        assert x160._sha256_file(ROOT / rel) == digest


def test_target_identity_verification_passes() -> None:
    x160._verify_target_identity()


def test_x160_preregistration_is_hash_bound_and_semantic(payload: dict) -> None:
    assert payload["prereg"]["sha256"] == x160.PINNED_X160_PREREG_SHA256
    assert payload["prereg"]["valid"] is True
    assert x160.validate_x160_prereg() == []


def test_x157_preregistration_is_hash_bound_and_semantic() -> None:
    assert x160.validate_x157_prereg(ROOT / x160.X157_PREREG_REL) == []


def test_original_x157_evidence_is_accepted(payload: dict) -> None:
    assert payload["original_evidence"]["x157_strict_accepted"] is True
    assert payload["original_evidence"]["x157_strict_errors"] == []
    assert payload["summary"]["n_original_evidence_accepted"] == 1


def test_summary_matches_preregistered_counts(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["n_mutations"] == 15
    assert summary["n_x157_false_accept"] == 15
    assert summary["n_x157_correct_rejection"] == 0
    assert summary["n_x157_uncaught_crash"] == 0
    assert summary["n_x160_strict_rejected"] == 15
    assert summary["n_x160_false_accept"] == 0
    assert summary["n_legal_controls"] == 9
    assert summary["n_x160_legal_controls_accepted"] == 9


def test_findings_are_severity_ranked(payload: dict) -> None:
    assert [item["id"] for item in payload["findings"]] == [
        "X160-F1",
        "X160-F2",
        "X160-F3",
        "X160-F4",
    ]
    assert [item["severity"] for item in payload["findings"]] == [
        "major",
        "major",
        "major",
        "info",
    ]
    assert [item["blocking"] for item in payload["findings"]] == [True, True, True, False]


def test_scope_makes_no_physical_claim(payload: dict) -> None:
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "stationarity_assessed": False,
        "physical_accuracy_claim": False,
    }


@pytest.mark.parametrize("name", x160.MUTATION_NAMES)
def test_x157_false_accepts_each_predeclared_mutation(name: str, payload: dict) -> None:
    row = next(item for item in payload["mutation_suite"]["mutations"] if item["name"] == name)
    assert row["x157_outcome"] == "false_accept"
    assert row["x157_errors"] == []


@pytest.mark.parametrize("name", x160.MUTATION_NAMES)
def test_x160_rejects_each_predeclared_mutation(name: str, payload: dict) -> None:
    row = next(item for item in payload["mutation_suite"]["mutations"] if item["name"] == name)
    assert row["x160_outcome"] == "correct_rejection"
    assert row["x160_errors"]


@pytest.mark.parametrize("name", x160.LEGAL_CONTROL_NAMES)
def test_x160_accepts_each_legal_control(name: str, payload: dict) -> None:
    row = next(item for item in payload["legal_controls"]["controls"] if item["name"] == name)
    assert row["x157_outcome"] == "false_accept"
    assert row["x160_strict_accepted"] is True
    assert row["x160_errors"] == []


def test_strict_case_validator_accepts_base(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    assert x160.strict_validate_case(base, reference, source) == []


def test_strict_case_validator_forbids_canonical_case(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    errors = x160.strict_validate_case(base, reference, source, canonical_case=base)
    assert any("caller-supplied canonical_case is forbidden" in error for error in errors)


def test_strict_case_validator_rejects_forged_reference(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    forged = copy.deepcopy(reference)
    forged["ct_ref_analytic"] *= 1.01
    errors = x160.strict_validate_case(base, forged, source)
    assert any("pinned archived reference" in error for error in errors)


def test_strict_case_validator_rejects_forged_source(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    forged = copy.deepcopy(source)
    forged["inputs"]["raw_fx"][0]["fx"] += 1.0
    errors = x160.strict_validate_case(base, reference, forged)
    assert any("pinned archived source" in error for error in errors)


def test_strict_case_validator_rejects_non_dict_source_without_crashing(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, _ = base_context
    errors = x160.strict_validate_case(base, reference, None)  # type: ignore[arg-type]
    assert any("source case is not present" in error for error in errors)
    assert any("malformed case" in error for error in errors)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (False, 0),
        (True, 1),
        (14, 14.0),
        (0.0, False),
    ],
    ids=["false_zero", "true_one", "int_float", "float_bool"],
)
def test_strict_typed_equal_rejects_coercions(left: object, right: object) -> None:
    assert x160._strict_typed_equal(left, right) is False


def test_strict_typed_equal_accepts_reordered_dict() -> None:
    assert x160._strict_typed_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}) is True


def test_strict_diff_reports_type_path() -> None:
    errors = x160._strict_diff({"scope": {"solver_steps": False}}, {"scope": {"solver_steps": 0}})
    assert errors == ["$.scope.solver_steps: type bool != int"]


def test_evidence_round_trip_passes_strict_check(tmp_path: Path, payload: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x160.write_evidence(payload, out, md_out)
    monkeypatch.setattr(x160, "build_payload", lambda: payload)
    assert x160.check_evidence(out, md_out)


def test_check_rejects_type_coerced_json(tmp_path: Path, payload: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x160.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_mutations"] = 15.0
    out.write_text(json.dumps(tampered), encoding="utf-8")
    monkeypatch.setattr(x160, "build_payload", lambda: payload)
    assert not x160.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x160.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    monkeypatch.setattr(x160, "build_payload", lambda: payload)
    assert not x160.check_evidence(out, md_out)


def test_cli_check_passes_after_write(tmp_path: Path, payload: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x160.write_evidence(payload, out, md_out)
    monkeypatch.setattr(x160, "build_payload", lambda: payload)
    assert x160.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out


def test_cli_check_mutation_returns_one(capsys: pytest.CaptureFixture[str]) -> None:
    assert x160.main(["--check-mutation", "evidence_n_mutations_int_to_float"]) == 1
    output = capsys.readouterr().out
    assert "evidence_n_mutations_int_to_float" in output
    assert "correct_rejection" in output


def test_cli_unknown_mutation_returns_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert x160.main(["--check-mutation", "not_a_mutation"]) == 2
    assert "unknown mutation" in capsys.readouterr().out


def test_markdown_contains_key_numbers_and_limits(payload: dict) -> None:
    text = x160.render_markdown(payload)
    assert "15/15" in text
    assert "9/9" in text
    assert "canonical_case" in text
    assert "type coercion" in text
    assert "preregistration semantic drift" in text
    assert "physical C_T accuracy" in text
    assert "待独立复核" in text


def test_source_files_include_target_and_x160_artifacts(payload: dict) -> None:
    files = payload["source_files"]
    assert files["tools/suboff_accuracy/x157_x153_strict_gate_audit.py"] == x160.TARGET_HASHES[
        "tools/suboff_accuracy/x157_x153_strict_gate_audit.py"
    ]
    assert files["docs/suboff_accuracy/X160_prereg.json"] == x160.PINNED_X160_PREREG_SHA256
    assert files["tools/suboff_accuracy/x160_x157_strict_gate_audit.py"] == x160._sha256_file(
        ROOT / "tools/suboff_accuracy/x160_x157_strict_gate_audit.py"
    )
    assert files["tools/suboff_accuracy/x160_test_x157_strict_gate_audit.py"] == x160._sha256_file(
        ROOT / "tools/suboff_accuracy/x160_test_x157_strict_gate_audit.py"
    )


def test_original_evidence_type_coercion_has_type_error(payload: dict) -> None:
    row = next(item for item in payload["mutation_suite"]["mutations"] if item["name"] == "evidence_n_mutations_int_to_float")
    assert any("type float != int" in error for error in row["x160_errors"])


def test_prereg_drift_has_pinned_hash_error(payload: dict) -> None:
    row = next(item for item in payload["mutation_suite"]["mutations"] if item["name"] == "prereg_wrong_lane")
    assert any("pinned X157 prediction" in error for error in row["x160_errors"])
    assert any("lane must be X157" in error for error in row["x160_errors"])
