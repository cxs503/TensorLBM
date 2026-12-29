from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).with_name("x97_stationarity_contract_audit.py")
SPEC = importlib.util.spec_from_file_location("x97_under_test", PATH)
assert SPEC is not None and SPEC.loader is not None
x97 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x97)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x97.build_payload()


def _nonpositive_row(name: str) -> dict:
    return next(row for row in x97.audit_nonpositive_cases() if row["name"] == name)


def test_nonpositive_case_count_is_four() -> None:
    assert len(x97.build_nonpositive_cases()) == 4


def test_zero_constant_is_x92_false_pass() -> None:
    row = _nonpositive_row("zero_constant")
    assert row["x92"]["accepted"] is True
    assert row["x92"]["result"]["stationary"] is True
    assert row["x92_false_pass"] is True


def test_negative_constant_is_x92_false_pass() -> None:
    row = _nonpositive_row("negative_constant")
    assert row["x92"]["accepted"] is True
    assert row["x92"]["result"]["stationary"] is True
    assert row["x92_false_pass"] is True


def test_zero_post_warmup_is_x92_false_pass() -> None:
    row = _nonpositive_row("zero_post_warmup")
    assert row["x92"]["result"]["stationary"] is True
    assert row["x92_false_pass"] is True


def test_negative_post_warmup_is_x92_false_pass() -> None:
    row = _nonpositive_row("negative_post_warmup")
    assert row["x92"]["result"]["stationary"] is True
    assert row["x92_false_pass"] is True


def test_x97_rejects_every_nonpositive_case() -> None:
    rows = x97.audit_nonpositive_cases()
    assert all(row["x97_rejected"] for row in rows)
    assert all(row["x97"]["error_type"] == "StationarityContractError" for row in rows)


def test_x97_positive_float_control_remains_stationary() -> None:
    result = x97.assess_stationarity_x97(
        [0.003142] * 100,
        total_steps=100,
        warmup_steps=20,
        flow_through_steps=10.0,
    )
    assert result["stationary"] is True
    assert result["input_contract"]["normalized_dtype"] == "float64"


def test_x97_nonpositive_error_names_physical_contract() -> None:
    with pytest.raises(x97.StationarityContractError, match="strictly positive"):
        x97.assess_stationarity_x97(
            [0.0] * 100,
            total_steps=100,
            warmup_steps=20,
            flow_through_steps=10.0,
        )


def test_legal_input_case_count_is_five() -> None:
    assert len(x97.build_legal_input_cases()) == 5


def test_object_float_is_x92_false_rejection() -> None:
    rows = x97.audit_legal_input_cases()
    row = next(item for item in rows if item["name"] == "object_float")
    assert row["x92"]["accepted"] is False
    assert row["x92_false_rejection"] is True


def test_fraction_list_is_x92_false_rejection() -> None:
    rows = x97.audit_legal_input_cases()
    row = next(item for item in rows if item["name"] == "fraction_list")
    assert row["x92"]["accepted"] is False
    assert row["x92_false_rejection"] is True


def test_object_fraction_is_x92_false_rejection() -> None:
    rows = x97.audit_legal_input_cases()
    row = next(item for item in rows if item["name"] == "object_fraction")
    assert row["x92"]["accepted"] is False
    assert row["x92_false_rejection"] is True


def test_x97_accepts_all_legal_inputs_and_matches_control() -> None:
    rows = x97.audit_legal_input_cases()
    assert all(row["x97"]["accepted"] for row in rows)
    assert all(row["x97_matches_control"] for row in rows)


def test_x97_normalizes_object_input_to_float64() -> None:
    values = np.array([0.003142] * 100, dtype=object)
    result = x97.assess_stationarity_x97(
        values, total_steps=100, warmup_steps=20, flow_through_steps=10.0
    )
    assert result["input_contract"]["normalized_dtype"] == "float64"
    assert result["stationary"] is True


def test_x97_does_not_mutate_input_sequence() -> None:
    values = [0.003142] * 100
    before = list(values)
    x97.assess_stationarity_x97(
        values, total_steps=100, warmup_steps=20, flow_through_steps=10.0
    )
    assert values == before


def test_duplicate_key_case_count_is_three() -> None:
    assert len(x97.build_duplicate_key_cases()) == 3


def test_x92_evidence_check_accepts_all_duplicate_key_mutations() -> None:
    rows = x97.build_duplicate_key_cases()
    assert all(row["x92_check_accepted"] for row in rows)


def test_strict_loader_rejects_all_duplicate_key_mutations() -> None:
    rows = x97.build_duplicate_key_cases()
    assert all(row["x97_strict_loader_rejected"] for row in rows)
    assert all(row["x97_strict_loader_error_type"] == "DuplicateKeyError" for row in rows)


def test_strict_json_loader_rejects_duplicate_key(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(x97.DuplicateKeyError):
        x97.load_json_strict(path)


def test_strict_json_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nan.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        x97.load_json_strict(path)


def test_duplicate_schema_records_first_and_last_semantics() -> None:
    rows = x97.build_duplicate_key_cases()
    row = next(item for item in rows if item["name"] == "duplicate_top_level_schema")
    assert row["first_key_value"] == "attacker-first"
    assert row["last_key_value"] == x97.X92.build_payload()["schema"]


def test_invalid_call_count_is_at_least_twenty(payload: dict) -> None:
    assert payload["summary"]["n_invalid_calls"] >= 20


def test_invalid_calls_are_all_rejected(payload: dict) -> None:
    assert payload["summary"]["n_invalid_x97_rejections"] == payload["summary"]["n_invalid_calls"]


def test_invalid_calls_have_zero_crashes(payload: dict) -> None:
    assert payload["summary"]["n_invalid_x97_crashes"] == 0


def test_invalid_calls_use_strict_contract_error(payload: dict) -> None:
    assert all(
        row["x97_error_type"] == "StationarityContractError"
        for row in payload["invalid_calls"]
    )


def test_fraction_overflow_is_rejected_without_crash(payload: dict) -> None:
    row = next(item for item in payload["invalid_calls"] if item["name"] == "fraction_overflow")
    assert row["x97_rejected"] is True
    assert row["x97_crashed"] is False


def test_thirteen_baseline_classifications_are_preserved(payload: dict) -> None:
    assert payload["summary"]["n_baseline_cases"] == 13
    assert payload["summary"]["n_baseline_classification_agreements"] == 13


def test_thirteen_baseline_expectations_are_preserved(payload: dict) -> None:
    assert payload["summary"]["n_baseline_expected_matches"] == 13


def test_four_archived_effective_classifications_are_preserved(payload: dict) -> None:
    assert payload["summary"]["n_archived_runs"] == 4
    assert payload["summary"]["n_archived_classification_agreements"] == 4
    assert payload["summary"]["n_archived_x46_agreements"] == 4


def test_four_archived_series_are_rejected_as_nonpositive(payload: dict) -> None:
    assert payload["summary"]["n_archived_x97_rejections"] == 4
    assert all(row["x97_rejected"] for row in payload["archived"]["runs"].values())


def test_payload_is_deterministic(payload: dict) -> None:
    assert x97._canonical(payload) == x97._canonical(x97.build_payload())


def test_all_acceptance_gates_pass(payload: dict) -> None:
    assert payload["all_acceptance_pass"] is True
    assert all(payload["acceptance"].values())


def test_scope_records_no_solver_or_remote_work(payload: dict) -> None:
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["node_hours"] == 0.0


def test_scope_binds_all_reviewed_sources(payload: dict) -> None:
    for key in (
        "x97_source_sha256",
        "x92_source_sha256",
        "x86_source_sha256",
        "x92_evidence_sha256",
        "x92_prereg_sha256",
        "x97_prereg_sha256",
    ):
        assert len(payload["scope"][key]) == 64


def test_three_severity_ranked_findings_are_present(payload: dict) -> None:
    assert [row["id"] for row in payload["findings"]] == ["X97-F1", "X97-F2", "X97-F3"]
    assert [row["severity"] for row in payload["findings"]] == ["high", "medium", "medium"]


def test_evidence_round_trip_and_check(payload: dict, tmp_path: Path) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x97.write_evidence(payload, out, md_out)
    assert x97.check_evidence(out, md_out)
    assert x97.load_json_strict(out)["schema"].endswith("/v1")


def test_check_rejects_tampered_json(payload: dict, tmp_path: Path) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x97.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_invalid_x97_crashes"] = 1
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x97.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(payload: dict, tmp_path: Path) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x97.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x97.check_evidence(out, md_out)


def test_check_rejects_duplicate_key_json(payload: dict, tmp_path: Path) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x97.write_evidence(payload, out, md_out)
    text = out.read_text(encoding="utf-8")
    text = text.replace('"schema":', '"schema": "attacker-first",\n  "schema":', 1)
    out.write_text(text, encoding="utf-8")
    assert not x97.check_evidence(out, md_out)


def test_markdown_contains_key_numbers_and_disposition(payload: dict) -> None:
    text = x97.render_markdown(payload)
    assert "X97 invalid-call rejections: **33/33**" in text
    assert "X92/X97 baseline classification agreements: **13/13**" in text
    assert "X97 physical-input rejections: **4/4**" in text
    assert "request_changes_to_x92_before_production_use" in text


def test_selftest_cli_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert x97.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero_after_write(
    payload: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x97.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x97.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
