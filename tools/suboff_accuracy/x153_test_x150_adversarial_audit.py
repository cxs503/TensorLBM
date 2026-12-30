"""Invariant and adversarial tests for the X153 audit of X150."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x153_x150_adversarial_audit as x153  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def payload() -> dict:
    return x153.build_payload()


@pytest.fixture(scope="module")
def evidence(payload: dict) -> dict:
    return x153.load_json(ROOT / x153.X150_REL)


@pytest.fixture(scope="module")
def originals(payload: dict) -> dict:
    return {str(case["name"]): case for case in x153.load_json(ROOT / x153.X48_REL)["cases"]}


@pytest.fixture(scope="module")
def reference(payload: dict) -> dict:
    target = payload["target"]
    return {
        "length_m": 4.356,
        "wsa_m2": 5.998,
        "ct_ref": target["cases"][0]["ct_ref"],
    }


@pytest.fixture(scope="module")
def analytic_area_m2(payload: dict) -> float:
    return float(payload["target"]["independent_area_m2"])


@pytest.fixture(scope="module")
def control(payload: dict, evidence: dict, reference: dict, analytic_area_m2: float) -> dict:
    return x153.make_repaired_control(evidence["cases"][0], reference, analytic_area_m2)


def test_schema_and_scope(payload: dict) -> None:
    assert payload["schema"] == x153.SCHEMA
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "stationarity_assessed": False,
        "physical_accuracy_claim": False,
    }


def test_reviewed_commit_is_pinned(payload: dict) -> None:
    assert payload["reviewed_commit"] == "61affcee3cb97842a10d1cc96b3e7d444696ab11"
    assert payload["base_commit"] == "d51a3440cc74370d891c6f5cc73a48681192f9c6"


def test_source_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest


def test_target_checker_false_accepts(payload: dict) -> None:
    assert payload["target"]["target_check_evidence_pass"] is True
    assert payload["target"]["target_repair_proposal_valid"] is True
    assert payload["summary"]["target_checker_false_accept"] is True


def test_stale_checks_are_four_of_four(payload: dict) -> None:
    assert payload["summary"]["stale_check_cases"] == 4
    assert payload["summary"]["n_cases"] == 4
    assert payload["summary"]["max_stale_check_relative_difference"] == pytest.approx(
        0.0010745763267357943, rel=1.0e-12
    )


def test_ambiguous_field_is_four_of_four(payload: dict) -> None:
    assert payload["summary"]["ambiguous_field_cases"] == 4
    assert payload["summary"]["ambiguous_field_ratio_max"] == pytest.approx(
        149.59849672255535, rel=1.0e-12
    )


def test_independent_force_algebra_is_preserved(payload: dict) -> None:
    assert payload["summary"]["independent_force_max_relative_error"] <= 1.0e-12
    assert payload["summary"]["independent_force_max_relative_error"] == pytest.approx(
        3.2896452241432685e-16, rel=1.0e-12
    )


def test_independent_area_crosscheck(payload: dict) -> None:
    assert payload["summary"]["area_crosscheck_relative_difference"] <= 1.0e-8
    for row in payload["target"]["cases"]:
        assert row["correction_crosscheck_relative_difference"] <= 1.0e-6


def test_ct_ref_mutations_are_accepted_by_target(payload: dict) -> None:
    assert payload["summary"]["ct_ref_mutations_accepted"] == 3
    assert payload["summary"]["ct_ref_mutations_total"] == 3
    assert all(item["accepted"] for item in payload["target"]["ct_ref_mutations"])


def test_patch_label_mismatch(payload: dict) -> None:
    assert payload["summary"]["patch_label_mismatch"] is True
    assert payload["target"]["patch_has_explicit_normalization_definition"] is False


def test_target_tests_have_blind_spots(payload: dict) -> None:
    assert payload["target"]["x150_test_blind_spots"] == {
        "asserts_embedded_check_refresh": False,
        "asserts_area_correction_field": False,
        "asserts_ct_ref_validation": False,
    }


def test_strict_gate_rejects_all_target_cases(payload: dict) -> None:
    assert payload["summary"]["strict_target_cases_rejected"] == 4
    assert all(errors for errors in payload["target_strict_errors"].values())


def test_strict_gate_rejects_twelve_mutations(payload: dict) -> None:
    assert payload["summary"]["strict_mutations_rejected"] == 12
    assert payload["summary"]["strict_mutations_total"] == 12
    assert all(item["rejected"] for item in payload["mutation_results"])


def test_strict_gate_accepts_four_repaired_controls(payload: dict) -> None:
    assert payload["summary"]["strict_controls_accepted"] == 4
    assert payload["summary"]["strict_controls_total"] == 4
    assert all(item["accepted"] for item in payload["control_results"])


@pytest.mark.parametrize("mutation", x153.MUTATIONS)
def test_each_predeclared_mutation_is_rejected(
    mutation: str, control: dict, originals: dict, reference: dict, analytic_area_m2: float
) -> None:
    mutated = x153.mutate_control(control, mutation)
    errors = x153.strict_validate_case(
        originals[str(control["name"])], mutated, reference, analytic_area_m2
    )
    assert errors, mutation


def test_repaired_control_is_accepted(
    control: dict, originals: dict, reference: dict, analytic_area_m2: float
) -> None:
    assert x153.strict_validate_case(
        originals[str(control["name"])], control, reference, analytic_area_m2
    ) == []


def test_target_ct_ref_reproduction(payload: dict, evidence: dict) -> None:
    reference = {
        "length_m": 4.356,
        "wsa_m2": 5.998,
        "ct_ref": evidence["reference"]["ct_ref"],
    }
    area = evidence["reference"]["analytic_area"]["analytic_richardson_m2"]
    original = x153.load_json(ROOT / x153.X48_REL)["cases"][0]
    for value in (0.123, None, "0.003142"):
        case = copy.deepcopy(original)
        case["coefficients"]["ct_ref"] = value
        migrated, _ = x153.x150.migrate_case(case, reference, area)
        assert migrated["coefficients"]["ct_ref"] == value


def test_evidence_round_trip(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x153.write_evidence(payload, out, md_out)
    assert x153.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == x153.SCHEMA


def test_check_rejects_tampered_json(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x153.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["stale_check_cases"] = 0
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x153.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x153.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x153.check_evidence(out, md_out)


def test_strict_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        x153.load_json(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(tmp_path: Path, constant: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + constant + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        x153.load_json(path)


@pytest.mark.parametrize("value", [True, False, "1", None, math.nan, math.inf])
def test_number_rejects_bool_string_and_nonfinite(value: object) -> None:
    with pytest.raises(ValueError):
        x153._number("value", value)


def test_cli_target_check_returns_one(capsys: pytest.CaptureFixture[str]) -> None:
    assert x153.main(["--check"]) == 1
    output = capsys.readouterr().out
    assert '"accepted": false' in output


def test_cli_evidence_check_returns_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x153.write_evidence(payload, out, md_out)
    assert x153.main(["--check-evidence", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out


def test_markdown_contains_key_numbers_and_limits(payload: dict) -> None:
    text = x153.render_markdown(payload)
    assert "149.598497" in text
    assert "0.0010745763267357943" in text
    assert "Request changes" in text
    assert "no solver" in text
    assert "pending independent review" in text


def test_payload_is_deterministic(payload: dict) -> None:
    assert x153.build_payload() == payload


def test_independence_limitations_are_explicit(payload: dict) -> None:
    text = " ".join(payload["independence_limitations"]).lower()
    assert "same executor and working-tree context" in text
    assert "no second-model or human review" in text
    assert "does not rerun the flow solver" in text


def test_predeclared_contract_is_recorded(payload: dict) -> None:
    contract = payload["predeclared_contract"]
    assert contract["tolerance"] == 1.0e-12
    assert contract["area_tolerance"] == 1.0e-8
    assert contract["correction_tolerance"] == 1.0e-6
    assert contract["mutations"] == list(x153.MUTATIONS)
    assert contract["normalization_definition"] == x153.NORMALIZATION_DEFINITION


def test_findings_are_severity_ranked(payload: dict) -> None:
    assert [item["id"] for item in payload["findings"]] == [
        "X153-F1",
        "X153-F2",
        "X153-F3",
        "X153-F4",
    ]
    assert [item["severity"] for item in payload["findings"][:3]] == ["major", "major", "major"]
