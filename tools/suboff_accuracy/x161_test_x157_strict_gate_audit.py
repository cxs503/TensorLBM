from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x161_x157_strict_gate_audit as x161  # noqa: E402


@pytest.fixture(scope="module")
def payload(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return x161.build_payload(tmp_path_factory.mktemp("x161_payload"))


@pytest.fixture(scope="module")
def x157_payload() -> dict[str, Any]:
    return x161.x157.x153.load_json(x161.x157.DEFAULT_OUT)


@pytest.fixture(scope="module")
def x157_markdown() -> str:
    return (x161.REPO_ROOT / x161.x157.DEFAULT_MD_OUT).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def base_context() -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    _, x48_payload, target, reference = x161.x157._load_inputs()
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    source_case = source_cases[sorted(source_cases)[0]]
    base = x161.x157._canonical_case(str(source_case["name"]), target, reference, source_case)
    base["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    return base, reference, source_case


def _write_payload(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_target_identity_is_pinned() -> None:
    x161._verify_target_identity()
    assert x161.TARGET_COMMIT == "9bc1e908241c74c92b37922878724eec919afad9"


def test_payload_summary_matches_preregistration(payload: dict[str, Any]) -> None:
    assert payload["summary"] == {
        "n_evidence_type_mutations": 11,
        "n_x157_evidence_false_accept": 9,
        "n_x161_evidence_strict_rejected": 11,
        "n_legal_controls": 4,
        "n_x161_legal_controls_accepted": 4,
        "n_semantic_injections": 14,
        "n_x157_injection_false_accept": 6,
        "n_x161_injection_strict_rejected": 14,
        "n_injection_prediction_mismatch": 1,
        "n_supplementary_evidence_mutations": 2,
        "n_x157_supplementary_evidence_false_accept": 2,
        "n_x161_supplementary_evidence_strict_rejected": 2,
        "n_supplementary_injections": 2,
        "n_x157_supplementary_injection_false_accept": 2,
        "n_x161_supplementary_injection_strict_rejected": 2,
    }


def test_findings_are_severity_ranked(payload: dict[str, Any]) -> None:
    assert [item["id"] for item in payload["findings"]] == ["X161-F1", "X161-F2", "X161-F3"]
    assert [item["severity"] for item in payload["findings"]] == ["high", "high", "info"]
    assert [item["blocking"] for item in payload["findings"]] == [True, True, False]


def test_scope_makes_no_physical_claim(payload: dict[str, Any]) -> None:
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "stationarity_assessed": False,
        "physical_accuracy_claim": False,
    }


@pytest.mark.parametrize("left,right", [(True, 1), (False, 0), (14, 14.0), (0.0, -0.0), (1, 1.0)])
def test_strict_json_equal_rejects_python_coercions(left: object, right: object) -> None:
    assert not x161.strict_json_equal(left, right)


@pytest.mark.parametrize(
    "value",
    [
        {"a": [1, 2.0, True, None, "x"]},
        [1, 2.0, False],
        -0.0,
        14,
        14.0,
    ],
)
def test_strict_json_equal_accepts_identical_json_values(value: object) -> None:
    assert x161.strict_json_equal(copy.deepcopy(value), value)


@pytest.mark.parametrize("name", x161.EVIDENCE_MUTATION_NAMES)
def test_each_evidence_type_mutation_is_false_accepted_by_x157_and_rejected_by_x161(
    name: str,
    tmp_path: Path,
    x157_payload: dict[str, Any],
    x157_markdown: str,
) -> None:
    mutated = copy.deepcopy(x157_payload)
    x161.apply_evidence_mutation(name, mutated)
    out = tmp_path / f"{name}.json"
    md_out = tmp_path / "evidence.md"
    _write_payload(out, mutated)
    md_out.write_text(x157_markdown, encoding="utf-8")
    expected_x157_accept = name not in {
        "summary_node_hours_float_to_false",
        "summary_node_hours_signed_zero",
    }
    assert x161.x157.check_evidence(out, md_out) is expected_x157_accept
    assert x161.strict_check_evidence(out, md_out) is False


@pytest.mark.parametrize("name", x161.SUPPLEMENTARY_EVIDENCE_MUTATION_NAMES)
def test_supplementary_evidence_probes_are_false_accepted_by_x157_and_rejected_by_x161(
    name: str,
    tmp_path: Path,
    x157_payload: dict[str, Any],
    x157_markdown: str,
) -> None:
    mutated = copy.deepcopy(x157_payload)
    x161.apply_evidence_mutation(name, mutated)
    out = tmp_path / f"{name}.json"
    md_out = tmp_path / "evidence.md"
    _write_payload(out, mutated)
    md_out.write_text(x157_markdown, encoding="utf-8")
    assert x161.x157.check_evidence(out, md_out) is True
    assert x161.strict_check_evidence(out, md_out) is False


@pytest.mark.parametrize("name", x161.LEGAL_CONTROL_NAMES)
def test_each_legal_serialization_control_is_accepted(
    name: str,
    tmp_path: Path,
    x157_payload: dict[str, Any],
    x157_markdown: str,
) -> None:
    out = tmp_path / f"control_{name}.json"
    md_out = tmp_path / "evidence.md"
    x161._write_json_variant(out, copy.deepcopy(x157_payload), name)
    md_out.write_text(x157_markdown, encoding="utf-8")
    assert x161.x157.check_evidence(out, md_out) is True
    assert x161.strict_check_evidence(out, md_out) is True


@pytest.mark.parametrize("name", x161.x157.MUTATION_NAMES)
def test_canonical_injection_is_rejected_by_x161(
    name: str,
    base_context: tuple[dict[str, Any], dict[str, float], dict[str, Any]],
) -> None:
    base, reference, source = base_context
    case = copy.deepcopy(base)
    x161.x157.apply_mutation(name, case, reference)
    x157_errors = x161.x157.strict_validate_case(case, reference, source, canonical_case=case)
    x161_errors = x161.strict_validate_case(case, reference, source, canonical_case=case)
    assert (not x157_errors) == (name in x161.EXPECTED_INJECTION_FALSE_ACCEPTS)
    assert x161_errors


@pytest.mark.parametrize("name", x161.SUPPLEMENTARY_INJECTION_NAMES)
def test_supplementary_canonical_injections_are_rejected_by_x161(
    name: str,
    base_context: tuple[dict[str, Any], dict[str, float], dict[str, Any]],
) -> None:
    base, reference, source = base_context
    case = copy.deepcopy(base)
    if name == "summary_max_fx_summary_scaled_error_missing":
        case["summary"].pop("max_fx_summary_scaled_error")
    elif name == "summary_fx_last_scaled_error_missing":
        case["summary"].pop("fx_last_scaled_error")
    else:
        raise AssertionError(name)
    x157_errors = x161.x157.strict_validate_case(case, reference, source, canonical_case=case)
    x161_errors = x161.strict_validate_case(case, reference, source, canonical_case=case)
    assert x157_errors == []
    assert x161_errors


def test_legitimate_canonical_case_is_accepted(
    base_context: tuple[dict[str, Any], dict[str, float], dict[str, Any]],
) -> None:
    _, reference, source = base_context
    derived = x161._derive_canonical_case(reference, source)
    assert x161.strict_validate_case(derived, reference, source, canonical_case=derived) == []


def test_strict_json_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        x161.x157.x153.load_json_bytes(b'{"a": 1, "a": 2}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(constant: str) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        x161.x157.x153.load_json_bytes(('{"a": ' + constant + "}").encode())


def test_evidence_round_trip_and_check(tmp_path: Path, payload: dict[str, Any]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x161.write_evidence(payload, out, md_out)
    assert x161.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == x161.SCHEMA


def test_check_rejects_type_tampered_json(tmp_path: Path, payload: dict[str, Any]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x161.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_evidence_type_mutations"] = float(tampered["summary"]["n_evidence_type_mutations"])
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x161.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict[str, Any]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x161.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x161.check_evidence(out, md_out)


def test_cli_check_passes_after_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x161.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x161.main(["--check-evidence", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out


def test_markdown_contains_key_numbers_and_limits(payload: dict[str, Any]) -> None:
    text = x161.render_markdown(payload)
    assert "9/11" in text
    assert "6/14" in text
    assert "2/2" in text
    assert "4/4" in text
    assert "physical C_T accuracy" in text
    assert "待独立复核" in text
