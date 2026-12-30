from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x157_x153_strict_gate_audit as x157  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def payload() -> dict:
    return x157.build_payload()


@pytest.fixture(scope="module")
def base_context() -> tuple[dict, dict, dict]:
    _, x48_payload, target, reference = x157._load_inputs()
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    name = sorted(source_cases)[0]
    source = source_cases[name]
    base = x157._canonical_case(name, target, reference, source)
    base["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    return base, reference, source


def test_target_artifact_hashes_are_pinned(payload: dict) -> None:
    assert payload["target"]["commit"] == x157.TARGET_COMMIT
    for rel, digest in payload["target"]["artifact_sha256"].items():
        assert x157._sha256_file(ROOT / rel) == digest


def test_target_identity_verification_passes() -> None:
    x157._verify_target_identity()


def test_preregistration_is_hash_bound(payload: dict) -> None:
    assert payload["target"]["prereg_sha256"] == x157._sha256_file(ROOT / x157.PREREG_REL)


def test_reference_basis_conversion(payload: dict) -> None:
    reference = payload["reference"]
    assert reference["ct_ref_wsa"] == pytest.approx(0.0031420662705313055, rel=0.0, abs=1.0e-18)
    assert reference["analytic_area_m2"] == pytest.approx(5.991554691192238, rel=1.0e-12)
    assert reference["ct_ref_analytic"] == pytest.approx(0.003145446292654411, rel=1.0e-12)
    assert reference["reference_conversion_factor"] == pytest.approx(1.0010757322831814, rel=1.0e-12)


def test_summary_matches_preregistered_counts(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["n_mutations"] == 14
    assert summary["n_x153_false_accept"] == 14
    assert summary["n_x153_correct_rejection"] == 0
    assert summary["n_x153_uncaught_crash"] == 0
    assert summary["n_x157_strict_rejected"] == 14
    assert summary["n_legal_controls"] == 9
    assert summary["n_x157_legal_controls_accepted"] == 9


def test_independent_recompute_covers_four_cases(payload: dict) -> None:
    recompute = payload["independent_recompute"]
    assert recompute["n_cases"] == 4
    assert recompute["n_source_hash_matches"] == 4
    assert recompute["n_strict_repaired_valid"] == 4
    assert recompute["max_physical_coefficient_relative_difference"] <= 1.0e-12


def test_findings_are_severity_ranked(payload: dict) -> None:
    assert [item["id"] for item in payload["findings"]] == [
        "X157-F1",
        "X157-F2",
        "X157-F3",
        "X157-F4",
        "X157-F5",
    ]
    assert [item["severity"] for item in payload["findings"]] == [
        "major",
        "major",
        "major",
        "major",
        "info",
    ]


def test_scope_makes_no_physical_claim(payload: dict) -> None:
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "stationarity_assessed": False,
        "physical_accuracy_claim": False,
    }


@pytest.mark.parametrize("name", x157.MUTATION_NAMES)
def test_each_mutation_is_false_accepted_by_x153(name: str, base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    case = copy.deepcopy(base)
    x157.apply_mutation(name, case, reference)
    assert x157._outcome(case, reference, source, strict=False)["kind"] == "false_accept"


@pytest.mark.parametrize("name", x157.MUTATION_NAMES)
def test_each_mutation_is_strictly_rejected_by_x157(name: str, base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    case = copy.deepcopy(base)
    x157.apply_mutation(name, case, reference)
    outcome = x157._outcome(case, reference, source, strict=True)
    assert outcome["kind"] == "correct_rejection"
    assert outcome["errors"]


@pytest.mark.parametrize("name", x157.LEGAL_CONTROL_NAMES)
def test_each_legal_control_is_accepted(name: str, payload: dict) -> None:
    row = next(item for item in payload["legal_controls"]["controls"] if item["name"] == name)
    assert row["x157_strict_accepted"] is True


def test_x153_accepts_fully_repaired_base(payload: dict) -> None:
    assert payload["mutation_suite"]["base_x153_outcome"] == "false_accept"


def test_strict_gate_requires_complete_labels(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    case = copy.deepcopy(base)
    case["coefficients"]["ct_normalization"] = "C_T = fx / S_analytic"
    errors = x157.strict_validate_case(case, reference, source)
    assert any("complete canonical" in error for error in errors)


def test_strict_gate_validates_optional_conversion_factor(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    case = copy.deepcopy(base)
    case["coefficients"]["reference_conversion_factor"] *= 1.01
    errors = x157.strict_validate_case(case, reference, source)
    assert any("reference_conversion_factor" in error for error in errors)


def test_strict_gate_authenticates_check_set(base_context: tuple[dict, dict, dict]) -> None:
    base, reference, source = base_context
    case = copy.deepcopy(base)
    case["checks"].append({"name": "fabricated", "pass": True})
    x157._refresh_summary_counts(case)
    errors = x157.strict_validate_case(case, reference, source)
    assert any("unexpected non-canonical checks" in error for error in errors)


def test_strict_json_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        x157.x153.load_json_bytes(b'{"a": 1, "a": 2}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(constant: str) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        x157.x153.load_json_bytes(('{"a": ' + constant + "}").encode())


@pytest.mark.parametrize(
    "value",
    [True, False, "1", None, math.nan, math.inf, 10**10000],
    ids=["bool_true", "bool_false", "string", "none", "nan", "inf", "giant_int"],
)
def test_number_rejects_bool_string_nonfinite_and_overflow(value: object) -> None:
    with pytest.raises(ValueError):
        x157.x153.number("value", value)


def test_evidence_round_trip_and_check(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x157.write_evidence(payload, out, md_out)
    assert x157.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == x157.SCHEMA


def test_check_rejects_tampered_json(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x157.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x153_false_accept"] = 13
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x157.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x157.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x157.check_evidence(out, md_out)


def test_cli_check_passes_after_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x157.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x157.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out


def test_markdown_contains_key_numbers_and_limits(payload: dict) -> None:
    text = x157.render_markdown(payload)
    assert "14/14" in text
    assert "9/9" in text
    assert "0.003145446292654411" in text
    assert "physical C_T accuracy" in text
    assert "待独立复核" in text
