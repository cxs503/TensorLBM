from __future__ import annotations

import importlib.util
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_x95_test_target", ROOT / "tools/suboff_accuracy/x95_x02_stationarity_contract.py"
)
assert SPEC is not None and SPEC.loader is not None
x95 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x95)


@pytest.fixture(scope="module")
def payload():
    return x95.build_payload()


@pytest.mark.parametrize("case", x95.invalid_cases(), ids=lambda case: case["id"])
def test_every_invalid_case_is_rejected_without_crash(case):
    result = x95.assess_stationarity_strict(**case["inputs"])
    assert result["status"] == x95.INVALID
    assert result["valid"] is False
    assert result["stationary"] is False
    assert result["invalid_checks"]


def test_invalid_audit_reproduces_predeclared_x02_failure_magnitude(payload):
    audit = payload["invalid_audit"]
    assert audit["n_cases"] == 20
    assert audit["n_x02_false_steady"] == 11
    assert audit["n_x02_crashes"] == 4
    assert audit["n_x02_invalid_accepted"] == 16
    assert audit["n_x02_invalid_not_stationary"] == 5
    assert audit["n_x02_explicit_rejections"] == 0
    assert audit["n_x95_rejections"] == 20
    assert audit["n_x95_false_accepts"] == 0
    assert audit["n_x95_crashes"] == 0
    assert payload["summary"]["predicted_magnitude_matches"] is True


@pytest.mark.parametrize("case", x95.legal_cases(), ids=lambda case: case["id"])
def test_every_legal_control_matches_x02_and_expected_status(case):
    strict = x95.assess_stationarity_strict(**case["inputs"])
    assert strict["valid"] is True
    assert strict["status"] == case["expected"]
    assert strict["stationary"] is (case["expected"] == x95.STEADY)


def test_legal_control_audit_has_full_agreement(payload):
    assert payload["legal_controls"]["n_cases"] == 20
    assert payload["legal_controls"]["n_agreements"] == 20
    assert all(row["agreement"] for row in payload["legal_controls"]["rows"])


def test_real_table_status_and_gate_classifications_are_unchanged(payload):
    replay = payload["real_table_replay"]
    assert replay["n_rows"] == 26
    assert replay["n_status_agreements"] == 26
    assert replay["n_gate_agreements"] == 26
    assert replay["n_stationary"] == 0
    assert replay["n_not_stationary"] == 11
    assert replay["n_withheld"] == 15
    assert replay["n_invalid"] == 0
    assert replay["n_gate_eligible"] == 0
    assert replay["n_comparable_main_anchor_rows"] == 4
    assert all(row["max_numeric_difference"] == 0.0 for row in replay["rows"])


def test_exact_threshold_boundaries_are_inclusive():
    result = x95.assess_stationarity_strict(
        warmup_flow_through=2,
        sample_fraction=0.2,
        half_mean_drift_pct=2,
        linear_trend_pct=1,
        ci95_pct=1,
    )
    assert result["status"] == x95.STEADY
    assert result["failed_checks"] == []


def test_integer_and_fraction_real_values_are_accepted():
    result = x95.assess_stationarity_strict(
        warmup_flow_through=Fraction(5, 2),
        sample_fraction=1,
        half_mean_drift_pct=0,
        linear_trend_pct=0,
        ci95_pct=0,
    )
    assert result["status"] == x95.STEADY
    assert result["values"]["warmup_flow_through"] == 2.5


def test_boolean_is_rejected_even_when_numerically_equal():
    result = x95.assess_stationarity_strict(
        warmup_flow_through=True,
        sample_fraction=False,
        half_mean_drift_pct=False,
        linear_trend_pct=False,
        ci95_pct=False,
    )
    assert result["status"] == x95.INVALID
    assert result["invalid_checks"]["warmup_flow_through"] == "not_real"
    assert result["invalid_checks"]["sample_fraction"] == "not_real"


def test_decimal_is_rejected_as_non_real_without_crash():
    result = x95.assess_stationarity_strict(
        warmup_flow_through=Decimal("2.0"),
        sample_fraction=0.5,
        half_mean_drift_pct=0.0,
        linear_trend_pct=0.0,
        ci95_pct=0.0,
    )
    assert result["status"] == x95.INVALID
    assert result["invalid_checks"]["warmup_flow_through"] == "not_real"


def test_missing_is_withheld_but_invalid_takes_precedence():
    missing = x95.assess_stationarity_strict(
        warmup_flow_through=2.0,
        sample_fraction=0.5,
        half_mean_drift_pct=0.0,
        linear_trend_pct=None,
        ci95_pct=0.0,
    )
    assert missing["status"] == x95.WITHHELD
    assert missing["valid"] is True
    invalid = x95.assess_stationarity_strict(
        warmup_flow_through=1.0,
        sample_fraction=0.5,
        half_mean_drift_pct=0.0,
        linear_trend_pct=None,
        ci95_pct=float("nan"),
    )
    assert invalid["status"] == x95.INVALID
    assert invalid["failed_checks"] == ["warmup_flow_through<2.0"]
    assert invalid["missing_checks"] == ["linear_trend_pct"]


def test_negative_zero_is_valid_and_sample_fraction_one_is_allowed():
    result = x95.assess_stationarity_strict(
        warmup_flow_through=2.0,
        sample_fraction=1.0,
        half_mean_drift_pct=-0.0,
        linear_trend_pct=-0.0,
        ci95_pct=-0.0,
    )
    assert result["status"] == x95.STEADY


def test_payload_is_deterministic(payload):
    assert x95._canonical(payload) == x95._canonical(x95.build_payload())


def test_payload_is_strict_json_without_nonfinite_tokens(payload):
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)

    def reject_constant(value):
        raise AssertionError(f"non-finite JSON token: {value}")

    json.loads(text, parse_constant=reject_constant)
    # The strings are retained only as explicit invalid-input evidence.
    assert payload["invalid_audit"]["rows"][0]["inputs"]["warmup_flow_through"] == "NaN"


def test_evidence_round_trip_and_check(tmp_path: Path):
    out = tmp_path / "evidence.md"
    x95.write_evidence(x95.build_payload(), out)
    assert x95.check_evidence(out)
    assert x95._extract_payload(out.read_text(encoding="utf-8"))["schema"] == x95.SCHEMA


def test_check_rejects_tampered_json(tmp_path: Path):
    out = tmp_path / "evidence.md"
    payload = x95.build_payload()
    payload["summary"]["n_x95_rejections"] = 19
    out.write_text(x95.render_markdown(payload), encoding="utf-8")
    assert not x95.check_evidence(out)


def test_check_rejects_tampered_markdown(tmp_path: Path):
    out = tmp_path / "evidence.md"
    x95.write_evidence(x95.build_payload(), out)
    out.write_text(out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x95.check_evidence(out)



def test_check_rejects_missing_or_duplicate_payload_markers(tmp_path: Path):
    out = tmp_path / "evidence.md"
    x95.write_evidence(x95.build_payload(), out)
    text = out.read_text(encoding="utf-8")
    out.write_text(text.replace(x95.PAYLOAD_BEGIN, ""), encoding="utf-8")
    assert not x95.check_evidence(out)
    out.write_text(text + "\n" + x95.PAYLOAD_BEGIN + "\n", encoding="utf-8")
    assert not x95.check_evidence(out)


def test_check_missing_file_returns_false(tmp_path: Path):
    assert not x95.check_evidence(tmp_path / "missing.md")

def test_duplicate_json_keys_are_rejected():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        json.loads('{"a": 1, "a": 2}', object_pairs_hook=x95._reject_duplicate_keys)


def test_markdown_contains_key_numbers_and_disposition(payload):
    text = x95.render_markdown(payload)
    assert "X02 false steady: **11/20**" in text
    assert "X02 crashes: **4/20**" in text
    assert "X95 rejections: **20/20**" in text
    assert "Status agreements: **26/26**" in text
    assert "request_changes_before_external_or_untyped_use" in text
    assert "pending_independent_review" in text


def test_scope_records_no_solver_or_remote_work_and_binds_sources(payload):
    scope = payload["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["node_hours"] == 0.0
    reviewed = payload["reviewed"]
    for path_key, hash_key in (
        ("x02_generator", "x02_generator_sha256"),
        ("x02_table", "x02_table_sha256"),
        ("x65_evidence", "x65_evidence_sha256"),
        ("prereg", "prereg_sha256"),
    ):
        assert reviewed[hash_key] == x95._sha256(reviewed[path_key])


def test_findings_are_severity_ranked_and_evidence_bound(payload):
    findings = payload["findings"]
    assert [item["id"] for item in findings] == ["X95-F1", "X95-F2", "X95-F3", "X95-F4", "X95-F5"]
    assert [item["severity"] for item in findings] == ["HIGH", "HIGH", "HIGH", "MEDIUM", "MEDIUM"]
    assert all(item["evidence"] and item["remediation"] for item in findings)


def test_selftest_cli_returns_zero(capsys):
    assert x95.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero_after_write(tmp_path: Path, capsys):
    out = tmp_path / "evidence.md"
    assert x95.main(["--out", str(out)]) == 0
    capsys.readouterr()
    assert x95.main(["--check", "--out", str(out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
