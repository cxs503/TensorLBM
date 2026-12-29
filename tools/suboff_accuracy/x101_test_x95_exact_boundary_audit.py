from __future__ import annotations

import importlib.util
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_x101_test_target", ROOT / "tools/suboff_accuracy/x101_x95_exact_boundary_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
x101 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x101)


@pytest.fixture(scope="module")
def payload():
    return x101.build_payload()


@pytest.mark.parametrize("case", x101.boundary_cases(), ids=lambda case: case["id"])
def test_each_exact_boundary_violation_is_a_false_steady_in_x95(case):
    x95 = x101._load_x95()
    old = x95.assess_stationarity_strict(**case["inputs"])
    exact = x101.assess_stationarity_exact(**case["inputs"])
    assert case["float_value"] == case["float_threshold"]
    assert old["status"] == x101.STEADY
    assert old["stationary"] is True
    assert exact["status"] == x101.NOT_STEADY
    assert exact["stationary"] is False
    assert exact["failed_checks"]


def test_boundary_summary_is_five_of_five(payload):
    audit = payload["boundary_audit"]
    assert audit["n_cases"] == 5
    assert audit["n_float_collapsed"] == 5
    assert audit["n_x95_false_steady"] == 5
    assert audit["n_exact_corrections"] == 5
    assert all(row["x95_false_steady"] and row["exact_correct"] for row in audit["rows"])


@pytest.mark.parametrize("case", x101.exact_legal_controls(), ids=lambda case: case["id"])
def test_exact_rational_legal_controls(case):
    result = x101.assess_stationarity_exact(**case["inputs"])
    assert result["status"] == case["expected"]
    assert result["valid"] is True


def test_x95_legal_controls_are_unchanged(payload):
    replay = payload["control_replay"]["x95_legal"]
    assert replay["n_cases"] == 20
    assert replay["n_agreements"] == 20
    assert all(row["agreement"] for row in replay["rows"])


def test_x95_invalid_controls_remain_rejected(payload):
    replay = payload["control_replay"]["x95_invalid"]
    assert replay["n_cases"] == 20
    assert replay["n_rejections"] == 20
    assert all(row["rejected"] for row in replay["rows"])


def test_exact_gate_accepts_exact_threshold_fractions():
    result = x101.assess_stationarity_exact(
        warmup_flow_through=Fraction(2),
        sample_fraction=Fraction(1, 5),
        half_mean_drift_pct=Fraction(2),
        linear_trend_pct=Fraction(1),
        ci95_pct=Fraction(1),
    )
    assert result["status"] == x101.STEADY
    assert result["failed_checks"] == []


def test_exact_gate_handles_huge_fraction_without_float_overflow():
    result = x101.assess_stationarity_exact(
        warmup_flow_through=Fraction(10**1000),
        sample_fraction=Fraction(1, 2),
        half_mean_drift_pct=Fraction(0),
        linear_trend_pct=Fraction(0),
        ci95_pct=Fraction(0),
    )
    assert result["status"] == x101.STEADY
    assert result["values"]["warmup_flow_through"] == str(Fraction(10**1000))


@pytest.mark.parametrize("value", [True, False, Decimal("2.0"), 2 + 0j, "2.0", {}, []])
def test_exact_gate_rejects_non_exact_input_types(value):
    result = x101.assess_stationarity_exact(
        warmup_flow_through=value,
        sample_fraction=Fraction(1, 2),
        half_mean_drift_pct=Fraction(0),
        linear_trend_pct=Fraction(0),
        ci95_pct=Fraction(0),
    )
    assert result["status"] == x101.INVALID
    assert result["valid"] is False
    assert result["invalid_checks"]["warmup_flow_through"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_exact_gate_rejects_nonfinite_floats(value):
    result = x101.assess_stationarity_exact(
        warmup_flow_through=value,
        sample_fraction=Fraction(1, 2),
        half_mean_drift_pct=Fraction(0),
        linear_trend_pct=Fraction(0),
        ci95_pct=Fraction(0),
    )
    assert result["status"] == x101.INVALID
    assert result["invalid_checks"]["warmup_flow_through"] == "nonfinite"


def test_exact_gate_enforces_domains_before_thresholds():
    result = x101.assess_stationarity_exact(
        warmup_flow_through=Fraction(-1),
        sample_fraction=Fraction(6, 5),
        half_mean_drift_pct=Fraction(-1),
        linear_trend_pct=Fraction(-1),
        ci95_pct=Fraction(-1),
    )
    assert result["status"] == x101.INVALID
    assert set(result["invalid_checks"].values()) == {"out_of_domain"}


def test_missing_and_failed_precedence_matches_x95_contract():
    missing = x101.assess_stationarity_exact(
        warmup_flow_through=Fraction(2),
        sample_fraction=Fraction(1, 2),
        half_mean_drift_pct=Fraction(0),
        linear_trend_pct=None,
        ci95_pct=Fraction(0),
    )
    assert missing["status"] == x101.WITHHELD
    failed = x101.assess_stationarity_exact(
        warmup_flow_through=Fraction(1),
        sample_fraction=Fraction(1, 2),
        half_mean_drift_pct=Fraction(0),
        linear_trend_pct=None,
        ci95_pct=Fraction(0),
    )
    assert failed["status"] == x101.NOT_STEADY


def test_payload_is_deterministic(payload):
    assert x101._canonical(payload) == x101._canonical(x101.build_payload())


def test_payload_is_strict_json(payload):
    text = x101._canonical(payload)
    json.loads(text, parse_constant=x101._reject_constant)
    assert ": NaN" not in text
    assert ": Infinity" not in text
    assert ": -Infinity" not in text


def test_evidence_round_trip_and_check(tmp_path: Path):
    out = tmp_path / "evidence.md"
    x101.write_evidence(x101.build_payload(), out)
    assert x101.check_evidence(out)
    assert out.with_suffix(".json").is_file()


def test_check_rejects_tampered_json(tmp_path: Path):
    out = tmp_path / "evidence.md"
    payload = x101.build_payload()
    x101.write_evidence(payload, out)
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    data["summary"]["n_x95_false_steady"] = 4
    out.with_suffix(".json").write_text(json.dumps(data), encoding="utf-8")
    assert not x101.check_evidence(out)


def test_check_rejects_tampered_markdown(tmp_path: Path):
    out = tmp_path / "evidence.md"
    x101.write_evidence(x101.build_payload(), out)
    out.write_text(out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x101.check_evidence(out)


def test_duplicate_json_keys_are_rejected():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        json.loads('{"a": 1, "a": 2}', object_pairs_hook=x101._reject_duplicate_keys)


def test_nonfinite_json_tokens_are_rejected():
    with pytest.raises(ValueError, match="non-finite JSON token"):
        json.loads('{"a": NaN}', parse_constant=x101._reject_constant)


def test_predeclared_mutation_campaign_rejects_every_case(payload):
    core = x101.build_core_payload()
    campaign = x101.run_mutation_campaign(core)
    assert campaign["n_cases"] >= 12
    assert campaign["n_cases"] == len(payload["mutation_plan"])
    assert campaign["n_rejected"] == campaign["n_cases"]
    assert campaign["n_accepted"] == 0
    assert campaign["n_crashes"] == 0
    assert {row["id"] for row in campaign["rows"]} == {item["id"] for item in payload["mutation_plan"]}
    assert all(row["rejected"] and row["crash"] is None for row in campaign["rows"])


def test_scope_records_no_solver_or_remote_work(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["node_hours"] == 0.0


def test_reviewed_sources_are_hash_bound(payload):
    reviewed = payload["reviewed"]
    for path_key, hash_key in (
        ("x95_source", "x95_source_sha256"),
        ("x95_test", "x95_test_sha256"),
        ("x95_evidence", "x95_evidence_sha256"),
        ("prereg", "prereg_sha256"),
    ):
        assert reviewed[hash_key] == x101._sha256(reviewed[path_key])


def test_findings_are_severity_ranked_and_actionable(payload):
    findings = payload["findings"]
    assert [item["id"] for item in findings] == ["X101-F1", "X101-F2"]
    assert [item["severity"] for item in findings] == ["MEDIUM", "LOW"]
    assert all(item["likelihood"] and item["evidence"] and item["affected_scope"] and item["remediation"] for item in findings)


def test_selftest_cli_returns_zero(capsys):
    assert x101.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero_after_write(tmp_path: Path, capsys):
    out = tmp_path / "evidence.md"
    assert x101.main(["--out", str(out)]) == 0
    capsys.readouterr()
    assert x101.main(["--check", "--out", str(out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
