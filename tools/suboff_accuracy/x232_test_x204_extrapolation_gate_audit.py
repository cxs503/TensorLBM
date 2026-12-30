import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "x232_test_module", HERE / "x232_x204_extrapolation_gate_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def computed() -> dict:
    return audit.compute_audit()


@pytest.fixture(scope="module")
def stored() -> dict:
    return audit.load_json_strict(audit.REPO / audit.EVIDENCE_PATH)


def test_target_hashes_match_frozen_identities() -> None:
    assert audit.verify_target_identity() == {
        "source": audit.TARGET_SHA256,
        "evidence": audit.TARGET_EVIDENCE_SHA256,
    }


def test_canonical_payload_has_known_parameter_identity() -> None:
    payload = audit.canonical_payload()
    assert payload["fit"]["C_INF"] == pytest.approx(0.2, rel=0.0, abs=0.0)
    assert payload["fit"]["A"] == pytest.approx(0.5, rel=0.0, abs=0.0)
    assert payload["fit"]["p"] == pytest.approx(1.5, rel=0.0, abs=0.0)
    assert payload["fit"]["l_for_2pct"] == pytest.approx(25.0, rel=1.0e-14)
    assert payload["gate"]["l_for_2pct"] == pytest.approx(25.0, rel=1.0e-14)


def test_canonical_is_accepted_by_both_gates(computed: dict) -> None:
    row = computed["canonical_control"]
    assert row["old_gate"]["engineering_eligible"] is True
    assert row["strict_gate"]["engineering_eligible"] is True
    assert row["strict_gate"]["violations"] == []


@pytest.mark.parametrize("index", range(12))
def test_predeclared_mutation_is_false_accepted_by_x204(computed: dict, index: int) -> None:
    row = computed["mutations"][index]
    assert row["old_gate"]["engineering_eligible"] is True, row["id"]


@pytest.mark.parametrize("index", range(12))
def test_predeclared_mutation_is_rejected_by_x232(computed: dict, index: int) -> None:
    row = computed["mutations"][index]
    assert row["strict_gate"]["engineering_eligible"] is False, row["id"]
    assert row["strict_gate"]["violations"], row["id"]


@pytest.mark.parametrize(
    "mutation_id,needle",
    [
        ("M01", "at_least_three_distinct_lengths_required"),
        ("M02", "duplicate_lengths"),
        ("M03", "loo_record_count_does_not_match_lengths"),
        ("M04", "loo_record_count_does_not_match_lengths"),
        ("M05", "l_for_2pct_outside_observed_domain"),
        ("M06", "l_for_2pct_outside_observed_domain"),
        ("M07", "loo_omitted_lengths_do_not_cover_sample"),
        ("M08", "gate.l_for_2pct does not match full fit"),
        ("M09", "full_fit.A must be finite and positive"),
        ("M10", "full_fit.p must be finite and positive"),
        ("M11", "gate.C_INF does not match full fit"),
        ("M12", "loo_records[2]: l_for_2pct identity mismatch"),
    ],
)
def test_mutation_has_specific_failure_reason(computed: dict, mutation_id: str, needle: str) -> None:
    row = next(item for item in computed["mutations"] if item["id"] == mutation_id)
    assert any(needle in violation for violation in row["strict_gate"]["violations"])


@pytest.mark.parametrize("index", range(6))
def test_legal_control_is_accepted_by_both_gates(computed: dict, index: int) -> None:
    row = computed["legal_controls"][index]
    assert row["old_gate"]["engineering_eligible"] is True, row["id"]
    assert row["strict_gate"]["engineering_eligible"] is True, row["id"]
    assert row["strict_gate"]["violations"] == []


def test_campaign_summary_matches_preregistration(computed: dict) -> None:
    assert computed["summary"] == {
        "old_false_accepts": 12,
        "strict_rejects": 12,
        "legal_controls_accepted": 6,
        "canonical_old_eligible": True,
        "canonical_strict_eligible": True,
        "mutation_total": 12,
        "legal_control_total": 6,
    }


def test_scope_has_no_solver_or_remote_claim(computed: dict) -> None:
    assert computed["scope"]["solver_steps"] == 0
    assert computed["scope"]["remote_jobs"] == 0
    assert computed["scope"]["gpu_jobs"] == 0
    assert computed["scope"]["physical_accuracy_claim"] is False
    assert computed["scope"]["engineering_acceptance_claim"] is False


def test_strict_json_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_loader_rejects_nonfinite_constant() -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"a": NaN}')


def test_strict_gate_rejects_boolean_length_without_crashing() -> None:
    payload = audit.canonical_payload()
    payload["lengths"][0] = True
    result = audit.strict_gate(payload)
    assert result["engineering_eligible"] is False
    assert result["violations"]


def test_strict_gate_rejects_unhashable_length_without_crashing() -> None:
    payload = audit.canonical_payload()
    payload["lengths"][0] = []
    result = audit.strict_gate(payload)
    assert result["engineering_eligible"] is False
    assert result["violations"]


def test_strict_gate_rejects_boolean_stationary_alias() -> None:
    payload = audit.canonical_payload()
    payload["stationary"] = 1
    result = audit.strict_gate(payload)
    assert result["engineering_eligible"] is False
    assert "not_stationary" in result["violations"]


def test_strict_gate_rejects_boolean_smooth_reference_alias() -> None:
    payload = audit.canonical_payload()
    payload["independent_smooth_reference"] = 1
    result = audit.strict_gate(payload)
    assert result["engineering_eligible"] is False
    assert "no_independent_smooth_reference" in result["violations"]


def test_strict_gate_rejects_nonfinite_gate_l2_without_crashing() -> None:
    payload = audit.canonical_payload()
    payload["gate"]["l_for_2pct"] = float("nan")
    result = audit.strict_gate(payload)
    assert result["engineering_eligible"] is False
    assert result["violations"]


def test_strict_gate_rejects_nonfinite_loo_l2_without_crashing() -> None:
    payload = audit.canonical_payload()
    payload["loo_records"][0]["fit"]["l_for_2pct"] = float("inf")
    result = audit.strict_gate(payload)
    assert result["engineering_eligible"] is False
    assert result["violations"]


def test_expected_l2_matches_independent_algebra() -> None:
    c_inf, amplitude, p = 0.2, 0.5, 1.5
    expected = math.exp(math.log(0.02 * c_inf / amplitude) / (-p))
    assert audit.expected_l2(c_inf, amplitude, p) == pytest.approx(expected, rel=1.0e-15)


def test_stored_evidence_matches_deterministic_recomputation(computed: dict, stored: dict) -> None:
    stored_payload = {key: value for key, value in stored.items() if key != "generated_at"}
    assert audit.canonical_sha256(stored_payload) == audit.canonical_sha256(computed)


def test_report_contains_mutation_and_control_tables(computed: dict) -> None:
    text = (audit.REPO / audit.REPORT_PATH).read_text(encoding="utf-8")
    assert "| X204 false accepts | 12/12 |" in text
    assert "| X232 strict rejections | 12/12 |" in text
    assert "| legal controls accepted | 6/6 |" in text
    assert "M12" in text and "L06" in text
    assert "not evaluated" in text
    assert "pending independent review" in text


def test_report_is_finite_json(computed: dict) -> None:
    encoded = json.dumps(computed, allow_nan=False)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded


def test_mutation_payloads_are_independent_objects() -> None:
    rows = audit.mutation_campaign()
    rows[0]["payload"]["lengths"].append(99.0)
    assert 99.0 not in rows[1]["payload"]["lengths"]
    assert 99.0 not in audit.canonical_payload()["lengths"]


def test_legal_control_payloads_are_independent_objects() -> None:
    rows = audit.legal_controls()
    rows[0]["payload"]["lengths"].append(99.0)
    assert 99.0 not in rows[1]["payload"]["lengths"]
    assert 99.0 not in audit.canonical_payload()["lengths"]
