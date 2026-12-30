import decimal
import json
import math

import pytest

from tools.suboff_accuracy import x229_x223_numeric_lexical_audit as x229


@pytest.fixture(scope="session")
def canonical():
    return x229._canonical_artifacts()


@pytest.fixture(scope="session")
def audit_result():
    return x229.run_audit()


@pytest.mark.parametrize("case", x229._mutation_cases(), ids=lambda case: case["name"])
def test_x223_false_accepts_and_x229_rejects_each_precision_loss_mutation(case, canonical):
    expected, _, markdown = canonical
    old = x229._outcome(
        x229.x223.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
    )
    strict = x229._outcome(x229.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown)
    assert decimal.Decimal(case["token"]) != decimal.Decimal(case["canonical_token"])
    assert float(decimal.Decimal(case["token"])) == float(decimal.Decimal(case["canonical_token"]))
    assert old["status"] == "accepted"
    assert strict["status"] == "rejected"


@pytest.mark.parametrize("case", x229._legal_controls(), ids=lambda case: case["name"])
def test_legal_serialization_controls_are_accepted(case, canonical):
    expected, _, markdown = canonical
    assert (
        x229._outcome(
            x229.x223.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
        )["status"]
        == "accepted"
    )
    assert (
        x229._outcome(x229.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown)[
            "status"
        ]
        == "accepted"
    )


@pytest.mark.parametrize("case", x229._exact_equality_controls(), ids=lambda case: case["name"])
def test_exact_equality_lexical_controls_are_accepted(case, canonical):
    expected, _, markdown = canonical
    assert decimal.Decimal(case["token"]) == decimal.Decimal(case["canonical_token"])
    assert (
        x229._outcome(x229.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown)[
            "status"
        ]
        == "accepted"
    )


@pytest.mark.parametrize("case", x229._loader_negatives(), ids=lambda case: case["name"])
def test_x229_loader_rejects_all_ambiguous_or_lossy_json(case):
    with pytest.raises(ValueError):
        x229.load_json_strict(case["text"])


def test_loaders_preserve_signed_zero_sign():
    assert math.copysign(1.0, x229.x223.load_json_strict('{"a": -0.0}')["a"]) == -1.0
    parsed = x229.load_json_strict('{"a": -0.0}')
    assert parsed["a"].decimal.is_signed()
    assert math.copysign(1.0, parsed["a"].value) == -1.0


def test_signed_zero_evidence_mutation_is_rejected_by_both_gates(canonical):
    expected, _, markdown = canonical
    case = x229._signed_zero_controls()[0]
    assert (
        x229._outcome(
            x229.x223.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
        )["status"]
        == "rejected"
    )
    assert (
        x229._outcome(x229.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown)[
            "status"
        ]
        == "rejected"
    )


def test_loader_preserves_exact_decimal_token():
    token = "0.5000000000000000000000000000000000000001"
    parsed = x229.load_json_strict('{"a": ' + token + "}")
    assert isinstance(parsed["a"], x229.ExactFloat)
    assert parsed["a"].token == token
    assert parsed["a"].decimal == decimal.Decimal(token)
    assert parsed["a"].value == 0.5


def test_strict_comparator_rejects_bool_int_confusion():
    assert not x229._strict_equal(True, 1)
    assert not x229._strict_equal(1, True)
    assert not x229._strict_equal(1, 1.0)


def test_strict_comparator_accepts_exact_decimal_equality():
    actual = x229.load_json_strict('{"a": 5e-1}')
    assert x229._strict_equal(actual, {"a": 0.5})
    assert not x229._strict_equal(actual, {"a": 0.5000000000000001})


def test_canonical_control_is_accepted_by_both_gates(canonical):
    expected, json_text, markdown = canonical
    assert x229.x223.validate_evidence(json_text, markdown, expected, markdown) == expected
    assert x229.validate_evidence(json_text, markdown, expected, markdown) == expected


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x223_false_accepts": 12,
        "x229_mutation_rejections": 12,
        "n_legal_controls": 6,
        "x223_legal_control_accepts": 6,
        "x229_legal_control_accepts": 6,
        "n_exact_equality_controls": 4,
        "x229_exact_equality_accepts": 4,
        "n_loader_negatives": 7,
        "x223_loader_false_accepts": 0,
        "x229_loader_rejections": 7,
        "n_signed_zero_controls": 1,
        "x223_signed_zero_rejections": 1,
        "x229_signed_zero_rejections": 1,
        "canonical_x223_accepted": True,
        "canonical_x229_accepted": True,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_hash_and_artifacts_are_bound(audit_result):
    assert audit_result["target_hashes_ok"] == {"x223": True, "x219": True}
    assert audit_result["target_artifacts_match"] == {"json": True, "markdown": True}
    assert audit_result["target_sha256"] == {
        "tools/suboff_accuracy/x223_x219_numeric_representation_audit.py": x229.TARGET_X223_SHA256,
    }
    assert audit_result["dependency_sha256"] == {
        "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py": x229.x223.TARGET_X219_SHA256,
    }


def test_target_commit_is_bound(audit_result):
    assert audit_result["target_commit"] == x229.TARGET_COMMIT


def test_mutation_cardinality_and_field_coverage(audit_result):
    rows = audit_result["mutations"]
    assert len(rows) == 12
    assert {row["field"] for row in rows} == {
        "protocol.dt",
        "protocol.flow_through_time",
        "mutations[0].x219.ci95_pct",
    }
    for field in {row["field"] for row in rows}:
        assert sum(row["field"] == field for row in rows) == 4


def test_committed_evidence_matches_fresh_replay(audit_result):
    json_text = x229.OUT_JSON.read_text(encoding="utf-8")
    markdown_text = x229.OUT_MD.read_text(encoding="utf-8")
    assert x229.validate_evidence(json_text, markdown_text, audit_result, x229._render_markdown(audit_result)) == audit_result
    assert json.loads(json_text)["lane"] == "X229"
