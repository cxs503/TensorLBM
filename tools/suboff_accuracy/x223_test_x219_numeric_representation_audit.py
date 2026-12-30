import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x223_x219_numeric_representation_audit as x223


@pytest.fixture(scope="session")
def canonical():
    return x223._canonical_artifacts()


@pytest.fixture(scope="session")
def audit_result():
    return x223.run_audit()


@pytest.mark.parametrize("case", x223._mutation_cases(), ids=lambda case: case["name"])
def test_x219_false_accepts_and_x223_rejects_each_numeric_mutation(case, canonical):
    expected, _, markdown = canonical
    old = x223._run_x219_check(case["json_text"], case["markdown_text"])
    strict = x223._evidence_outcome(
        x223.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
    )
    assert old["status"] == "accepted"
    assert old["rc"] == 0
    assert strict["status"] == "rejected"


@pytest.mark.parametrize("case", x223._legal_controls(), ids=lambda case: case["name"])
def test_legal_serialization_controls_are_accepted(case, canonical):
    expected, _, markdown = canonical
    assert x223._run_x219_check(case["json_text"], case["markdown_text"])["status"] == "accepted"
    assert (
        x223._evidence_outcome(
            x223.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
        )["status"]
        == "accepted"
    )


@pytest.mark.parametrize("case", x223._loader_negatives(), ids=lambda case: case["name"])
def test_x223_loader_rejects_all_ambiguous_or_lossy_json(case):
    with pytest.raises(ValueError):
        x223.load_json_strict(case["text"])


@pytest.mark.parametrize(
    "case",
    [item for item in x223._loader_negatives() if item["name"] in {"positive_underflow", "negative_underflow"}],
    ids=lambda item: item["name"],
)
def test_x219_loader_false_accepts_underflow(case):
    assert x223.x219.load_json_strict(case["text"]) == {"a": 0.0}


def test_canonical_control_is_accepted_by_both_gates(canonical):
    expected, json_text, markdown = canonical
    assert x223._run_x219_check(json_text, markdown)["status"] == "accepted"
    assert x223.validate_evidence(json_text, markdown, expected, markdown) == expected


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x219_false_accepts": 12,
        "x223_mutation_rejections": 12,
        "n_underflow_mutations": 6,
        "x219_underflow_false_accepts": 6,
        "n_signed_zero_mutations": 6,
        "x219_signed_zero_false_accepts": 6,
        "n_legal_controls": 6,
        "x219_legal_control_accepts": 6,
        "x223_legal_control_accepts": 6,
        "n_loader_negatives": 7,
        "x219_loader_false_accepts": 2,
        "x223_loader_rejections": 7,
        "canonical_x219_accepted": True,
        "canonical_x223_accepted": True,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_hash_and_artifacts_are_bound(audit_result):
    assert audit_result["target_hashes_ok"] == {"x219": True}
    assert audit_result["target_artifacts_match"] == {"json": True, "markdown": True}
    assert audit_result["target_sha256"] == {
        "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py": x223.TARGET_X219_SHA256,
    }


def test_target_commit_is_bound(audit_result):
    assert audit_result["target_commit"] == x223.TARGET_COMMIT


def test_strict_equal_distinguishes_signed_zero():
    assert not x223._strict_equal(0.0, -0.0)
    assert not x223._strict_equal(-0.0, 0.0)
    assert x223._strict_equal(0.0, 0.0)
    assert x223._strict_equal(-0.0, -0.0)


def test_strict_equal_distinguishes_bool_int_and_float():
    assert not x223._strict_equal(True, 1)
    assert not x223._strict_equal(False, 0)
    assert not x223._strict_equal(1, 1.0)
    assert not x223._strict_equal(0, 0.0)


def test_strict_equal_rejects_nonfinite_floats():
    assert not x223._strict_equal(math.nan, math.nan)
    assert not x223._strict_equal(math.inf, math.inf)
    assert not x223._strict_equal(-math.inf, -math.inf)


@pytest.mark.parametrize("token", ["1e-9999", "-1e-9999", "9e-3240"])
def test_parser_rejects_nonzero_underflow(token):
    with pytest.raises(x223.StrictJSONError, match="underflows"):
        x223.load_json_strict('{"a": ' + token + "}")


@pytest.mark.parametrize("token", ["0e-9999", "-0e-9999", "0.0", "-0.0"])
def test_parser_accepts_exact_zero_tokens(token):
    assert x223.load_json_strict('{"a": ' + token + "}") == {"a": float(token)}


def test_parser_rejects_overflow():
    with pytest.raises(x223.StrictJSONError, match="non-finite"):
        x223.load_json_strict('{"a": 1e999}')


def test_markdown_tamper_is_rejected(canonical):
    expected, json_text, markdown = canonical
    with pytest.raises(ValueError, match="Markdown"):
        x223.validate_evidence(json_text, markdown + "\ntampered\n", expected, markdown)


def test_type_mutation_is_rejected(canonical):
    expected, json_text, markdown = canonical
    mutated = json_text.replace('"schema": "suboff-acc/x219-x213-scale-invariance-audit/v1"', '"schema": true', 1)
    with pytest.raises(ValueError, match="JSON evidence"):
        x223.validate_evidence(mutated, markdown, expected, markdown)


def test_cli_check_returns_zero(capsys):
    assert x223.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x219_false_accepts"] == 12
    assert summary["x223_mutation_rejections"] == 12
    committed = json.loads(x223.OUT_JSON.read_text(encoding="utf-8"))
    assert committed["summary"] == summary


def test_markdown_contains_key_numbers(audit_result):
    text = x223._render_markdown(audit_result)
    assert "12/12" in text
    assert "6/6" in text
    assert "underflow" in text
    assert "signed zero" in text


def test_result_is_strict_json_serializable(audit_result):
    encoded = json.dumps(audit_result, allow_nan=False)
    assert json.loads(encoded)["lane"] == "X223"


def test_resource_usage_is_static(audit_result):
    summary = audit_result["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_disposition_requests_changes(audit_result):
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X219_NUMERIC_CHECKER_BEFORE_REUSE"


def test_mutation_names_are_unique(audit_result):
    names = [row["name"] for row in audit_result["mutations"]]
    assert len(names) == len(set(names)) == 12


def test_each_zero_float_field_has_four_mutations(audit_result):
    rows = audit_result["mutations"]
    for path, _, _ in x223.ZERO_FLOAT_FIELDS:
        assert sum(row["field"] == path for row in rows) == 4


def test_legal_control_names_are_preserved(audit_result):
    assert [row["name"] for row in audit_result["legal_controls"]] == [
        "canonical",
        "sorted_keys",
        "compact_json",
        "indent_four",
        "ascii_escapes",
        "extra_trailing_newline",
    ]


def test_copy_of_canonical_result_is_not_mutated(audit_result, canonical):
    expected, _, _ = canonical
    snapshot = copy.deepcopy(expected)
    assert expected == snapshot
    assert audit_result["canonical_control"]["x223"]["status"] == "accepted"


def test_artifacts_are_within_size_limit():
    for path in (x223.OUT_JSON, x223.OUT_MD, x223.PREREG):
        assert path.stat().st_size <= 5 * 1024 * 1024
        assert isinstance(path, Path)
