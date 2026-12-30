from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x128_x117_evidence_audit as x128


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return x128._repo_root()


@pytest.fixture(scope="module")
def target_payload(repo_root: Path) -> dict:
    return x128.load_json_strict(
        (repo_root / x128.DEFAULT_TARGET).read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def mutation_results(target_payload: dict, repo_root: Path) -> list[dict]:
    return x128.evaluate_mutations(target_payload, repo_root)


def test_real_payload_strict_self_compare_passes(target_payload: dict) -> None:
    result = x128.compare_strict(target_payload, target_payload)
    assert result["pass"] is True
    assert result["mismatches"] == []
    assert result["max_relative_diff"] == 0.0


def test_mutation_catalogue_matches_prereg(repo_root: Path) -> None:
    prereg = x128.load_json_strict(
        (repo_root / x128.DEFAULT_PREREG).read_text(encoding="utf-8")
    )
    assert [row["name"] for row in x128.MUTATION_SPECS] == prereg["mutation_catalogue"]
    assert len(x128.MUTATION_SPECS) == 19


@pytest.mark.parametrize(
    "name", [row["name"] for row in x128.MUTATION_SPECS]
)
def test_each_predeclared_mutation_is_strictly_rejected(
    name: str, mutation_results: list[dict]
) -> None:
    result = next(row for row in mutation_results if row["name"] == name)
    assert result["strict_rejected"] is True
    assert result["old_matches_reference_expectation"] is True
    assert result["pass"] is True


def test_old_gate_false_accept_count_and_strict_count(mutation_results: list[dict]) -> None:
    assert sum(row["old_accepted"] for row in mutation_results) == 14
    assert sum(row["strict_rejected"] for row in mutation_results) == 19
    assert sum(row["old_accepted"] for row in mutation_results) >= 12


def test_tiny_float_to_false_is_rejected_by_final_relative_gate(
    mutation_results: list[dict],
) -> None:
    row = next(item for item in mutation_results if item["name"] == "tiny_float_to_false")
    assert row["old_accepted"] is False
    assert row["strict_rejected"] is True


@pytest.mark.parametrize(
    "control", x128.LEGAL_CONTROLS, ids=lambda row: row["name"]
)
def test_legal_json_controls_pass(control: dict) -> None:
    result = x128.compare_strict(control["actual"], control["expected"])
    assert result["pass"] is True
    assert result["mismatches"] == []


def test_legal_control_summary() -> None:
    results = x128.evaluate_legal_controls()
    assert len(results) == 8
    assert all(row["pass"] for row in results)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ({"x": True}, {"x": 1}),
        ({"x": 1}, {"x": True}),
        ({"x": False}, {"x": 0}),
        ({"x": 0.0}, {"x": False}),
        ({"x": "1"}, {"x": 1.0}),
        ({"x": 1.0}, {"x": "1"}),
        ({"x": None}, {"x": False}),
        ({"x": [True]}, {"x": [1]}),
        ({"x": {"y": False}}, {"x": {"y": 0.0}}),
    ],
)
def test_strict_comparator_rejects_type_confusion(actual: dict, expected: dict) -> None:
    result = x128.compare_strict(actual, expected)
    assert result["pass"] is False
    assert result["mismatches"]
    assert result["mismatches"][0]["rel_diff"] is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_strict_comparator_rejects_nonfinite_values(value: float) -> None:
    assert x128.compare_strict({"x": value}, {"x": value})["pass"] is False


def test_strict_comparator_rejects_missing_and_extra_keys() -> None:
    result = x128.compare_strict({"x": 1, "extra": 2}, {"x": 1})
    assert result["pass"] is False
    assert {row["path"] for row in result["mismatches"]} == {"/extra"}


def test_strict_comparator_rejects_list_length_change() -> None:
    result = x128.compare_strict({"x": [1, 2]}, {"x": [1]})
    assert result["pass"] is False
    assert result["mismatches"][0]["path"] == "/x"


def test_strict_comparator_rejects_non_json_python_container() -> None:
    result = x128.compare_strict({"x": (1, 2)}, {"x": [1, 2]})
    assert result["pass"] is False


def test_strict_comparator_handles_huge_integer_without_overflow() -> None:
    result = x128.compare_strict({"x": 10**10000}, {"x": 10**10000})
    assert result["pass"] is False
    assert result["mismatches"][0]["rel_diff"] is None


def test_strict_comparator_zero_reference_requires_exact_zero() -> None:
    assert x128.compare_strict({"x": 0.0}, {"x": 0})["pass"] is True
    result = x128.compare_strict({"x": 1e-20}, {"x": 0.0})
    assert result["pass"] is False
    assert result["mismatches"][0]["rel_diff"] is None


def test_strict_comparator_relative_tolerance_boundary() -> None:
    assert x128.compare_strict({"x": 1.0 + 5e-13}, {"x": 1.0})["pass"] is True
    assert x128.compare_strict({"x": 1.0 + 2e-12}, {"x": 1.0})["pass"] is False


def test_strict_comparator_escapes_json_pointer_keys() -> None:
    result = x128.compare_strict({"a/b": 1}, {"a/b": 2})
    assert result["mismatches"][0]["path"] == "/a~1b"


def test_strict_loader_accepts_valid_nested_json() -> None:
    value = x128.load_json_strict('{"x": [1, 2.0, true, null, "3"]}')
    assert value == {"x": [1, 2.0, True, None, "3"]}


@pytest.mark.parametrize(
    "text",
    [
        '{"x": 1, "x": 1}',
        '{"x": 1, "x": 2}',
        '{"outer": {"x": 1, "x": 1}}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
    ],
)
def test_strict_loader_rejects_ambiguous_or_nonfinite_json(text: str) -> None:
    with pytest.raises(ValueError):
        x128.load_json_strict(text)


def test_raw_duplicate_mutations_are_detected(target_payload: dict) -> None:
    for name in ("duplicate_same_key", "duplicate_shadow_key", "duplicate_nested_key"):
        raw = x128._raw_duplicate_text(target_payload, name)
        assert len(raw) > len(x128._canonical_json(target_payload))
        with pytest.raises(ValueError, match="duplicate JSON key"):
            x128.load_json_strict(raw)


def test_check_payload_detects_nested_bool_number_mutation(target_payload: dict) -> None:
    changed = copy.deepcopy(target_payload)
    changed["summary"]["all_adversarial_passed"] = 1
    assert x128.check_payload(changed, target_payload) == [
        "/summary/all_adversarial_passed"
    ]


def test_build_payload_core_acceptance(repo_root: Path) -> None:
    payload = x128.build_payload(repo_root, generated_utc="fixed", base_commit="fixed")
    summary = payload["summary"]
    assert summary["core_acceptance_pass"] is True
    assert summary["n_mutations"] == 19
    assert summary["n_old_false_accepts"] == 14
    assert summary["n_strict_rejections"] == 19
    assert summary["n_legal_controls_passed"] == 8
    assert summary["real_payload_strict_mismatches"] == 0
    assert summary["old_false_accept_magnitude_delta"] == -1


def test_render_markdown_contains_computed_numbers(repo_root: Path) -> None:
    payload = x128.build_payload(repo_root, generated_utc="fixed", base_commit="fixed")
    markdown = x128.render_markdown(payload)
    assert "| X117 false accepts | 14 |" in markdown
    assert "| X128 strict rejections | 19 |" in markdown
    assert "| legal controls passed | 8/8 |" in markdown
    assert "pending independent review" in markdown


def test_saved_evidence_check_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert x128.main(["check"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["check"] == "PASS"
    assert result["errors"] == []


def test_selftest_cli_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert x128.main(["selftest"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selftest"] == "PASS"


def test_dash_check_alias_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert x128.main(["--check"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["check"] == "PASS"


def test_source_artifacts_are_hashed(repo_root: Path) -> None:
    payload = x128.build_payload(repo_root, generated_utc="fixed", base_commit="fixed")
    assert len(payload["source_artifacts"]) == 6
    assert all(len(row["sha256"]) == 64 for row in payload["source_artifacts"])
    assert payload["target"]["strict_self_compare_pass"] is True
