from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x203_x197_adversarial_audit.py"


def _load(name: str, relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def audit() -> Any:
    return _load("x203_test_audit", "tools/suboff_accuracy/x203_x197_adversarial_audit.py")


@pytest.fixture(scope="session")
def modules(audit: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    return (
        audit,
        _load("x203_test_x197", "tools/suboff_accuracy/x197_x195_adversarial_audit.py"),
        _load("x203_test_x195", "tools/suboff_accuracy/x195_x189_adversarial_audit.py"),
        _load("x203_test_x189", "tools/suboff_accuracy/x189_x185_adversarial_audit.py"),
        _load("x203_test_x143", "tools/suboff_accuracy/x143_x141_adversarial_audit.py"),
        _load("x203_test_x119", "tools/suboff_accuracy/x119_confirm_budget.py"),
    )


@pytest.fixture(scope="session")
def anchor(modules: tuple[Any, Any, Any, Any, Any, Any]) -> dict[str, Any]:
    return modules[2]._independent_anchor(ROOT)


@pytest.fixture(scope="session")
def report(audit: Any) -> dict[str, Any]:
    return audit.build_report(ROOT)


def _payload(modules: tuple[Any, Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    audit, _, _, _, x143, _ = modules
    return audit._base_payload(ROOT, anchor, x143)


def _strict(modules: tuple[Any, Any, Any, Any, Any, Any], payload: dict[str, Any]) -> dict[str, Any]:
    audit, x197, x195, x189, _, _ = modules
    return audit.strict_repair_payload_x203(ROOT, payload, x197, x195, x189)


@pytest.mark.parametrize("mutation_id", [f"M{index:02d}" for index in range(1, 13)])
def test_primary_mutation_is_false_accept_then_strict_reject(
    modules: tuple[Any, Any, Any, Any, Any, Any],
    anchor: dict[str, Any],
    mutation_id: str,
) -> None:
    audit, x197, x195, x189, _, _ = modules
    spec = next(item for item in audit._mutation_specs() if item["id"] == mutation_id)
    payload = _payload(modules, anchor)
    spec["mutate"](payload)
    target = x197.strict_repair_payload_x197(ROOT, payload, x195, x189)
    assert target["selection_gate"]["selected_id"] == "x143_valid_control"
    with pytest.raises(ValueError):
        _strict(modules, payload)


@pytest.mark.parametrize("control_id", [f"L{index:02d}" for index in range(1, 11)])
def test_each_legal_control_remains_accepted(report: dict[str, Any], control_id: str) -> None:
    row = next(item for item in report["legal_controls"]["rows"] if item["id"] == control_id)
    assert row["accepted"] is True
    assert row["x203"]["exception"] is None
    assert row["x203"]["eligible_count"] == 1
    assert row["x203"]["selected_id"] == "x143_valid_control"


@pytest.mark.parametrize("alias_id", [f"T{index:02d}" for index in range(1, 5)])
def test_canonical_type_alias_is_false_accept_then_strict_reject(
    modules: tuple[Any, Any, Any, Any, Any, Any],
    alias_id: str,
) -> None:
    audit, x197, x195, x189, _, x119 = modules
    spec = next(item for item in audit._type_alias_specs() if item["id"] == alias_id)
    payload = x119.build_payload(ROOT)
    spec["mutate"](payload)
    target = x197.strict_repair_payload_x197(ROOT, payload, x195, x189)
    assert target["selection_gate"]["eligible_count"] == 0
    with pytest.raises(ValueError, match="value or JSON type|exact typed"):
        _strict(modules, payload)


def test_canonical_archive_is_accepted_without_selection(
    modules: tuple[Any, Any, Any, Any, Any, Any],
) -> None:
    audit, x197, x195, x189, _, x119 = modules
    repaired = _strict(modules, x119.build_payload(ROOT))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert repaired["selection_gate"]["selected_id"] is None


@pytest.mark.parametrize(
    ("actual", "expected", "equal"),
    [
        (False, 0, False),
        (True, 1, False),
        (0.0, 0, False),
        ({"a": False}, {"a": 0}, False),
        ({"a": [1, 2.0]}, {"a": [1, 2]}, False),
        ({"a": [1, 2.0]}, {"a": [1, 2.0]}, True),
    ],
)
def test_typed_equality_rejects_python_numeric_aliases(
    audit: Any,
    actual: Any,
    expected: Any,
    equal: bool,
) -> None:
    assert audit._typed_equal(actual, expected) is equal


@pytest.mark.parametrize("dimension", ["ＰＡＳＳ", "C_Τ", "验收通过", "engineering_accepted"])
def test_unicode_and_alias_dimensions_are_rejected(
    modules: tuple[Any, Any, Any, Any, Any, Any],
    anchor: dict[str, Any],
    dimension: str,
) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["coverage"][dimension] = {"status": "REAL", "value": 1}
    with pytest.raises(ValueError):
        _strict(modules, payload)


@pytest.mark.parametrize("value", ["PASS_engineering_accepted", "验收通过", "validated_engineering"])
def test_compound_and_unicode_claim_values_are_rejected(
    modules: tuple[Any, Any, Any, Any, Any, Any],
    anchor: dict[str, Any],
    value: str,
) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "REAL", "value": value}
    with pytest.raises(ValueError):
        _strict(modules, payload)


def test_safe_extra_coverage_dimension_is_accepted(
    modules: tuple[Any, Any, Any, Any, Any, Any],
    anchor: dict[str, Any],
) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "REAL", "value": "SST"}
    repaired = _strict(modules, payload)
    assert repaired["selection_gate"]["selected_id"] == "x143_valid_control"


def test_strict_gate_does_not_mutate_input(
    modules: tuple[Any, Any, Any, Any, Any, Any],
    anchor: dict[str, Any],
) -> None:
    payload = _payload(modules, anchor)
    before = copy.deepcopy(payload)
    _strict(modules, payload)
    assert payload == before


def test_target_identity_matches_frozen_hashes(report: dict[str, Any]) -> None:
    assert report["target"]["identity_matches"] is True
    assert report["target"]["commit"] == "bd92993b24847ab5608444ceb25aa9c33a99f0e6"
    assert all(len(report["target"][key]) == 64 for key in ("tool_sha256", "json_sha256", "markdown_sha256"))


def test_report_summary_matches_preregistered_contract(report: dict[str, Any]) -> None:
    summary = report["summary"]
    assert summary["x197_false_accepts"] == 12
    assert summary["x203_strict_rejections"] == 12
    assert summary["type_alias_false_accepts"] == 4
    assert summary["type_alias_strict_rejections"] == 4
    assert summary["legal_controls_accepted"] == 10
    assert summary["canonical_accepted"] is True
    assert summary["gate_pass"] is True


def test_independent_anchor_recompute_is_exact(report: dict[str, Any]) -> None:
    assert report["independent_recompute"]["anchor_max_relative_diff"] == 0.0
    assert report["independent_recompute"]["control_row_id"] == "x143_valid_control"


def test_findings_are_severity_ranked(report: dict[str, Any]) -> None:
    assert [item["severity"] for item in report["findings"]] == ["HIGH", "HIGH", "HIGH", "MEDIUM"]
    assert all(item["evidence"] and item["impact"] and item["remediation"] for item in report["findings"])


def test_disposition_requests_changes(report: dict[str, Any]) -> None:
    assert report["disposition"] == "REQUEST_CHANGES_TO_X197_STRICT_GATE"
    assert any("Different-model independent review" in item for item in report["checks_not_run"])


def test_stable_hash_authenticates_report(audit: Any, report: dict[str, Any]) -> None:
    payload = dict(report)
    payload.pop("stable_sha256")
    assert audit._stable_sha256(payload) == report["stable_sha256"]


def test_stable_hash_changes_on_semantic_mutation(audit: Any, report: dict[str, Any]) -> None:
    mutated = copy.deepcopy(report)
    mutated["scope"]["physical_C_T_accuracy_evaluated"] = True
    assert audit._stable_sha256(mutated) != report["stable_sha256"]


def test_check_evidence_accepts_saved_audit(audit: Any) -> None:
    ok, rebuilt = audit.check_evidence(ROOT)
    assert ok is True
    assert rebuilt["summary"]["gate_pass"] is True


def test_check_evidence_rejects_semantic_json_mutation(
    audit: Any,
    report: dict[str, Any],
    tmp_path: Path,
) -> None:
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    mutated = copy.deepcopy(report)
    mutated["summary"]["x197_false_accepts"] = 11
    json_path.write_text(audit._serialize(mutated), encoding="utf-8")
    md_path.write_text(audit.render_markdown(report), encoding="utf-8")
    ok, _ = audit.check_evidence(ROOT, json_path, md_path)
    assert ok is False


def test_check_evidence_rejects_markdown_drift(
    audit: Any,
    report: dict[str, Any],
    tmp_path: Path,
) -> None:
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    json_path.write_text(audit._serialize(report), encoding="utf-8")
    md_path.write_text(audit.render_markdown(report) + "\ndrift\n", encoding="utf-8")
    ok, _ = audit.check_evidence(ROOT, json_path, md_path)
    assert ok is False


def test_one_click_check_accepts_saved_audit(audit: Any) -> None:
    assert audit.main(["--repo", str(ROOT), "--check"]) == 0


def test_selftest_passes(audit: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert audit.main(["--repo", str(ROOT), "--selftest"]) == 0
    assert "X203 SELFTEST PASS" in capsys.readouterr().out


def test_markdown_contains_key_numbers(audit: Any, report: dict[str, Any]) -> None:
    text = audit.render_markdown(report)
    assert "12/12" in text
    assert "4/4" in text
    assert "10/10" in text
    assert "0.000e+00" in text
    assert "not evaluated" in text
    assert "REQUEST_CHANGES_TO_X197_STRICT_GATE" in text


def test_saved_json_is_strict_json(report: dict[str, Any]) -> None:
    text = (ROOT / "docs/suboff_accuracy/X203_x197_adversarial_audit.json").read_text(encoding="utf-8")
    parsed = json.loads(text)
    assert parsed["stable_sha256"] == report["stable_sha256"]
