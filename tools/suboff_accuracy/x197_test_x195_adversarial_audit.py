from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x197_x195_adversarial_audit.py"


def _load(name: str, relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit() -> Any:
    return _load("x197_test_module", "tools/suboff_accuracy/x197_x195_adversarial_audit.py")


@pytest.fixture(scope="module")
def modules(audit: Any) -> tuple[Any, Any, Any, Any, Any]:
    x195 = audit._load_module(ROOT, "x197_test_x195", audit.X195_PATH)
    x189 = audit._load_module(ROOT, "x197_test_x189", "tools/suboff_accuracy/x189_x185_adversarial_audit.py")
    x143 = audit._load_module(ROOT, "x197_test_x143", audit.X143_PATH)
    x119 = audit._load_module(ROOT, "x197_test_x119", audit.X119_PATH)
    return audit, x195, x189, x143, x119


@pytest.fixture(scope="module")
def anchor(modules: tuple[Any, Any, Any, Any, Any]) -> dict[str, Any]:
    audit, x195, _, _, _ = modules
    return x195._independent_anchor(ROOT)


@pytest.fixture(scope="module")
def report(audit: Any) -> dict[str, Any]:
    return audit.build_report(ROOT)


def _payload(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    audit, _, _, x143, _ = modules
    return audit._base_payload(ROOT, anchor, x143)


def _strict(modules: tuple[Any, Any, Any, Any, Any], payload: dict[str, Any]) -> dict[str, Any]:
    audit, x195, x189, _, _ = modules
    return audit.strict_repair_payload_x197(ROOT, payload, x195, x189)


def test_summary_contract_pass(report: dict[str, Any]) -> None:
    assert report["summary"] == {
        "mutation_count": 12,
        "x195_false_accepts": 12,
        "x197_strict_rejections": 12,
        "legal_control_count": 10,
        "legal_controls_accepted": 10,
        "canonical_accepted": True,
        "independent_x195_summary_max_rel_diff": 0.0,
        "gate_pass": True,
    }


def test_target_identity_is_frozen(report: dict[str, Any]) -> None:
    assert report["target"]["lane"] == "X195"
    assert report["target"]["commit"] == "c2f5ca22f839c004158a82a30c31f176d54bfa33"
    assert report["target"]["identity_matches"] is True


def test_all_invariants_hold(report: dict[str, Any]) -> None:
    assert all(report["invariants"].values()) is True


def test_canonical_archive_has_zero_eligible_rows(report: dict[str, Any]) -> None:
    canonical = report["canonical"]
    assert canonical["accepted"] is True
    assert canonical["n_rows"] == 5
    assert canonical["x197"]["eligible_count"] == 0
    assert canonical["x197"]["selected_id"] is None


def test_independent_x195_summary_is_exact(report: dict[str, Any]) -> None:
    independent = report["independent_recompute"]
    assert independent["max_relative_diff"] == 0.0
    assert independent["stable_sha256_matches"] is True
    assert independent["recomputed"] == independent["archived"]


def test_report_stable_hash_authenticates_payload(audit: Any, report: dict[str, Any]) -> None:
    payload = dict(report)
    payload.pop("stable_sha256")
    assert audit._stable_sha256(payload) == report["stable_sha256"]


def test_stable_hash_changes_on_scope_mutation(audit: Any, report: dict[str, Any]) -> None:
    mutated = copy.deepcopy(report)
    mutated["scope"]["physical_C_T_accuracy_evaluated"] = True
    assert audit._stable_sha256(mutated) != report["stable_sha256"]


@pytest.mark.parametrize("mutation_id", [f"M{index:02d}" for index in range(1, 13)])
def test_each_predeclared_mutation_is_reproduced(report: dict[str, Any], mutation_id: str) -> None:
    row = next(item for item in report["mutations"]["rows"] if item["id"] == mutation_id)
    assert row["expected_x195"] == "FALSE_ACCEPT"
    assert row["x195_false_accept"] is True
    assert row["x195"]["selected_id"] == "x143_valid_control"
    assert row["expected_x197"] == "REJECT"
    assert row["x197_strict_reject"] is True
    assert row["x197"]["selected_id"] is None
    assert row["correct"] is True


@pytest.mark.parametrize("control_id", [f"L{index:02d}" for index in range(1, 9)])
def test_each_existing_legal_control_remains_accepted(report: dict[str, Any], control_id: str) -> None:
    row = next(item for item in report["legal_controls"]["rows"] if item["id"] == control_id)
    assert row["accepted"] is True
    assert row["x197"]["exception"] is None
    assert row["x197"]["eligible_count"] == 1
    assert row["x197"]["selected_id"] == "x143_valid_control"


def test_pending_top_level_claims_remain_legal(report: dict[str, Any]) -> None:
    row = next(item for item in report["legal_controls"]["rows"] if item["id"] == "L09")
    assert row["accepted"] is True
    assert row["x197"]["selected_id"] == "x143_valid_control"


def test_safe_extra_coverage_dimension_remains_legal(report: dict[str, Any]) -> None:
    row = next(item for item in report["legal_controls"]["rows"] if item["id"] == "L10")
    assert row["accepted"] is True
    assert row["x197"]["selected_id"] == "x143_valid_control"


def test_unknown_top_level_field_is_rejected(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    payload["engineering_usable"] = True
    with pytest.raises(ValueError, match="unregistered fields"):
        _strict(modules, payload)


def test_unknown_row_field_is_rejected(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["engineering_usable"] = True
    with pytest.raises(ValueError, match="unregistered or missing fields"):
        _strict(modules, payload)


@pytest.mark.parametrize("dimension", ["ct", "C_T ", "engineering-acceptance"])
def test_normalized_coverage_aliases_are_rejected(
    modules: tuple[Any, Any, Any, Any, Any],
    anchor: dict[str, Any],
    dimension: str,
) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["coverage"][dimension] = {"status": "REAL", "value": 0.003142}
    with pytest.raises(ValueError, match="normalizes to a forbidden claim"):
        _strict(modules, payload)


def test_exact_approval_token_is_rejected(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "REAL", "value": "PASS"}
    with pytest.raises(ValueError, match="approval claim"):
        _strict(modules, payload)


def test_safe_extra_coverage_dimension_is_accepted(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "REAL", "value": "SST"}
    repaired = _strict(modules, payload)
    assert repaired["selection_gate"]["selected_id"] == "x143_valid_control"


def test_pending_claims_are_accepted(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    payload.update(
        {
            "cfd_validation": False,
            "physical_validation": False,
            "physical_C_T_accuracy_evaluated": False,
            "engineering_acceptance": "PENDING_INDEPENDENT_VERIFICATION",
            "disposition": "REQUEST_CHANGES",
        }
    )
    repaired = _strict(modules, payload)
    assert repaired["selection_gate"]["selected_id"] == "x143_valid_control"


def test_strict_gate_does_not_mutate_input(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    before = copy.deepcopy(payload)
    _strict(modules, payload)
    assert payload == before


def test_incomplete_canonical_metadata_is_rejected(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    payload["status"] = "NO_VALIDATED_CHEAPEST_PATH"
    with pytest.raises(ValueError, match="canonical metadata is incomplete"):
        _strict(modules, payload)


def test_archive_row_mutation_is_rejected(modules: tuple[Any, Any, Any, Any, Any]) -> None:
    audit, x195, x189, _, x119 = modules
    payload = x119.build_payload(ROOT)
    payload["evidence_rows"][0]["note"] = "changed archive note"
    with pytest.raises(ValueError, match="exact frozen evidence rows"):
        audit.strict_repair_payload_x197(ROOT, payload, x195, x189)


def test_budget_extra_field_is_rejected(modules: tuple[Any, Any, Any, Any, Any], anchor: dict[str, Any]) -> None:
    payload = _payload(modules, anchor)
    payload["evidence_rows"][0]["budget"]["engineering_acceptance"] = 1.0
    with pytest.raises(ValueError, match="budget has unregistered fields"):
        _strict(modules, payload)


def test_markdown_contains_key_numbers(audit: Any, report: dict[str, Any]) -> None:
    text = audit.render_markdown(report)
    assert "12/12" in text
    assert "10/10" in text
    assert "0.000e+00" in text
    assert "not evaluated" in text
    assert "REQUEST_CHANGES_TO_X195_STRICT_GATE" in text


def test_findings_are_severity_ranked(report: dict[str, Any]) -> None:
    assert [item["severity"] for item in report["findings"]] == ["HIGH", "HIGH", "HIGH", "MEDIUM"]
    assert all(item["evidence"] and item["impact"] and item["remediation"] for item in report["findings"])


def test_disposition_requests_changes(report: dict[str, Any]) -> None:
    assert report["disposition"] == "REQUEST_CHANGES_TO_X195_STRICT_GATE"
    assert any("Different-model independent review" in item for item in report["checks_not_run"])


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
    mutated["summary"]["x195_false_accepts"] = 11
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
    assert "X197 SELFTEST PASS" in capsys.readouterr().out


def test_source_hashes_are_complete(report: dict[str, Any]) -> None:
    required = {
        "tools/suboff_accuracy/x195_x189_adversarial_audit.py",
        "docs/suboff_accuracy/X195_x189_adversarial_audit.json",
        "docs/suboff_accuracy/X195_x189_adversarial_audit.md",
        "docs/suboff_accuracy/X197_prereg.json",
    }
    assert required <= set(report["source_sha256"])
    assert all(len(value) == 64 for value in report["source_sha256"].values())


def test_saved_json_is_strict_json(report: dict[str, Any]) -> None:
    text = (ROOT / "docs/suboff_accuracy/X197_x195_adversarial_audit.json").read_text(encoding="utf-8")
    parsed = json.loads(text)
    assert parsed["stable_sha256"] == report["stable_sha256"]
