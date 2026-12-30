from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-adapp-1230-1632-82_mrt_second_order_audit.py"
ARCHIVED = ROOT / "docs" / "theme-adapp-1230-1552-41" / "results.json"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1632_82", TOOL)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def original():
    return audit._load_original()


@pytest.fixture(scope="module")
def fresh(original) -> dict:
    return json.loads(json.dumps(original.run_all(), allow_nan=False))


@pytest.fixture(scope="module")
def archived() -> dict:
    return audit.load_strict_json(ARCHIVED)


def test_canonical_evidence_is_accepted(archived: dict, fresh: dict) -> None:
    summary = audit.validate_payload(archived, fresh)
    assert summary["case_count"] == 12
    assert summary["passed"] == 12
    assert summary["failed"] == 0
    assert summary["legacy_detected"] == 12
    assert summary["all_passed"] is True
    assert summary["negative_control_passed"] is True


def test_independent_recompute_matches_archive(archived: dict, fresh: dict) -> None:
    evidence = audit.recompute_evidence(archived, fresh)
    assert evidence["max_abs_diff_vs_fresh"] <= 1.0e-12
    assert evidence["output_hashes_compared"] == 36
    assert evidence["output_hash_mismatches"] == 0
    assert evidence["sha256_compared"] == 45
    assert evidence["summary_matches"] is True


def test_scalar_and_raw_relationships_are_recomputed(archived: dict, fresh: dict) -> None:
    evidence = audit.recompute_evidence(archived, fresh)
    assert evidence["richardson_max_abs_residual"] <= 1.0e-12
    assert evidence["scalar_raw_max_abs_residual"] <= 1.0e-12
    assert evidence["raw_ratio_max_abs_residual"] <= 1.0e-12
    assert evidence["loss_hash_max_abs_residual"] <= 1.0e-12


def test_strict_loader_rejects_duplicate_keys(archived: dict) -> None:
    text = audit._duplicate_key_text(archived)
    with pytest.raises(audit.EvidenceError, match="duplicate JSON key"):
        audit.strict_json_loads(text)


def test_strict_loader_rejects_nonfinite_constants() -> None:
    with pytest.raises(audit.EvidenceError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"value": NaN}')


def test_exact_top_level_schema_rejects_extra_fields(archived: dict, fresh: dict) -> None:
    tampered = copy.deepcopy(archived)
    tampered["engineering_acceptance"] = True
    with pytest.raises(audit.EvidenceError, match="keys mismatch"):
        audit.validate_payload(tampered, fresh)


def test_config_integer_type_is_enforced(archived: dict, fresh: dict) -> None:
    tampered = copy.deepcopy(archived)
    tampered["config"]["steps"] = 2.0
    with pytest.raises(audit.EvidenceError, match="type mismatch"):
        audit.validate_payload(tampered, fresh)


def test_verdict_interpretation_is_bound(archived: dict, fresh: dict) -> None:
    tampered = copy.deepcopy(archived)
    tampered["verdict"]["interpretation"] = "engineering acceptance passed"
    with pytest.raises(audit.EvidenceError, match="interpretation mismatch"):
        audit.validate_payload(tampered, fresh)


@pytest.mark.parametrize("name", audit.MUTATIONS)
def test_old_gate_false_accepts_predeclared_mutation(
    archived: dict, original, name: str
) -> None:
    assert audit._old_gate_accepts(original, archived, name) is True


@pytest.mark.parametrize("name", audit.MUTATIONS)
def test_strict_gate_rejects_predeclared_mutation(
    archived: dict, fresh: dict, name: str
) -> None:
    error = audit._strict_gate_rejects(archived, fresh, name)
    assert error


def test_old_gate_false_accept_count_meets_predeclared_floor(
    archived: dict, original
) -> None:
    accepted = sum(
        audit._old_gate_accepts(original, archived, name) for name in audit.MUTATIONS
    )
    assert accepted >= 12


@pytest.mark.parametrize(
    "name",
    [
        "archived",
        "fresh",
        "compact_roundtrip",
        "top_level_key_order",
        "row_key_order",
        "provenance_key_order",
    ],
)
def test_strict_gate_accepts_legal_controls(
    archived: dict, fresh: dict, name: str
) -> None:
    controls = audit.legal_controls(archived, fresh)
    audit.validate_payload(controls[name], fresh)


def test_audit_cli_writes_machine_readable_evidence(
    archived: dict, tmp_path: Path
) -> None:
    output = tmp_path / "audit.json"
    mutations = tmp_path / "mutations.json"
    markdown = tmp_path / "report.md"
    assert (
        audit.main(
            [
                "--audit",
                str(ARCHIVED),
                "--output",
                str(output),
                "--mutation-json",
                str(mutations),
                "--markdown",
                str(markdown),
            ]
        )
        == 0
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["all_passed"] is True
    assert payload["mutation_summary"]["old_gate_false_accepts"] == 16
    assert payload["mutation_summary"]["strict_gate_rejections"] == 16
    assert payload["legal_control_summary"]["accepted"] == 6
    mutation_payload = json.loads(mutations.read_text(encoding="utf-8"))
    assert len(mutation_payload["mutations"]) == 16
    text = markdown.read_text(encoding="utf-8")
    assert "16/16" in text
    assert "6/6" in text
    assert "independent engineering review remains pending" in text


def test_render_markdown_is_bounded_and_does_not_claim_physical_validation(
    archived: dict, fresh: dict
) -> None:
    result = audit.run_audit(ARCHIVED)
    markdown = audit.render_markdown(result)
    assert "old-gate false accepts | 16/16" in markdown
    assert "strict-gate rejections | 16/16" in markdown
    assert "is it <3%?" in markdown
    assert "not applicable" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_auditor_does_not_mutate_archived_payload(archived: dict, fresh: dict) -> None:
    before = copy.deepcopy(archived)
    audit.validate_payload(archived, fresh)
    audit.legal_controls(archived, fresh)
    assert archived == before
