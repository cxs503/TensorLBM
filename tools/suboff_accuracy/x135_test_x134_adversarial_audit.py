"""Tests for the X135 adversarial audit of the X134 strict budget reference."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x135_x134_adversarial_audit", ROOT / "tools/suboff_accuracy/x135_x134_adversarial_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
x135 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x135)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x135.build_audit(ROOT)


@pytest.fixture(scope="module")
def target():
    return x135._load_target(ROOT)


def test_schema_target_and_exact_commit(audit: dict) -> None:
    assert audit["schema"] == "suboff-x134-strict-reference-adversarial-audit/v1"
    assert audit["tool"] == "X135"
    assert audit["target"] == "X134"
    assert audit["reviewed_commit"] == "a74e8e93c6a76ebb363e1abd534c5f89e997613c"
    assert audit["target_last_commit"] == audit["reviewed_commit"]


def test_source_hashes_cover_all_reviewed_files(audit: dict) -> None:
    assert set(audit["source_sha256"]) == set(x135.SOURCE_PATHS)
    assert all(len(value) == 64 for value in audit["source_sha256"].values())


def test_x134_committed_baseline_reproduced(audit: dict) -> None:
    baseline = audit["baseline"]
    assert baseline["committed_artifact_reproduced"] is True
    assert baseline["n_evidence_rows"] == 5
    assert baseline["n_source_hash_matches"] == 5
    assert baseline["n_budget_rows"] == 4
    assert baseline["n_budget_matches"] == 4
    assert baseline["max_budget_rel_diff"] == 0.0


def test_x134_original_probes_and_controls_reproduced(audit: dict) -> None:
    baseline = audit["baseline"]
    assert baseline["n_target_defects"] == 35
    assert baseline["n_target_probes"] == 35
    assert baseline["n_original_controls"] == 7
    assert baseline["n_original_control_accepts"] == 7
    assert baseline["original_numeric_coverage_control_present"] is True


def test_predeclared_probe_catalog_is_complete(audit: dict) -> None:
    probes = audit["probes"]
    assert probes["n_probes"] == 23
    assert [row["id"] for row in probes["probes"]] == [
        f"B{i:02d}" for i in range(1, 12)
    ] + [f"C{i:02d}" for i in range(1, 8)] + [f"I{i:02d}" for i in range(1, 6)]


@pytest.mark.parametrize("index", range(23))
def test_x134_false_accepts_each_predeclared_probe(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["target_false_accept"] is True, row["id"]
    assert row["target"]["accepted"] is True, row["id"]
    assert row["target"]["exception"] is None, row["id"]


@pytest.mark.parametrize("index", range(23))
def test_x135_rejects_each_predeclared_probe(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["reference_rejected"] is True, row["id"]
    assert row["reference"]["accepted"] is False, row["id"]
    assert row["reference"]["result"] == "WITHHELD", row["id"]


@pytest.mark.parametrize("index", range(8))
def test_both_gates_accept_each_legal_control(audit: dict, index: int) -> None:
    row = audit["probes"]["controls"][index]
    assert row["target_accepted"] is True, row["id"]
    assert row["reference_accepted"] is True, row["id"]


def test_probe_summary_counts(audit: dict) -> None:
    probes = audit["probes"]
    assert probes["n_target_false_accepts"] == 23
    assert probes["n_target_untyped_exceptions"] == 0
    assert probes["n_reference_rejections"] == 23
    assert probes["n_controls"] == 8
    assert probes["n_target_control_accepts"] == 8
    assert probes["n_reference_control_accepts"] == 8


def test_audit_flags(audit: dict) -> None:
    assert audit["baseline_pass"] is True
    assert audit["strict_reference_pass"] is True
    assert audit["target_gate_pass"] is False
    assert audit["hypothesis_supported"] is True


def test_findings_are_severity_ranked(audit: dict) -> None:
    findings = audit["findings"]
    assert [row["id"] for row in findings] == ["F1", "F2", "F3", "F4"]
    assert [row["severity"] for row in findings] == ["HIGH", "HIGH", "HIGH", "MEDIUM"]
    assert sum(row["blocking"] for row in findings) == 3


def test_disposition_and_limits(audit: dict) -> None:
    assert audit["disposition"] == "REQUEST_CHANGES"
    assert "No archived or new C_T is claimed accurate or stationary" in audit["overstated_claims_avoided"]
    assert "Independent second-model review" in audit["checks_not_run"]
    assert "Catalog-level duplicate-id selection test" in audit["checks_not_run"]


def test_markdown_binds_key_numbers_and_error_judgment(audit: dict) -> None:
    text = x135.render_markdown(audit)
    assert "**23/23**" in text
    assert "**8/8**" in text
    assert "not evaluated" in text
    assert "待独立复核" in text


def test_check_evidence_reproduces_committed_outputs(audit: dict) -> None:
    ok, fresh = x135.check_evidence(
        ROOT,
        ROOT / "docs/suboff_accuracy/X135_x134_adversarial_audit.json",
        ROOT / "docs/suboff_accuracy/X135_x134_adversarial_audit.md",
    )
    assert ok is True
    assert fresh == audit


def test_cli_check_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert x135.main(["--repo", str(ROOT), "--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["target_false_accepts"] == 23
    assert payload["reference_rejections"] == 23


def test_cost_only_budget_is_legal() -> None:
    row = x135._valid_row()
    row["budget"] = {"wall_h": row["budget"]["wall_h"]}
    assert x135.strict_selection_status(row, x135.TARGET_RE) == "ELIGIBLE"


@pytest.mark.parametrize("missing", ["s_per_step", "steps", "wall_s"])
def test_partial_step_time_budget_is_rejected(missing: str) -> None:
    row = x135._valid_row()
    row["budget"].pop(missing)
    assert x135.strict_selection_status(row, x135.TARGET_RE) == "WITHHELD"


@pytest.mark.parametrize("count_key,cost_key", [("nodes", "node_hours"), ("procs", "rank_hours")])
def test_unpaired_optional_count_cost_is_rejected(count_key: str, cost_key: str) -> None:
    row = x135._valid_row()
    row["budget"][cost_key] = None
    assert x135.strict_selection_status(row, x135.TARGET_RE) == "WITHHELD"


def test_all_numeric_categorical_control_is_rejected() -> None:
    row = x135._valid_row()
    for dimension in x135.CATEGORICAL_DIMENSIONS:
        row["coverage"][dimension]["value"] = 1.0
    assert x135.strict_selection_status(row, x135.TARGET_RE) == "WITHHELD"


@pytest.mark.parametrize("bad_id", [None, "", "   ", [], True, 1])
def test_malformed_row_id_is_rejected(bad_id) -> None:
    row = x135._valid_row()
    row["id"] = bad_id
    assert x135.strict_selection_status(row, x135.TARGET_RE) == "WITHHELD"


def test_budget_identity_tolerance_is_not_a_calibration_knob() -> None:
    row = x135._valid_row()
    row["budget"]["wall_s"] *= 1.0 + 5e-13
    assert x135.strict_selection_status(row, x135.TARGET_RE) == "ELIGIBLE"
    row = x135._valid_row()
    row["budget"]["wall_s"] *= 1.0 + 2e-12
    assert x135.strict_selection_status(row, x135.TARGET_RE) == "WITHHELD"


def test_payload_is_finite_json(audit: dict) -> None:
    text = x135._serialize(audit)

    def reject_constant(value: str) -> None:
        raise AssertionError(f"non-finite JSON constant: {value}")

    assert json.loads(text, parse_constant=reject_constant) == audit


def test_no_site_or_mission_identity_in_render(audit: dict) -> None:
    text = json.dumps(audit, ensure_ascii=False) + x135.render_markdown(audit)
    assert "/root/" not in text
    assert "m36489" not in text
    assert "tp_worker" not in text
