"""Tests for the X141 adversarial audit of the X135 strict candidate gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x141_x135_adversarial_audit", ROOT / "tools/suboff_accuracy/x141_x135_adversarial_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
x141 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x141)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x141.build_audit(ROOT)


@pytest.fixture(scope="module")
def target():
    return x141._load_target(ROOT)


def test_schema_target_and_exact_commit(audit: dict) -> None:
    assert audit["schema"] == "suboff-x135-strict-reference-adversarial-audit/v1"
    assert audit["tool"] == "X141"
    assert audit["target"] == "X135"
    assert audit["reviewed_commit"] == "5c689aab6b1133333dd604178dae7ead347a2eb7"


def test_baseline_reproduces_x135_sources_and_counts(audit: dict) -> None:
    baseline = audit["baseline"]
    assert baseline["committed_artifact_reproduced"] is True
    assert baseline["target_check_pass"] is True
    assert baseline["counts_match"] is True
    assert baseline["n_source_hash_matches"] == baseline["n_source_paths"] == 4
    assert baseline["n_evidence_rows"] == 5
    assert baseline["n_budget_matches"] == baseline["n_budget_rows"] == 4
    assert baseline["n_target_defects"] == baseline["n_target_probes"] == 35
    assert baseline["n_original_control_accepts"] == baseline["n_original_controls"] == 7
    assert baseline["n_x135_false_accepts"] == baseline["n_x135_probes"] == 23
    assert baseline["n_x135_control_accepts"] == baseline["n_x135_controls"] == 8


def test_target_source_hashes_are_bound_to_current_files(audit: dict) -> None:
    assert len(audit["source_sha256"]) == 4
    for relative, digest in audit["source_sha256"].items():
        assert x141._sha256(ROOT / relative) == digest


def test_predeclared_probe_catalog_is_complete(audit: dict) -> None:
    probes = audit["probes"]
    assert probes["n_probes"] == 18
    assert [row["id"] for row in probes["probes"]] == [
        f"P{i:02d}" for i in range(1, 13)
    ] + [f"M{i:02d}" for i in range(1, 4)] + [f"V{i:02d}" for i in range(1, 4)]


@pytest.mark.parametrize("index", range(18))
def test_x135_false_accepts_each_predeclared_probe(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["target_false_accept"] is True, row["id"]
    assert row["target"]["accepted"] is True, row["id"]
    assert row["target"]["exception"] is None, row["id"]


@pytest.mark.parametrize("index", range(18))
def test_x141_rejects_each_predeclared_probe(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["reference_rejected"] is True, row["id"]
    assert row["reference"]["accepted"] is False, row["id"]
    assert row["reference"]["result"] == "WITHHELD", row["id"]


@pytest.mark.parametrize("index", range(8))
def test_both_gates_accept_each_legal_control(audit: dict, index: int) -> None:
    row = audit["controls"]["controls"][index]
    assert row["target_accepted"] is True, row["id"]
    assert row["reference_accepted"] is True, row["id"]


def test_probe_and_control_summary_counts(audit: dict) -> None:
    probes = audit["probes"]
    controls = audit["controls"]
    assert probes["n_target_false_accepts"] == 18
    assert probes["n_target_untyped_exceptions"] == 0
    assert probes["n_reference_rejections"] == 18
    assert controls["n_controls"] == 8
    assert controls["n_target_control_accepts"] == 8
    assert controls["n_reference_control_accepts"] == 8


def test_audit_flags(audit: dict) -> None:
    assert audit["baseline_pass"] is True
    assert audit["strict_reference_pass"] is True
    assert audit["target_gate_pass"] is False
    assert audit["hypothesis_supported"] is True


def test_findings_are_severity_ranked(audit: dict) -> None:
    findings = audit["findings"]
    assert [row["id"] for row in findings] == ["F1", "F2", "F3", "F4", "F5"]
    assert [row["severity"] for row in findings] == ["HIGH", "HIGH", "HIGH", "HIGH", "MEDIUM"]
    assert sum(row["blocking"] for row in findings) == 4


def test_disposition_and_limits(audit: dict) -> None:
    assert audit["disposition"] == "REQUEST_CHANGES"
    assert "No archived or new C_T is claimed accurate or stationary" in audit["overstated_claims_avoided"]
    assert "Independent second-model review" in audit["checks_not_run"]
    assert "Categorical vocabulary audit beyond non-empty string semantics" in audit["checks_not_run"]


def test_markdown_binds_key_numbers_and_error_judgment(audit: dict) -> None:
    text = x141.render_markdown(audit)
    assert "**18/18**" in text
    assert "**8/8**" in text
    assert "not evaluated" in text
    assert "待独立复核" in text


def test_check_evidence_reproduces_committed_outputs(audit: dict) -> None:
    ok, fresh = x141.check_evidence(
        ROOT,
        ROOT / "docs/suboff_accuracy/X141_x135_adversarial_audit.json",
        ROOT / "docs/suboff_accuracy/X141_x135_adversarial_audit.md",
    )
    assert ok is True
    assert fresh == audit


def test_cli_check_returns_one_for_reproduced_target_defect(capsys: pytest.CaptureFixture[str]) -> None:
    assert x141.main(["--repo", str(ROOT), "--check"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["target_gate_pass"] is False
    assert payload["target_false_accepts"] == 18
    assert payload["reference_rejections"] == 18


def test_cost_only_budget_is_rejected() -> None:
    row = x141._valid_row(ROOT)
    for key in ("s_per_step", "steps", "wall_s"):
        row["budget"].pop(key)
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "WITHHELD"


@pytest.mark.parametrize("L,expected", [(120.0, 120_000), (240.0, 240_000)])
def test_minimum_confirmation_steps(L: float, expected: int) -> None:
    assert x141.minimum_confirmation_steps(L) == expected


def test_exact_minimum_step_budget_is_legal() -> None:
    row = x141._valid_row(ROOT)
    x141._set_L(row, 120.0)
    x141._set_steps(row, 120_000)
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "ELIGIBLE"


def test_one_step_below_minimum_is_rejected() -> None:
    row = x141._valid_row(ROOT)
    x141._set_steps(row, 239_999)
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "WITHHELD"


def test_mach_upper_boundary_is_exclusive() -> None:
    row = x141._valid_row(ROOT)
    row["coverage"]["Ma"]["value"] = 0.249
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "ELIGIBLE"
    row["coverage"]["Ma"]["value"] = 0.25
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "WITHHELD"


def test_valid_explicit_plan_is_legal() -> None:
    row = x141._valid_row(ROOT)
    row["protocol_plan"] = x141._valid_plan()
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "ELIGIBLE"


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_steps", 239_999),
        ("warmup_steps", 0),
        ("sample_fraction", 0.1),
        ("sample_flow_through_blocks", 7),
        ("total_flow_throughs", 9.0),
        ("steps_per_flow_through", 23_999),
        ("L", 120.0),
    ],
)
def test_invalid_explicit_plan_is_rejected(field: str, value) -> None:
    row = x141._valid_row(ROOT)
    plan = x141._valid_plan()
    plan[field] = value
    row["protocol_plan"] = plan
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "WITHHELD"


def test_verified_source_record_is_legal() -> None:
    row = x141._valid_row(ROOT)
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "ELIGIBLE"


def test_empty_source_record_is_rejected() -> None:
    row = x141._valid_row(ROOT)
    row["source_files"] = []
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "WITHHELD"


def test_wrong_source_hash_is_rejected() -> None:
    row = x141._valid_row(ROOT)
    row["source_files"][0]["sha256"] = "0" * 64
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "WITHHELD"


def test_escaping_source_path_is_rejected() -> None:
    row = x141._valid_row(ROOT)
    row["source_files"][0]["path"] = "../outside.json"
    assert x141.strict_selection_status(row, x141.TARGET_RE, ROOT) == "WITHHELD"


def test_payload_is_finite_json(audit: dict) -> None:
    text = x141._serialize(audit)

    def reject_constant(value: str) -> None:
        raise AssertionError(f"non-finite JSON constant: {value}")

    assert json.loads(text, parse_constant=reject_constant) == audit


def test_no_site_or_mission_identity_in_render(audit: dict) -> None:
    text = json.dumps(audit, ensure_ascii=False) + x141.render_markdown(audit)
    assert "/root/" not in text
    assert "m36507" not in text
    assert "tp_worker" not in text
