"""Tests for the strict T03 MRT/cumulant first-order AD evidence audit."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-adapp-1230-1658-96_mrt_cumulant_first_order_audit.py"
SPEC = importlib.util.spec_from_file_location("t03_first_order_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def canonical():
    return audit.load_evidence(audit.DEFAULT_INPUT)


@pytest.fixture(scope="module")
def regenerated():
    return audit.regenerate_expected()


def test_canonical_contract_and_recompute(canonical):
    summary = audit.validate_evidence(canonical)
    rows = audit.recompute_metrics(canonical)
    assert summary == {"checks": 29, "passed": 29, "pass": True}
    assert len(rows) == 17
    assert max(row["abs_diff"] for row in rows) <= 1.0e-12


def test_current_source_regeneration_matches_archive(canonical, regenerated):
    result = audit.compare_regenerated(canonical, regenerated)
    assert result["numeric_leaves"] >= 50
    assert result["max_abs_diff"] <= 1.0e-12


@pytest.mark.parametrize("name", [name for name, _ in audit.MUTATIONS])
def test_predeclared_mutation_is_legacy_false_accept_and_strict_reject(canonical, name):
    mutate = dict(audit.MUTATIONS)[name]
    candidate = copy.deepcopy(canonical)
    mutate(candidate)
    assert audit.legacy_summary_gate(candidate) is True
    with pytest.raises(audit.EvidenceError):
        audit.validate_evidence(candidate)


@pytest.mark.parametrize(
    "name",
    [
        "canonical",
        "reversed_key_order",
        "integral_numbers_as_ints",
        "negative_zero",
        "compact_json_roundtrip",
        "pretty_json_roundtrip",
    ],
)
def test_semantically_valid_control_is_accepted(canonical, name):
    candidate = dict(audit.valid_controls(canonical))[name]
    assert audit.validate_evidence(candidate)["pass"] is True


def test_mutation_summary_meets_preregistered_counts(canonical):
    rows = audit.evaluate_mutations(canonical)
    assert len(rows) == 16
    assert sum(row["legacy_accepted"] for row in rows) == 16
    assert sum(not row["strict_accepted"] for row in rows) == 16
    assert all(row["strict_error"] for row in rows)


def test_control_summary_meets_preregistered_count(canonical):
    rows = audit.evaluate_controls(canonical)
    assert len(rows) == 6
    assert all(row["strict_accepted"] for row in rows)


def test_duplicate_json_key_is_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"task":"first","task":"second"}', encoding="utf-8")
    with pytest.raises(audit.EvidenceError, match="duplicate JSON key"):
        audit.load_evidence(path)


def test_nonfinite_json_constant_is_rejected(tmp_path):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(audit.EvidenceError, match="non-finite JSON constant"):
        audit.load_evidence(path)


def test_top_level_list_is_rejected(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(audit.EvidenceError, match="top-level"):
        audit.load_evidence(path)


def test_missing_top_level_key_is_rejected(canonical):
    candidate = copy.deepcopy(canonical)
    del candidate["omega_odd"]
    with pytest.raises(audit.EvidenceError, match="keys mismatch"):
        audit.validate_evidence(candidate)


def test_extra_top_level_key_is_rejected(canonical):
    candidate = copy.deepcopy(canonical)
    candidate["unbound_claim"] = True
    with pytest.raises(audit.EvidenceError, match="keys mismatch"):
        audit.validate_evidence(candidate)


def test_loosened_threshold_is_rejected_even_when_rows_pass(canonical):
    candidate = copy.deepcopy(canonical)
    candidate["thresholds"]["forward_rel"] = 1.0e-3
    with pytest.raises(audit.EvidenceError, match="thresholds.forward_rel"):
        audit.validate_evidence(candidate)


def test_changed_rate_reference_scalar_is_rejected(canonical):
    candidate = copy.deepcopy(canonical)
    candidate["rate_gradient_parity_vs_eager"]["mrt.s_e"]["eager"] += 1.0e-6
    with pytest.raises(audit.EvidenceError, match="mrt.s_e.rel"):
        audit.validate_evidence(candidate)


def test_forged_verdict_count_is_rejected(canonical):
    candidate = copy.deepcopy(canonical)
    candidate["verdict"]["checks"] = 30
    with pytest.raises(audit.EvidenceError, match="verdict.checks"):
        audit.validate_evidence(candidate)


def test_cli_audit_writes_machine_readable_evidence(canonical, tmp_path, capsys):
    output = tmp_path / "audit"
    rc = audit.main(["--audit", "--no-regenerate", "--json", str(audit.DEFAULT_INPUT), "--output", str(output)])
    captured = capsys.readouterr()
    assert rc == 0
    assert json.loads(captured.out)["pass"] is True
    payload = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    assert payload["canonical"]["recompute_max_abs_diff"] <= 1.0e-12
    assert payload["mutations"]["strict_rejected"] == 16
    assert payload["controls"]["strict_accepted"] == 6
    assert (output / "mutations.json").is_file()
    assert (output / "recompute.json").is_file()
