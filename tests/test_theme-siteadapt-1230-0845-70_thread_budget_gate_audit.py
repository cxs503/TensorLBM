"""Tests for the independent adversarial audit of the thread-budget evidence gate."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-siteadapt-1230-0845-70_thread_budget_gate_audit.py"
EVIDENCE = (
    ROOT
    / "docs"
    / "theme-siteadapt-1230-0727-15_suboff_thread_budget"
    / "theme-siteadapt-1230-0727-15_post_fix.json"
)
PRE_FIX = EVIDENCE.with_name(EVIDENCE.name.replace("post_fix", "pre_fix"))
AUDIT_DIR = ROOT / "docs" / "theme-siteadapt-1230-0845-70"
REPLAY_EVIDENCE = AUDIT_DIR / "theme-siteadapt-1230-0845-70_replay.json"
MATRIX_EVIDENCE = AUDIT_DIR / "theme-siteadapt-1230-0845-70_mutations.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load("theme_siteadapt_thread_budget_gate_audit", TOOL)

MUTATION_NAMES = [name for name, _ in AUDIT.MUTATIONS] + [AUDIT.DUPLICATE_KEY_MUTATION]


def _doc() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _strict(path: Path, *, require_git: bool = True) -> list[str]:
    return AUDIT.check_strict(path, repo_root=ROOT, require_git=require_git)


def _strict_text(text: str, *, require_git: bool = True) -> list[str]:
    try:
        doc = AUDIT.load_strict_json(text)
    except ValueError as exc:
        return [str(exc)]
    return AUDIT.check_strict_doc(doc, repo_root=ROOT, require_git=require_git)


def test_predeclared_mutation_count_and_contract():
    assert len(MUTATION_NAMES) == 18
    assert len(set(MUTATION_NAMES)) == 18
    assert AUDIT.AFFINITY_CPUS == 2
    assert len(AUDIT.INVALID_CASES) == 8 and len(AUDIT.VALID_CASES) == 4


def test_genuine_post_fix_evidence_passes_strict_gate():
    assert _strict(EVIDENCE) == []


def test_merged_gate_accepts_the_same_genuine_evidence():
    outcome = AUDIT.evaluate_merged_gate(ROOT, EVIDENCE.read_text(encoding="utf-8"))
    assert outcome["outcome"] == "accepted"


def test_pre_fix_evidence_rejected_by_both_gates():
    assert _strict(PRE_FIX)
    outcome = AUDIT.evaluate_merged_gate(ROOT, PRE_FIX.read_text(encoding="utf-8"))
    assert outcome["outcome"] == "rejected"


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_merged_gate_false_accept_and_strict_gate_rejects(name):
    text = AUDIT.apply_mutation(_doc(), name)
    merged = AUDIT.evaluate_merged_gate(ROOT, text)
    assert merged["outcome"] == "accepted", (name, merged)
    errors = _strict_text(text)
    assert errors, name


@pytest.mark.parametrize(
    "name,needle",
    [
        ("bool_invalid_accepted", "summary.invalid_accepted"),
        ("float_invalid_rejected", "summary.invalid_rejected_value_error"),
        ("nan_summary_delta", "non-finite"),
        ("string_accepted_valid", "accepted must be a JSON boolean"),
        ("string_rejected_invalid", "rejected_value_error must be a JSON boolean"),
        ("forged_summary_drift", "fx_rel_delta is not the recomputed"),
        ("missing_invalid_result", "must appear exactly once"),
        ("duplicate_valid_result", "must appear exactly once"),
        ("unknown_result_id", "unknown or non-string id"),
        ("budget_allowed_inflated", "allowed_per_rank must be 2"),
        ("budget_affinity_inflated", "affinity_cpus must be 2"),
        ("budget_placement_mismatch", "placement must be 'affinity'"),
        ("budget_requested_unbound", "requested must be"),
        ("budget_effective_float", "effective must be an integer"),
        ("contract_drifted", "case_contract.steps"),
        ("source_commit_foreign", "not a commit in this repository"),
        ("duplicate_json_key", "duplicate JSON key"),
    ],
)
def test_strict_gate_reports_the_expected_violation(name, needle):
    errors = _strict_text(AUDIT.apply_mutation(_doc(), name))
    assert any(needle in error for error in errors), (name, errors[:4])


def test_duplicate_key_mutation_keeps_last_value_for_plain_json():
    text = AUDIT.apply_mutation(_doc(), AUDIT.DUPLICATE_KEY_MUTATION)
    assert text.count('"valid_max_fx_rel_delta"') == 2
    plain = json.loads(text)
    assert plain["summary"]["valid_max_fx_rel_delta"] == 0.0


def test_load_strict_json_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        AUDIT.load_strict_json('{"a": 1, "a": 2}')


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_load_strict_json_rejects_non_finite_tokens(token):
    with pytest.raises(ValueError, match="non-finite"):
        AUDIT.load_strict_json('{"a": %s}' % token)


@pytest.mark.parametrize("control", ["genuine", "reversed_results", "source_commit_head"])
def test_legal_controls_stay_accepted(control):
    rows = {row["control"]: row for row in AUDIT.legal_controls(EVIDENCE, ROOT)}
    assert control in rows
    assert rows[control]["outcome"] == "accepted", rows[control]["errors"]


def test_legal_control_set_has_three_accepted_entries():
    rows = AUDIT.legal_controls(EVIDENCE, ROOT)
    assert len(rows) == 3
    assert all(row["outcome"] == "accepted" for row in rows)


def test_strict_gate_without_git_binding_only_checks_sha_format():
    text = AUDIT.apply_mutation(_doc(), "source_commit_foreign")
    errors = _strict_text(text, require_git=False)
    assert all("source_commit" not in error for error in errors), errors


def test_strict_gate_rejects_source_commit_without_matching_blobs():
    doc = _doc()
    doc["source_commit"] = "478447d477351ae389a1429b1bfe5a2dcb4f31bc"
    errors = _strict_text(json.dumps(doc))
    assert any("blob at source_commit does not match" in error for error in errors), errors


def test_source_commit_binding_accepts_head_commit():
    doc = _doc()
    doc["source_commit"] = AUDIT._head(ROOT)
    assert _strict_text(json.dumps(doc)) == []


def test_inconsistent_summary_count_rejected():
    doc = _doc()
    doc["summary"]["valid_total"] = 3
    errors = _strict_text(json.dumps(doc))
    assert any("summary.valid_total must be integer 4" in error for error in errors)


def test_summary_drift_above_tolerance_rejected_even_if_consistent():
    doc = _doc()
    for result in doc["results"]:
        if result["id"] == "p1_none_t2":
            baseline = result["baseline_fx_last"]
            drifted = baseline * (1.0 + 2.0e-12)
            result["current_fx_last"] = drifted
            result["worker"]["record"]["fx_last"] = drifted
            result["fx_abs_delta"] = abs(drifted - baseline)
            result["fx_rel_delta"] = abs(drifted - baseline) / max(1.0e-12, abs(baseline))
            doc["summary"]["valid_max_fx_rel_delta"] = result["fx_rel_delta"]
    errors = _strict_text(json.dumps(doc))
    assert any("recomputed fx drift exceeds" in error for error in errors), errors


@pytest.mark.parametrize(
    "case_id,expected",
    [
        ("p1_none_t1", (2, 1, 1)),
        ("p1_none_t2", (2, 2, 2)),
        ("p2_none_t1", (1, 1, 1)),
        ("p2_none_auto", (1, 1, 0)),
    ],
)
def test_expected_budget_formula_matches_archived_records(case_id, expected):
    doc = _doc()
    result = next(r for r in doc["results"] if r["id"] == case_id)
    budget = result["worker"]["record"]["thread_budget"]
    allowed, effective, requested = expected
    assert (
        budget["allowed_per_rank"],
        budget["effective"],
        budget["requested"],
    ) == (allowed, effective, requested)
    case = AUDIT.BY_ID[case_id]
    assert AUDIT.expected_budget(case, 2, effective)["allowed_per_rank"] == allowed


def test_replay_evidence_passes_strict_gate_and_reproduces_summary():
    assert REPLAY_EVIDENCE.is_file()
    assert _strict(REPLAY_EVIDENCE) == []
    doc = json.loads(REPLAY_EVIDENCE.read_text(encoding="utf-8"))
    assert doc["summary"]["invalid_rejected_value_error"] == 8
    assert doc["summary"]["invalid_accepted"] == 0
    assert doc["summary"]["valid_finite"] == 4
    assert doc["summary"]["valid_max_fx_rel_delta"] == 0.0


def test_mutation_matrix_evidence_is_consistent_with_live_recomputation():
    recorded = json.loads(MATRIX_EVIDENCE.read_text(encoding="utf-8"))
    assert recorded["mutation_count"] == 18
    assert recorded["merged_false_accepts"] == 18
    assert recorded["merged_crashes"] == 0
    assert recorded["strict_rejections"] == 18
    assert recorded["genuine"]["strict_outcome"] == "accepted"
    assert recorded["pre_fix"]["strict"] == "rejected"
    assert [row["outcome"] for row in recorded["legal_controls"]] == ["accepted"] * 3


def test_live_mutation_matrix_reproduces_the_archived_counts():
    matrix = AUDIT.run_mutation_matrix(EVIDENCE, ROOT)
    assert matrix["mutation_count"] == 18
    assert matrix["merged_false_accepts"] == 18
    assert matrix["merged_crashes"] == 0
    assert matrix["strict_rejections"] == 18
    assert matrix["genuine"]["strict_outcome"] == "accepted"
    assert matrix["pre_fix"]["strict"] == "rejected"


def test_cli_check_exit_codes(tmp_path):
    ok = subprocess.run(
        [sys.executable, str(TOOL), "--check", str(EVIDENCE)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout
    mutated = tmp_path / "mutated.json"
    mutated.write_text(
        AUDIT.apply_mutation(_doc(), "budget_allowed_inflated"), encoding="utf-8"
    )
    bad = subprocess.run(
        [sys.executable, str(TOOL), "--check", str(mutated)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert bad.returncode == 1
    assert json.loads(bad.stdout)["error_count"] >= 1
