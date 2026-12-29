"""Tests for the X88 adversarial audit of X82 uncertainty evidence."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools.suboff_accuracy import x88_x82_contract_audit as x88  # noqa: E402


@pytest.fixture(scope="module")
def audit():
    return x88.build_audit()


@pytest.fixture(scope="module")
def baseline():
    return x88.load_json_strict(x88.EVIDENCE_PATH)


@pytest.fixture(scope="module")
def recomputed():
    return x88.x82.build_evidence(x88.SOURCE_PATH)


def test_baseline_strict_validation(baseline, recomputed):
    result = x88.validate_evidence(baseline, x88.SOURCE_PATH, x88.MD_PATH, recomputed=recomputed)
    assert result["ok"] is True
    assert result["problems"] == []


def test_source_contract_baseline():
    source = x88.load_json_strict(x88.SOURCE_PATH)
    assert x88.validate_source(source) == []


def test_expected_run_tag_set_has_100_members():
    tags = x88.expected_run_tags()
    assert len(tags) == 100
    assert "L12_base_start" in tags
    assert "L20_u_in_h0.01_s+1_r1" in tags


def test_expected_group_key_set_has_36_members():
    assert len(x88.expected_group_keys()) == 36


def test_strict_json_accepts_baseline():
    assert x88.load_json_strict(x88.EVIDENCE_PATH)["schema"] == x88.x82.SCHEMA


def test_strict_json_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema": "one", "schema": "two"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x88.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": ' + token + '}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x88.load_json_strict(path)


def test_validate_groups_baseline(baseline):
    assert x88.validate_groups(baseline["groups"]) == []


@pytest.mark.parametrize(
    "mutation_id,expected_x82_pass",
    [(row[0], row[3]) for row in x88.MUTATIONS],
)
def test_predeclared_mutation_results(audit, mutation_id, expected_x82_pass):
    row = next(item for item in audit["mutations"] if item["id"] == mutation_id)
    assert row["x82_pass"] is expected_x82_pass
    assert row["x88_ok"] is False
    assert row["x88_problems"]
    assert row["x82_crash"] is None
    assert row["x88_crash"] is None


def test_audit_summary_meets_predeclared_gates(audit):
    summary = audit["summary"]
    assert summary["mutation_classes"] == 14
    assert summary["x82_false_pass_classes"] == 13
    assert summary["x88_rejections"] == 14
    assert summary["x88_accepts"] == 0
    assert summary["crashes"] == 0
    assert summary["pass"] is True


def test_baseline_numbers_are_reproduced(audit):
    baseline = audit["baseline"]
    assert baseline["x82_check"]["pass"] is True
    assert baseline["x88_validation"]["ok"] is True
    assert baseline["elasticity_rows"] == 126
    assert baseline["bootstrap_groups"] == 36
    assert baseline["max_elasticity_relative_difference"] == 0.0
    assert baseline["max_raw_history_relative_difference"] < 1.0e-12
    assert baseline["hypothesis_checks"] == {
        "H1_reproduction": True,
        "H2_eps_rank": True,
        "H3_inflow_rank": True,
        "H4_zero_crossing": False,
        "H5_block_length": True,
    }


def test_findings_are_severity_ranked(audit):
    findings = audit["findings"]
    assert [item["id"] for item in findings] == ["X88-F1", "X88-F2", "X88-F3", "X88-F4"]
    assert [item["severity"] for item in findings] == ["HIGH", "HIGH", "HIGH", "MEDIUM"]
    assert all(item["evidence"] and item["remediation"] for item in findings)


def test_scope_makes_no_physical_claim(audit):
    assert audit["scope"]["solver_steps"] == 0
    assert audit["scope"]["remote_jobs"] == 0
    assert audit["scope"]["gpu_jobs"] == 0
    assert audit["scope"]["valid_C_T_claim"] is False
    assert audit["scope"]["C_T"] is None
    assert audit["scope"]["C_T_ref"] is None


def test_disposition_requests_changes(audit):
    assert "Request changes" in audit["disposition"]
    assert "pending independent review" in audit["disposition"]


def test_independence_and_missing_checks_are_explicit(audit):
    assert any("Same executor" in item for item in audit["independence_limitations"])
    assert any("No flow-solver step" in item for item in audit["checks_not_run"])
    assert any("No remote job" in item for item in audit["checks_not_run"])


def test_render_markdown_contains_key_numbers(audit):
    text = x88.render_markdown(audit)
    assert "14 predeclared" in text
    assert "**13/14**" in text
    assert "**14/14**" in text
    assert "pending independent review" in text


def test_check_audit_reproduces_committed_evidence():
    result = x88.check_audit()
    assert result["pass"] is True
    assert result["problems"] == []


def test_positive_u_in_is_rejected(baseline, recomputed):
    mutated = x88._mutate_groups(baseline, "M08_positive_u_in")
    result = x88.validate_evidence(mutated, x88.SOURCE_PATH, None, recomputed=recomputed)
    assert result["ok"] is False
    assert any("hypothesis_checks differ" in problem for problem in result["problems"])


def test_ci_flag_inconsistency_is_rejected(baseline, recomputed):
    mutated = x88._mutate_groups(baseline, "M09_ci_flag_inconsistent")
    result = x88.validate_evidence(mutated, x88.SOURCE_PATH, None, recomputed=recomputed)
    assert result["ok"] is False
    assert any("ci95_includes_zero inconsistent" in problem for problem in result["problems"])


def test_rank_probability_inconsistency_is_rejected(baseline, recomputed):
    mutated = x88._mutate_groups(baseline, "M11_rank_sum_inconsistent")
    result = x88.validate_evidence(mutated, x88.SOURCE_PATH, None, recomputed=recomputed)
    assert result["ok"] is False
    assert any("rank_probabilities do not sum to one" in problem for problem in result["problems"])


def test_scope_overclaim_is_rejected(baseline, recomputed):
    mutated = copy.deepcopy(baseline)
    mutated["scope"]["valid_C_T_claim"] = True
    mutated["scope"]["C_T"] = 0.003142
    result = x88.validate_evidence(mutated, x88.SOURCE_PATH, None, recomputed=recomputed)
    assert result["ok"] is False
    assert "evidence scope mismatch" in result["problems"]


def test_markdown_tamper_is_rejected(baseline, recomputed, tmp_path):
    md_path = tmp_path / "tampered.md"
    md_path.write_text(x88.MD_PATH.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    result = x88.validate_evidence(baseline, x88.SOURCE_PATH, md_path, recomputed=recomputed)
    assert result["ok"] is False
    assert "Markdown report differs from regenerated evidence" in result["problems"]


def test_independent_checks_require_negative_u_in(baseline):
    groups = copy.deepcopy(baseline["groups"])
    for group in groups:
        for row in group["rows"]:
            if row["param"] == "u_in":
                row["point_log_central"] = abs(row["point_log_central"])
    summary = x88.independent_summary(groups)
    checks = x88.independent_checks(baseline["reproduction"], summary, groups)
    assert summary["u_in_sign_all_primary_pass"] is True
    assert checks["H3_inflow_rank"] is False


def test_median_rank_all_zero_is_safe():
    assert math.isnan(x88._median_rank([0.0] * 7))


@pytest.mark.parametrize(
    "mutation_id",
    [
        "M01_published_elasticity_drift",
        "M02_design_run_count",
        "M03_run_tag_identity",
        "M04_u_in_metadata",
        "M05_normalization_metadata",
        "M06_stationarity_scope",
    ],
)
def test_source_mutations_are_single_defect(mutation_id):
    source = x88.load_json_strict(x88.SOURCE_PATH)
    mutated = x88._source_mutation(source, mutation_id)
    assert mutated != source
    assert len(mutated["runs"]) == len(source["runs"]) == 100


def test_duplicate_group_mutation_preserves_count_but_changes_identity(baseline):
    mutated = x88._mutate_groups(baseline, "M07_duplicate_missing_group")
    assert len(mutated["groups"]) == 36
    keys = [x88._group_key(group) for group in mutated["groups"]]
    assert len(set(keys)) == 35


def test_top1_mutation_is_rejected_without_crash(baseline, recomputed):
    mutated = x88._mutate_groups(baseline, "M10_top1_inconsistent")
    result = x88.validate_evidence(mutated, x88.SOURCE_PATH, None, recomputed=recomputed)
    assert result["ok"] is False
    assert any("top1_probability inconsistent" in problem for problem in result["problems"])


def test_stable_payload_excludes_only_nondeterministic_metadata(audit):
    stable = x88._stable_payload(audit)
    assert "generated_at" not in stable
    assert "wall_s" not in stable
    assert stable["schema"] == x88.SCHEMA
    assert stable["summary"] == audit["summary"]


def test_validate_groups_malformed_unhashable_key_does_not_crash(baseline):
    groups = copy.deepcopy(baseline["groups"])
    groups[0]["length_lu"] = [12]
    problems = x88.validate_groups(groups)
    assert any("malformed group key" in problem for problem in problems)
