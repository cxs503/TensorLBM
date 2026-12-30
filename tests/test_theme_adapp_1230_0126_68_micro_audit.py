"""Tests for the independent AD microbenchmark evidence-gate audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_adapp_1230_0126_68_micro_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_0126_68_micro_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def archived() -> dict[str, object]:
    return json.loads(MODULE.ARCHIVED_REPORT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fresh(archived: dict[str, object]) -> dict[str, object]:
    del archived
    return MODULE.ORIGINAL.run_benchmark(git_sha="a" * 40)


@pytest.fixture(scope="module")
def audit_result(archived: dict[str, object], fresh: dict[str, object]) -> dict[str, object]:
    return MODULE.run_audit(fresh_report=fresh)


def test_archived_report_passes_strict_gate(archived: dict[str, object]) -> None:
    gate = MODULE.strict_validate(archived)
    assert gate["passed"] is True
    assert gate["direction_rows_checked"] == 20
    assert gate["timing_identities_checked"] == 40
    assert gate["duration_minus_raw_total_s"] > 0.0


def test_fresh_report_passes_strict_gate(fresh: dict[str, object]) -> None:
    gate = MODULE.strict_validate(fresh)
    assert gate["passed"] is True
    assert gate["direction_rows_checked"] == 20
    assert gate["timing_identities_checked"] == 40


def test_archived_and_fresh_correctness_recompute(audit_result: dict[str, object]) -> None:
    comparison = audit_result["correctness_recompute"]
    assert comparison["direction_rows_compared"] == 20
    assert comparison["mismatch_count"] == 0
    assert comparison["max_ad_abs_difference"] <= MODULE.COMPARE_ATOL
    assert comparison["max_fd_abs_difference"] <= 1e-8
    assert comparison["max_relative_error_abs_difference"] <= MODULE.ORIGINAL.FD_TOLERANCE
    assert comparison["passed"] is True


def test_reviewed_commit_and_configuration_are_bound(audit_result: dict[str, object]) -> None:
    assert audit_result["reviewed_commit"] == MODULE.REVIEWED_COMMIT
    assert audit_result["reviewed_commit_matches"] is True
    assert audit_result["config_equal"] is True


def test_current_validator_false_accepts_all_mutations(audit_result: dict[str, object]) -> None:
    assert audit_result["summary"]["mutation_count"] == 16
    assert audit_result["summary"]["original_false_accepts"] == 16
    assert all(
        row["original_accepted"] and row["original_all_gates_passed"]
        for row in audit_result["mutations"]
    )


def test_strict_gate_rejects_all_mutations(audit_result: dict[str, object]) -> None:
    assert audit_result["summary"]["strict_rejections"] == 16
    assert all(row["strict_rejected"] for row in audit_result["mutations"])


@pytest.mark.parametrize("mutation", MODULE.MUTATIONS, ids=lambda item: item.mutation_id)
def test_each_mutation_is_a_current_false_accept(
    archived: dict[str, object], mutation: MODULE.Mutation
) -> None:
    result = MODULE.evaluate_mutation(archived, mutation)
    assert result["original_accepted"] is True
    assert result["original_all_gates_passed"] is True
    assert result["original_error"] is None


@pytest.mark.parametrize("mutation", MODULE.MUTATIONS, ids=lambda item: item.mutation_id)
def test_each_mutation_is_rejected_by_strict_gate(
    archived: dict[str, object], mutation: MODULE.Mutation
) -> None:
    result = MODULE.evaluate_mutation(archived, mutation)
    assert result["strict_rejected"] is True
    assert result["strict_rejection_reason"]


def test_relative_error_is_recomputed_from_ad_and_fd(archived: dict[str, object]) -> None:
    mutated = copy.deepcopy(archived)
    direction = MODULE._first_direction(mutated)
    direction["ad"] = -float(direction["ad"])
    MODULE._refresh_summary(mutated)
    MODULE.ORIGINAL.validate_report(mutated)
    with pytest.raises(ValueError, match="relative_error is not bound"):
        MODULE.strict_validate(mutated)


def test_zero_tau_direction_is_rejected(archived: dict[str, object]) -> None:
    mutated = copy.deepcopy(archived)
    MODULE._mutate_tau_zero(mutated)
    MODULE._refresh_summary(mutated)
    MODULE.ORIGINAL.validate_report(mutated)
    with pytest.raises(ValueError, match="sensitivity floor"):
        MODULE.strict_validate(mutated)


def test_total_sample_identity_is_enforced(archived: dict[str, object]) -> None:
    mutated = copy.deepcopy(archived)
    MODULE._mutate_forward_drift(mutated)
    MODULE._refresh_summary(mutated)
    MODULE.ORIGINAL.validate_report(mutated)
    with pytest.raises(ValueError, match="total sample is not forward"):
        MODULE.strict_validate(mutated)


def test_duration_lower_bound_is_enforced(archived: dict[str, object]) -> None:
    mutated = copy.deepcopy(archived)
    MODULE._mutate_duration_below_raw_sum(mutated)
    MODULE._refresh_summary(mutated)
    MODULE.ORIGINAL.validate_report(mutated)
    with pytest.raises(ValueError, match="duration_s is below"):
        MODULE.strict_validate(mutated)


@pytest.mark.parametrize(
    "mutate",
    [MODULE._mutate_timestamp_invalid, MODULE._mutate_timestamp_naive],
)
def test_timestamp_contract_is_enforced(
    archived: dict[str, object], mutate
) -> None:
    mutated = copy.deepcopy(archived)
    mutate(mutated)
    MODULE.ORIGINAL.validate_report(mutated)
    with pytest.raises(ValueError, match="created_utc"):
        MODULE.strict_validate(mutated)


def test_audit_result_validates(audit_result: dict[str, object]) -> None:
    MODULE.validate_audit_result(audit_result)
    assert audit_result["summary"]["all_checks_passed"] is True


def test_audit_result_rejects_inconsistent_count(audit_result: dict[str, object]) -> None:
    mutated = copy.deepcopy(audit_result)
    mutated["summary"]["mutation_count"] = 15
    with pytest.raises(ValueError, match="mutation count"):
        MODULE.validate_audit_result(mutated)


def test_markdown_contains_findings_and_disposition(audit_result: dict[str, object]) -> None:
    text = MODULE.render_markdown(audit_result)
    assert "Current validator false accepts: **16/16**" in text
    assert "Strict gate rejections: **16/16**" in text
    assert "request changes" in text
    assert "same model family" in text


def test_cli_check_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--check",
            "--out",
            str(out),
            "--markdown-out",
            str(markdown),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    result = json.loads(out.read_text(encoding="utf-8"))
    MODULE.validate_audit_result(result)
    assert result["summary"]["all_checks_passed"] is True
    assert markdown.read_text(encoding="utf-8").startswith("# " + MODULE.SCHEMA_VERSION)
