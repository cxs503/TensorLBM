"""Regression tests for the residual T13 regression-binding audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_adapp_1230_1755_36_regression_binding_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1755_36_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def artifacts() -> tuple[dict[str, object], dict[str, object]]:
    return MODULE.load_json(MODULE.CANDIDATE_REPORT), MODULE.load_json(MODULE.BASELINE_REPORT)


@pytest.fixture(scope="module")
def audit_result() -> dict[str, object]:
    return MODULE.run_audit()


def _mutated_pair(
    candidate: dict[str, object], baseline: dict[str, object], mutation: MODULE.Mutation
) -> tuple[dict[str, object], dict[str, object]]:
    left = copy.deepcopy(candidate)
    right = copy.deepcopy(baseline)
    mutation.apply(left, right)
    return left, right


def test_archived_hashes_are_pinned(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    assert MODULE.canonical_sha256(candidate) == MODULE.EXPECTED_CANDIDATE_SHA256
    assert MODULE.canonical_sha256(baseline) == MODULE.EXPECTED_BASELINE_SHA256
    assert candidate["git_sha"] == MODULE.REVIEWED_COMMIT


def test_prior_strict_gate_accepts_canonical_candidate(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, _ = artifacts
    gate = MODULE.PRIOR.strict_validate(candidate)
    assert gate["passed"] is True
    assert gate["direction_rows_checked"] == 20
    assert gate["timing_identities_checked"] == 40


def test_cumulative_gate_accepts_canonical_pair(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    gate = MODULE.strict_validate(
        candidate,
        baseline,
        expected_baseline_sha256=MODULE.EXPECTED_BASELINE_SHA256,
        expected_candidate_sha256=MODULE.EXPECTED_CANDIDATE_SHA256,
    )
    assert gate["binding_passed"] is True
    assert gate["performance_passed"] is True
    assert gate["compatible"] is True
    assert gate["rows_checked"] == 24
    assert gate["max_allowed_ratio"] == 1.35


def test_independent_recompute_matches_original_on_canonical(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    expected = MODULE.ORIGINAL.compare_to_baseline(candidate, baseline, max_ratio=1.35)
    assert MODULE.recompute_regression(candidate, baseline) == expected


def test_audit_summary_is_predeclared(audit_result: dict[str, object]) -> None:
    summary = audit_result["summary"]
    assert summary["mutation_count"] == 16
    assert summary["old_false_accepts"] == 16
    assert summary["new_rejections"] == 16
    assert summary["baseline_pinned_rejections"] == 12
    assert summary["control_count"] == 6
    assert summary["controls_passed"] == 6
    assert summary["all_checks_passed"] is True


@pytest.mark.parametrize("mutation", MODULE.MUTATIONS, ids=lambda item: item.mutation_id)
def test_each_mutation_is_a_prior_false_accept(
    artifacts: tuple[dict[str, object], dict[str, object]], mutation: MODULE.Mutation
) -> None:
    candidate, baseline = artifacts
    mutated, _ = _mutated_pair(candidate, baseline, mutation)
    MODULE.PRIOR.strict_validate(mutated)


@pytest.mark.parametrize("mutation", MODULE.MUTATIONS, ids=lambda item: item.mutation_id)
def test_each_mutation_is_rejected_by_cumulative_gate(
    artifacts: tuple[dict[str, object], dict[str, object]], mutation: MODULE.Mutation
) -> None:
    candidate, baseline = artifacts
    mutated_candidate, mutated_baseline = _mutated_pair(candidate, baseline, mutation)
    with pytest.raises(ValueError):
        MODULE.strict_validate(
            mutated_candidate,
            mutated_baseline,
            expected_baseline_sha256=MODULE.EXPECTED_BASELINE_SHA256,
            expected_candidate_sha256=MODULE.EXPECTED_CANDIDATE_SHA256,
        )


def _all_controls() -> list[dict[str, object]]:
    candidate = MODULE.load_json(MODULE.CANDIDATE_REPORT)
    baseline = MODULE.load_json(MODULE.BASELINE_REPORT)
    return MODULE._control_reports(candidate, baseline)


@pytest.mark.parametrize(
    "control",
    _all_controls(),
    ids=lambda item: item["control_id"],
)
def test_legitimate_controls_pass_binding(control: dict[str, object]) -> None:
    gate = MODULE.strict_validate(
        control["candidate"],
        control["baseline"],
        expected_baseline_sha256=MODULE.EXPECTED_BASELINE_SHA256,
        expected_candidate_sha256=(
            MODULE.EXPECTED_CANDIDATE_SHA256 if control["pin_candidate"] else None
        ),
    )
    assert gate["binding_passed"] is True
    assert gate["rows_checked"] in {0, 24}


def test_honest_slowdown_is_bound_but_performance_failed(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    controls = {item["control_id"]: item for item in MODULE._control_reports(candidate, baseline)}
    gate = MODULE.strict_validate(
        controls["C03_honest_slowdown"]["candidate"],
        controls["C03_honest_slowdown"]["baseline"],
        expected_baseline_sha256=MODULE.EXPECTED_BASELINE_SHA256,
    )
    assert gate["binding_passed"] is True
    assert gate["performance_passed"] is False


def test_honest_speedup_is_bound_and_performance_passed(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    controls = {item["control_id"]: item for item in MODULE._control_reports(candidate, baseline)}
    gate = MODULE.strict_validate(
        controls["C04_honest_speedup"]["candidate"],
        controls["C04_honest_speedup"]["baseline"],
        expected_baseline_sha256=MODULE.EXPECTED_BASELINE_SHA256,
    )
    assert gate["binding_passed"] is True
    assert gate["performance_passed"] is True


def test_honest_incompatibility_is_bound_but_performance_failed(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    controls = {item["control_id"]: item for item in MODULE._control_reports(candidate, baseline)}
    gate = MODULE.strict_validate(
        controls["C05_honest_incompatible"]["candidate"],
        controls["C05_honest_incompatible"]["baseline"],
        expected_baseline_sha256=MODULE.EXPECTED_BASELINE_SHA256,
    )
    assert gate["binding_passed"] is True
    assert gate["compatible"] is False
    assert gate["performance_passed"] is False


def test_missing_regression_is_rejected_without_hash_pins(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    mutated = copy.deepcopy(candidate)
    MODULE._drop_regression(mutated, copy.deepcopy(baseline))
    with pytest.raises(ValueError, match="regression evidence is required"):
        MODULE.strict_validate(mutated, baseline)


def test_inflated_threshold_is_rejected_without_hash_pins(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    mutated = copy.deepcopy(candidate)
    MODULE._inflate_threshold(mutated, copy.deepcopy(baseline))
    with pytest.raises(ValueError, match="pinned to 1.35"):
        MODULE.strict_validate(mutated, baseline)


def test_baseline_hash_pin_is_enforced(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    with pytest.raises(ValueError, match="baseline canonical SHA-256"):
        MODULE.strict_validate(candidate, baseline, expected_baseline_sha256="0" * 64)


def test_candidate_hash_pin_is_enforced(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    with pytest.raises(ValueError, match="candidate canonical SHA-256"):
        MODULE.strict_validate(candidate, baseline, expected_candidate_sha256="0" * 64)


def test_regression_row_order_is_bound(
    artifacts: tuple[dict[str, object], dict[str, object]]
) -> None:
    candidate, baseline = artifacts
    mutated = copy.deepcopy(candidate)
    MODULE._reorder_rows(mutated, copy.deepcopy(baseline))
    with pytest.raises(ValueError, match="not bound"):
        MODULE.strict_validate(mutated, baseline)


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        MODULE.load_json(path)


def test_strict_json_loader_rejects_nonfinite_constants(tmp_path: Path) -> None:
    path = tmp_path / "nan.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        MODULE.load_json(path)


def test_audit_result_rejects_inconsistent_count(audit_result: dict[str, object]) -> None:
    mutated = copy.deepcopy(audit_result)
    mutated["summary"]["mutation_count"] = 15
    with pytest.raises(ValueError, match="mutation count"):
        MODULE.validate_audit_result(mutated)


def test_markdown_contains_findings_and_limits(audit_result: dict[str, object]) -> None:
    text = MODULE.render_markdown(audit_result)
    assert "prior strict-gate false accepts: **16/16**" in text
    assert "cumulative-gate rejections: **16/16**" in text
    assert "baseline-pinned-only rejections: **12/16**" in text
    assert "legitimate controls accepted: **6/6**" in text
    assert "no physical error or `<3%` claim is made" in text
    assert "request changes" in text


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
