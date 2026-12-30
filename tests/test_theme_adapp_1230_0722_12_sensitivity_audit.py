"""Contract and adversarial tests for the geometric sensitivity evidence audit."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.theme_adapp_1230_0722_12_sensitivity_audit import (
    ACTIVE_PARAMS,
    ACTIVE_REL_L2_MAX,
    ARCHIVE_REL_MAX,
    DEFAULT_ARCHIVE,
    EXPECTED_CONFIG,
    FD_STEPS,
    PARAM_NAMES,
    SCHEMA,
    SOURCE_FILES,
    STRUCTURAL_ZERO_ABS_MAX,
    STRUCTURAL_ZERO_PARAMS,
    _fd_metrics,
    _ranking,
    _relative_difference,
    _step_key,
    acceptance_failures,
    legacy_projection,
    legacy_schema_accepts,
    load_evidence,
    mutation_audit,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "theme-adapp-1230-0722-12" / "theme_adapp_1230_0722_12_results.json"
HARNESS = ROOT / "tools" / "theme_adapp_1230_0722_12_sensitivity_audit.py"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return load_evidence(EVIDENCE)


def test_preregistered_thresholds_are_explicit() -> None:
    assert FD_STEPS == (3.0e-4, 1.0e-4, 3.0e-5)
    assert ACTIVE_REL_L2_MAX == 1.0e-4
    assert STRUCTURAL_ZERO_ABS_MAX == 1.0e-10
    assert ARCHIVE_REL_MAX == 1.0e-10


def test_parameter_sets_partition_all_seven_axes() -> None:
    assert len(PARAM_NAMES) == 7
    assert set(ACTIVE_PARAMS).isdisjoint(STRUCTURAL_ZERO_PARAMS)
    assert set(ACTIVE_PARAMS) | set(STRUCTURAL_ZERO_PARAMS) == set(PARAM_NAMES)


def test_relative_difference_zero_and_nonzero() -> None:
    assert _relative_difference(0.0, 0.0) == 0.0
    assert _relative_difference(2.0, 1.0) == 1.0
    assert _relative_difference(-1.0, 1.0) == 2.0


def test_ranking_has_deterministic_tie_break() -> None:
    gradients = {name: 0.0 for name in PARAM_NAMES}
    assert _ranking(gradients) == list(ACTIVE_PARAMS)
    gradients["stern_len_mult"] = -5.0
    assert _ranking(gradients)[0] == "stern_len_mult"


def test_fd_metrics_use_common_l2_scale_and_zero_contract() -> None:
    ad = {name: 0.0 for name in PARAM_NAMES}
    fd = {name: 0.0 for name in PARAM_NAMES}
    ad["r_over_l"] = 2.0
    fd["r_over_l"] = 1.0
    metrics = _fd_metrics(ad, fd)
    assert metrics["active_relative_l2"] == pytest.approx(1.0)
    assert metrics["structural_zero_max_abs"] == 0.0
    assert metrics["ranking"] == ["r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"]


def test_evidence_schema_and_source_binding(evidence: dict) -> None:
    assert evidence["schema"] == SCHEMA
    assert len(evidence["source_commit"]) == 40
    assert set(evidence["source_files"]) == set(SOURCE_FILES)
    assert all(len(value) == 64 for value in evidence["source_files"].values())


def test_evidence_uses_predeclared_config(evidence: dict) -> None:
    assert evidence["config"] == EXPECTED_CONFIG


def test_evidence_parameter_baseline_is_complete(evidence: dict) -> None:
    assert evidence["parameters"]["order"] == list(PARAM_NAMES)
    assert set(evidence["parameters"]["baseline"]) == set(PARAM_NAMES)
    assert evidence["parameters"]["active"] == list(ACTIVE_PARAMS)
    assert evidence["parameters"]["structural_zero"] == list(STRUCTURAL_ZERO_PARAMS)


def test_ad_repeat_is_bitwise_and_active_gradients_are_live(evidence: dict) -> None:
    ad = evidence["ad"]
    assert ad["repeat_bitwise"] is True
    assert ad["loss"] == ad["repeat_loss"]
    assert ad["gradients"] == ad["repeat_gradients"]
    assert all(abs(ad["gradients"][name]) > STRUCTURAL_ZERO_ABS_MAX for name in ACTIVE_PARAMS)
    assert all(abs(ad["gradients"][name]) <= STRUCTURAL_ZERO_ABS_MAX for name in STRUCTURAL_ZERO_PARAMS)


def test_fd_sweep_has_exact_predeclared_steps(evidence: dict) -> None:
    assert evidence["fd"]["steps"] == list(FD_STEPS)
    assert set(evidence["fd"]["evals"]) == {_step_key(step) for step in FD_STEPS}
    assert set(evidence["fd"]["metrics"]) == {_step_key(step) for step in FD_STEPS}


def test_raw_fd_losses_recompute_every_gradient(evidence: dict) -> None:
    for step in FD_STEPS:
        key = _step_key(step)
        for name in PARAM_NAMES:
            row = evidence["fd"]["evals"][key][name]
            expected = (row["plus_loss"] - row["minus_loss"]) / (2.0 * step)
            assert row["gradient"] == pytest.approx(expected, rel=1.0e-14, abs=1.0e-12)


def test_fd_active_relative_l2_meets_preregistered_limit(evidence: dict) -> None:
    worst = max(
        evidence["fd"]["metrics"][_step_key(step)]["active_relative_l2"] for step in FD_STEPS
    )
    assert worst <= ACTIVE_REL_L2_MAX
    assert evidence["summary"]["fd_active_relative_l2_max"] == worst


def test_fd_structural_zero_contract_holds_at_every_step(evidence: dict) -> None:
    worst = max(
        evidence["fd"]["metrics"][_step_key(step)]["structural_zero_max_abs"] for step in FD_STEPS
    )
    assert worst <= STRUCTURAL_ZERO_ABS_MAX
    assert evidence["summary"]["fd_structural_zero_max_abs_max"] == worst


def test_fd_ranking_is_stable_and_matches_ad(evidence: dict) -> None:
    rankings = [evidence["fd"]["metrics"][_step_key(step)]["ranking"] for step in FD_STEPS]
    assert rankings[0] == ["r_over_l", "l_over_d_mult", "stern_len_mult", "nose_len_mult"]
    assert all(row == rankings[0] for row in rankings)
    assert evidence["summary"]["fd_ranking_stable"] is True


def test_archive_ad_gradients_are_reproduced(evidence: dict) -> None:
    archive = evidence["archive"]
    assert archive["path"] == DEFAULT_ARCHIVE
    assert archive["max_relative_diff"] <= ARCHIVE_REL_MAX
    assert evidence["summary"]["archive_max_relative_diff"] == archive["max_relative_diff"]


def test_summary_criteria_are_all_true(evidence: dict) -> None:
    assert evidence["summary"]["all_criteria"] is True
    assert all(evidence["summary"]["criteria"].values())


def test_strict_gate_accepts_real_evidence(evidence: dict) -> None:
    assert acceptance_failures(evidence) == []

def test_mutation_audit_rejects_all_twelve_and_exposes_legacy_false_accepts(evidence: dict) -> None:
    result = mutation_audit(evidence)
    assert result["mutation_count"] == 12
    assert result["legacy_false_accept_count"] == 12
    assert result["strict_reject_count"] == 12
    assert all(row["strict_failure_count"] > 0 for row in result["rows"])


def test_duplicate_json_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema": "one", "schema": "two"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_evidence(path)


def test_strict_gate_rejects_nan_ad_gradient(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["ad"]["gradients"]["r_over_l"] = math.nan
    assert any("finite" in failure for failure in acceptance_failures(mutated, verify_sources=False))


def test_strict_gate_rejects_non_utc_timestamp(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["created_utc"] = "2026-12-30T07:00:00"
    assert any("UTC" in failure for failure in acceptance_failures(mutated, verify_sources=False))


def test_strict_gate_rejects_raw_loss_drift(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    row = mutated["fd"]["evals"][_step_key(FD_STEPS[0])]["r_over_l"]
    row["plus_loss"] += 1.0e-3
    failures = acceptance_failures(mutated, verify_sources=False)
    assert any("gradient" in failure and "recomputation" in failure for failure in failures)


def test_strict_gate_rejects_source_hash_drift(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["source_files"][SOURCE_FILES[0]] = "0" * 64
    assert any("hash differs" in failure for failure in acceptance_failures(mutated))


def test_legacy_schema_consumer_accepts_nonfinite_payload(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["ad"]["gradients"]["r_over_l"] = math.nan
    assert legacy_schema_accepts(legacy_projection(mutated))


def test_check_cli_accepts_committed_evidence() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(HARNESS), "--check", str(EVIDENCE)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert '"ok": true' in completed.stdout


def test_check_cli_rejects_tampered_evidence(evidence: dict, tmp_path: Path) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["ad"]["gradients"]["r_over_l"] = math.nan
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(HARNESS), "--check", str(path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 1
    assert "finite" in completed.stdout


def test_strict_gate_rejects_archive_path_traversal(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["archive"]["path"] = "../outside.json"
    assert any("repository-relative" in failure for failure in acceptance_failures(mutated, verify_sources=False))


def test_strict_gate_rejects_extra_metric_key(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["fd"]["metrics"]["unexpected"] = {}
    assert any("fd.metrics: keys differ" in failure for failure in acceptance_failures(mutated, verify_sources=False))


def test_strict_gate_fails_closed_on_invalid_archive_type(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["archive"] = []
    failures = acceptance_failures(mutated, verify_sources=False)
    assert any("archive: expected an object" in failure for failure in failures)
