"""Regression tests for the strict full-SUBOFF BF16 evidence audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-adapp-1230-1335-01_bf16_evidence_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1335_01_bf16_evidence_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GATE
SPEC.loader.exec_module(GATE)

BUNDLE_PATH = ROOT / GATE.BUNDLE_PATH
REPORT_PATH = ROOT / "docs" / GATE.TASK_KEY / f"{GATE.TASK_KEY}_REPORT.md"
FIGURE_PATH = ROOT / "docs" / GATE.TASK_KEY / f"{GATE.TASK_KEY}_audit.png"


@pytest.fixture(scope="module")
def bundle() -> dict:
    return GATE.build_bundle()


@pytest.fixture(scope="module")
def audit() -> dict:
    return GATE.run_audit()


def test_mutation_names_are_exactly_predeclared():
    assert GATE.MUTATION_NAMES == (
        "all_threads_2",
        "all_threads_8",
        "tool_source_rollforward",
        "solver_source_drift",
        "evidence_hash_drift",
        "verification_hash_drift",
        "repeat_gradient_coordinated",
        "fd_loss_coordinated",
        "forward_loss_coordinated",
        "duplicate_pass_key",
        "audit_environment_drift",
        "overstated_acceptance",
    )


def test_canonical_bundle_is_accepted(bundle):
    summary = GATE.validate_bundle(bundle)
    assert summary["pass"] is True
    assert all(summary["gates"].values())
    assert summary["engineering_acceptance"] is False


def test_independent_recompute_is_within_one_e_minus_twelve(bundle):
    summary = GATE.validate_bundle(bundle)
    assert summary["independent_recompute_max_abs_diff"] <= 1e-12
    assert summary["independent_recompute_comparisons"] == 88


def test_archived_metrics_are_reported_without_rounding(bundle):
    metrics = bundle["payload"]["metrics"]
    assert metrics["max_rel_fp32"] == pytest.approx(1.6876263994203076e-07, rel=1e-12)
    assert metrics["max_rel_bf16"] == pytest.approx(0.021924991705952097, rel=1e-12)
    assert metrics["max_rel_fd"] == pytest.approx(3.8317291011822836e-07, rel=1e-12)
    assert metrics["max_bf16_param_rel"] == pytest.approx(0.18461624612652602, rel=1e-12)


def test_original_environment_is_explicitly_not_recorded(bundle):
    assert bundle["provenance"]["original_environment"]["status"] == "not_recorded"
    assert GATE.validate_bundle(bundle)["original_environment_recorded"] is False


def test_engineering_acceptance_remains_false(bundle):
    assert bundle["provenance"]["engineering_acceptance"] is False
    assert GATE.validate_bundle(bundle)["engineering_acceptance"] is False


def test_source_and_sidecar_maps_have_expected_sizes(bundle):
    assert len(bundle["provenance"]["source_sha256"]) == 13
    assert len(bundle["provenance"]["sidecar_sha256"]) == 5


@pytest.mark.parametrize(
    "mutation",
    [item for item in GATE.MUTATIONS if item["name"] != "duplicate_pass_key"],
    ids=lambda item: item["name"],
)
def test_each_bundle_mutation_is_rejected(bundle, mutation):
    mutated = copy.deepcopy(bundle)
    mutation["apply"](mutated)
    with pytest.raises(GATE.EvidenceError):
        GATE.validate_bundle(mutated)


def test_duplicate_pass_key_is_rejected_by_strict_loader(bundle):
    accepted, detail = GATE._duplicate_pass_strict_rejects(bundle["payload"])
    assert accepted is False
    assert "duplicate JSON key: pass" in detail


def test_old_checker_falsely_accepts_at_least_six_mutations(audit):
    assert audit["summary"]["old_false_accepts"] >= 6
    assert audit["summary"]["old_false_accepts"] == 12


def test_strict_gate_rejects_all_twelve_mutations(audit):
    assert audit["summary"]["strict_false_accepts"] == 0
    assert audit["summary"]["strict_rejects"] == 12


def test_four_legal_controls_are_accepted(audit):
    assert audit["summary"]["legal_controls_accepted"] == 4
    assert audit["summary"]["legal_controls_total"] == 4
    assert all(row["strict_accept"] for row in audit["legal_controls"])


def test_all_predeclared_audit_criteria_are_met(audit):
    assert audit["summary"]["all_criteria_met"] is True
    assert all(audit["summary"]["criteria"].values())


def test_strict_loader_rejects_nonfinite_json(tmp_path):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(GATE.EvidenceError, match="non-finite JSON constant"):
        GATE.load_json_strict(path)


def test_strict_loader_rejects_nested_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"outer": {"value": 1, "value": 2}}', encoding="utf-8")
    with pytest.raises(GATE.EvidenceError, match="duplicate JSON key: value"):
        GATE.load_json_strict(path)


def test_independent_recompute_detects_uncoordinated_gradient_change(bundle):
    mutated = copy.deepcopy(bundle)
    mutated["payload"]["rows"][0]["grad_bf16"]["r_over_l"] += 1e-6
    with pytest.raises(GATE.EvidenceError, match="rel_bf16 mismatch"):
        GATE.validate_bundle(mutated)


def test_coordinated_thread_change_is_rejected(bundle):
    mutated = copy.deepcopy(bundle)
    GATE._set_all_threads(mutated, 8)
    with pytest.raises(GATE.EvidenceError, match="exactly one intra-op thread"):
        GATE.validate_bundle(mutated)


def test_cli_check_returns_zero_for_canonical_bundle():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", str(BUNDLE_PATH)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["pass"] is True


def test_report_contains_raw_key_numbers():
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Old checker false accepts: 12/12" in text
    assert "Strict gate false accepts: 0/12" in text
    assert "8.882e-16" in text
    assert "2.192499e-02" in text
    assert "1.846162e-01" in text


def test_figure_is_nonempty():
    assert FIGURE_PATH.is_file()
    assert FIGURE_PATH.stat().st_size > 1000
