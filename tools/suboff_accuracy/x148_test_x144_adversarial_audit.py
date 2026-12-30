"""Invariant tests for the X148 adversarial audit of X144."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x148_x144_adversarial_audit.py"
SPEC = importlib.util.spec_from_file_location("x148_audit", TOOL_PATH)
assert SPEC.loader is not None
x148 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x148)


@pytest.fixture()
def baseline() -> dict:
    return json.loads((REPO_ROOT / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.json").read_text(encoding="utf-8"))


@pytest.fixture()
def markdown() -> str:
    return (REPO_ROOT / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.md").read_text(encoding="utf-8")


@pytest.fixture()
def x144():
    return x148._load_x144()


def test_target_baseline_check_passes(x144) -> None:
    result = x144.check_evidence(x148.BASELINE_PATH, x148.BASELINE_MARKDOWN)
    assert result["passed"] is True
    assert all(result["checks"].values())


def test_strict_baseline_rejects_resource_accounting(baseline: dict, markdown: str) -> None:
    result = x148.strict_check_evidence(baseline, markdown)
    assert result["passed"] is False
    assert result["errors"] == ["recomputed_summary", "resource_accounting_180_steps"]
    assert result["recomputed_summary"]["local_solver_steps"] == 180
    assert result["recomputed_run_steps"]["split_7_resume"] == 33
    assert result["recomputed_run_steps"]["split_13_resume"] == 27
    assert result["recomputed_run_steps"]["split_20_resume"] == 20
    assert result["recomputed_run_steps"]["equivalent_0_to_2_resume_attempt"] == 0


def test_corrected_baseline_passes_strict_gate(baseline: dict, markdown: str) -> None:
    result = x148.strict_check_evidence(x148.corrected_baseline(baseline), markdown)
    assert result["passed"] is True
    assert all(result["checks"].values())


@pytest.mark.parametrize("mutation_id", x148.MUTATION_IDS)
def test_predeclared_mutation_is_rejected_by_strict_gate(
    mutation_id: str, baseline: dict, markdown: str, x144, tmp_path: Path
) -> None:
    mutated, mutated_markdown = x148.apply_mutation(
        x148.corrected_baseline(baseline), markdown, mutation_id
    )
    json_path, markdown_path = x148._write_pair(tmp_path, mutation_id, mutated, mutated_markdown)
    target = x148._safe_x144_check(x144, json_path, markdown_path)
    strict = x148.strict_check_evidence(mutated, mutated_markdown)
    assert strict["passed"] is False
    if mutation_id == "M15":
        assert target["error_type"] == "KeyError"
        assert target["passed"] is False
    else:
        assert target["passed"] is True
        assert strict["errors"]


@pytest.mark.parametrize("control_id", x148.LEGAL_CONTROL_IDS)
def test_legal_control_is_accepted_by_both_gates(
    control_id: str, baseline: dict, markdown: str, x144, tmp_path: Path
) -> None:
    controlled, controlled_markdown = x148.apply_legal_control(
        x148.corrected_baseline(baseline), markdown, control_id
    )
    json_path, markdown_path = x148._write_pair(tmp_path, control_id, controlled, controlled_markdown)
    assert x144.check_evidence(json_path, markdown_path)["passed"] is True
    assert x148.strict_check_evidence(controlled, controlled_markdown)["passed"] is True


def test_mutation_accounting_matches_preregistered_deviation(baseline: dict, markdown: str, x144, tmp_path: Path) -> None:
    records = []
    for mutation_id in x148.MUTATION_IDS:
        mutated, mutated_markdown = x148.apply_mutation(
            x148.corrected_baseline(baseline), markdown, mutation_id
        )
        json_path, markdown_path = x148._write_pair(tmp_path, mutation_id, mutated, mutated_markdown)
        target = x148._safe_x144_check(x144, json_path, markdown_path)
        strict = x148.strict_check_evidence(mutated, mutated_markdown)
        records.append((target, strict))
    assert sum(target["passed"] and not strict["passed"] for target, strict in records) == 23
    assert sum("error_type" in target for target, _ in records) == 1
    assert sum(not strict["passed"] for _, strict in records) == 24


def test_comparator_probes_match_predictions(x144) -> None:
    probes = x148._comparator_probes(x144)
    assert len(probes) == 4
    assert sum(item["false_accept"] for item in probes) == 2
    assert sum(item["false_reject"] for item in probes) == 1
    assert [item["id"] for item in probes if item["false_accept"]] == ["P01", "P02"]
    assert [item["id"] for item in probes if item["false_reject"]] == ["P03"]


def test_bitwise_comparator_detects_signed_zero() -> None:
    assert x148.bitwise_tensor_equal(
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([-0.0], dtype=torch.float32),
    ) is False


def test_bitwise_comparator_detects_stride_change() -> None:
    contiguous = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    strided = torch.empty_strided((2, 3), (1, 2), dtype=torch.float32).copy_(contiguous)
    assert torch.equal(contiguous, strided) is True
    assert x148.bitwise_tensor_equal(contiguous, strided) is False


def test_bitwise_comparator_accepts_identical_nan_payload() -> None:
    left = torch.tensor([float("nan")], dtype=torch.float32)
    right = torch.tensor([float("nan")], dtype=torch.float32)
    assert x148.bitwise_tensor_equal(left, right) is True


def test_bitwise_comparator_accepts_identical_tensor() -> None:
    tensor = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    assert x148.bitwise_tensor_equal(tensor, tensor.clone()) is True


def test_reproduction_semantics_match() -> None:
    baseline = json.loads(x148.BASELINE_PATH.read_text(encoding="utf-8"))
    reproduction = json.loads(x148.REPRODUCTION_PATH.read_text(encoding="utf-8"))
    assert x148._semantic_reproduction_match(baseline, reproduction) is True



def test_direct_step_accounting_probe_confirms_resume_semantics() -> None:
    probe = json.loads(x148.STEP_PROBE_PATH.read_text(encoding="utf-8"))
    assert probe["physical_C_T_claim"] is False
    assert probe["remote_jobs"] == 0
    assert probe["first"] == {"steps_completed": 7, "resumed_from_step": 0, "executed_steps": 7}
    assert probe["resume"] == {"steps_completed": 10, "resumed_from_step": 7, "executed_steps": 3}
    assert probe["total_executed_steps"] == 10
    assert [item["rc"] for item in probe["runs"]] == [0, 0]


def test_committed_audit_evidence_is_coherent() -> None:
    result = x148.check_committed_evidence()
    assert result["passed"] is True
    assert result["target_defect_reproduced"] is True
    assert all(result["checks"].values())


def test_committed_summary_has_exact_key_numbers() -> None:
    result = x148.check_committed_evidence()
    summary = result["summary"]
    assert summary["n_x144_false_accepts"] == 23
    assert summary["n_x144_crashes"] == 1
    assert summary["n_strict_rejections"] == 24
    assert summary["n_legal_controls_accepted_by_both"] == 5
    assert summary["n_comparator_false_accepts"] == 2
    assert summary["n_comparator_false_rejections"] == 1
    assert summary["recorded_local_solver_steps"] == 220
    assert summary["recomputed_local_solver_steps"] == 180


@pytest.mark.parametrize(
    "value",
    ["/absolute/path", "../outside", "tools/../suboff_accuracy/x.py", "tools\\suboff.py", ""],
)
def test_unsafe_source_paths_are_rejected(value: str) -> None:
    assert x148._safe_source_path(value) is False


def test_safe_source_path_is_accepted() -> None:
    assert x148._safe_source_path("tools/suboff_accuracy/x144_suboff_checkpoint_audit.py") is True


def test_utc_timestamp_contract() -> None:
    assert x148._is_utc_iso("2026-12-30T05:00:00+00:00") is True
    assert x148._is_utc_iso("2026-12-30T05:00:00Z") is True
    assert x148._is_utc_iso("2026-12-30T05:00:00") is False
    assert x148._is_utc_iso("2026-12-30T05:00:00+01:00") is False
    assert x148._is_utc_iso("not-a-timestamp") is False


def test_type_exact_equality_rejects_bool_int_and_float_aliases() -> None:
    assert x148._typed_equal(True, 1) is False
    assert x148._typed_equal(3, 3.0) is False
    assert x148._typed_equal(0.0, -0.0) is False
    assert x148._typed_equal({"a": [1, True]}, {"a": [1, True]}) is True


def test_strict_gate_rejects_empty_source_manifest(baseline: dict, markdown: str) -> None:
    mutated = copy.deepcopy(baseline)
    mutated["summary"]["local_solver_steps"] = 180
    mutated["source_files"] = {}
    result = x148.strict_check_evidence(mutated, markdown)
    assert result["passed"] is False
    assert "source_manifest_shape" in result["errors"]
    assert "trusted_source_hashes" in result["errors"]


def test_strict_gate_rejects_forged_commit(baseline: dict, markdown: str) -> None:
    mutated = copy.deepcopy(baseline)
    mutated["summary"]["local_solver_steps"] = 180
    mutated["git_commit"] = "0" * 40
    result = x148.strict_check_evidence(mutated, markdown)
    assert result["passed"] is False
    assert "known_git_commit" in result["errors"]
