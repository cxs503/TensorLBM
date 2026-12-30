from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x144_suboff_checkpoint_audit.py"
SPEC = importlib.util.spec_from_file_location("x144_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x144 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x144)


@pytest.fixture()
def signature() -> dict:
    return {
        "sponge_width": 2,
        "outlet_sponge_width": 0,
        "sponge_strength": 0.2,
        "boundary": "projected_wall",
        "report_interval": 10,
    }


def test_canonical_signature_inherits_sponge_width(signature: dict) -> None:
    canonical = x144.canonical_checkpoint_signature(signature)
    assert canonical["outlet_sponge_width"] == 2
    assert signature["outlet_sponge_width"] == 0


def test_equivalent_zero_and_explicit_width_are_accepted(signature: dict) -> None:
    requested = copy.deepcopy(signature)
    requested["outlet_sponge_width"] = 2
    result = x144.strict_resume_allowed(signature, requested)
    assert result["allowed"] is True
    assert result["reason"] is None


def test_real_outlet_width_mismatch_is_rejected(signature: dict) -> None:
    requested = copy.deepcopy(signature)
    requested["outlet_sponge_width"] = 4
    result = x144.strict_resume_allowed(signature, requested)
    assert result["allowed"] is False
    assert "outlet_sponge_width" in result["reason"]


def test_existing_raw_guard_reproduces_false_rejection(signature: dict) -> None:
    requested = copy.deepcopy(signature)
    requested["outlet_sponge_width"] = 2
    assert (signature == requested) is False
    assert x144.strict_resume_allowed(signature, requested)["allowed"] is True


def test_missing_signature_key_is_rejected(signature: dict) -> None:
    requested = copy.deepcopy(signature)
    del requested["sponge_width"]
    result = x144.strict_resume_allowed(signature, requested)
    assert result["allowed"] is False
    assert "missing keys" in result["reason"]


def test_extra_signature_key_is_rejected(signature: dict) -> None:
    requested = copy.deepcopy(signature)
    requested["unexpected"] = 1
    assert x144.strict_resume_allowed(signature, requested)["allowed"] is False


def test_bool_integer_type_confusion_is_rejected(signature: dict) -> None:
    requested = copy.deepcopy(signature)
    requested["report_interval"] = True
    result = x144.strict_resume_allowed(signature, requested)
    assert result["allowed"] is False
    assert "type" in result["reason"]


@pytest.mark.parametrize("bad_width", [-1, 1.5, True])
def test_invalid_sponge_width_is_rejected(signature: dict, bad_width: object) -> None:
    requested = copy.deepcopy(signature)
    requested["outlet_sponge_width"] = bad_width
    assert x144.strict_resume_allowed(signature, requested)["allowed"] is False


def test_strict_compare_detects_tensor_change() -> None:
    left = torch.tensor([1.0, 2.0], dtype=torch.float32)
    right = torch.tensor([1.0, 2.0], dtype=torch.float32)
    assert x144._strict_compare(left, right)["equal"] is True
    right[1] = 3.0
    result = x144._strict_compare(left, right)
    assert result["equal"] is False
    assert result["max_abs_diff"] == 1.0


def test_strict_compare_detects_float_sign_bit() -> None:
    result = x144._strict_compare(0.0, -0.0)
    assert result["equal"] is False
    assert result["first_mismatch"] == "$: float bits"


def test_strict_compare_detects_nested_key_loss() -> None:
    result = x144._strict_compare({"a": [1, 2]}, {"a": [1]})
    assert result["equal"] is False
    assert "length" in result["first_mismatch"]


def test_volatile_fields_are_removed_recursively() -> None:
    value = {
        "elapsed_s": 1.0,
        "configuration": {"checkpoint_path": "a", "steps_requested": 40},
        "snapshots": [{"step": 10, "elapsed_s": 0.5}],
        "result": {"total_resistance_n": 1.0},
    }
    cleaned = x144._without_volatile(value)
    assert cleaned == {
        "configuration": {},
        "snapshots": [{"step": 10}],
        "result": {"total_resistance_n": 1.0},
    }


def test_equivalent_sponge_masks_are_bitwise_equal() -> None:
    assert x144._strict_compare(x144._sponge_mask(0), x144._sponge_mask(2))["equal"] is True


def test_mismatch_sponge_masks_are_not_equal() -> None:
    assert x144._strict_compare(x144._sponge_mask(0), x144._sponge_mask(4))["equal"] is False


def test_committed_evidence_passes_independent_invariants() -> None:
    output = REPO_ROOT / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.json"
    markdown = REPO_ROOT / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.md"
    result = x144.check_evidence(output, markdown)
    assert result["passed"] is True
    assert all(result["checks"].values())


def test_committed_evidence_has_no_physical_claim() -> None:
    payload = json.loads(
        (REPO_ROOT / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["scope"]["physical_C_T_claim"] is False
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["summary"]["n_bitwise_equal"] == 3
    assert payload["summary"]["n_equivalent_false_rejections"] == 1
    assert payload["summary"]["n_true_mismatch_false_accepts"] == 0
