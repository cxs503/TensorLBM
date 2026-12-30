"""Regression tests for the SME preallocated-output contract."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tensorlbm.kernels import sme_bf16_gemm, sme_f64_gemm

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-siteadapt-1230-2018-37"
AUDIT_PATH = ROOT / "tools" / (TASK_KEY + "_sme_out_audit.py")
EVIDENCE = ROOT / "docs" / "evidence" / TASK_KEY

SPEC = importlib.util.spec_from_file_location("sme_out_contract_audit", AUDIT_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _module(name: str):
    return sme_f64_gemm if name == "sme_f64_gemm" else sme_bf16_gemm


def _forbidden_library():
    raise AssertionError("invalid output reached library discovery")


@pytest.mark.parametrize(
    "case",
    [case for case in AUDIT._cases() if case["category"] == "alias"],
    ids=lambda case: case["name"],
)
def test_alias_outputs_fail_closed_before_library(case, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(case["module"])
    before = (case["a"].clone(), case["x"].clone(), case["out"].clone())
    monkeypatch.setattr(module, "library", _forbidden_library)

    assert case["call"](case["a"], case["x"], case["out"], threads=1) is False
    assert torch.equal(case["a"], before[0])
    assert torch.equal(case["x"], before[1])
    assert torch.equal(case["out"], before[2])


@pytest.mark.parametrize(
    "case",
    [case for case in AUDIT._cases() if case["category"] == "non_tensor"],
    ids=lambda case: case["name"],
)
def test_non_tensor_outputs_return_false(case, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(case["module"])
    monkeypatch.setattr(module, "library", _forbidden_library)

    assert case["call"](case["a"], case["x"], case["out"], threads=1) is False


@pytest.mark.parametrize(
    "case",
    [case for case in AUDIT._cases() if case["category"] == "valid"],
    ids=lambda case: case["name"],
)
def test_valid_outputs_reach_abi_once(case, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(case["module"])
    probe = AUDIT._DispatchProbe()
    monkeypatch.setattr(module, "library", lambda: probe)

    assert case["call"](case["a"], case["x"], case["out"], threads=1) is True
    assert len(probe.calls) == 1
    call = probe.calls[0]
    assert call["m"] == 2 and call["k"] == 4 and call["n"] == 2
    assert call["threads"] == 1
    assert call["a_ptr"] != call["out_ptr"]
    assert call["x_ptr"] != call["out_ptr"]


def test_before_evidence_reproduces_legacy_defects() -> None:
    report = json.loads((EVIDENCE / (TASK_KEY + "_before.json")).read_text(encoding="utf-8"))
    assert report["summary"] == {
        "alias_cases": 8,
        "alias_reached_kernel": 8,
        "alias_rejected_before_library": 0,
        "f64_non_tensor_raised": 3,
        "non_tensor_cases": 6,
        "non_tensor_raised": 3,
        "non_tensor_returned_false": 3,
        "valid_called_kernel_once": 8,
        "valid_controls": 8,
    }
    alias = [row for row in report["cases"] if row["category"] == "alias"]
    assert all(row["kernel_calls"] == 1 for row in alias)
    assert all(row["overlap_bytes_a"] > 0 or row["overlap_bytes_x"] > 0 for row in alias)


def test_after_evidence_matches_current_sources_and_contract() -> None:
    report = json.loads((EVIDENCE / (TASK_KEY + "_after.json")).read_text(encoding="utf-8"))
    assert report["source_sha256"] == AUDIT._source_hashes()
    assert report["summary"] == {
        "alias_cases": 8,
        "alias_reached_kernel": 0,
        "alias_rejected_before_library": 8,
        "f64_non_tensor_raised": 0,
        "non_tensor_cases": 6,
        "non_tensor_raised": 0,
        "non_tensor_returned_false": 6,
        "valid_called_kernel_once": 8,
        "valid_controls": 8,
    }


def test_shares_storage_is_conservative_for_dtype_and_shifted_views() -> None:
    base = torch.ones(12, dtype=torch.bfloat16)
    shifted = base[2:10].view(torch.float32).view(2, 2)
    separate = torch.empty(2, 2, dtype=torch.float32)

    assert sme_bf16_gemm._shares_storage(base[:8].view(2, 4), shifted)
    assert sme_bf16_gemm._shares_storage(base[:8].view(4, 2), shifted)
    assert not sme_bf16_gemm._shares_storage(torch.ones(2, 4, dtype=torch.bfloat16), separate)
