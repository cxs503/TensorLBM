"""Regression tests for storage-alias rejection in the common GEMM dispatcher."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tensorlbm import gemm_step as gs

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-1858-75_mm_out_alias_audit.py"


def _alias_inputs(dtype: torch.dtype, target: str) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1858 + (0 if dtype == torch.float32 else 100) + (0 if target == "a" else 10))
    if target == "a":
        return torch.randn(4, 7, dtype=dtype), torch.randn(7, 7, dtype=dtype)
    return torch.randn(7, 7, dtype=dtype), torch.randn(7, 4, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("target", ["a", "x"])
@pytest.mark.parametrize("backend", ["torch", "smallk"])
def test_alias_rejected_before_backend(monkeypatch, dtype, target, backend) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", backend)
    a, x = _alias_inputs(dtype, target)
    a_before = a.clone()
    x_before = x.clone()
    out = a if target == "a" else x

    def forbidden_backend():
        raise AssertionError("backend must not be resolved for an aliasing output")

    monkeypatch.setattr(gs, "_mm_backend", forbidden_backend)
    with pytest.raises(ValueError, match="out must not overlap the storage"):
        gs._mm_out(a, x, out)
    assert torch.equal(a, a_before)
    assert torch.equal(x, x_before)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("backend", ["torch", "smallk"])
@pytest.mark.parametrize("layout", ["contiguous", "noncontiguous"])
def test_legal_outputs_remain_bitwise(monkeypatch, dtype, backend, layout) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", backend)
    torch.manual_seed(2718 + (0 if dtype == torch.float32 else 100))
    a = torch.randn(4, 19, dtype=dtype)
    x = torch.randn(19, 257, dtype=dtype)
    reference = torch.mm(a, x)
    if layout == "contiguous":
        out = torch.empty(4, 257, dtype=dtype)
    else:
        out = torch.empty(257, 4, dtype=dtype).t()
    returned = gs._mm_out(a, x, out)
    assert returned is out
    assert torch.equal(out, reference)


def test_audit_script_checks_repaired_contract(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("mm_out_alias_audit", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "after.json"
    record = module.run(out, "after")
    assert record["summary"]["contract_ok"] is True
    assert record["summary"]["alias_rejected"] == 4
    assert record["summary"]["alias_input_mutated"] == 0
    assert record["summary"]["legal_bitwise_equal"] == 8
    assert json.loads(out.read_text(encoding="utf-8"))["summary"] == record["summary"]


def test_archived_before_evidence_records_four_false_accepts() -> None:
    path = ROOT / "docs" / "theme-siteadapt-1230-1858-75" / "before.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    summary = record["summary"]
    assert summary["reproduced"] is True
    assert summary["alias_total"] == 4
    assert summary["alias_returned"] == 4
    assert summary["alias_rejected"] == 0
    assert summary["alias_input_mutated"] == 4
    assert summary["alias_max_abs_error"] > 1e-3
    assert summary["legal_bitwise_equal"] == 8


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("backend", ["torch", "smallk"])
def test_disjoint_views_of_one_storage_remain_legal(monkeypatch, dtype, backend) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", backend)
    torch.manual_seed(3141)
    packed = torch.randn(29, 257, dtype=dtype)
    a = torch.randn(4, 19, dtype=dtype)
    x = packed[:19]
    out = packed[19:23]
    reference = torch.mm(a, x)
    returned = gs._mm_out(a, x, out)
    assert returned is out
    assert torch.equal(out, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_shifted_overlapping_view_is_rejected(monkeypatch, dtype) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", "torch")
    torch.manual_seed(1618)
    storage = torch.empty(35, dtype=dtype)
    a = storage[7:35].view(4, 7)
    x = torch.randn(7, 7, dtype=dtype)
    out = storage[:28].view(4, 7)
    a_before = a.clone()
    with pytest.raises(ValueError, match="out must not overlap the storage"):
        gs._mm_out(a, x, out)
    assert torch.equal(a, a_before)
