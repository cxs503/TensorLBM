"""Regression tests for mixed-VJP second-order AD and fail-closed BF16 behavior."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch.autograd.function import once_differentiable

from tensorlbm import gemm_step
from tensorlbm.gemm_step import differentiable_step_gemm, equilibrium_plane
from tensorlbm.mixed_ad import _MixedMM, _autocast_enabled, _mixed_vjp, bf16_mm_fp32, mixed_mm

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools" / "theme-adapp-1229-2224-65_mixed_vjp_second_order.py"
SPEC = importlib.util.spec_from_file_location("mixed_vjp_second_order_gate", GATE_PATH)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)

EVIDENCE = ROOT / "docs" / "theme-adapp-1229-2224-65" / "theme-adapp-1229-2224-65_after.json"
BASELINE = ROOT / "docs" / "theme-adapp-1229-2224-65" / "theme-adapp-1229-2224-65_before.json"
NUMERICAL_ROWS = GATE.ROW_NAMES[:-1]


@pytest.fixture(scope="module")
def payload():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def baseline():
    return json.loads(BASELINE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", NUMERICAL_ROWS)
def test_numerical_row_meets_predeclared_gates(payload, name):
    row = next(item for item in payload["rows"] if item["name"] == name)
    assert row["pass"] is True
    assert row["hvp_available"] is True
    assert row["metrics"]["hvp_fd_rel_l2"] <= GATE.HVP_FD_LIMIT
    assert row["metrics"]["hvp_fp64_rel_l2"] <= GATE.HVP_FP64_LIMIT


def test_bf16_guard_row_is_fail_closed(payload):
    row = next(item for item in payload["rows"] if item["name"] == GATE.ROW_NAMES[-1])
    assert row["pass"] is True
    assert row["first_order_finite"] is True
    assert row["double_backward_error_type"] == "RuntimeError"
    assert "double backward" in row["double_backward_error_message"].lower()


def test_verify_payload_accepts_archived_evidence(payload):
    summary = GATE.verify_payload(payload)
    assert summary == {"cases": 5, "passed": 5, "failed": 0}


def test_verify_payload_rejects_tampered_metric(payload):
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["metrics"]["hvp_fd_rel_l2"] = 1.0
    with pytest.raises(ValueError, match="row verdict mismatch"):
        GATE.verify_payload(tampered)


def test_verify_payload_rejects_tampered_summary(payload):
    tampered = copy.deepcopy(payload)
    tampered["summary"]["passed"] -= 1
    with pytest.raises(ValueError, match="summary does not match"):
        GATE.verify_payload(tampered)


def test_verify_payload_rejects_tampered_verdict(payload):
    tampered = copy.deepcopy(payload)
    tampered["verdict"]["pass"] = False
    with pytest.raises(ValueError, match="verdict does not match"):
        GATE.verify_payload(tampered)


def test_verify_payload_rejects_tampered_threshold(payload):
    tampered = copy.deepcopy(payload)
    tampered["thresholds"]["hvp_fd_rel_l2"] = 1.0
    with pytest.raises(ValueError, match="thresholds do not match"):
        GATE.verify_payload(tampered)


def test_verify_payload_rejects_deleted_row_even_with_summary_rewritten(payload):
    tampered = copy.deepcopy(payload)
    tampered["rows"].pop()
    tampered["summary"] = {"cases": 4, "passed": 4, "failed": 0}
    with pytest.raises(ValueError, match="row coverage or order"):
        GATE.verify_payload(tampered)


def test_verify_payload_rejects_tampered_task_key(payload):
    tampered = copy.deepcopy(payload)
    tampered["task_key"] = "another_task"
    with pytest.raises(ValueError, match="unexpected task key"):
        GATE.verify_payload(tampered)


def test_verify_payload_rejects_tampered_schema(payload):
    tampered = copy.deepcopy(payload)
    tampered["schema"] = "wrong/v0"
    with pytest.raises(ValueError, match="unexpected schema"):
        GATE.verify_payload(tampered)


def test_archived_baseline_records_the_original_defect(baseline):
    assert baseline["summary"] == {"cases": 5, "passed": 0, "failed": 5}
    direct = [row for row in baseline["rows"] if row["kind"] == "direct_matrix"]
    assert len(direct) == 2
    assert all(row["hvp_available"] is False for row in direct)
    split = next(row for row in baseline["rows"] if row["name"] == "d3q19_split")
    packed = next(row for row in baseline["rows"] if row["name"] == "d3q19_packed")
    assert split["hvp_available"] is True
    assert split["metrics"]["hvp_fp64_rel_l2"] > 1.0
    assert packed["hvp_available"] is False
    guard = next(row for row in baseline["rows"] if row["kind"] == "bf16_guard")
    assert guard["double_backward_error_type"] is None


@pytest.mark.parametrize("name", NUMERICAL_ROWS[:2])
def test_direct_first_order_gradient_hash_is_unchanged(payload, baseline, name):
    before = next(row for row in baseline["rows"] if row["name"] == name)
    after = next(row for row in payload["rows"] if row["name"] == name)
    assert after["first_order_grad_sha256"] == before["first_order_grad_sha256"]


class _LegacyMixedMM(torch.autograd.Function):
    """Exact pre-fix local VJP, retained only as a first-order bitwise control."""

    @staticmethod
    def forward(ctx, a, x, mode):
        ctx.mode = mode
        if ctx.needs_input_grad[1]:
            a_t = a.T.float() if mode == "float32" else a.T.bfloat16()
            ctx.save_for_backward(a, a_t)
        if _autocast_enabled(x.device.type):
            with torch.autocast(device_type=x.device.type, enabled=False):
                return torch.mm(a, x)
        return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (_a, a_t) = ctx.saved_tensors
        if _autocast_enabled(g.device.type):
            with torch.autocast(device_type=g.device.type, enabled=False):
                dx = _mixed_vjp(a_t, g, ctx.mode)
        else:
            dx = _mixed_vjp(a_t, g, ctx.mode)
        return None, dx, None


def _legacy_mixed_mm(a, x, mode="float64"):
    if mode == "float64":
        return torch.mm(a, x)
    return _LegacyMixedMM.apply(a, x, mode)


def _direct_gradient(fn):
    generator = torch.Generator().manual_seed(71)
    a = torch.randn((5, 4), generator=generator, dtype=torch.float64)
    x = torch.randn((4, 6), generator=generator, dtype=torch.float64, requires_grad=True)
    loss = 0.5 * fn(a, x, "float32").square().sum()
    return torch.autograd.grad(loss, x)[0]


def test_direct_first_order_gradient_is_bitwise_unchanged():
    current = _direct_gradient(mixed_mm)
    legacy = _direct_gradient(_legacy_mixed_mm)
    assert torch.equal(current, legacy)


def test_lbm_first_order_gradient_is_bitwise_unchanged(monkeypatch):
    def run():
        generator = torch.Generator().manual_seed(72)
        equilibrium = equilibrium_plane(1.0, 0.03, 0.0, 0.0, torch.float64, "cpu")
        leaf = equilibrium.expand(19, 4, 4, 4).contiguous()
        leaf = (leaf + 1e-3 * torch.randn(leaf.shape, generator=generator, dtype=torch.float64)).requires_grad_(True)
        state = leaf
        for _ in range(2):
            state = differentiable_step_gemm(state, 0.8, form="split", backward_precision="float32")
        loss = 0.5 * state.square().sum()
        return torch.autograd.grad(loss, leaf)[0]

    current = run()
    monkeypatch.setitem(gemm_step._MM_BACKENDS, "torch", _legacy_mixed_mm)
    legacy = run()
    assert torch.equal(current, legacy)


def test_direct_hvp_matches_independent_fp64_finite_difference():
    generator = torch.Generator().manual_seed(73)
    a = torch.randn((5, 4), generator=generator, dtype=torch.float64)
    x0 = torch.randn((4, 6), generator=generator, dtype=torch.float64)
    direction = torch.randn((4, 6), generator=generator, dtype=torch.float64)
    direction /= direction.norm()

    def gradient(x, fn):
        leaf = x.detach().clone().requires_grad_(True)
        loss = 0.5 * fn(a, leaf, "float32").square().sum()
        return torch.autograd.grad(loss, leaf)[0]

    x = x0.detach().clone().requires_grad_(True)
    loss = 0.5 * mixed_mm(a, x, "float32").square().sum()
    first = torch.autograd.grad(loss, x, create_graph=True)[0]
    hvp = torch.autograd.grad((first * direction).sum(), x)[0]
    step = 1e-5
    fd = (gradient(x0 + step * direction, lambda aa, xx, _mode: torch.mm(aa, xx))
          - gradient(x0 - step * direction, lambda aa, xx, _mode: torch.mm(aa, xx))) / (2.0 * step)
    assert hvp is not None
    assert GATE._relative_l2(hvp, fd) <= GATE.HVP_FD_LIMIT


def test_public_bf16_cpu_contract_is_unchanged():
    a = torch.ones((3, 2), dtype=torch.float64)
    x = torch.ones((2, 4), dtype=torch.float64, requires_grad=True)
    with pytest.raises(RuntimeError, match="BF16 mode requires supported CUDA"):
        mixed_mm(a, x, "bfloat16")


def test_bf16_create_graph_raises_instead_of_returning_missing_hvp():
    generator = torch.Generator().manual_seed(74)
    a = torch.randn((5, 4), generator=generator, dtype=torch.float64)
    x = torch.randn((4, 6), generator=generator, dtype=torch.float64, requires_grad=True)
    loss = 0.5 * _MixedMM.apply(a, x, "bfloat16").square().sum()
    with pytest.raises(RuntimeError, match="double backward"):
        torch.autograd.grad(loss, x, create_graph=True)


def test_markdown_explains_fp32_finite_difference_diagnostic(payload):
    markdown = GATE.render_markdown(payload)
    assert "FP64 first-order-gradient central difference" in markdown
    assert "diagnostic only" in markdown
    assert "does not validate" in markdown or "not physical flow accuracy" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_bf16_mm_fp32_falls_back_when_out_dtype_kernel_is_not_implemented(monkeypatch):
    real_mm = torch.mm
    a = torch.randn((3, 5), dtype=torch.bfloat16)
    b = torch.randn((5, 4), dtype=torch.bfloat16)

    def mm_without_out_dtype(left, right, **kwargs):
        if "out_dtype" in kwargs:
            raise NotImplementedError("out_dtype kernel is not registered")
        return real_mm(left, right, **kwargs)

    monkeypatch.setattr(torch, "mm", mm_without_out_dtype)
    actual = bf16_mm_fp32(a, b)
    expected = real_mm(a.float(), b.float())
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)


def test_bf16_mm_fp32_does_not_swallow_unrelated_type_errors(monkeypatch):
    a = torch.ones((2, 3), dtype=torch.bfloat16)
    b = torch.ones((3, 4), dtype=torch.bfloat16)

    def broken_mm(*args, **kwargs):
        raise TypeError("unrelated failure")

    monkeypatch.setattr(torch, "mm", broken_mm)
    with pytest.raises(TypeError, match="unrelated failure"):
        bf16_mm_fp32(a, b)
