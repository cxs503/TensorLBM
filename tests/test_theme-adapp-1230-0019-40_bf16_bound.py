"""T10 mixed-precision AD gradient error-bound gates (predeclared).

The gates below were fixed before any suite result was inspected:

* FP32 arm vs FP64 reference: relative L2 error <= 1e-4 (20 and 40 steps);
* BF16 arm vs FP64 reference: relative L2 error <= 5e-2 (20 and 40 steps);
* long-term stability: rel(40) <= 2*rel(20) + 1e-6 per arm;
* FP64 reference vs central finite difference (relative step 1e-6):
  relative L2 error <= 1e-5 (20 and 40 steps);
* the forward is FP64 in every arm, so the drag loss must be identical
  across arms (bit-level, up to 1e-12 relative).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODULE_NAME = "theme_adapp_1230_0019_40_bf16_bound"
MODULE_PATH = ROOT / "tools" / "theme-adapp-1230-0019-40_bf16_bound.py"
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
sys.modules[MODULE_NAME] = GATE
SPEC.loader.exec_module(GATE)

EVIDENCE = ROOT / "docs" / "theme-adapp-1230-0019-40" / "results.json"


@pytest.fixture(scope="module")
def payload():
    if EVIDENCE.exists():
        return json.loads(EVIDENCE.read_text(encoding="utf-8"))
    return GATE.run_suite()


def _rel_l2(a, b):
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    den = math.sqrt(sum(x * x for x in b))
    return num / den if den > 0.0 else float("inf")


def test_scheme_and_params_are_as_declared(payload):
    assert payload["task_key"] == "theme-adapp-1230-0019-40"
    assert payload["scheme"]["params"] == list(GATE.PARAMS)
    assert [row["steps"] for row in payload["rows"]] == list(GATE.STEPS)
    assert payload["gates"]["fp32_max"] == GATE.GATE_FP32
    assert payload["gates"]["bf16_max"] == GATE.GATE_BF16
    assert payload["gates"]["fd_max"] == GATE.GATE_FD


def test_forward_is_identical_across_arms(payload):
    for row in payload["rows"]:
        ref = row["loss_fp64"]
        assert math.isfinite(ref)
        for key in ("loss_fp32", "loss_bf16"):
            assert abs(row[key] - ref) <= 1e-12 * max(1.0, abs(ref))


def test_all_gradients_finite(payload):
    for row in payload["rows"]:
        for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd"):
            for name in GATE.PARAMS:
                assert math.isfinite(row[key][name]), (key, name)


def test_fp32_arm_within_predeclared_bound(payload):
    for row in payload["rows"]:
        assert row["rel_fp32"] <= GATE.GATE_FP32, row


def test_bf16_arm_within_predeclared_bound(payload):
    for row in payload["rows"]:
        assert row["rel_bf16"] <= GATE.GATE_BF16, row


def test_long_term_stability(payload):
    r20, r40 = payload["rows"]
    for key in ("rel_fp32", "rel_bf16"):
        assert r40[key] <= GATE.STABILITY_FACTOR * r20[key] + GATE.STABILITY_FLOOR, (key, r20, r40)


def test_fp64_reference_matches_central_fd(payload):
    for row in payload["rows"]:
        assert row["rel_fd"] <= GATE.GATE_FD, row


def test_every_gate_recorded_and_passed(payload):
    assert set(payload["gates_passed"]) == {
        "fp32_20", "fp32_40", "bf16_20", "bf16_40",
        "stability_fp32", "stability_bf16", "fd_20", "fd_40",
    }
    assert all(payload["gates_passed"].values())
    assert payload["pass"] is True


def test_cpu_bf16_optin_contract(monkeypatch):
    from tensorlbm.mixed_ad import mixed_mm

    a = torch.ones((3, 2), dtype=torch.float64)
    x = torch.ones((2, 4), dtype=torch.float64, requires_grad=True)
    # default contract: CPU bf16 still rejected with the public error
    monkeypatch.delenv("TENSORLBM_BF16_CPU", raising=False)
    with pytest.raises(RuntimeError, match="BF16 mode requires supported CUDA"):
        mixed_mm(a, x, "bfloat16")
    # opt-in: forward bit-identical to FP64, FP64 finite gradient,
    # double backward still raises explicitly
    monkeypatch.setenv("TENSORLBM_BF16_CPU", "1")
    y = mixed_mm(a, x, "bfloat16")
    assert torch.equal(y, torch.mm(a, x))
    g = torch.autograd.grad(y.sum(), x)[0]
    assert g.dtype == torch.float64 and torch.isfinite(g).all()
    with pytest.raises(RuntimeError, match="double backward"):
        torch.autograd.grad(y.sum(), x, create_graph=True)
