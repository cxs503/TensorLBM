"""Regression tests for non-cubic D3Q19 checkpoint resource accounting."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from tensorlbm import diff3d

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[1]
_BENCHMARK = _REPO / "benchmarks" / "theme_adapp_1230_1315_88_non_cubic_checkpoint_accounting.py"
_EVIDENCE = _REPO / "docs" / "theme_adapp_1230_1315_88" / "results.json"
_spec = importlib.util.spec_from_file_location("non_cubic_checkpoint_accounting", _BENCHMARK)
benchmark = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(benchmark)


@pytest.fixture(autouse=True)
def _single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((19, 4, 4, 2), torch.float64),
        ((19, 2, 3, 4), torch.float64),
        ((19, 3, 2, 5), torch.float64),
        ((19, 4, 4, 2), torch.float32),
        ((19, 2, 3, 4), torch.float32),
        ((19, 3, 2, 5), torch.float32),
    ],
)
def test_state_bytes_shape_is_exact(shape, dtype):
    expected = math.prod(shape) * torch.tensor([], dtype=dtype).element_size()
    assert diff3d.state_bytes_shape(shape, dtype=dtype) == expected


@pytest.mark.parametrize("n", [2, 4, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shape_helpers_reduce_to_cubic_api(n, dtype):
    shape = (19, n, n, n)
    assert diff3d.state_bytes_shape(shape, dtype=dtype) == diff3d.state_bytes(n, dtype=dtype)
    for segment in (1, 3, 8):
        assert diff3d.memory_model_bytes_shape(shape, segment, dtype=dtype) == (
            diff3d.memory_model_bytes(n, segment, dtype=dtype)
        )
        shaped = diff3d.checkpoint_disk_plan_shape(shape, 11, segment, dtype=dtype)
        cubic = diff3d.checkpoint_disk_plan(n, 11, segment, dtype=dtype)
        assert shaped.pop("shape") == list(shape)
        assert shaped == cubic


@pytest.mark.parametrize(
    ("shape", "steps", "segment"),
    [
        ((19, 4, 4, 2), 6, 2),
        ((19, 4, 4, 2), 8, 3),
        ((19, 2, 3, 4), 6, 2),
        ((19, 2, 3, 4), 8, 3),
        ((19, 3, 2, 5), 6, 2),
        ((19, 3, 2, 5), 8, 3),
    ],
)
def test_disk_plan_shape_payload_is_exact(shape, steps, segment):
    plan = diff3d.checkpoint_disk_plan_shape(shape, steps, segment, dtype=torch.float64)
    state_bytes = math.prod(shape) * 8
    assert plan["shape"] == list(shape)
    assert plan["grid"] == shape[-1]
    assert plan["checkpoint_count"] == math.ceil(steps / segment)
    assert plan["state_bytes"] == state_bytes
    assert plan["payload_bytes"] == math.ceil(steps / segment) * state_bytes


@pytest.mark.parametrize("shape", [(19, 4, 4, 2), (19, 2, 3, 4), (19, 3, 2, 5)])
def test_checkpoint_gradient_non_cubic_accounting(shape, tmp_path):
    generator = torch.Generator().manual_seed(1729)
    f0 = torch.randn(shape, dtype=torch.float64, generator=generator)
    result = diff3d.checkpointed_gradient(
        f0, 0.8, 6, segment=2, ckpt_dir=str(tmp_path), cleanup=False
    )
    reference = diff3d.full_bptt_gradient(f0, 0.8, 6)
    state_bytes = f0.numel() * f0.element_size()
    payload_bytes = result.checkpoints * state_bytes

    assert result.extra["checkpoint_state_shape"] == list(shape)
    assert result.extra["checkpoint_state_bytes"] == state_bytes
    assert result.extra["checkpoint_payload_bytes"] == payload_bytes
    assert result.extra["checkpoint_write_bytes"] >= payload_bytes
    assert result.extra["checkpoint_read_bytes"] == result.extra["checkpoint_write_bytes"]
    assert result.bytes_model == diff3d.memory_model_bytes_shape(shape, 2, torch.float64)
    relative = abs(result.grad["tau"] - reference.grad["tau"]) / max(
        abs(result.grad["tau"]), abs(reference.grad["tau"]), 1e-300
    )
    assert relative <= 1e-12


@pytest.mark.parametrize("shape", [(19, 4, 4, 2), (19, 2, 3, 4), (19, 3, 2, 5)])
def test_full_bptt_non_cubic_model_uses_actual_shape(shape):
    generator = torch.Generator().manual_seed(1729)
    f0 = torch.randn(shape, dtype=torch.float64, generator=generator)
    result = diff3d.full_bptt_gradient(f0, 0.8, 6)
    assert result.bytes_model == diff3d.state_bytes_shape(shape, torch.float64) * (6 + 2)


@pytest.mark.parametrize(
    "shape",
    [
        (19, 4, 4),
        (18, 4, 4, 2),
        (19, 0, 4, 2),
        (19, 4, 4, -2),
        (19, 4.5, 4, 2),
        None,
    ],
)
def test_shape_helpers_reject_invalid_population_shape(shape):
    with pytest.raises(ValueError):
        diff3d.state_bytes_shape(shape)
    with pytest.raises(ValueError):
        diff3d.memory_model_bytes_shape(shape, 2)
    with pytest.raises(ValueError):
        diff3d.checkpoint_disk_plan_shape(shape, 6, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"segment": 0},
        {"segment": True},
        {"segment": 1.5},
        {"f_obs": 1},
    ],
)
def test_memory_model_shape_rejects_invalid_limits(kwargs):
    with pytest.raises((ValueError, TypeError)):
        diff3d.memory_model_bytes_shape((19, 4, 4, 2), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"steps": True},
        {"segment": 0},
        {"segment": 1.5},
    ],
)
def test_disk_plan_shape_rejects_invalid_limits(kwargs):
    defaults = {"steps": 6, "segment": 2}
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        diff3d.checkpoint_disk_plan_shape((19, 4, 4, 2), **defaults)


def _evidence() -> dict:
    return json.loads(_EVIDENCE.read_text(encoding="utf-8"))


def test_committed_evidence_passes_strict_check():
    verdict = benchmark.verify(_evidence())
    assert verdict["status"] == "PASS"
    assert verdict["cases"] == 6
    assert verdict["payload_exact"] == 6
    assert verdict["model_covers"] == 6
    assert verdict["trace_closed"] == 6


def test_baseline_rows_pin_legacy_underestimate():
    payload = _evidence()
    baseline = next(
        row
        for row in payload["rows"]
        if row["shape"] == [19, 4, 4, 2] and row["steps"] == 6 and row["segment"] == 2
    )
    assert baseline["payload_underestimate_factor"] == 4.0
    assert baseline["legacy_model_covers"] is False
    assert baseline["model_underestimate_factor"] > 2.0
    assert baseline["model_covers"] is True


def test_fresh_worker_is_covered_and_exact():
    row = benchmark.run_fresh(((19, 4, 4, 2), 6, 2))
    assert row["trace_closed"] is True
    assert row["payload_exact"] is True
    assert row["model_covers"] is True
    assert row["gradient_relative_error"] <= 1e-12


def test_verifier_rejects_forged_payload():
    payload = copy.deepcopy(_evidence())
    payload["rows"][0]["recorded_payload_bytes"] += 1
    with pytest.raises(AssertionError):
        benchmark.verify(payload)


def test_verifier_rejects_forged_model_coverage():
    payload = copy.deepcopy(_evidence())
    payload["rows"][0]["model_bytes"] = payload["rows"][0]["peak_bytes"] - 1
    payload["rows"][0]["model_covers"] = True
    with pytest.raises(AssertionError):
        benchmark.verify(payload)


def test_verifier_rejects_forged_gradient_error():
    payload = copy.deepcopy(_evidence())
    payload["rows"][0]["gradient_relative_error"] = 1e-3
    with pytest.raises(AssertionError):
        benchmark.verify(payload)


def test_verifier_rejects_unclosed_trace():
    payload = copy.deepcopy(_evidence())
    payload["rows"][0]["trace_closed"] = False
    with pytest.raises(AssertionError):
        benchmark.verify(payload)
