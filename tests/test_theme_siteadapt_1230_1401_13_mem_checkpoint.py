"""Regression tests for shape-aware in-memory D3Q19 checkpointing."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from tensorlbm import diff3d, diff3d_opt

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "benchmarks" / "theme_siteadapt_1230_1401_13_mem_checkpoint.py"
EVIDENCE_DIR = REPO / "docs" / "theme-siteadapt-1230-1401-13"

spec = importlib.util.spec_from_file_location("mem_checkpoint_benchmark", BENCHMARK)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _initial_state(shape: tuple[int, int, int, int]) -> torch.Tensor:
    return benchmark._initial_state(shape)


@pytest.mark.parametrize("shape,steps,segment", benchmark.CASES)
def test_gradient_and_value_match_full_bptt(shape, steps, segment):
    f0 = _initial_state(shape)
    result = diff3d_opt.checkpointed_gradient_mem(
        f0, 0.8, steps, segment=segment, dtype=torch.float64
    )
    reference = diff3d.full_bptt_gradient(f0, 0.8, steps, dtype=torch.float64)

    grad_rel = abs(result.grad["tau"] - reference.grad["tau"]) / max(
        abs(reference.grad["tau"]), 1.0e-300
    )
    value_rel = abs(result.value - reference.value) / max(
        abs(reference.value), 1.0e-300
    )
    assert grad_rel <= 1.0e-12
    assert value_rel <= 1.0e-12
    assert result.checkpoints == (steps + segment - 1) // segment
    assert result.n_forward_steps == 2 * steps - result.checkpoints
    assert result.bytes_model == diff3d_opt.memory_model_bytes_mem_shape(
        shape, steps, segment, dtype=torch.float64
    )


@pytest.mark.parametrize("shape,steps,segment", benchmark.CASES)
def test_checkpoint_metadata_is_shape_exact(shape, steps, segment):
    f0 = _initial_state(shape)
    result = diff3d_opt.checkpointed_gradient_mem(
        f0, 0.8, steps, segment=segment, dtype=torch.float64
    )
    state_bytes = f0.numel() * f0.element_size()
    checkpoint_count = (steps + segment - 1) // segment

    assert result.extra["checkpoint_state_shape"] == list(shape)
    assert result.extra["checkpoint_state_bytes"] == state_bytes
    assert result.extra["checkpoint_payload_bytes"] == checkpoint_count * state_bytes
    assert result.extra["checkpoint_cache_states"] == checkpoint_count
    assert result.extra["segment_cache_states_max"] == segment
    assert result.extra["logical_peak_population_states"] <= checkpoint_count + segment


@pytest.mark.parametrize("shape", [(19, 4, 4, 2), (19, 2, 3, 4), (19, 3, 2, 5)])
def test_memory_model_uses_actual_shape_and_resident_payload(shape):
    steps, segment = 16, 4
    state_bytes = math.prod(shape) * 8
    checkpoint_count = (steps + segment - 1) // segment
    expected = (
        diff3d.memory_model_bytes_shape(shape, segment, dtype=torch.float64)
        + checkpoint_count * state_bytes
    )
    assert diff3d_opt.memory_model_bytes_mem_shape(
        shape, steps, segment, dtype=torch.float64
    ) == expected
    legacy = diff3d.state_bytes(shape[-1], dtype=torch.float64) * (checkpoint_count + 2)
    assert expected != legacy


@pytest.mark.parametrize("segment", [1, 2, 4, 8])
def test_cubic_path_matches_disk_checkpoint_reference(segment):
    f0 = diff3d.abc_initial(4, amp=0.03, dtype=torch.float64)
    result = diff3d_opt.checkpointed_gradient_mem(
        f0, 0.8, 8, segment=segment, dtype=torch.float64
    )
    reference = diff3d.checkpointed_gradient(
        f0, 0.8, 8, segment=segment, dtype=torch.float64
    )
    assert result.grad["tau"] == pytest.approx(reference.grad["tau"], rel=1.0e-12)
    assert result.value == pytest.approx(reference.value, rel=1.0e-12)


def test_want_grad_f0_false_preserves_tau_gradient():
    f0 = _initial_state((19, 4, 4, 2))
    with_grad = diff3d_opt.checkpointed_gradient_mem(
        f0, 0.8, 8, segment=2, dtype=torch.float64, want_grad_f0=True
    )
    without_grad = diff3d_opt.checkpointed_gradient_mem(
        f0, 0.8, 8, segment=2, dtype=torch.float64, want_grad_f0=False
    )
    assert with_grad.grad == without_grad.grad
    assert "grad_f0_norm" in with_grad.extra
    assert "grad_f0_norm" not in without_grad.extra


@pytest.mark.parametrize("name", ["steps", "segment"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_limits_are_rejected(name, value):
    kwargs = {"steps": 8, "segment": 2}
    kwargs[name] = value
    with pytest.raises(ValueError):
        diff3d_opt.memory_model_bytes_mem_shape((19, 4, 4, 2), **kwargs)
    f0 = _initial_state((19, 4, 4, 2))
    with pytest.raises(ValueError):
        diff3d_opt.checkpointed_gradient_mem(f0, 0.8, **kwargs)


def test_fresh_worker_is_exact_and_model_covers_peak():
    row = benchmark.run_fresh(benchmark.CASES[0])
    assert row["trace_closed"] is True
    assert row["memory_events"] > 0
    assert row["gradient_relative_error"] <= 1.0e-12
    assert row["value_relative_error"] <= 1.0e-12
    assert row["model_covers"] is True
    assert row["model_bytes"] >= row["peak_bytes"]
    assert row["logical_peak_population_states"] <= (
        row["expected_checkpoint_count"] + row["segment"]
    )


def test_committed_baseline_records_pre_fix_failure():
    payload = json.loads((EVIDENCE_DIR / "baseline.json").read_text(encoding="utf-8"))
    assert payload["summary"]["cases"] == 6
    assert payload["summary"]["model_covers"] == 0
    assert payload["summary"]["max_gradient_relative_error"] > 0.1
    assert payload["summary"]["max_peak_over_model"] > 2.0


def test_committed_results_pass_strict_check():
    payload = json.loads((EVIDENCE_DIR / "results.json").read_text(encoding="utf-8"))
    assert benchmark.verify(payload) == []
    assert payload["summary"]["model_covers"] == 6
    assert payload["summary"]["max_gradient_relative_error"] <= 1.0e-12


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data["rows"][0].update(gradient_relative_error=1.0e-3),
        lambda data: data["rows"][0].update(value_relative_error=1.0e-3),
        lambda data: data["rows"][0].update(model_bytes=data["rows"][0]["peak_bytes"] - 1),
        lambda data: data["rows"][0].update(expected_model_bytes=1),
        lambda data: data["rows"][0].update(checkpoint_cache_states=99),
        lambda data: data["rows"][0].update(segment_cache_states_max=99),
        lambda data: data["rows"][0].update(logical_peak_population_states=99),
        lambda data: data["rows"][0].update(trace_closed=False),
        lambda data: data["rows"][0].update(shape=[19, 4, 4, 3]),
        lambda data: data["summary"].update(model_covers=5),
    ],
)
def test_verifier_rejects_semantic_mutations(mutate):
    canonical = json.loads((EVIDENCE_DIR / "results.json").read_text(encoding="utf-8"))
    payload = copy.deepcopy(canonical)
    mutate(payload)
    assert benchmark.verify(payload)
