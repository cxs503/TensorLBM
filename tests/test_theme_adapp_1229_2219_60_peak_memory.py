"""Contract tests for the segment-dependent checkpoint peak-memory model."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorlbm import diff3d

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "benchmarks" / "theme_adapp_1229_2219_60_peak_memory.py"
EVIDENCE = REPO / "docs" / "theme_adapp_1229_2219_60" / "results.json"
ENVELOPE_RUNNER = REPO / "benchmarks" / "gap_difflbm_3d_cost" / "run.py"

spec = importlib.util.spec_from_file_location("checkpoint_peak_benchmark", BENCHMARK)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

envelope_spec = importlib.util.spec_from_file_location("gap_envelope_runner", ENVELOPE_RUNNER)
assert envelope_spec is not None and envelope_spec.loader is not None
envelope_runner = importlib.util.module_from_spec(envelope_spec)
envelope_spec.loader.exec_module(envelope_runner)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _expected_model(n: int, segment: int, dtype: torch.dtype, f_obs: bool = False) -> int:
    per = diff3d.state_bytes(n, dtype=dtype)
    element_size = torch.tensor([], dtype=dtype).element_size()
    small = 12 * n**3 * element_size + 7 * 19 * element_size + element_size
    return per * (max(segment + 17, 30) + int(f_obs)) + small


def test_model_matches_declared_conservative_formula():
    assert diff3d.memory_model_bytes(8, 16, torch.float64) == _expected_model(
        8, 16, torch.float64
    )
    assert diff3d.memory_model_bytes(8, 1, torch.float32) == _expected_model(
        8, 1, torch.float32
    )


def test_model_is_monotone_in_segment():
    values = [diff3d.memory_model_bytes(8, segment, torch.float64) for segment in (1, 4, 8, 16, 32)]
    assert all(later >= earlier for earlier, later in zip(values, values[1:]))
    assert values[-1] > values[0]
    assert values[-1] > values[-2]


def test_model_has_no_steps_parameter():
    with pytest.raises(TypeError):
        diff3d.memory_model_bytes(8, segment=4, steps=64)


def test_observed_field_adds_exactly_one_population():
    n = 8
    per = diff3d.state_bytes(n, dtype=torch.float64)
    assert (
        diff3d.memory_model_bytes(n, 4, torch.float64, f_obs=True)
        - diff3d.memory_model_bytes(n, 4, torch.float64, f_obs=False)
        == per
    )


def test_float32_model_is_half_float64_model():
    assert diff3d.memory_model_bytes(8, 16, torch.float32) * 2 == diff3d.memory_model_bytes(
        8, 16, torch.float64
    )


@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_model_rejects_invalid_grid(n):
    with pytest.raises(ValueError, match="n must be a positive integer"):
        diff3d.memory_model_bytes(n, 4)


@pytest.mark.parametrize("segment", [0, -1, True, 1.5])
def test_model_rejects_invalid_segment(segment):
    with pytest.raises(ValueError, match="segment must be a positive integer"):
        diff3d.memory_model_bytes(8, segment)


def test_model_rejects_non_boolean_observed_flag():
    with pytest.raises(TypeError, match="f_obs must be a bool"):
        diff3d.memory_model_bytes(8, 4, f_obs=1)


def test_checkpoint_result_records_corrected_model():
    f0 = diff3d.abc_initial(4, amp=0.03)
    result = diff3d.checkpointed_gradient(f0, 0.8, 8, segment=3)
    assert result.bytes_model == diff3d.memory_model_bytes(4, 3, torch.float64)


@pytest.mark.parametrize("segment", [1, 3, 8])
def test_model_change_preserves_gradient(segment):
    f0 = diff3d.abc_initial(4, amp=0.03)
    result = diff3d.checkpointed_gradient(f0, 0.8, 8, segment=segment)
    reference = diff3d.full_bptt_gradient(f0, 0.8, 8)
    relative = abs(result.grad["tau"] - reference.grad["tau"]) / abs(reference.grad["tau"])
    assert relative <= 1e-12


def _evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_committed_evidence_passes_strict_check():
    verdict = benchmark.verify(_evidence())
    assert verdict["status"] == "PASS"
    assert verdict["cases"] >= 12
    assert verdict["new_model_covers"] == verdict["cases"]


def test_old_model_underestimates_multiple_measured_peaks():
    rows = _evidence()["rows"]
    assert sum(not row["old_model_covers"] for row in rows) >= 2
    assert any(row["segment"] >= 16 for row in rows if not row["old_model_covers"])


def test_all_evidence_gradients_match_full_bptt():
    rows = _evidence()["rows"]
    assert max(row["gradient_relative_error"] for row in rows) <= 1e-12
    assert all(row["grad_ad"] == row["grad_full_bptt"] for row in rows)


def test_verifier_rejects_forged_model_coverage():
    payload = copy.deepcopy(_evidence())
    row = payload["rows"][0]
    row["new_model_bytes"] = row["peak_bytes"] - 1
    row["new_model_covers"] = True
    with pytest.raises(AssertionError):
        benchmark.verify(payload)


def test_verifier_rejects_forged_gradient_error():
    payload = copy.deepcopy(_evidence())
    payload["rows"][0]["gradient_relative_error"] = 1e-3
    with pytest.raises(AssertionError):
        benchmark.verify(payload)


def test_fresh_child_measurement_is_covered_by_model():
    row = benchmark.run_fresh_case((4, 8, 4, "float64"))
    assert row["memory_events"] > 0
    assert row["new_model_covers"] is True
    assert row["new_model_bytes"] >= row["peak_bytes"]
    assert row["gradient_relative_error"] <= 1e-12


def test_envelope_runner_reports_model_states_consistently(monkeypatch):
    monkeypatch.setattr(
        envelope_runner,
        "_step_timing",
        lambda grids, threads: [{"grid": 4, "ns_per_cell": 1.0}],
    )

    def fake_probe(command):
        grid = int(command[command.index("--grid") + 1])
        mode = command[command.index("--mode") + 1]
        return {
            "peak_bytes": 1000 if mode == "baseline" else 2000,
            "state_bytes": diff3d.state_bytes(grid, torch.float64),
            "seconds": 0.1,
        }

    monkeypatch.setattr(envelope_runner, "_probe", fake_probe)
    monkeypatch.setattr(
        envelope_runner,
        "_overhead_factor",
        lambda grid, steps, segment, threads: {
            "grid": grid,
            "overhead_factor_vs_forward": 2.0,
        },
    )
    args = SimpleNamespace(
        env_grids="4",
        dtype=torch.float64,
        env_steps=8,
        segment=4,
        threads=1,
        mem_steps=[8, 16],
        over_grid=4,
        over_steps=4,
        final_T=8,
    )
    result = envelope_runner.case_envelope(args)
    row = result["memory"][0]
    assert row["model_states"] == row["bytes_model"] / row["state_bytes"]
    assert row["bytes_model"] == diff3d.memory_model_bytes(4, 4, torch.float64)
