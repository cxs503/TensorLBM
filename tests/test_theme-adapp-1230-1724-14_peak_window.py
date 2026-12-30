"""Tests for the SUBOFF AD window peak-memory precheck and raw evidence."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "benchmarks" / "theme-adapp-1230-1724-14_peak_window.py"
EVIDENCE = REPO / "docs" / "theme-adapp-1230-1724-14" / "results.json"
CASE_SPEC = REPO / "docs" / "theme-adapp-1230-1724-14" / "case.json"

SPEC = importlib.util.spec_from_file_location("peak_window_benchmark", BENCHMARK)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)
model = benchmark.model

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _case(**updates) -> dict:
    case = {
        "L": 4.0,
        "dtype": "float32",
        "solver": "gemm",
        "form": "split",
        "window": 4,
        "checkpoint": True,
    }
    case.update(updates)
    return case


def test_declared_matrix_has_72_unique_cases():
    cases = benchmark.declared_cases()
    assert len(cases) == 72
    assert len({benchmark.case_key(case) for case in cases}) == 72
    assert sum(case["checkpoint"] for case in cases) == 36


def test_fp64_peak_model_is_exactly_double_fp32():
    for solver, form in (("eager", "split"), ("gemm", "split"), ("gemm", "packed")):
        for checkpoint in (False, True):
            for window in (4, 8, 16):
                fp32 = model.peak_window_bytes(
                    torch.empty(1, 1, 1, dtype=torch.float32),
                    solver,
                    form,
                    window,
                    checkpoint,
                )
                fp64 = model.peak_window_bytes(
                    torch.empty(1, 1, 1, dtype=torch.float64),
                    solver,
                    form,
                    window,
                    checkpoint,
                )
                assert fp64 == 2 * fp32


@pytest.mark.parametrize("window", [0, -1, True, 2.5])
def test_peak_model_rejects_invalid_window(window):
    with pytest.raises(ValueError, match="window"):
        model.peak_window_bytes(
            torch.empty(1, 1, 1), "gemm", "split", window, True
        )


def test_old_checkpoint_model_underestimates_every_archived_case(evidence):
    rows = [row for row in evidence["rows"] if row["case"]["checkpoint"]]
    assert len(rows) == 36
    assert sum(row["old_covers"] for row in rows) == 0
    assert min(row["measured_excess_over_old"] for row in rows) > 0.32


def test_new_model_covers_every_archived_measurement(evidence):
    rows = evidence["rows"]
    assert len(rows) == 72
    assert all(row["new_covers"] for row in rows)
    assert min(row["new_model_margin"] for row in rows) > 0.0


def test_checkpoint_pairs_are_bitwise_equal(evidence):
    pairs = benchmark._pair_rows(evidence["rows"])
    assert len(pairs) == 36
    for plain, checked in pairs:
        assert plain["loss_bits"] == checked["loss_bits"]
        assert plain["gradient_sha256"] == checked["gradient_sha256"]
        assert plain["gradient_abs_max"] == checked["gradient_abs_max"]


def test_fit_window_rejects_gemm_checkpoint_regression_budget():
    cfg, weight, _ = benchmark.subject.case(4.0, torch.device("cpu"), torch.float32)
    cells = weight.numel()
    field = cells * 19 * weight.element_size()
    old_w8 = 4 * field + benchmark.subject.saved_per_cell("gemm", "split", True) * cells * 8
    new_w4 = model.peak_window_bytes(weight, "gemm", "split", 4, True)
    new_w8 = model.peak_window_bytes(weight, "gemm", "split", 8, True)
    budget = new_w4 + 1
    assert old_w8 < budget < new_w8
    assert model.fit_window(cfg, weight, "gemm", "split", 8, True, budget) == 4


def test_fit_window_rejects_eager_fp64_checkpoint_regression_budget():
    cfg, weight, _ = benchmark.subject.case(8.0, torch.device("cpu"), torch.float64)
    cells = weight.numel()
    field = cells * 19 * weight.element_size()
    old_w16 = 4 * field + benchmark.subject.saved_per_cell("eager", "split", True) * cells * 16
    new_w4 = model.peak_window_bytes(weight, "eager", "split", 4, True)
    new_w8 = model.peak_window_bytes(weight, "eager", "split", 8, True)
    budget = new_w4 + 1
    assert old_w16 < budget < new_w8
    assert model.fit_window(cfg, weight, "eager", "split", 16, True, budget) == 4


def test_fit_window_returns_zero_at_or_below_one_step_bound():
    cfg, weight, _ = benchmark.subject.case(4.0, torch.device("cpu"), torch.float32)
    bound = model.peak_window_bytes(weight, "gemm", "split", 1, True)
    assert model.fit_window(cfg, weight, "gemm", "split", 8, True, bound) == 0


def test_fresh_micro_window_reproduces_archived_measurement(evidence):
    case = _case()
    cfg, weight, _ = benchmark.subject.case(4.0, torch.device("cpu"), torch.float32)
    fresh = benchmark.run_window(case, cfg, weight)
    archived = next(
        row for row in evidence["rows"] if row["key"] == benchmark.case_key(case)
    )
    assert math.isclose(
        fresh["measured_peak_bytes"],
        archived["measured_peak_bytes"],
        rel_tol=2.0e-3,
        abs_tol=4096,
    )
    assert fresh["loss_bits"] == archived["loss_bits"]
    assert fresh["gradient_sha256"] == archived["gradient_sha256"]
    assert fresh["new_covers"] is True


def test_verifier_rejects_missing_case(evidence):
    payload = copy.deepcopy(evidence)
    payload["rows"].pop()
    with pytest.raises(AssertionError, match="incomplete|unexpected"):
        benchmark.verify(payload)


def test_verifier_rejects_duplicate_case(evidence):
    payload = copy.deepcopy(evidence)
    payload["rows"][-1] = copy.deepcopy(payload["rows"][0])
    with pytest.raises(AssertionError, match="duplicate"):
        benchmark.verify(payload)


def test_verifier_rejects_forged_peak(evidence):
    payload = copy.deepcopy(evidence)
    row = payload["rows"][0]
    row["measured_peak_bytes"] = row["new_estimate_bytes"] + 1
    with pytest.raises(AssertionError, match="coverage|summary"):
        benchmark.verify(payload)


def test_verifier_rejects_forged_model_coverage(evidence):
    payload = copy.deepcopy(evidence)
    row = payload["rows"][0]
    row["new_estimate_bytes"] = row["measured_peak_bytes"] - 1
    row["new_covers"] = True
    with pytest.raises(AssertionError, match="estimate|coverage|summary"):
        benchmark.verify(payload)


def test_verifier_rejects_checkpoint_gradient_change(evidence):
    payload = copy.deepcopy(evidence)
    row = next(row for row in payload["rows"] if row["case"]["checkpoint"])
    row["gradient_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="gradient|summary"):
        benchmark.verify(payload)


def test_reproduction_comparison_rejects_raw_peak_change(evidence):
    fresh = copy.deepcopy(evidence)
    assert benchmark.compare_reproduction(evidence, fresh)["reproduced_cases"] == 72
    fresh["rows"][0]["measured_peak_bytes"] += 1
    with pytest.raises(AssertionError, match="reproduction mismatch"):
        benchmark.compare_reproduction(evidence, fresh)


def test_case_spec_matches_archived_summary(evidence):
    spec = json.loads(CASE_SPEC.read_text(encoding="utf-8"))
    acceptance = spec["acceptance"]
    summary = evidence["summary"]
    assert spec["matrix"]["expected_cases"] == summary["case_count"] == 72
    assert acceptance["new_model_covers"] == summary["new_model_covers"] == 72
    assert acceptance["old_checkpoint_covers"] == summary["old_checkpoint_covers"] == 0
    assert acceptance["checkpoint_plain_pairs"] == summary["checkpoint_plain_pairs"] == 36
    assert acceptance["loss_bitwise_matches"] == summary["loss_bitwise_matches"] == 36
    assert acceptance["gradient_bitwise_matches"] == summary["gradient_bitwise_matches"] == 36
    assert acceptance["minimum_new_pytest_cases"] >= 12


def test_all_archived_values_are_finite(evidence):
    for row in evidence["rows"]:
        assert math.isfinite(row["loss"])
        assert math.isfinite(row["gradient_abs_max"])
        assert row["measured_peak_bytes"] > 0
        assert row["trace_closed"] is True
