from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "benchmarks" / "theme-adapp-1230-0932-93_saved_bytes.py"
EVIDENCE = REPO / "docs" / "theme-adapp-1230-0932-93" / "results.json"

SPEC = importlib.util.spec_from_file_location("saved_bytes_benchmark", BENCHMARK)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)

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


def test_conservative_fp32_constants():
    assert benchmark.subject.saved_per_cell("gemm", "split", False) == 400
    assert benchmark.subject.saved_per_cell("gemm", "packed", False) == 400
    assert benchmark.subject.saved_per_cell("eager", "split", False) == 768
    assert benchmark.subject.saved_per_cell("gemm", "split", True) == 76


def test_fp64_model_is_exactly_double_fp32():
    for solver, form, checkpoint in (
        ("gemm", "split", False),
        ("gemm", "packed", False),
        ("eager", "split", False),
        ("gemm", "split", True),
    ):
        fp32 = benchmark.model_bytes_per_cell_step(
            {
                "dtype": "float32",
                "solver": solver,
                "form": form,
                "checkpoint": checkpoint,
            }
        )
        fp64 = benchmark.model_bytes_per_cell_step(
            {
                "dtype": "float64",
                "solver": solver,
                "form": form,
                "checkpoint": checkpoint,
            }
        )
        assert fp64 == 2 * fp32


def test_checkpoint_model_is_one_population_per_step():
    assert benchmark.subject.saved_per_cell("gemm", "split", True) == 19 * 4
    assert benchmark.model_bytes_per_cell_step(
        {"dtype": "float64", "solver": "gemm", "form": "split", "checkpoint": True}
    ) == 19 * 8


def test_declared_matrix_has_72_unique_cases():
    cases = benchmark.declared_cases()
    assert len(cases) == 72
    assert len({benchmark.case_key(case) for case in cases}) == 72
    assert sum(case["checkpoint"] for case in cases) == 36


def test_committed_evidence_is_consistent(evidence):
    verdict = benchmark.verify(evidence)
    assert verdict["status"] == "evidence-consistent"
    assert verdict["cases"] == 72
    assert verdict["new_model_covers"] == 72
    assert verdict["independent_verification"] == "pending"


def test_old_gemm_model_fails_every_fp32_plain_case(evidence):
    rows = [
        row
        for row in evidence["rows"]
        if row["case"]["solver"] == "gemm"
        and row["case"]["dtype"] == "float32"
        and not row["case"]["checkpoint"]
    ]
    assert len(rows) == 12
    assert all(not row["old_model_covers"] for row in rows)
    assert min(row["measured_excess_over_old_model"] for row in rows) >= 0.34
    assert min(row["old_model_shortfall_fraction"] for row in rows) > 0.339


def test_new_model_covers_every_committed_measurement(evidence):
    assert all(row["model_covers"] for row in evidence["rows"])
    assert all(
        row["model_bytes_per_cell_step"] >= row["saved_bytes_per_cell_step"]
        for row in evidence["rows"]
    )


def test_checkpoint_pairs_are_bitwise_equal(evidence):
    pairs = benchmark._pair_rows(evidence["rows"])
    assert len(pairs) == 36
    for plain, checked in pairs:
        assert plain["loss_bits"] == checked["loss_bits"]
        assert plain["gradient_sha256"] == checked["gradient_sha256"]
        assert plain["gradient_abs_max"] == checked["gradient_abs_max"]


def test_reproduction_comparison_rejects_raw_measurement_change(evidence):
    fresh = copy.deepcopy(evidence)
    assert benchmark.compare_reproduction(evidence, fresh)["reproduced_cases"] == 72
    fresh["rows"][0]["saved_bytes"] += 1
    with pytest.raises(AssertionError, match="reproduction mismatch"):
        benchmark.compare_reproduction(evidence, fresh)


def test_verifier_rejects_missing_case(evidence):
    payload = copy.deepcopy(evidence)
    payload["rows"].pop()
    with pytest.raises(AssertionError, match="incomplete|duplicates"):
        benchmark.verify(payload)


def test_verifier_rejects_duplicate_case(evidence):
    payload = copy.deepcopy(evidence)
    payload["rows"][-1] = copy.deepcopy(payload["rows"][0])
    with pytest.raises(AssertionError, match="incomplete|duplicates"):
        benchmark.verify(payload)


def test_verifier_rejects_forged_saved_bytes(evidence):
    payload = copy.deepcopy(evidence)
    payload["rows"][0]["saved_bytes_per_cell_step"] *= 2
    with pytest.raises(AssertionError, match="does not cover|summary"):
        benchmark.verify(payload)


def test_verifier_rejects_forged_model_coverage(evidence):
    payload = copy.deepcopy(evidence)
    row = payload["rows"][0]
    row["model_bytes_per_cell_step"] = row["saved_bytes_per_cell_step"] - 1
    row["model_covers"] = True
    with pytest.raises(AssertionError, match="model value mismatch|does not cover"):
        benchmark.verify(payload)


def test_verifier_rejects_forged_checkpoint_gradient(evidence):
    payload = copy.deepcopy(evidence)
    row = next(row for row in payload["rows"] if row["case"]["checkpoint"])
    row["gradient_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="summary|changed a complete"):
        benchmark.verify(payload)


def test_verifier_rejects_subject_hash_mismatch(evidence):
    payload = copy.deepcopy(evidence)
    payload["subject_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="subject file hash"):
        benchmark.verify(payload)


def test_fit_window_uses_the_corrected_conservative_budget():
    cfg, weight, _ = benchmark.subject.case(4.0, torch.device("cpu"), torch.float32)
    field_bytes = weight.numel() * 19 * weight.element_size()
    budget = 4 * field_bytes + 300 * weight.numel() * 8
    old_estimate = 259 * weight.numel() * 8
    new_estimate = 400 * weight.numel() * 8
    assert 4 * field_bytes + old_estimate < budget
    assert 4 * field_bytes + new_estimate >= budget
    assert benchmark.subject.fit_window(cfg, weight, "gemm", "split", 8, False, budget) == 4


def test_fresh_micro_window_reproduces_archived_measurement(evidence):
    case = {
        "L": 4.0,
        "dtype": "float32",
        "solver": "gemm",
        "form": "split",
        "window": 4,
        "checkpoint": False,
    }
    cfg, weight, _ = benchmark.subject.case(4.0, torch.device("cpu"), torch.float32)
    fresh = benchmark.run_window(case, cfg, weight)
    archived = next(row for row in evidence["rows"] if row["key"] == benchmark.case_key(case))
    assert math.isclose(
        fresh["saved_bytes_per_cell_step"],
        archived["saved_bytes_per_cell_step"],
        rel_tol=1e-12,
        abs_tol=0.0,
    )
    assert fresh["gradient_sha256"] == archived["gradient_sha256"]
    assert benchmark.model_bytes_per_cell_step(case) >= fresh["saved_bytes_per_cell_step"]


def test_fresh_checkpoint_pair_is_bitwise_equal():
    case = {
        "L": 4.0,
        "dtype": "float32",
        "solver": "gemm",
        "form": "split",
        "window": 4,
        "checkpoint": False,
    }
    cfg, weight, _ = benchmark.subject.case(4.0, torch.device("cpu"), torch.float32)
    plain = benchmark.run_window(case, cfg, weight)
    checked_case = {**case, "checkpoint": True}
    checked = benchmark.run_window(checked_case, cfg, weight)
    assert plain["loss_bits"] == checked["loss_bits"]
    assert plain["gradient_sha256"] == checked["gradient_sha256"]
    assert plain["gradient_abs_max"] == checked["gradient_abs_max"]
