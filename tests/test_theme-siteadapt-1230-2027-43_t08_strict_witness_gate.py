"""Residual audit tests for the T08 witnessed-GEMM evidence contract."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old_gate_test = _load(
    "t08_old_witness_gate",
    ROOT / "tests" / "test_theme-siteadapt-1230-1858-78_t08_witness_gate.py",
)
old_witness = old_gate_test.witness_bench
strict_witness = _load(
    "t08_strict_witness",
    BENCHMARKS / "theme-siteadapt-1230-2027-43_t08_strict_witness.py",
)
strict_gate = _load(
    "t08_strict_gate",
    BENCHMARKS / "theme-siteadapt-1230-2027-43_t08_strict_gate.py",
)

MUTATION_NAMES = (
    "empty_results",
    "omit_6_of_7",
    "duplicate_label",
    "witness_false",
    "missing_metadata",
    "nan_tolerance",
    "inconsistent_throughput",
)


@pytest.fixture(scope="module")
def real_rows() -> list[dict]:
    return strict_witness.run_benchmarks(
        seed=strict_witness.DEFAULT_SEED,
        target_s=0.005,
        runs=1,
        min_iterations=3,
        max_iterations=3,
        warmup=0,
    )


def _baseline(rows: list[dict]) -> dict[str, float]:
    return {row["label"]: row["throughput_gflops"] for row in rows}


def _mutate(name: str, rows: list[dict]) -> tuple[list[dict], float]:
    if name == "empty_results":
        return [], strict_gate.DEFAULT_TOLERANCE_PCT
    if name == "omit_6_of_7":
        return copy.deepcopy(rows[:1]), strict_gate.DEFAULT_TOLERANCE_PCT
    if name == "duplicate_label":
        return copy.deepcopy(rows + [rows[0]]), strict_gate.DEFAULT_TOLERANCE_PCT
    if name == "witness_false":
        changed = copy.deepcopy(rows)
        changed[0]["witness_ok"] = False
        return changed, strict_gate.DEFAULT_TOLERANCE_PCT
    if name == "missing_metadata":
        changed = copy.deepcopy(rows)
        del changed[0]["witnessed_iterations"]
        return changed, strict_gate.DEFAULT_TOLERANCE_PCT
    if name == "nan_tolerance":
        return copy.deepcopy(rows), float("nan")
    if name == "inconsistent_throughput":
        changed = copy.deepcopy(rows)
        changed[0]["throughput_gflops"] *= 100.0
        return changed, strict_gate.DEFAULT_TOLERANCE_PCT
    raise AssertionError(name)


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_old_gate_false_accepts_predeclared_mutation(name, real_rows):
    results, tolerance = _mutate(name, real_rows)
    verdict = old_gate_test.gate(results, _baseline(real_rows), tolerance_pct=tolerance)
    assert verdict["ok"] is True


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_strict_gate_rejects_predeclared_mutation(name, real_rows):
    results, tolerance = _mutate(name, real_rows)
    with pytest.raises(ValueError):
        strict_gate.strict_gate(results, _baseline(real_rows), tolerance_pct=tolerance)


def test_stateful_kernel_old_last_witness_accepts_strict_per_iteration_rejects(monkeypatch):
    real_matmul = torch.matmul
    calls = 0

    def stateful_matmul(A, B):
        nonlocal calls
        calls += 1
        if calls == 11:  # probe plus ten timed calls; only the final timed call is real
            return real_matmul(A, B)
        return torch.zeros((A.shape[0], B.shape[1]), dtype=A.dtype)

    monkeypatch.setattr(torch, "matmul", stateful_matmul)
    old_row = old_witness.witnessed_gemm(
        8,
        8,
        8,
        torch.float64,
        "stateful",
        target_s=0.01,
        min_iterations=10,
        max_iterations=10,
        warmup=0,
    )
    assert old_row["witness_ok"] is True

    calls = 0
    strict_row = strict_witness.strict_witnessed_gemm(
        8,
        8,
        8,
        torch.float64,
        "stateful",
        target_s=0.01,
        min_iterations=10,
        max_iterations=10,
        warmup=0,
    )
    assert strict_row["probe_witness_ok"] is False
    assert strict_row["witnessed_iterations"] == 1
    assert strict_row["failed_iteration_count"] == 9
    assert strict_row["all_iterations_witness_ok"] is False
    assert strict_row["witness_ok"] is False


def test_real_matmul_all_labels_two_seeds_are_witnessed_every_iteration():
    rows: list[dict] = []
    for seed in (strict_witness.DEFAULT_SEED, strict_witness.DEFAULT_SEED + 1):
        rows.extend(
            strict_witness.run_benchmarks(
                seed=seed,
                target_s=0.005,
                runs=1,
                min_iterations=3,
                max_iterations=3,
                warmup=0,
            )
        )
    assert len(rows) == 14
    for row in rows:
        assert row["probe_witness_ok"] is True
        assert row["witnessed_iterations"] == row["iterations"] == 3
        assert row["failed_iteration_count"] == 0
        assert row["all_iterations_witness_ok"] is True
        assert row["witness_ok"] is True
        assert math.isfinite(row["max_relative_l2_error"])
        assert row["max_relative_l2_error"] <= row["witness_tolerance"]


def test_strict_gate_accepts_real_rows(real_rows):
    verdict = strict_gate.strict_gate(real_rows, _baseline(real_rows))
    assert verdict["ok"] is True
    assert verdict["regressions"] == []
    assert verdict["row_checks"] == 7
    assert set(verdict["labels_checked"]) == set(_baseline(real_rows))


def test_strict_gate_catches_consistent_50_percent_drop(real_rows):
    slowed = copy.deepcopy(real_rows)
    for row in slowed:
        row["elapsed_s"] *= 2.0
        row["throughput_gflops"] /= 2.0
    verdict = strict_gate.strict_gate(slowed, _baseline(real_rows))
    assert verdict["ok"] is False
    assert len(verdict["regressions"]) == 7
    assert all(item["pct_change"] == pytest.approx(-50.0, abs=1e-6) for item in verdict["regressions"])


def test_strict_gate_cli_accepts_canonical_and_rejects_missing_label(tmp_path, real_rows):
    results_path = tmp_path / "results.json"
    baseline_path = tmp_path / "baseline.json"
    out_path = tmp_path / "verdict.json"
    results_path.write_text(json.dumps({"rows": real_rows}), encoding="utf-8")
    baseline_path.write_text(json.dumps(_baseline(real_rows)), encoding="utf-8")
    args = [
        "--results",
        str(results_path),
        "--baseline",
        str(baseline_path),
        "--out",
        str(out_path),
    ]
    assert strict_gate.main(args) == 0
    assert json.loads(out_path.read_text(encoding="utf-8"))["ok"] is True

    results_path.write_text(json.dumps({"rows": real_rows[:1]}), encoding="utf-8")
    assert strict_gate.main(args) == 2
    assert json.loads(out_path.read_text(encoding="utf-8"))["exit_code"] == 2


@pytest.mark.parametrize("tolerance", [-1.0, 100.0, float("nan"), float("inf"), True])
def test_strict_gate_rejects_invalid_tolerance(tolerance, real_rows):
    with pytest.raises(ValueError):
        strict_gate.strict_gate(real_rows, _baseline(real_rows), tolerance_pct=tolerance)


@pytest.mark.parametrize("kind", ["empty", "nan", "zero", "bool"])
def test_strict_gate_rejects_invalid_baseline(kind, real_rows):
    baseline = _baseline(real_rows)
    label = next(iter(baseline))
    if kind == "empty":
        baseline = {}
    elif kind == "nan":
        baseline[label] = float("nan")
    elif kind == "zero":
        baseline[label] = 0.0
    else:
        baseline[label] = True
    with pytest.raises(ValueError):
        strict_gate.strict_gate(real_rows, baseline)


def test_schema_constants_match_benchmark():
    assert strict_gate.EXPECTED_SCHEMA_VERSION == strict_witness.SCHEMA_VERSION
    assert strict_gate.EXPECTED_KIND == strict_witness.KIND
    assert strict_gate.EXPECTED_WITNESS == strict_witness.WITNESS_NAME
    assert strict_gate.EXPECTED_TIMING_SCOPE == strict_witness.TIMING_SCOPE


def test_strict_witness_rejects_nonfinite_kernel_output(monkeypatch):
    def nan_matmul(A, B):
        return torch.full((A.shape[0], B.shape[1]), float("nan"), dtype=A.dtype)

    monkeypatch.setattr(torch, "matmul", nan_matmul)
    row = strict_witness.strict_witnessed_gemm(
        8,
        8,
        8,
        torch.float64,
        "nan",
        target_s=0.01,
        min_iterations=2,
        max_iterations=2,
        warmup=0,
    )
    assert row["probe_witness_ok"] is False
    assert row["witnessed_iterations"] == 0
    assert row["failed_iteration_count"] == 2
    assert row["witness_ok"] is False
