"""Tests for the incremental blocked FP64 GEMM and affinity benchmark."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme-siteadapt-1229-2143-27_sme_f64_variants.py"
SPEC = importlib.util.spec_from_file_location("sme_f64_variants", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
VARIANTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VARIANTS)


def _matrices(shape: tuple[int, int, int] = (19, 19, 257)):
    rows, inner, columns = shape
    generator = torch.Generator().manual_seed(1000 * rows + 31 * inner + columns)
    left = torch.randn(rows, inner, dtype=torch.float64, generator=generator)
    right = torch.randn(inner, columns, dtype=torch.float64, generator=generator)
    out = torch.empty(rows, columns, dtype=torch.float64)
    return left, right, out


@pytest.mark.parametrize("shape", VARIANTS.SMOKE_SHAPES)
@pytest.mark.parametrize("blocks", VARIANTS.BLOCK_CONFIGS)
def test_blocked_portable_matches_torch_reference(shape, blocks):
    left, right, out = _matrices(shape)
    reference = torch.mm(left, right)
    VARIANTS.blocked_mm_out(left, right, out, *blocks)
    assert bool(torch.isfinite(out).all().item())
    assert VARIANTS.relative_max_error(out, reference) <= VARIANTS.FP64_TOLERANCE


def _selected_cpus(selection: int) -> list[int]:
    current = sorted(os.sched_getaffinity(0))
    candidates = [
        current[:1],
        current[-1:],
        current[::2],
        current[1::2],
        current[:2],
        current[-2:],
    ]
    unique: list[list[int]] = []
    for candidate in candidates:
        if candidate and candidate not in unique:
            unique.append(candidate)
    return unique[selection % len(unique)]


@pytest.mark.parametrize("selection", range(6))
def test_affinity_context_restores_original_mask(selection):
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("CPU affinity is unavailable")
    requested = _selected_cpus(selection)
    thread_ids = VARIANTS._thread_ids() or [0]
    before = {tid: frozenset(os.sched_getaffinity(tid)) for tid in thread_ids}
    with VARIANTS.affinity_context(requested) as record:
        for thread_id in thread_ids:
            assert frozenset(os.sched_getaffinity(thread_id)) == frozenset(requested)
        assert record["active_cpu_count"] == len(requested)
        assert record["bound_thread_count"] == len(thread_ids)
    for thread_id in thread_ids:
        assert frozenset(os.sched_getaffinity(thread_id)) == before[thread_id]
    assert record["restored"] is True


@pytest.mark.parametrize("selection", range(6))
def test_affinity_context_restores_after_exception(selection):
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("CPU affinity is unavailable")
    requested = _selected_cpus(selection)
    thread_ids = VARIANTS._thread_ids() or [0]
    before = {tid: frozenset(os.sched_getaffinity(tid)) for tid in thread_ids}
    with pytest.raises(RuntimeError, match="intentional"):
        with VARIANTS.affinity_context(requested):
            raise RuntimeError("intentional")
    for thread_id in thread_ids:
        assert frozenset(os.sched_getaffinity(thread_id)) == before[thread_id]


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "8", None])
def test_invalid_block_sizes_fail_closed(value):
    left, right, out = _matrices((8, 8, 16))
    with pytest.raises((TypeError, ValueError)):
        VARIANTS.blocked_mm_out(left, right, out, value, 8, 16)


@pytest.mark.parametrize(
    "cpus",
    [[], [True], [-1], [1, 1], "1", None],
)
def test_invalid_affinity_requests_fail_closed(cpus):
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("CPU affinity is unavailable")
    with pytest.raises((TypeError, ValueError)):
        with VARIANTS.affinity_context(cpus):
            pass


def test_affinity_rejects_cpu_outside_current_mask():
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("CPU affinity is unavailable")
    outside = max(os.sched_getaffinity(0)) + 1_000_000
    with pytest.raises(ValueError, match="subset"):
        with VARIANTS.affinity_context([outside]):
            pass


@pytest.mark.parametrize(
    "case",
    [
        "left_dtype",
        "right_dtype",
        "out_dtype",
        "left_rank",
        "right_rank",
        "out_rank",
        "inner_mismatch",
        "out_shape",
        "left_noncontiguous",
        "right_noncontiguous",
        "out_noncontiguous",
        "zero_dimension",
        "left_not_tensor",
    ],
)
def test_invalid_tensor_contracts_fail_closed(case):
    left, right, out = _matrices((8, 8, 16))
    if case == "left_dtype":
        left = left.float()
    elif case == "right_dtype":
        right = right.float()
    elif case == "out_dtype":
        out = out.float()
    elif case == "left_rank":
        left = left.reshape(-1)
    elif case == "right_rank":
        right = right.reshape(-1)
    elif case == "out_rank":
        out = out.reshape(-1)
    elif case == "inner_mismatch":
        right = torch.randn(7, 16, dtype=torch.float64)
    elif case == "out_shape":
        out = torch.empty(7, 16, dtype=torch.float64)
    elif case == "left_noncontiguous":
        left = torch.randn(8, 8, dtype=torch.float64).t()
    elif case == "right_noncontiguous":
        right = torch.randn(16, 8, dtype=torch.float64).t()
    elif case == "out_noncontiguous":
        out = torch.empty(16, 8, dtype=torch.float64).t()
    elif case == "zero_dimension":
        left = torch.empty(0, 8, dtype=torch.float64)
        right = torch.empty(8, 16, dtype=torch.float64)
        out = torch.empty(0, 16, dtype=torch.float64)
    elif case == "left_not_tensor":
        left = [[1.0]]
    with pytest.raises((TypeError, ValueError)):
        VARIANTS.blocked_mm_out(left, right, out, 4, 4, 8)


@pytest.fixture(scope="module")
def smoke_report():
    return VARIANTS.run_smoke(repeats=3, warmup=1, threads=1)


def test_smoke_report_has_nine_passing_rows(smoke_report):
    assert smoke_report["row_count"] == 9
    assert smoke_report["summary"]["all_within_tolerance"] is True
    assert smoke_report["summary"]["all_finite_timings"] is True
    assert smoke_report["summary"]["all_affinity_restored"] is True
    assert smoke_report["summary"]["max_relative_max_error"] <= VARIANTS.FP64_TOLERANCE
    VARIANTS.validate_report(smoke_report)


@pytest.mark.parametrize(
    "mutation",
    [
        "row_count",
        "duplicate_row",
        "error_bound",
        "summary_drift",
        "sample_length",
        "affinity_flip",
        "affinity_thread_count",
        "leaf_mismatch",
        "extra_field",
        "nonfinite_timing",
        "missing_coverage",
    ],
)
def test_report_validator_rejects_semantic_mutations(smoke_report, mutation):
    report = copy.deepcopy(smoke_report)
    if mutation == "row_count":
        report["row_count"] = 8
    elif mutation == "duplicate_row":
        report["rows"][1] = copy.deepcopy(report["rows"][0])
    elif mutation == "error_bound":
        report["rows"][0]["relative_max_error"] = VARIANTS.FP64_TOLERANCE * 2
    elif mutation == "summary_drift":
        report["summary"]["max_relative_max_error"] = 0.0
    elif mutation == "sample_length":
        report["rows"][0]["samples_s"].pop()
    elif mutation == "affinity_flip":
        report["rows"][0]["affinity_restored"] = False
    elif mutation == "affinity_thread_count":
        report["rows"][0]["affinity_thread_count"] = 0
    elif mutation == "leaf_mismatch":
        report["rows"][0]["leaf"] = "sme"
    elif mutation == "extra_field":
        report["unexpected"] = True
    elif mutation == "nonfinite_timing":
        report["rows"][0]["samples_s"][0] = float("nan")
    elif mutation == "missing_coverage":
        report["rows"].pop()
        report["row_count"] = 8
    with pytest.raises((TypeError, ValueError)):
        VARIANTS.validate_report(report)


def test_invalid_leaf_name_fails_closed():
    with pytest.raises(ValueError, match="leaf_name"):
        VARIANTS.run_smoke(repeats=1, warmup=1, threads=1, leaf_name="unknown")


def test_sme_leaf_fails_closed_when_runtime_unavailable():
    if VARIANTS.sme.available():
        pytest.skip("SME runtime is available")
    with pytest.raises(RuntimeError, match="SME|unavailable|rejected"):
        VARIANTS.run_smoke(repeats=1, warmup=1, threads=1, leaf_name="sme")


def test_smoke_report_records_two_thread_variant():
    report = VARIANTS.run_smoke(repeats=3, warmup=1, threads=2)
    VARIANTS.validate_report(report)
    assert {row["threads"] for row in report["rows"]} == {2}
    assert report["summary"]["all_affinity_restored"] is True


def test_markdown_is_rendered_from_report_values(smoke_report):
    markdown = VARIANTS.render_markdown(smoke_report)
    assert "Rows: 9" in markdown
    assert f"{smoke_report['summary']['max_relative_max_error']:.3e}" in markdown
    assert "No cross-node" in markdown


def test_cli_writes_json_markdown_and_check_passes(tmp_path):
    output = tmp_path / "evidence.json"
    markdown = tmp_path / "evidence.md"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--repeats",
            "3",
            "--warmup",
            "1",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-1000:]
    report = json.loads(output.read_text(encoding="utf-8"))
    VARIANTS.validate_report(report)
    assert report["row_count"] == 9
    assert markdown.is_file()
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr[-1000:]
    assert json.loads(checked.stdout)["ok"] is True
