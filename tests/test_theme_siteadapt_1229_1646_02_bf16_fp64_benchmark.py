"""Evidence-schema and tamper tests for the BF16-to-FP64 benchmark report."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py"
)
_SPEC = importlib.util.spec_from_file_location("_theme_siteadapt_bf16_benchmark", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    out = tmp_path_factory.mktemp("bf16_fp64") / "equivalence.json"
    return bench.run_benchmark(out, threads=1, repeats=2, k_chunk=17)


def test_benchmark_emits_complete_passing_report(report: dict[str, object]) -> None:
    bench.validate_report(report, expected_repeats=2)
    assert report["shape_count"] == 12
    assert report["operator"] == "bf16_forward_fp64_mm"
    assert report["timed_operator"] == "bf16_forward_fp64_mm"
    assert report["passed"] is True
    assert float(report["max_relative_max_error"]) <= 1e-12
    assert float(report["max_bf16_forward_relative_max_error"]) <= 1e-2


def test_validator_accepts_reloaded_json(report: dict[str, object], tmp_path: Path) -> None:
    import json

    path = tmp_path / "report.json"
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    bench.validate_report(loaded, expected_repeats=2)


def test_validator_rejects_relaxed_tolerance(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    tampered["relative_tolerance"] = 1e-6
    with pytest.raises(ValueError, match="tolerance"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_failed_row_marked_pass(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows[0]["relative_max_error"] = 1e-3
    rows[0]["max_abs_error"] = 1e-3 * float(rows[0]["reference_max_abs"])
    with pytest.raises(ValueError, match="failed"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_relaxed_forward_tolerance(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    tampered["bf16_forward_relative_tolerance"] = 0.1
    with pytest.raises(ValueError, match="forward tolerance"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_failed_forward_row(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows[0]["bf16_forward_relative_max_error"] = 0.02
    with pytest.raises(ValueError, match="BF16 forward gate"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_forward_summary_mismatch(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    tampered["max_bf16_forward_relative_max_error"] = 0.5
    with pytest.raises(ValueError, match="forward summary"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_missing_row(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows.pop()
    with pytest.raises(ValueError, match="every declared shape"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_changed_shape(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows[0]["shape"] = [2, 2, 2]
    with pytest.raises(ValueError, match="shape"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_summary_mismatch(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    tampered["max_relative_max_error"] = 0.5
    with pytest.raises(ValueError, match="summary"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_nonfinite_error(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows[0]["relative_max_error"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_missing_timing_sample(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows[0]["samples_ms"] = [1.0]
    with pytest.raises(ValueError, match="sample count"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_changed_timed_operator(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    tampered["timed_operator"] = "bf16_mm_fp64"
    with pytest.raises(ValueError, match="timed operator"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_invalid_k_chunk(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    tampered["k_chunk"] = 0
    with pytest.raises(ValueError, match="k_chunk"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_repeat_mismatch(report: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="repeats"):
        bench.validate_report(report, expected_repeats=3)


def test_validator_rejects_inconsistent_raw_error(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows[0]["max_abs_error"] = 123.0
    with pytest.raises(ValueError, match="inconsistent"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_inconsistent_median(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    rows = tampered["rows"]
    assert isinstance(rows, list)
    rows[0]["median_ms"] = 123.0
    with pytest.raises(ValueError, match="median"):
        bench.validate_report(tampered, expected_repeats=2)


def test_validator_rejects_false_overall_flag(report: dict[str, object]) -> None:
    tampered = copy.deepcopy(report)
    tampered["passed"] = False
    with pytest.raises(ValueError, match="overall"):
        bench.validate_report(tampered, expected_repeats=2)
