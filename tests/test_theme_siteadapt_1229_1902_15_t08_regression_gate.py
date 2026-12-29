"""Tests for the cross-run throughput regression gate of the CPU GEMM microbenchmark."""

from __future__ import annotations

import copy
import importlib.util
import json
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO / "tools" / "theme_siteadapt_1229_1902_15_t08_regression_gate.py"
ARCHIVE = REPO / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"


def _load_gate():
    spec = importlib.util.spec_from_file_location("t08_regression_gate_under_test", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


GATE = _load_gate()

FP64_SHAPE = (19, 19, 257)
BF16_SHAPE = (19, 518, 257)
BASE_FP64_SAMPLES = [900_000, 950_000, 1_000_000, 1_000_000, 1_050_000, 1_100_000, 1_150_000]
BASE_BF16_SAMPLES = [2_000_000, 2_050_000, 2_100_000, 2_100_000, 2_150_000, 2_200_000, 2_250_000]


# --------------------------------------------------------------------------- #
# synthetic but contract-complete reports
# --------------------------------------------------------------------------- #
def _row(precision, shape, route, route_order, samples, *, available=True, error=0.0):
    order = list(route_order)
    row = {
        "precision": precision,
        "shape": list(shape),
        "route": route,
        "route_order": order,
        "order_index": order.index(route),
        "available": available,
    }
    if not available:
        row["reason"] = "route unavailable"
        return row
    median = int(round(statistics.median(samples)))
    m, k, n = shape
    row.update(
        {
            "output_dtype": "float64" if precision == "fp64" else "float32",
            "relative_max_error": error,
            "tolerance": 1e-12 if precision == "fp64" else 1e-2,
            "within_tolerance": error <= (1e-12 if precision == "fp64" else 1e-2),
            "median_ns": median,
            "min_ns": min(samples),
            "max_ns": max(samples),
            "samples_ns": list(samples),
            "gflops": 2.0 * m * k * n / median,
        }
    )
    return row


def _rebuild(report):
    rows = report["rows"]
    available = [row for row in rows if row["available"]]
    groups: dict[tuple[str, tuple[int, ...]], dict[str, dict]] = {}
    for row in rows:
        groups.setdefault((row["precision"], tuple(row["shape"])), {})[row["route"]] = row
    controls = []
    for row in rows:
        entry = {
            "precision": row["precision"],
            "shape": list(row["shape"]),
            "route": row["route"],
            "available": row["available"],
        }
        if row["available"]:
            control = groups[(row["precision"], tuple(row["shape"]))][
                GATE.CONTROL_ROUTE[row["precision"]]
            ]
            entry["latency_ratio_vs_control"] = row["median_ns"] / control["median_ns"]
            entry["speedup_vs_control"] = control["median_ns"] / row["median_ns"]
        else:
            entry["latency_ratio_vs_control"] = None
            entry["speedup_vs_control"] = None
        controls.append(entry)
    report["control_table"] = controls
    summary = report["summary"]
    summary["row_count"] = len(rows)
    summary["available_count"] = len(available)
    summary["unavailable_count"] = len(rows) - len(available)
    summary["all_numerical_gates_passed"] = all(row["within_tolerance"] for row in available)
    for precision, field in (
        ("fp64", "max_relative_error_fp64"),
        ("bf16_fp32_accum", "max_relative_error_bf16"),
    ):
        summary[field] = max(
            float(row["relative_max_error"]) for row in available if row["precision"] == precision
        )
    return report


def _make_report():
    fp64_order = ("torch_mm", "small_k", "sme_f64")
    bf16_order = ("torch_fp32_accum", "torch_bf16", "sme_bf16_fp32_accum")
    rows = [
        _row("fp64", FP64_SHAPE, "torch_mm", fp64_order, BASE_FP64_SAMPLES),
        _row("fp64", FP64_SHAPE, "small_k", fp64_order, BASE_FP64_SAMPLES),
        _row("fp64", FP64_SHAPE, "sme_f64", fp64_order, BASE_FP64_SAMPLES, available=False),
        _row("bf16_fp32_accum", BF16_SHAPE, "torch_fp32_accum", bf16_order, BASE_BF16_SAMPLES),
        _row("bf16_fp32_accum", BF16_SHAPE, "torch_bf16", bf16_order, BASE_BF16_SAMPLES),
        _row(
            "bf16_fp32_accum",
            BF16_SHAPE,
            "sme_bf16_fp32_accum",
            bf16_order,
            BASE_BF16_SAMPLES,
            available=False,
        ),
    ]
    report = {
        "schema_version": GATE.REPORT_SCHEMA_VERSION,
        "kind": GATE.REPORT_KIND,
        "git_sha": None,
        "created_utc": "2026-01-01T00:00:00+00:00",
        "config": {
            "threads": 1,
            "repeats": len(BASE_FP64_SAMPLES),
            "warmup": 2,
            "seed": 20261229,
            "max_duration_s": 10.0,
        },
        "environment": {"python": "3.11.6", "torch": "2.7.1", "machine_class": "arm64"},
        "kernels": {
            "small_k": {"available": True, "sve": False},
            "sme_f64": {"enabled": False, "available": False},
            "sme_bf16": {"enabled": False, "available": False},
        },
        "summary": {
            "row_count": 0,
            "available_count": 0,
            "unavailable_count": 0,
            "duration_s": 0.05,
            "duration_within_budget": True,
            "all_numerical_gates_passed": True,
            "max_relative_error_fp64": 0.0,
            "max_relative_error_bf16": 0.0,
        },
        "rows": rows,
        "control_table": [],
    }
    return _rebuild(report)


def _set_samples(row, samples):
    median = int(round(statistics.median(samples)))
    m, k, n = (int(v) for v in row["shape"])
    row["samples_ns"] = list(samples)
    row["median_ns"] = median
    row["min_ns"] = min(samples)
    row["max_ns"] = max(samples)
    row["gflops"] = 2.0 * m * k * n / median


def _row_of(report, precision, route):
    return next(
        row for row in report["rows"] if row["precision"] == precision and row["route"] == route
    )


def _scaled(samples, factor):
    return [max(1, int(round(value * factor))) for value in samples]


def _status(result):
    return result["summary"]["status"]


def _verdicts(result):
    return {
        (row["precision"], row["route"]): row["verdict"]
        for row in result["rows"]
        if row["verdict"] != GATE.VERDICT_SKIPPED
    }


# --------------------------------------------------------------------------- #
# real archived evidence
# --------------------------------------------------------------------------- #
def test_archived_report_validates():
    report = GATE.load_report(ARCHIVE)
    assert GATE.validate_report(report) == []
    assert GATE.side_self_check(report) == GATE.STATUS_PASS


def test_self_comparison_passes():
    report = GATE.load_report(ARCHIVE)
    result = GATE.evaluate(report, copy.deepcopy(report))
    assert _status(result) == GATE.STATUS_PASS
    assert result["summary"]["compared_count"] == 12
    assert result["summary"]["skipped_count"] == 6
    assert result["summary"]["max_ratio"] == 1.0
    assert set(_verdicts(result).values()) == {GATE.VERDICT_STABLE}


def test_unavailable_rows_are_skipped():
    result = GATE.evaluate(_make_report(), _make_report())
    skipped = [row for row in result["rows"] if row["verdict"] == GATE.VERDICT_SKIPPED]
    assert len(skipped) == 2
    assert result["summary"]["compared_count"] == 4
    assert result["summary"]["skipped_count"] == 2


# --------------------------------------------------------------------------- #
# threshold semantics
# --------------------------------------------------------------------------- #
def test_three_x_slowdown_is_a_regression():
    base = _make_report()
    cand = _make_report()
    for row in cand["rows"]:
        if row["available"]:
            _set_samples(row, _scaled(row["samples_ns"], 3.0))
    _rebuild(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_REGRESSION
    assert result["summary"]["regressed_count"] == 4
    assert result["summary"]["max_ratio"] > 2.9


def test_ten_percent_slowdown_is_stable():
    base = _make_report()
    cand = _make_report()
    for row in cand["rows"]:
        if row["available"]:
            _set_samples(row, _scaled(row["samples_ns"], 1.10))
    _rebuild(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_PASS
    assert result["summary"]["regressed_count"] == 0


def test_ratio_boundary_is_strict():
    base = _make_report()
    cand = _make_report()
    _set_samples(_row_of(cand, "fp64", "small_k"), [1_250_000] * 7)
    _rebuild(cand)
    result = GATE.evaluate(base, cand)
    assert _verdicts(result)[("fp64", "small_k")] == GATE.VERDICT_STABLE
    cand = _make_report()
    _set_samples(_row_of(cand, "fp64", "small_k"), [1_250_001] * 7)
    _rebuild(cand)
    result = GATE.evaluate(base, cand)
    assert _verdicts(result)[("fp64", "small_k")] == GATE.VERDICT_REGRESSED
    assert _status(result) == GATE.STATUS_REGRESSION


def test_overlapping_ranges_block_the_regression():
    base = _make_report()
    cand = _make_report()
    _set_samples(
        _row_of(base, "fp64", "small_k"),
        [400_000, 500_000, 600_000, 700_000, 800_000, 900_000, 1_000_000],
    )
    _rebuild(base)
    _set_samples(
        _row_of(cand, "fp64", "small_k"),
        [900_000, 950_000, 1_000_000, 1_050_000, 1_100_000, 1_150_000, 1_200_000],
    )
    _rebuild(cand)
    strict = GATE.evaluate(base, cand)
    assert strict["summary"]["max_ratio"] > 1.25
    assert _verdicts(strict)[("fp64", "small_k")] == GATE.VERDICT_STABLE
    assert _status(strict) == GATE.STATUS_PASS
    relaxed = GATE.evaluate(base, cand, require_disjoint=False)
    assert _verdicts(relaxed)[("fp64", "small_k")] == GATE.VERDICT_REGRESSED
    assert _status(relaxed) == GATE.STATUS_REGRESSION


def test_absolute_floor_blocks_tiny_routes():
    base = _make_report()
    cand = _make_report()
    _set_samples(_row_of(base, "fp64", "small_k"), [30_000] * 7)
    _rebuild(base)
    _set_samples(_row_of(cand, "fp64", "small_k"), [70_000] * 7)
    _rebuild(cand)
    result = GATE.evaluate(base, cand)
    assert result["summary"]["max_ratio"] > 2.0
    assert _verdicts(result)[("fp64", "small_k")] == GATE.VERDICT_STABLE
    assert _status(result) == GATE.STATUS_PASS


def test_improvement_is_not_a_failure():
    base = _make_report()
    cand = _make_report()
    for row in cand["rows"]:
        if row["available"]:
            _set_samples(row, _scaled(row["samples_ns"], 0.5))
    _rebuild(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_PASS
    assert result["summary"]["improved_count"] == 4
    assert result["summary"]["regressed_count"] == 0


def test_thresholds_are_validated():
    base = _make_report()
    with pytest.raises(ValueError):
        GATE.evaluate(base, base, max_ratio=1.0)
    with pytest.raises(ValueError):
        GATE.evaluate(base, base, min_delta_ns=-1)


# --------------------------------------------------------------------------- #
# fail-closed: tampering
# --------------------------------------------------------------------------- #
def test_median_tamper_is_invalid():
    base = _make_report()
    cand = _make_report()
    _row_of(cand, "fp64", "small_k")["median_ns"] *= 3
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INVALID
    assert any("median_ns" in problem for problem in result["validation"]["candidate_problems"])


def test_samples_tamper_is_invalid():
    base = _make_report()
    cand = _make_report()
    row = _row_of(cand, "fp64", "small_k")
    row["samples_ns"] = _scaled(row["samples_ns"], 3.0)
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_min_max_tamper_is_invalid():
    base = _make_report()
    cand = _make_report()
    row = _row_of(cand, "fp64", "small_k")
    row["min_ns"] //= 2
    row["max_ns"] *= 2
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INVALID
    assert any("min_ns" in problem for problem in result["validation"]["candidate_problems"])
    assert any("max_ns" in problem for problem in result["validation"]["candidate_problems"])


def test_gflops_tamper_is_invalid():
    base = _make_report()
    cand = _make_report()
    _row_of(cand, "fp64", "small_k")["gflops"] *= 1.5
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_control_ratio_tamper_is_invalid():
    base = _make_report()
    cand = _make_report()
    entry = next(item for item in cand["control_table"] if item["available"])
    entry["latency_ratio_vs_control"] *= 1.01
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_duplicate_row_is_invalid():
    base = _make_report()
    cand = _make_report()
    cand["rows"].append(copy.deepcopy(cand["rows"][0]))
    cand["control_table"].append(copy.deepcopy(cand["control_table"][0]))
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INVALID
    assert any("duplicates" in problem for problem in result["validation"]["candidate_problems"])


def test_baseline_tamper_is_invalid():
    base = _make_report()
    cand = _make_report()
    _row_of(base, "fp64", "small_k")["median_ns"] *= 3
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INVALID
    assert result["validation"]["baseline_problems"]
    assert result["validation"]["candidate_problems"] == []


def test_unknown_key_is_invalid():
    base = _make_report()
    cand = _make_report()
    cand["extra"] = 1
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_schema_drift_is_invalid():
    base = _make_report()
    cand = _make_report()
    cand["schema_version"] = GATE.REPORT_SCHEMA_VERSION + ".x"
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_gate_lie_is_invalid():
    base = _make_report()
    cand = _make_report()
    row = _row_of(cand, "fp64", "small_k")
    row["relative_max_error"] = row["tolerance"] * 10.0
    row["within_tolerance"] = True
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_missing_summary_key_is_invalid():
    base = _make_report()
    cand = _make_report()
    cand["summary"].pop("row_count")
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_dropped_sample_is_invalid():
    base = _make_report()
    cand = _make_report()
    _row_of(cand, "fp64", "small_k")["samples_ns"].pop()
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_repeats_drift_is_invalid():
    base = _make_report()
    cand = _make_report()
    cand["config"]["repeats"] += 1
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INVALID


def test_non_finite_json_is_rejected(tmp_path):
    cand = _make_report()
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(cand).replace('"duration_s": 0.05', '"duration_s": NaN'), encoding="utf-8"
    )
    with pytest.raises(GATE.ReportError):
        GATE.load_report(bad)


# --------------------------------------------------------------------------- #
# fail-closed: comparability
# --------------------------------------------------------------------------- #
def test_availability_flip_is_incomparable():
    base = _make_report()
    cand = _make_report()
    GATE._mut_availability(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INCOMPARABLE
    assert any("availability" in reason for reason in result["comparability"]["reasons"])


def test_dropped_row_is_incomparable():
    base = _make_report()
    cand = _make_report()
    GATE._mut_drop_row(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INCOMPARABLE
    assert any("missing" in reason for reason in result["comparability"]["reasons"])


def test_renamed_route_is_incomparable():
    base = _make_report()
    cand = _make_report()
    GATE._mut_rename_route(cand)
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INCOMPARABLE


def test_shape_drift_is_incomparable():
    base = _make_report()
    cand = _make_report()
    GATE._mut_shape(cand)
    assert _status(GATE.evaluate(base, cand)) == GATE.STATUS_INCOMPARABLE


def test_route_order_drift_is_incomparable():
    base = _make_report()
    cand = _make_report()
    GATE._mut_route_order(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INCOMPARABLE
    assert any("route_order" in reason for reason in result["comparability"]["reasons"])


@pytest.mark.parametrize(
    "mutation, needle",
    [
        ("_mut_machine_class", "environment"),
        ("_mut_torch", "environment"),
        ("_mut_threads", "config.threads"),
        ("_mut_seed", "config.seed"),
        ("_mut_tolerance", "tolerance"),
        ("_mut_dtype", "output_dtype"),
        ("_mut_kernel_flag", "kernel"),
    ],
)
def test_environment_and_config_drift_is_incomparable(mutation, needle):
    base = _make_report()
    cand = _make_report()
    getattr(GATE, mutation)(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_INCOMPARABLE
    assert any(needle in reason for reason in result["comparability"]["reasons"])


# --------------------------------------------------------------------------- #
# fail-closed: side failures
# --------------------------------------------------------------------------- #
def test_side_numerical_gate_failure():
    base = _make_report()
    cand = _make_report()
    GATE._mut_numerical_gate(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_SIDE_FAILED
    assert result["candidate"]["self_check"] == GATE.STATUS_SIDE_FAILED


def test_side_duration_over_budget():
    base = _make_report()
    cand = _make_report()
    GATE._mut_duration_budget(cand)
    result = GATE.evaluate(base, cand)
    assert _status(result) == GATE.STATUS_SIDE_FAILED


# --------------------------------------------------------------------------- #
# battery, markdown and CLI
# --------------------------------------------------------------------------- #
def test_mutation_battery_catches_everything():
    report = GATE.load_report(ARCHIVE)
    battery = GATE.run_mutations(report, copy.deepcopy(report))
    assert battery["probe_count"] >= 20
    assert battery["all_caught"] is True
    assert battery["all_expected"] is True
    assert battery["uncaught"] == []
    assert battery["crashes"] == []


def test_markdown_lists_every_row():
    report = GATE.load_report(ARCHIVE)
    result = GATE.evaluate(report, copy.deepcopy(report))
    text = GATE.render_markdown(result)
    assert text.startswith("# CPU GEMM microbenchmark cross-run regression gate")
    assert text.count("| SKIPPED |") == 6
    assert text.count("| STABLE |") == 12


def _write(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return str(path)


def test_cli_exit_codes(tmp_path):
    base = _make_report()
    cand = _make_report()
    slow = _make_report()
    for row in slow["rows"]:
        if row["available"]:
            _set_samples(row, _scaled(row["samples_ns"], 3.0))
    _rebuild(slow)
    drifted = _make_report()
    drifted["environment"]["machine_class"] = "x86-64"

    base_path = _write(tmp_path / "base.json", base)
    cases = {
        "pass": _write(tmp_path / "cand_pass.json", cand),
        "regression": _write(tmp_path / "cand_slow.json", slow),
        "incomparable": _write(tmp_path / "cand_drift.json", drifted),
    }
    expected = {"pass": 0, "regression": 1, "incomparable": 2}
    for name, candidate_path in cases.items():
        out_json = tmp_path / f"gate_{name}.json"
        out_md = tmp_path / f"gate_{name}.md"
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL_PATH),
                "--baseline",
                base_path,
                "--candidate",
                candidate_path,
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == expected[name], (name, proc.stdout, proc.stderr)
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["gate_schema_version"] == GATE.GATE_SCHEMA_VERSION
        assert payload["baseline"]["source"] == "base.json"
        assert out_md.read_text(encoding="utf-8").startswith("# CPU GEMM")


def test_cli_rejects_unreadable_candidate(tmp_path):
    base_path = _write(tmp_path / "base.json", _make_report())
    missing = tmp_path / "nope.json"
    out_json = tmp_path / "gate.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--baseline",
            base_path,
            "--candidate",
            str(missing),
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["summary"]["status"] == GATE.STATUS_INVALID


def test_cli_rejects_bad_threshold(tmp_path):
    base_path = _write(tmp_path / "base.json", _make_report())
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--baseline",
            base_path,
            "--candidate",
            base_path,
            "--max-ratio",
            "0.9",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "max_ratio" in proc.stderr
