"""Tests for the X07 pointer-bound SUBOFF throughput ledger."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("x07_throughput_ledger", TOOLS_DIR / "x07_throughput_ledger.py")
assert SPEC is not None and SPEC.loader is not None
x07 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x07)


@pytest.fixture(scope="module")
def report():
    return x07.build_report(REPO)


@pytest.fixture(scope="module")
def raw_records():
    return json.loads((REPO / x07.ANALYSIS).read_text(encoding="utf-8"))["compute_budget"]


def _record(report, run_id):
    return next(record for record in report["records"] if record["run_id"] == run_id)


def test_nine_records_and_all_pointer_checks_pass(report):
    assert report["summary"]["n_records"] == 9
    assert report["summary"]["n_raw_checks"] == 18
    assert report["summary"]["n_scaling_groups"] == 1
    assert report["summary"]["n_arithmetic_passed"] == 8
    assert report["summary"]["n_arithmetic_failed"] == 1
    assert report["summary"]["n_raw_passed"] == 17
    assert report["summary"]["n_raw_failed"] == 1
    assert report["summary"]["all_checks_passed"] is False
    assert report["summary"]["max_arithmetic_relative_error"] == pytest.approx(
        5.4566714304313383e-05, abs=1.0e-18
    )
    assert report["summary"]["max_raw_pointer_relative_error"] == pytest.approx(
        1.2252399428163786e-05, abs=1.0e-18
    )
    assert report["status"] == "audit_completed_with_source_rounding_mismatches"
    assert report["physical_validation"] is False
    assert report["cfd_validation"] is False


def test_single_arithmetic_failure_is_the_rounded_two_node_wall_time(report):
    failed = [
        record for record in report["records"] if not record["arithmetic"]["passed"]
    ]
    assert len(failed) == 1
    record = failed[0]
    assert record["run_id"] == "fast_path_l240_2nodes_slow_batch"
    assert record["arithmetic"]["expected_wall_s"] == pytest.approx(769.658, abs=1.0e-12)
    assert record["wall_s"] == pytest.approx(769.7, abs=1.0e-12)
    wall_check = next(check for check in record["raw_checks"] if check["field"] == "wall_s")
    assert wall_check["pointer"] == "/t2000_s"
    assert wall_check["relative_error"] == 0.0


def test_non_strict_validation_preserves_arithmetic_failure(raw_records):
    record = copy.deepcopy(raw_records[4])
    validated = x07._validate_record(record, target_steps=12000, strict=False)
    assert validated["arithmetic"]["passed"] is False
    assert "5.457e-05" in validated["arithmetic"]["error"]


def test_every_raw_pointer_resolves_and_matches(report):
    for record in report["records"]:
        for check in record["raw_checks"]:
            data = json.loads((REPO / check["source"]).read_text(encoding="utf-8"))
            assert x07._get(data, check["pointer"]) == check["raw_value"]
            assert check["relative_error"] <= 1.2252399428163786e-05
            if check["passed"]:
                assert check["relative_error"] <= 1.0e-12
            else:
                assert check["error"] is not None


def test_arithmetic_rejects_inconsistent_wall_time(raw_records):
    record = copy.deepcopy(raw_records[0])
    record["wall_s"] *= 1.000000000001
    with pytest.raises(ValueError, match="wall_s does not equal"):
        x07._validate_record(record, target_steps=12000)


def test_zero_steps_are_rejected(raw_records):
    record = copy.deepcopy(raw_records[0])
    record["steps"] = 0
    with pytest.raises(ValueError, match="steps"):
        x07._validate_record(record, target_steps=12000)


def test_negative_step_time_is_rejected(raw_records):
    record = copy.deepcopy(raw_records[0])
    record["s_per_step"] = -1.0
    with pytest.raises(ValueError, match="s_per_step"):
        x07._validate_record(record, target_steps=12000)


def test_null_and_nonfinite_step_time_are_rejected(raw_records):
    for value in (None, float("nan"), float("inf")):
        record = copy.deepcopy(raw_records[0])
        record["s_per_step"] = value
        with pytest.raises(ValueError, match="s_per_step"):
            x07._validate_record(record, target_steps=12000)


def test_non_integer_process_count_is_rejected(raw_records):
    record = copy.deepcopy(raw_records[0])
    record["procs"] = 1.5
    with pytest.raises(ValueError, match="procs"):
        x07._validate_record(record, target_steps=12000)


def test_missing_required_field_is_rejected(raw_records):
    record = copy.deepcopy(raw_records[0])
    del record["wall_s"]
    with pytest.raises(ValueError, match="missing throughput fields"):
        x07._validate_record(record, target_steps=12000)


def test_bad_json_pointer_is_rejected(raw_records):
    spec = {"source": x07.RESULTS, "pointer": "/not/a/real/pointer", "field": "steps", "scale": 1.0}
    with pytest.raises(KeyError):
        x07._raw_check(REPO, raw_records[0], spec)


def test_single_raw_failure_is_the_rounded_fast_batch_wall_time(report):
    failed = [
        check
        for record in report["records"]
        for check in record["raw_checks"]
        if not check["passed"]
    ]
    assert len(failed) == 1
    check = failed[0]
    assert check["field"] == "wall_s"
    assert check["pointer"] == "/t2000_s"
    assert check["raw_value"] == pytest.approx(489.7, abs=1.0e-12)
    assert check["ledger_value"] == pytest.approx(489.694, abs=1.0e-12)
    assert check["relative_error"] == pytest.approx(1.2252399428163786e-05, abs=1.0e-18)


def test_projection_and_optional_cell_throughput(raw_records):
    record = copy.deepcopy(raw_records[0])
    record["cells_total"] = 128000
    validated = x07._validate_record(record, target_steps=12000)
    assert validated["projection"]["wall_h"] == pytest.approx(validated["s_per_step"] * 12000 / 3600)
    assert validated["projection"]["core_hours"] == pytest.approx(validated["projection"]["wall_h"] * 8)
    assert validated["projection"]["cell_steps_per_s"] == pytest.approx(128000 / validated["s_per_step"])


def test_only_slow_batch_l240_scaling_is_recomputed(report):
    assert len(report["scaling_groups"]) == 1
    group = report["scaling_groups"][0]
    assert group["name"] == "fast_path_l240_slow_batch_1_to_2_nodes"
    assert group["baseline_procs"] == 16
    assert group["candidate_procs"] == 32
    assert group["speedup"] == pytest.approx(1.6325458840160176, abs=1.0e-15)
    assert group["efficiency"] == pytest.approx(0.8162729420080088, abs=1.0e-15)
    assert group["absolute_delta"]["speedup"] <= 5.0e-5
    assert group["absolute_delta"]["efficiency"] <= 5.0e-5


def test_scaling_rejects_batch_mismatch(report):
    baseline = _record(report, "fast_path_l240_1node_slow_batch")
    candidate = copy.deepcopy(_record(report, "fast_path_l240_2nodes_slow_batch"))
    candidate["batch"] = "fast"
    with pytest.raises(ValueError, match="batch"):
        x07._compute_scaling(baseline, candidate, report["scaling_groups"][0]["source_reported"])


def test_scaling_rejects_hardware_mismatch(report):
    baseline = _record(report, "fast_path_l240_1node_slow_batch")
    candidate = copy.deepcopy(_record(report, "fast_path_l240_2nodes_slow_batch"))
    candidate["hardware_class"] = "GPU"
    with pytest.raises(ValueError, match="hardware_class"):
        x07._compute_scaling(baseline, candidate, report["scaling_groups"][0]["source_reported"])


def test_scaling_rejects_resolution_mismatch(report):
    baseline = _record(report, "fast_path_l240_1node_slow_batch")
    candidate = copy.deepcopy(_record(report, "fast_path_l240_2nodes_slow_batch"))
    candidate["hull_cells_L"] = 120.0
    with pytest.raises(ValueError, match="hull_cells_L"):
        x07._compute_scaling(baseline, candidate, report["scaling_groups"][0]["source_reported"])


def test_source_hashes_match_repository_files(report):
    assert x07._sha256(REPO, x07.ANALYSIS) == report["inputs"]["analysis_sha256"]
    for record in report["records"]:
        for check in record["raw_checks"]:
            assert x07._sha256(REPO, check["source"]) == check["source_sha256"]


def test_markdown_is_deterministic_and_reports_key_number(report):
    first = x07.render_md(report)
    second = x07.render_md(report)
    assert first == second
    assert "0.816272942008" in first
    assert "不适用" in first


def test_check_mode_detects_tampered_json(report, tmp_path):
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    output.write_text(x07.render_json(report), encoding="utf-8")
    markdown.write_text(x07.render_md(report), encoding="utf-8")
    x07.check_outputs(REPO, output, markdown, target_steps=12000)

    tampered = copy.deepcopy(report)
    tampered["records"][0]["s_per_step"] *= 2.0
    output.write_text(x07.render_json(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON output does not match"):
        x07.check_outputs(REPO, output, markdown, target_steps=12000)


def test_cli_build_and_check_round_trip(tmp_path):
    output = tmp_path / "X07_throughput_table.json"
    markdown = tmp_path / "X07_throughput_table.md"
    base = [
        sys.executable,
        str(TOOLS_DIR / "x07_throughput_ledger.py"),
        "--repo-root",
        str(REPO),
        "--output",
        str(output),
        "--markdown",
        str(markdown),
    ]
    built = subprocess.run(base, check=False, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    checked = subprocess.run(base + ["--check"], check=False, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    assert "OK" in checked.stdout
