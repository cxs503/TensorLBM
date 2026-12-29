#!/usr/bin/env python3
"""Tests for the X47 SUBOFF benchmark consistency and provenance gate.

Run with::

    PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x47_test_bench_consistency.py -q
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x47_bench_consistency", ROOT / "tools/suboff_accuracy/x47_bench_consistency.py"
)
assert SPEC is not None and SPEC.loader is not None
x47 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x47)


def _copy_bench(tmp_path: Path) -> Path:
    src = ROOT / "benchmarks/LBM-SUBOFF-BENCH"
    dst = tmp_path / "repo/benchmarks/LBM-SUBOFF-BENCH"
    dst.mkdir(parents=True)
    for name in ("case.json", "results.json", "verdict.json"):
        shutil.copy2(src / name, dst / name)
    shutil.copytree(src / "solver_runs", dst / "solver_runs")
    return tmp_path / "repo"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _checks(report: dict) -> dict[str, dict]:
    return {check["id"]: check for check in report["checks"]}


def _findings(report: dict) -> dict[str, dict]:
    return {finding["id"]: finding for finding in report["findings"]}


def test_real_audit_summary_and_primary_numerical_consistency() -> None:
    report = x47.audit_repo(ROOT, "2026-12-29T00:00:00Z")
    summary = report["summary"]
    assert summary["n_runs"] == 4
    assert summary["n_primary_runs"] == 3
    assert summary["numerical_consistency"] is True
    assert summary["metadata_consistency"] is False
    assert summary["n_blocking_fail"] == 0
    assert summary["n_major_fail"] == 8
    assert summary["overall"] == "FAIL"


def test_all_primary_means_reproduce_within_declared_tolerance() -> None:
    report = x47.audit_repo(ROOT)
    checks = _checks(report)
    for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"):
        check = checks[f"{run_id}:post_warmup_mean"]
        assert check["status"] == "PASS"
        assert check["evidence"]["rel_diff_post"] <= x47.REL_TOL
        assert check["evidence"]["rel_diff_primary"] <= x47.REL_TOL


def test_reference_coefficients_errors_and_gate_flags_reproduce() -> None:
    report = x47.audit_repo(ROOT)
    checks = _checks(report)
    for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"):
        assert checks[f"{run_id}:reference_ct"]["status"] == "PASS"
        assert checks[f"{run_id}:error_pct"]["status"] == "PASS"
        assert checks[f"{run_id}:gate_flags"]["status"] == "PASS"
        if run_id in ("S0-A1", "S0-A1-G0"):
            assert checks[f"{run_id}:frozen_anchor"]["status"] == "PASS"


def test_verdict_rows_match_results_field_by_field() -> None:
    report = x47.audit_repo(ROOT)
    check = _checks(report)["verdict_primary_rows"]
    assert check["status"] == "PASS"
    assert check["evidence"]["n_primary"] == 3
    assert check["evidence"]["n_verdict_rows"] == 3
    assert check["evidence"]["mismatches"] == []


def test_warmup_conflict_is_detected_for_all_four_runs() -> None:
    report = x47.audit_repo(ROOT)
    findings = _findings(report)
    for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"):
        finding = findings[f"{run_id}:warmup_provenance"]
        assert finding["severity"] == "major"
        evidence = finding["evidence"]
        assert evidence["top_level_warmup_steps"] == 0
        assert evidence["raw_meta_warmup_steps"] == 0
        assert evidence["raw_meta_window_start_steps"] == 600
        assert evidence["averaging_window_warmup_steps"] == 600


def test_trailing_window_mislabelling_is_detected_for_all_four_runs() -> None:
    report = x47.audit_repo(ROOT)
    findings = _findings(report)
    for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"):
        finding = findings[f"{run_id}:runner_window_metadata"]
        assert finding["severity"] == "major"
        evidence = finding["evidence"]
        assert "whole series" in evidence["claim"]
        assert evidence["trailing_window_n"] in (300, 400)
        assert evidence["full_series_rel_diff"] > 0.3


def test_aff8_runner_reference_is_quarantined() -> None:
    report = x47.audit_repo(ROOT)
    checks = _checks(report)
    for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"):
        check = checks[f"{run_id}:aff8_reference_quarantine"]
        assert check["status"] == "PASS"
        assert check["evidence"]["quarantined"] is True
        assert check["evidence"]["raw_runner_reference"] == x47.AFF8_RUNNER_REFERENCE


def test_input_hashes_cover_all_seven_json_artifacts() -> None:
    report = x47.audit_repo(ROOT)
    assert len(report["inputs"]) == 7  # case, results, verdict, four raw runs
    assert all(item["sha256"] and len(item["sha256"]) == 64 for item in report["inputs"])
    assert all(item["bytes"] and item["bytes"] > 0 for item in report["inputs"])


def test_tampered_primary_ct_is_blocking(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    path = repo / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    data = _load(path)
    data["solver_runs"][0]["Ct_sim_primary"] += 1.0e-6
    _save(path, data)
    report = x47.audit_repo(repo)
    check = _checks(report)["S0-A1:post_warmup_mean"]
    assert check["status"] == "FAIL"
    assert check["severity"] == "blocking"
    assert report["summary"]["numerical_consistency"] is False


def test_tampered_raw_series_is_blocking(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    path = repo / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json"
    data = _load(path)
    data["ct_time_series"][600]["ct_cv"] += 1.0
    _save(path, data)
    report = x47.audit_repo(repo)
    assert _checks(report)["S0-A1:post_warmup_mean"]["status"] == "FAIL"
    assert report["summary"]["n_blocking_fail"] >= 1


def test_tampered_reference_is_blocking(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    path = repo / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    data = _load(path)
    data["solver_runs"][0]["CT_ref_S0"] *= 1.01
    _save(path, data)
    report = x47.audit_repo(repo)
    checks = _checks(report)
    assert checks["S0-A1:reference_ct"]["status"] == "FAIL"
    # The error is independently recomputed from force/speed/area, so changing
    # only the published reference must not silently change the error check.
    assert checks["S0-A1:error_pct"]["status"] == "PASS"
    assert checks["verdict_primary_rows"]["status"] == "FAIL"


def test_tampered_verdict_is_blocking(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    path = repo / "benchmarks/LBM-SUBOFF-BENCH/verdict.json"
    data = _load(path)
    data["criteria"]["M1_primary_anchor_error"]["per_anchor"][0]["CT_sim"] += 1.0e-6
    _save(path, data)
    report = x47.audit_repo(repo)
    check = _checks(report)["verdict_primary_rows"]
    assert check["status"] == "FAIL"
    assert check["evidence"]["mismatches"]


def test_missing_source_is_blocking(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    (repo / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json").unlink()
    report = x47.audit_repo(repo)
    check = _checks(report)["S0-A1:source_file"]
    assert check["status"] == "FAIL"
    assert check["severity"] == "blocking"


def test_nonfinite_series_is_blocking(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    path = repo / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json"
    data = _load(path)
    data["ct_time_series"][600]["ct_cv"] = math.nan
    _save(path, data)
    report = x47.audit_repo(repo)
    check = _checks(report)["S0-A1:series_integrity"]
    assert check["status"] == "FAIL"
    assert check["evidence"]["finite"] is False


def test_source_path_traversal_is_rejected(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    path = repo / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    data = _load(path)
    data["solver_runs"][0]["source_file"] = "../outside.json"
    _save(path, data)
    report = x47.audit_repo(repo)
    assert _checks(report)["S0-A1:source_file"]["status"] == "FAIL"


def test_warmup_findings_clear_when_provenance_is_consistent(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    results_path = repo / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    results = _load(results_path)
    for row in results["solver_runs"]:
        row["warmup_steps"] = 600
    _save(results_path, results)
    for raw_path in (repo / "benchmarks/LBM-SUBOFF-BENCH/solver_runs").glob("*.json"):
        raw = _load(raw_path)
        raw["benchmark_meta"]["warmup_steps"] = 600
        _save(raw_path, raw)
    report = x47.audit_repo(repo)
    assert not any(key.endswith(":warmup_provenance") for key in _findings(report))


def test_runner_metadata_findings_clear_when_label_is_corrected(tmp_path: Path) -> None:
    repo = _copy_bench(tmp_path)
    path = repo / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    data = _load(path)
    for row in data["solver_runs"]:
        row["averaging_window"]["runner_mean_covers"] = "trailing stationarity window"
    _save(path, data)
    report = x47.audit_repo(repo)
    assert not any(key.endswith(":runner_window_metadata") for key in _findings(report))


def test_check_mode_and_markdown_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _copy_bench(tmp_path)
    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"
    rc = x47.main(
        [
            "--repo",
            str(repo),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--generated-utc",
            "2026-12-29T00:00:00Z",
            "--check",
        ]
    )
    assert rc == 1
    assert out_json.is_file() and out_md.is_file()
    text = out_md.read_text(encoding="utf-8")
    assert "warmup_provenance" in text
    assert "runner_window_metadata" in text
    assert "数值一致性 **True**" in text
    capsys.readouterr()


def test_audit_is_deterministic_for_fixed_timestamp() -> None:
    first = x47.audit_repo(ROOT, "2026-12-29T00:00:00Z")
    second = x47.audit_repo(ROOT, "2026-12-29T00:00:00Z")
    assert first == second
