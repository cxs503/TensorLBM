"""Contract tests for the committed evidence bundle of the cross-run regression gate."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO / "tools" / "theme_siteadapt_1229_1902_15_t08_regression_gate.py"
RUNNER_PATH = REPO / "tools" / "theme_siteadapt_1229_1902_15_t08_regression_evidence.py"
EVIDENCE = REPO / "docs" / "theme_siteadapt_1229_1902_15_t08_regression_gate"
ARCHIVE = REPO / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"


def _load_gate():
    spec = importlib.util.spec_from_file_location("t08_regression_gate_evidence_test", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


GATE = _load_gate()


def _read(name: str):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def test_replay_uses_the_case_owned_microbenchmark():
    spec = importlib.util.spec_from_file_location("t08_regression_evidence_test", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert runner.BENCHMARK_PATH.parent == REPO / "benchmarks" / "t08_cpu_gemm_micro_history"
    assert runner.BENCHMARK_PATH.is_file()


def test_committed_run_files_validate():
    runs = sorted(EVIDENCE.glob("fresh_run_*.json")) + sorted(EVIDENCE.glob("noise_run_*.json"))
    assert runs, "the evidence bundle must contain real benchmark runs"
    for path in runs:
        report = GATE.load_report(path)
        assert GATE.validate_report(report) == [], path.name
        assert GATE.side_self_check(report) == GATE.STATUS_PASS


def test_summary_contract():
    summary = _read("gate_summary.json")
    assert summary["thresholds"]["max_ratio"] == GATE.DEFAULT_MAX_RATIO
    assert summary["thresholds"]["min_delta_ns"] == GATE.DEFAULT_MIN_DELTA_NS
    assert summary["thresholds"]["require_disjoint"] is True
    pair_names = [entry["pair"] for entry in summary["pairs"]]
    assert pair_names[-1] == "run1_self"
    assert len(pair_names) == len(set(pair_names))
    battery = summary["mutation_battery"]
    assert battery["probe_count"] >= 20
    assert battery["caught_count"] == battery["probe_count"]
    assert battery["uncaught"] == []
    assert battery["crashes"] == []
    assert battery["status_mismatch"] == []
    factors = [row["factor"] for row in summary["sensitivity"]["rows"]]
    assert factors == sorted(factors)
    statuses = {row["status"] for row in summary["sensitivity"]["rows"]}
    assert statuses == {GATE.STATUS_PASS, GATE.STATUS_REGRESSION}
    for name, meta in summary["reports"].items():
        assert meta["validation_problems"] == [], name


def test_noise_matrix_contract():
    noise = _read("noise_matrix.json")
    runs = len(list(EVIDENCE.glob("fresh_run_*.json"))) + len(
        list(EVIDENCE.glob("noise_run_*.json"))
    )
    assert noise["fresh_run_count"] == runs
    assert noise["ordered_pair_count"] == runs * (runs - 1)
    assert sum(noise["status_counts"].values()) == noise["ordered_pair_count"]
    assert len(noise["flagged_pairs"]) == noise["status_counts"].get(GATE.STATUS_REGRESSION, 0)
    reference = GATE.load_report(next(EVIDENCE.glob("fresh_run_*.json")))
    available = {
        f"{row['precision']}{row['shape']}/{row['route']}"
        for row in reference["rows"]
        if row["available"]
    }
    assert set(noise["route_spread"]) == available
    for label, spread in noise["route_spread"].items():
        assert spread["pair_count"] == noise["ordered_pair_count"], label
        assert spread["min_ratio"] <= spread["median_ratio"] <= spread["max_ratio"]
    sweep = {row["max_ratio"]: row for row in noise["threshold_sweep"]["rows"]}
    assert sweep[GATE.DEFAULT_MAX_RATIO]["flagged_pairs"] == len(noise["flagged_pairs"])


def test_report_and_pytest_evidence_exist():
    report = (EVIDENCE / "REPORT.md").read_text(encoding="utf-8")
    assert str(GATE.DEFAULT_MAX_RATIO) in report
    assert "REGRESSED" in report
    log = (EVIDENCE / "pytest.txt").read_text(encoding="utf-8")
    assert "passed" in log


def test_skip_benchmark_recomputes_the_same_verdicts(tmp_path):
    for name in ("fresh_run_1.json", "fresh_run_2.json", "noise_run_1.json", "noise_run_2.json"):
        shutil.copy2(EVIDENCE / name, tmp_path / name)
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER_PATH),
            "--out",
            str(tmp_path),
            "--archive",
            str(ARCHIVE),
            "--runs",
            "2",
            "--noise-runs",
            "2",
            "--skip-benchmark",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((tmp_path / "gate_summary.json").read_text(encoding="utf-8"))
    noise = json.loads((tmp_path / "noise_matrix.json").read_text(encoding="utf-8"))
    assert noise["ordered_pair_count"] == 12
    assert [entry["pair"] for entry in summary["pairs"]] == [
        "archive_vs_run1",
        "archive_vs_run2",
        "run1_vs_run2",
        "run1_self",
    ]
    for entry in summary["pairs"]:
        assert entry["status"] in {
            GATE.STATUS_PASS,
            GATE.STATUS_REGRESSION,
            GATE.STATUS_INCOMPARABLE,
        }
    # the recomputation must not re-measure: the run files stay untouched
    for name in ("fresh_run_1.json", "noise_run_1.json"):
        assert (tmp_path / name).read_bytes() == (EVIDENCE / name).read_bytes()
