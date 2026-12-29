from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "t08_cpu_gemm_micro_history" / "theme_siteadapt_t08_micro.py"
AUDIT_SCRIPT = ROOT / "tools" / "theme_siteadapt_1229_1733_34_t08_audit.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCHMARK_MODULE = _load_module("theme_siteadapt_t08_micro_for_audit_tests", BENCHMARK)
AUDIT = _load_module("theme_siteadapt_1229_1733_34_t08_audit", AUDIT_SCRIPT)


@pytest.fixture(scope="module")
def baseline() -> dict[str, object]:
    return BENCHMARK_MODULE.run_benchmark(
        threads=1,
        repeats=3,
        warmup=1,
        seed=BENCHMARK_MODULE.DEFAULT_SEED,
        git_sha="a" * 40,
        max_duration_s=10.0,
    )


def test_baseline_passes_and_all_relationships_are_recomputed(baseline):
    result = AUDIT.audit_report(baseline)
    assert result["overall"] == "PASS"
    assert result["baseline"]["status"] == "PASS"
    assert result["baseline"]["metrics"]["row_count"] == 18
    assert result["baseline"]["metrics"]["available_count"] >= 12
    assert result["baseline"]["metrics"]["recomputed_value_count"] >= 36
    assert result["baseline"]["metrics"]["max_recompute_relative_error"] <= 1e-12
    assert result["mutation_summary"] == {"total": 23, "caught": 23, "survived": 0}


def test_expected_matrix_is_exact_and_unique():
    rows = AUDIT._expected_matrix()
    keys = [(row["precision"], tuple(row["shape"]), row["route"]) for row in rows]
    assert len(rows) == 18
    assert len(set(keys)) == 18
    assert sum(row["precision"] == "fp64" for row in rows) == 9
    assert sum(row["precision"] == "bf16_fp32_accum" for row in rows) == 9


def test_mutation_catalogue_is_predeclared_and_unique():
    names = [mutation[0] for mutation in AUDIT.MUTATIONS]
    assert len(names) == len(set(names)) == 23
    assert sum(mutation[3] == "FAIL" for mutation in AUDIT.MUTATIONS) == 2
    assert sum(mutation[3] == "INVALID" for mutation in AUDIT.MUTATIONS) == 21


@pytest.mark.parametrize(
    "name,description,mutator,expected_status",
    AUDIT.MUTATIONS,
    ids=[mutation[0] for mutation in AUDIT.MUTATIONS],
)
def test_predeclared_single_point_mutations_are_caught(
    baseline, name, description, mutator, expected_status
):
    broken = copy.deepcopy(baseline)
    mutator(broken)
    result = AUDIT.audit_report(broken, run_mutations=False)
    assert result["baseline"]["status"] == expected_status, name
    if expected_status == "INVALID":
        assert result["baseline"]["error"], name
    else:
        summary = result["baseline"]["summary"]
        assert (
            summary["all_numerical_gates_passed"] is False
            or summary["duration_within_budget"] is False
        )


def test_report_hash_is_content_addressed(baseline):
    first = AUDIT.audit_report(baseline, run_mutations=False)
    broken = copy.deepcopy(baseline)
    AUDIT._mutate_gflops(broken)
    second = AUDIT.audit_report(broken, run_mutations=False)
    assert first["report_sha256"] != second["report_sha256"]
    assert len(first["report_sha256"]) == 64


def test_cli_valid_report_exits_zero_and_writes_json_and_markdown(baseline, tmp_path):
    report_path = tmp_path / "report.json"
    audit_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"
    report_path.write_text(json.dumps(baseline, allow_nan=False), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--report",
            str(report_path),
            "--out",
            str(audit_path),
            "--markdown",
            str(markdown_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(audit_path.read_text(encoding="utf-8"))
    assert result["overall"] == "PASS"
    assert result["mutation_summary"]["caught"] == 23
    assert "Caught 23/23" in markdown_path.read_text(encoding="utf-8")


def test_cli_tampered_report_exits_nonzero(baseline, tmp_path):
    broken = copy.deepcopy(baseline)
    AUDIT._mutate_gflops(broken)
    report_path = tmp_path / "broken.json"
    audit_path = tmp_path / "broken-audit.json"
    report_path.write_text(json.dumps(broken, allow_nan=False), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--report",
            str(report_path),
            "--out",
            str(audit_path),
        ],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 1
    result = json.loads(audit_path.read_text(encoding="utf-8"))
    assert result["overall"] == "FAIL"
    assert result["baseline"]["status"] == "INVALID"
    assert "gflops" in result["baseline"]["error"]
