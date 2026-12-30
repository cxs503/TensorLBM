from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "benchmarks" / "theme_siteadapt_1230_0314_16_t12_contract.py"
TARGET_PATH = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"
BEFORE_PATH = ROOT / "docs" / "theme_siteadapt_1230_0314_16_t12_contract" / "before.json"
AUDIT_PATH = ROOT / "tools" / "theme-siteadapt-1229-2102-00_t12_thread_effect_audit.py"
SNAPSHOT_PATH = ROOT / "benchmarks" / "theme_siteadapt_1230_0314_16_t12_thread_scale_b52d0480de93.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROBE = _load("t12_contract_probe", PROBE_PATH)
TARGET = _load("t12_contract_target", TARGET_PATH)
AUDIT = _load("t12_thread_effect_audit", AUDIT_PATH)


def test_predeclared_invalid_catalogue_is_complete_and_unique() -> None:
    cases = PROBE._invalid_cases()
    assert len(cases) == 36
    assert len({name for name, _ in cases}) == 36


@pytest.mark.parametrize("name,kwargs", PROBE._invalid_cases(), ids=[row[0] for row in PROBE._invalid_cases()])
def test_invalid_configuration_fails_before_tempdir_or_worker(name: str, kwargs: dict) -> None:
    del name
    result = PROBE._probe_configuration(TARGET, kwargs)
    assert result["status"] == "early_value_error", result
    assert result["worker_calls"] == 0, result
    assert result["tempdir_calls"] == 0, result


@pytest.mark.parametrize("name,kwargs", PROBE._valid_cases(), ids=[row[0] for row in PROBE._valid_cases()])
def test_valid_configuration_reaches_worker_boundary(name: str, kwargs: dict) -> None:
    del name
    result = PROBE._probe_configuration(TARGET, kwargs)
    assert result["status"] == "worker_reached", result
    assert result["worker_calls"] == 1, result
    assert result["tempdir_calls"] == 1, result


def test_synthetic_valid_evidence_is_accepted() -> None:
    TARGET._validate_report(PROBE._valid_report())


@pytest.mark.parametrize(
    "name,mutate",
    PROBE._evidence_mutations(),
    ids=[row[0] for row in PROBE._evidence_mutations()],
)
def test_predeclared_evidence_mutation_is_rejected(name, mutate) -> None:
    del name
    report = PROBE._valid_report()
    mutate(report)
    with pytest.raises(ValueError):
        TARGET._validate_report(report)


def test_duplicate_thread_counts_cannot_alias_one_worker_artifact() -> None:
    result = PROBE._probe_duplicate_artifact(TARGET)
    assert result["status"] == "early_value_error", result
    assert result["worker_output_basenames"] == [], result
    assert result["same_output_basename"] is False, result
    assert result["duplicate_rows"] is False, result
    assert result["identical_samples"] is False, result


def test_committed_before_evidence_binds_the_reproduced_defect() -> None:
    report = json.loads(BEFORE_PATH.read_text(encoding="utf-8"))
    assert report["mode"] == "before"
    assert report["summary"] == {
        "duplicate_artifact_status": "returned",
        "evidence_accepted": 19,
        "evidence_crashed": 0,
        "evidence_rejected": 1,
        "evidence_total": 20,
        "invalid_early_other": 2,
        "invalid_early_value_error": 8,
        "invalid_total": 36,
        "invalid_worker_reached": 26,
        "valid_total": 10,
        "valid_worker_reached": 10,
    }
    duplicate = report["duplicate_artifact"]
    assert duplicate["worker_output_basenames"] == ["t1.json", "t1.json"]
    assert duplicate["same_output_basename"] is True
    assert duplicate["duplicate_rows"] is True
    assert duplicate["identical_samples"] is True


def test_after_probe_summary_matches_predeclared_acceptance() -> None:
    report = PROBE.run_probe("after")
    assert report["summary"] == {
        "duplicate_artifact_status": "early_value_error",
        "evidence_accepted": 0,
        "evidence_crashed": 0,
        "evidence_rejected": 20,
        "evidence_total": 20,
        "invalid_early_other": 0,
        "invalid_early_value_error": 36,
        "invalid_total": 36,
        "invalid_worker_reached": 0,
        "valid_total": 10,
        "valid_worker_reached": 10,
    }
    PROBE.check_report(report)


def test_check_rejects_tampered_summary() -> None:
    report = PROBE.run_probe("after")
    report["summary"]["invalid_early_value_error"] = 35
    with pytest.raises(ValueError, match="summary"):
        PROBE.check_report(report)


def test_check_rejects_tampered_source_identity() -> None:
    report = PROBE.run_probe("after")
    report["sources"]["target_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source hashes"):
        PROBE.check_report(report)


def test_check_rejects_tampered_configuration_outcome() -> None:
    report = PROBE.run_probe("after")
    report["invalid"][0]["status"] = "worker_reached"
    with pytest.raises(ValueError, match="configuration outcomes"):
        PROBE.check_report(report)


def test_cli_check_reproduces_after_evidence(tmp_path: Path) -> None:
    evidence = tmp_path / "after.json"
    evidence.write_text(json.dumps(PROBE.run_probe("after"), allow_nan=False), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(evidence)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["check"] == "PASS"
    assert payload["summary"]["invalid_early_value_error"] == 36
    assert payload["summary"]["evidence_rejected"] == 20


def test_zero_best_median_is_rejected_without_division_by_zero() -> None:
    report = PROBE._valid_report()
    for section in ("gemm", "step"):
        for row in report[section][0]["rows"]:
            row["median_ms"] = 0.0
            row["min_ms"] = 0.0
            row["max_ms"] = 0.0
            row["samples_ms"] = [0.0, 0.0, 0.0]
        report[section][0]["recommended"].update(
            {
                "recommended_threads": 1,
                "best_median_ms": 0.0,
                "full_core_threads": 2,
                "full_core_median_ms": 0.0,
                "full_core_penalty_ratio": 1.0,
            }
        )
    with pytest.raises(ValueError, match="best median must be positive"):
        TARGET._validate_report(report)


def test_probe_does_not_mutate_shared_valid_report() -> None:
    report = PROBE._valid_report()
    before = copy.deepcopy(report)
    TARGET._validate_report(report)
    assert report == before


def test_historical_benchmark_digest_accepts_exact_snapshot() -> None:
    expected = PROBE._sha256(SNAPSHOT_PATH)
    assert expected == "b52d0480de932545b6bd01ee3c6a4f4492fa46fd803cf83fa31b1a9a5ba878a9"
    assert AUDIT._benchmark_digest_matches(expected) is True


def test_current_benchmark_digest_remains_accepted() -> None:
    assert AUDIT._benchmark_digest_matches(PROBE._sha256(TARGET_PATH)) is True


def test_unknown_benchmark_digest_is_rejected() -> None:
    assert AUDIT._benchmark_digest_matches("0" * 64) is False
