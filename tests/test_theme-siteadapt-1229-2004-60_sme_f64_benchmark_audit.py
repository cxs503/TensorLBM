from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.py"
SPEC = importlib.util.spec_from_file_location("sme_f64_benchmark_audit", MODULE_PATH)
assert SPEC and SPEC.loader
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _load(name: str) -> dict:
    return json.loads((ROOT / "docs" / "evidence" / "gemm_sme" / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def micro_report() -> dict:
    return _load("microbenchmark.json")


@pytest.fixture(scope="module")
def app_report() -> dict:
    return _load("application.json")


@pytest.fixture(scope="module")
def fresh_smoke_metrics() -> dict:
    return AUDIT._fresh_smoke_metrics()


def test_real_micro_report_passes(micro_report: dict) -> None:
    metrics = AUDIT.validate_report(micro_report, expected_mode="micro")
    assert metrics["micro"]["blocks"] == 3
    assert metrics["micro"]["rows"] == 72
    assert metrics["micro"]["available_rows"] == 72
    assert metrics["micro"]["threads"] == [1, 8, 256]
    assert metrics["micro"]["max_relative_error"] <= AUDIT.MAX_RELATIVE_ERROR


def test_real_application_report_passes(app_report: dict) -> None:
    metrics = AUDIT.validate_report(app_report, expected_mode="app")
    assert metrics["app"]["arms"] == 2
    assert metrics["app"]["native_calls_on"] == 1344
    assert metrics["app"]["fallback_calls_on"] == 0
    assert metrics["app"]["speedup_max"] == pytest.approx(0.6918320484222169, rel=0.0, abs=1e-15)


def test_fresh_container_micro_smoke_passes(fresh_smoke_metrics: dict) -> None:
    assert fresh_smoke_metrics["mode"] == "micro"
    assert fresh_smoke_metrics["micro"]["rows"] == 12
    assert fresh_smoke_metrics["micro"]["available_rows"] >= 6
    assert fresh_smoke_metrics["micro"]["max_relative_error"] <= AUDIT.MAX_RELATIVE_ERROR


@pytest.mark.parametrize("mutation", AUDIT.MICRO_MUTATIONS, ids=lambda mutation: mutation.name)
def test_micro_mutations_are_rejected(micro_report: dict, mutation: AUDIT.Mutation) -> None:
    broken = copy.deepcopy(micro_report)
    mutation.apply(broken)
    with pytest.raises(ValueError):
        AUDIT.validate_report(broken)


@pytest.mark.parametrize("mutation", AUDIT.APP_MUTATIONS, ids=lambda mutation: mutation.name)
def test_application_mutations_are_rejected(app_report: dict, mutation: AUDIT.Mutation) -> None:
    broken = copy.deepcopy(app_report)
    mutation.apply(broken)
    with pytest.raises(ValueError):
        AUDIT.validate_report(broken)


def test_non_object_report_is_rejected() -> None:
    with pytest.raises(ValueError, match="report must be an object"):
        AUDIT.validate_report([])


def test_unexpected_top_level_field_is_rejected(micro_report: dict) -> None:
    broken = copy.deepcopy(micro_report)
    broken["unexpected"] = True
    with pytest.raises(ValueError, match="top-level"):
        AUDIT.validate_report(broken)


def test_mutation_runner_reports_false_accepts_without_crashing(micro_report: dict) -> None:
    result = AUDIT._run_mutations(micro_report, AUDIT.MICRO_MUTATIONS)
    assert result["total"] == len(AUDIT.MICRO_MUTATIONS)
    assert result["rejected"] == result["total"]
    assert result["false_accepts"] == []
    assert result["crashes"] == []
    assert result["harness_errors"] == []


def test_cli_writes_deterministic_json_and_markdown(tmp_path: Path, micro_report: dict) -> None:
    source = tmp_path / "micro.json"
    source.write_text(json.dumps(micro_report), encoding="utf-8")
    out1 = tmp_path / "one.json"
    out2 = tmp_path / "two.json"
    assert AUDIT.main(["--input", str(source), "--out", str(out1), "--no-mutations"]) == 0
    assert AUDIT.main(["--input", str(source), "--out", str(out2), "--no-mutations"]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    assert out1.with_suffix(".md").read_bytes() == out2.with_suffix(".md").read_bytes()
    evidence = json.loads(out1.read_text(encoding="utf-8"))
    assert evidence["summary"]["status"] == "PASS"
    assert evidence["sources"][0]["metrics"]["micro"]["rows"] == 72


def test_cli_mutation_gate_passes_real_micro_report(tmp_path: Path, micro_report: dict) -> None:
    source = tmp_path / "micro.json"
    source.write_text(json.dumps(micro_report), encoding="utf-8")
    out = tmp_path / "audit.json"
    assert AUDIT.main(["--input", str(source), "--out", str(out)]) == 0
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert evidence["summary"]["rejected"] == len(AUDIT.MICRO_MUTATIONS)
    assert evidence["summary"]["false_accepts"] == 0
    assert evidence["summary"]["crashes"] == 0
