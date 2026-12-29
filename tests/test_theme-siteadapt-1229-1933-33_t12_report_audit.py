from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "tools" / "theme-siteadapt-1229-1933-33_t12_report_audit.py"
REPORT_PATH = ROOT / "docs" / "theme-siteadapt-1229-1933-33_t12_real_report.json"
EVIDENCE_PATH = ROOT / "docs" / "theme-siteadapt-1229-1933-33_t12_audit.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _load_module("theme_siteadapt_1229_1933_33_t12_report_audit", AUDIT_SCRIPT)


@pytest.fixture(scope="module")
def baseline() -> dict[str, object]:
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def test_real_report_passes_with_independent_recomputation(baseline):
    result = AUDIT.audit_report(baseline, run_mutations=False)
    assert result["overall"] == "PASS"
    assert result["baseline"]["status"] == "PASS"
    metrics = result["baseline"]["metrics"]
    assert metrics == {
        "workload_count": 4,
        "row_count": 8,
        "sample_count": 24,
        "recomputed_value_count": 44,
        "max_recompute_relative_error": 0.0,
        "minimum_duration_s": 0.39989639818668365,
    }


def test_mutation_catalogue_is_predeclared_unique_and_quantified():
    names = [mutation[0] for mutation in AUDIT.MUTATIONS]
    assert len(names) == len(set(names)) == 50
    assert sum(mutation[3] for mutation in AUDIT.MUTATIONS) == 43
    assert sum(not mutation[3] for mutation in AUDIT.MUTATIONS) == 7


@pytest.mark.parametrize(
    "name,description,mutator,legacy_expected",
    AUDIT.MUTATIONS,
    ids=[mutation[0] for mutation in AUDIT.MUTATIONS],
)
def test_every_predeclared_mutation_is_rejected(
    baseline, name, description, mutator, legacy_expected
):
    broken = copy.deepcopy(baseline)
    mutator(broken)
    result = AUDIT.audit_report(broken, run_mutations=False)
    assert result["baseline"]["status"] == "INVALID", name
    assert result["overall"] == "FAIL", name


def test_full_mutation_run_catches_all_without_crashes(baseline):
    result = AUDIT.audit_report(baseline, run_mutations=True)
    assert result["mutation_summary"] == {
        "total": 50,
        "caught": 50,
        "survived": 0,
        "crashes": 0,
    }
    assert result["overall"] == "PASS"


def test_committed_legacy_probe_evidence_is_exact():
    evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    assert evidence["overall"] == "PASS"
    assert evidence["mutation_summary"]["caught"] == 50
    assert evidence["legacy_probe"]["false_pass_count"] == 43
    assert evidence["legacy_probe"]["expected_false_pass_count"] == 43
    assert evidence["legacy_probe"]["mismatch_count"] == 0
    assert len(evidence["legacy_probe"]["source_sha256"]) == 64


def test_report_hash_is_content_addressed(baseline):
    first = AUDIT.audit_report(baseline, run_mutations=False)
    broken = copy.deepcopy(baseline)
    AUDIT._mutate_best_median(broken)
    second = AUDIT.audit_report(broken, run_mutations=False)
    assert first["report_sha256"] != second["report_sha256"]
    assert len(first["report_sha256"]) == 64


def test_strict_json_loader_rejects_nan(tmp_path):
    path = tmp_path / "nan.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(AUDIT.ContractError, match="non-finite"):
        AUDIT.load_report(path)


def test_strict_json_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"value": 1, "value": 2}', encoding="utf-8")
    with pytest.raises(AUDIT.ContractError, match="duplicate JSON key"):
        AUDIT.load_report(path)


def test_strict_json_loader_accepts_valid_json(tmp_path):
    path = tmp_path / "valid.json"
    path.write_text('{"value": 1}', encoding="utf-8")
    assert AUDIT.load_report(path) == {"value": 1}


def test_extra_top_level_key_is_rejected(baseline):
    broken = copy.deepcopy(baseline)
    broken["extra"] = True
    with pytest.raises(AUDIT.ContractError, match="unexpected keys"):
        AUDIT.validate_report(broken)


def test_missing_workload_is_rejected(baseline):
    broken = copy.deepcopy(baseline)
    broken["gemm"].pop()
    with pytest.raises(AUDIT.ContractError, match="exactly 2 workloads"):
        AUDIT.validate_report(broken)


def test_thread_set_substitution_is_rejected(baseline):
    broken = copy.deepcopy(baseline)
    broken["gemm"][0]["rows"][0]["threads"] = 999
    with pytest.raises(AUDIT.ContractError, match="one of report.threads"):
        AUDIT.validate_report(broken)


def test_zero_timing_is_rejected(baseline):
    broken = copy.deepcopy(baseline)
    AUDIT._mutate_zero_timing(broken)
    with pytest.raises(AUDIT.ContractError, match="finite positive"):
        AUDIT.validate_report(broken)


def test_cli_valid_report_exits_zero_and_writes_json_and_markdown(baseline, tmp_path):
    report_path = tmp_path / "report.json"
    audit_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"
    report_path.write_text(json.dumps(baseline, allow_nan=False), encoding="utf-8")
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
            "--no-mutations",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(audit_path.read_text(encoding="utf-8"))
    assert result["overall"] == "PASS"
    assert result["mutation_summary"]["total"] == 0
    assert "Baseline: **PASS**" in markdown_path.read_text(encoding="utf-8")


def test_cli_tampered_report_exits_nonzero(baseline, tmp_path):
    broken = copy.deepcopy(baseline)
    AUDIT._mutate_best_median(broken)
    report_path = tmp_path / "broken.json"
    audit_path = tmp_path / "audit.json"
    report_path.write_text(json.dumps(broken, allow_nan=False), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--report",
            str(report_path),
            "--out",
            str(audit_path),
            "--no-mutations",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 1
    result = json.loads(audit_path.read_text(encoding="utf-8"))
    assert result["overall"] == "FAIL"
    assert result["baseline"]["status"] == "INVALID"


def test_markdown_renders_mutation_summary(baseline):
    result = AUDIT.audit_report(baseline, run_mutations=True)
    markdown = AUDIT._render_markdown(result)
    assert "Mutations caught: **50/50**" in markdown
    assert "Legacy false passes: **0**" in markdown
    assert "does not establish" in markdown
