from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x87_x62_report_audit.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x87 = _load("x87_under_test", TOOL)


@pytest.fixture(scope="module")
def x62():
    return x87._load_x62(ROOT)


@pytest.fixture(scope="module")
def base_report():
    return json.loads((ROOT / x87.X07_REPORT).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def base_manifest(x62):
    return x62.capture_manifest(ROOT)


def test_mutation_catalogue_is_predeclared_and_unique():
    assert len(x87.MUTATIONS) == 26
    assert len({mutation["id"] for mutation in x87.MUTATIONS}) == 26
    assert x87.MIN_X62_FALSE_ACCEPT == 12
    assert all(mutation["path"] and mutation["category"] for mutation in x87.MUTATIONS)


def test_baseline_passes_strict_gate():
    result = x87.validate(ROOT)
    assert result["ok"], result["errors"]
    assert result["n_differences"] == 0
    assert result["n_independent_checks"] >= 38


@pytest.mark.parametrize("mutation", x87.MUTATIONS, ids=lambda mutation: mutation["id"])
def test_predeclared_report_mutation_bypasses_x62_but_not_x87(
    mutation, x62, base_report, base_manifest
):
    result = x87._run_mutation(ROOT, x62, base_report, base_manifest, mutation)
    assert result["x62"]["false_accept"], result
    assert result["x87"]["rejected"], result
    assert result["x87"]["n_differences"] >= 1 or result["x87"]["first_error"], result


def test_diff_distinguishes_extra_missing_type_and_value():
    expected = {"a": 1, "b": [2], "c": {"d": 4}}
    actual = {"a": 2, "b": [2, 3], "c": {"d": "4"}, "extra": True}
    differences = x87._diff(expected, actual)
    assert any("/a:" in difference for difference in differences)
    assert any("/b: length" in difference for difference in differences)
    assert any("/c/d: type" in difference for difference in differences)
    assert any("/extra: unexpected" in difference for difference in differences)
    assert any("/missing: missing" in difference for difference in x87._diff({"missing": 1}, {}))


def test_timestamp_validation_requires_timezone():
    assert x87._valid_timestamp("2026-12-29T19:00:00+00:00")
    assert x87._valid_timestamp("2026-12-29T19:00:00Z")
    assert not x87._valid_timestamp("2026-12-29T19:00:00")
    assert not x87._valid_timestamp("not-a-timestamp")
    assert not x87._valid_timestamp(None)


def test_comparable_report_drops_only_unguessable_commit_without_git():
    report = {"generated_utc": "t", "source_commit": "a" * 40, "value": 1}
    comparable = x87._comparable_report(report, None)
    assert "generated_utc" not in comparable
    assert "source_commit" not in comparable
    assert comparable == {"value": 1}
    assert x87._comparable_report(report, "b" * 40)["source_commit"] == "a" * 40


def test_strict_gate_rejects_invalid_commit_format(tmp_path, x62, base_report, base_manifest):
    mutated = copy.deepcopy(base_report)
    mutated["source_commit"] = "not-a-commit"
    report_path = tmp_path / "report.json"
    manifest_path = tmp_path / "manifest.json"
    report_path.write_text(x87._dump_json(mutated), encoding="utf-8")
    manifest = copy.deepcopy(base_manifest)
    manifest["x07_report"]["raw_sha256"] = x87._sha256(report_path)
    manifest["x07_report"]["semantic_sha256"] = x62._semantic_hash(mutated)
    manifest_path.write_text(x87._dump_json(manifest), encoding="utf-8")
    result = x87.validate(ROOT, manifest_path, report_path, ROOT / x87.X07_MARKDOWN)
    assert not result["ok"]
    assert any("source_commit" in error for error in result["errors"])


def test_cli_check_round_trip():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "check", "--repo-root", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["ok"] is True


def test_full_audit_meets_predeclared_thresholds():
    payload = x87.run_audit(ROOT)
    summary = payload["summary"]
    assert summary["n_mutations"] == 26
    assert summary["n_x62_false_accept"] >= 12
    assert summary["n_x87_rejected"] == 26
    assert summary["thresholds_passed"] is True
    assert payload["baseline"]["x62"]["ok"] is True
    assert payload["baseline"]["x87"]["ok"] is True
    assert payload["resource"]["remote_node_hours"] == 0.0
    assert payload["resource"]["gpu_jobs"] == 0
