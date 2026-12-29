from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x113_x87_provenance_audit.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x113 = _load("x113_under_test", TOOL)


@pytest.fixture(scope="module")
def x62():
    return x113._load_module("x113_test_x62", ROOT / x113.X62_TOOL)


@pytest.fixture(scope="module")
def x87():
    return x113._load_module("x113_test_x87", ROOT / x113.X87_TOOL)


@pytest.fixture(scope="module")
def base_report():
    return x113._load_json_strict(ROOT / x113.X07_REPORT)


@pytest.fixture(scope="module")
def base_manifest():
    return x113._load_json(ROOT / x113.X62_MANIFEST)


def test_mutation_catalogue_is_predeclared_unique_and_balanced():
    assert len(x113.MUTATIONS) == 12
    assert len({mutation["id"] for mutation in x113.MUTATIONS}) == 12
    assert sum(mutation["target"] == "markdown" for mutation in x113.MUTATIONS) == 5
    assert sum(mutation["category"] == "timestamp" for mutation in x113.MUTATIONS) == 3
    assert sum(mutation["category"] == "duplicate_key" for mutation in x113.MUTATIONS) == 2
    assert sum(mutation["target"] == "archive_report" for mutation in x113.MUTATIONS) == 2


def test_baseline_x87_passes(x87):
    result = x87.validate(ROOT)
    assert result["ok"], result["errors"]
    assert result["n_differences"] == 0


def test_baseline_strict_gate_passes(base_report):
    result = x113.validate_strict(
        ROOT,
        expected_generated_utc=base_report["generated_utc"],
    )
    assert result["ok"], result["errors"]
    assert result["n_independent_checks"] >= 42


@pytest.mark.parametrize("mutation", x113.MUTATIONS, ids=lambda mutation: mutation["id"])
def test_predeclared_mutation_bypasses_x87_but_not_x113(
    mutation, x87, x62, base_report, base_manifest
):
    result = x113._run_mutation(
        ROOT,
        x87,
        x62,
        base_report,
        base_manifest,
        mutation,
    )
    assert result["x87"]["false_accept"], result
    assert result["x113"]["rejected"], result
    assert result["x113"]["errors"], result


def test_strict_json_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(x113.DuplicateKeyError, match="a"):
        x113._load_json_strict(path)


def test_duplicate_render_is_ambiguous_but_last_key_wins(base_report):
    rendered = x113._render_with_duplicate(base_report, "physical_validation", True)
    assert rendered.count('"physical_validation"') == 2
    assert json.loads(rendered)["physical_validation"] is False
    assert json.loads(rendered) == base_report


def test_strict_gate_requires_expected_timestamp(base_report):
    result = x113.validate_strict(ROOT, expected_generated_utc=None)
    assert not result["ok"]
    assert any("expected_generated_utc" in error for error in result["errors"])


def test_strict_gate_rejects_wrong_expected_timestamp(base_report):
    result = x113.validate_strict(
        ROOT,
        expected_generated_utc="2000-01-01T00:00:00+00:00",
    )
    assert not result["ok"]
    assert any("expected provenance timestamp" in error for error in result["errors"])


def test_no_git_honest_control_passes(x87, x62, base_report, base_manifest):
    result = x113._no_git_honest_control(
        ROOT,
        x87,
        x62,
        base_report,
        base_manifest,
    )
    assert result["passed"], result
    assert result["x87"]["ok"] is True
    assert result["x113"]["ok"] is True


def test_full_audit_meets_predeclared_thresholds():
    payload = x113.run_audit(ROOT)
    summary = payload["summary"]
    assert summary["n_mutations"] == 12
    assert summary["n_x87_false_accept"] == 12
    assert summary["n_x113_rejected"] == 12
    assert summary["no_git_honest_control_passed"] is True
    assert summary["thresholds_passed"] is True
    assert payload["resource"]["remote_node_hours"] == 0.0
    assert payload["resource"]["gpu_jobs"] == 0


def test_markdown_render_is_deterministic():
    payload = x113.run_audit(ROOT)
    first = x113.render_markdown(payload)
    second = x113.render_markdown(payload)
    assert first == second
    assert "12/12" in first
    assert "request changes" in first


def test_cli_check_round_trip():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "check", "--repo-root", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads(completed.stdout)
    assert result["ok"] is True
    assert result["n_independent_checks"] >= 42


def test_evidence_summary_matches_fresh_audit():
    saved = x113._load_json(ROOT / x113.AUDIT_JSON)
    fresh = x113.run_audit(ROOT)
    assert saved["summary"]["n_mutations"] == fresh["summary"]["n_mutations"] == 12
    assert saved["summary"]["n_x87_false_accept"] == fresh["summary"]["n_x87_false_accept"] == 12
    assert saved["summary"]["n_x113_rejected"] == fresh["summary"]["n_x113_rejected"] == 12
    assert saved["summary"]["thresholds_passed"] is True
    assert fresh["summary"]["thresholds_passed"] is True
