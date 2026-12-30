from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x127_x113_adversarial_audit.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x127 = _load("x127_under_test", TOOL)


@pytest.fixture(scope="module")
def payload():
    return x127.run_audit(ROOT)


def test_case_catalogue_is_balanced_and_unique():
    assert len(x127.INVALID_CASES) == 9
    assert len(x127.HONEST_CASES) == 3
    assert len({case["id"] for case in x127.CASES}) == 12
    assert sum(case["category"] == "manifest_duplicate_key" for case in x127.INVALID_CASES) == 5


def test_strict_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(x127.DuplicateKeyError, match="a"):
        x127._load_json_strict(path)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_strict_loader_rejects_nonfinite_json(tmp_path, value):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + value + "}\n", encoding="utf-8")
    with pytest.raises(x127.NonFiniteJSONError):
        x127._load_json_strict(path)


def test_baseline_x113_is_independently_reproduced(payload):
    assert payload["baseline_x113"]["reproduced"] is True
    summary = payload["baseline_x113"]["summary"]
    assert summary["n_mutations"] == 12
    assert summary["n_x87_false_accept"] == 12
    assert summary["n_x113_rejected"] == 12
    assert summary["no_git_honest_control_passed"] is True


@pytest.mark.parametrize("case", x127.INVALID_CASES[:6], ids=lambda case: case["id"])
def test_invalid_case_is_target_false_accept_and_reference_reject(payload, case):
    result = next(item for item in payload["results"] if item["id"] == case["id"])
    assert result["x113_false_accept"] is True, result
    assert result["x127"]["ok"] is False, result
    assert result["x127"]["errors"], result


@pytest.mark.parametrize("case", x127.INVALID_CASES[6:], ids=lambda case: case["id"])
def test_invalid_control_is_rejected_by_both_gates(payload, case):
    result = next(item for item in payload["results"] if item["id"] == case["id"])
    assert result["x113_false_accept"] is False, result
    assert result["x113"]["ok"] is False, result
    assert result["x127"]["ok"] is False, result


@pytest.mark.parametrize("case", x127.HONEST_CASES, ids=lambda case: case["id"])
def test_honest_control_is_accepted_by_both_gates(payload, case):
    result = next(item for item in payload["results"] if item["id"] == case["id"])
    assert result["x113"]["ok"] is True, result
    assert result["x127"]["ok"] is True, result
    assert result["x113_false_reject"] is False
    assert result["x127_false_reject"] is False


def test_summary_matches_predeclared_thresholds(payload):
    summary = payload["summary"]
    assert summary["n_invalid_cases"] == 9
    assert summary["n_honest_controls"] == 3
    assert summary["n_x113_false_accept"] == 6
    assert summary["n_x113_correct_reject"] == 3
    assert summary["n_x113_false_reject"] == 0
    assert summary["n_x127_invalid_reject"] == 9
    assert summary["n_x127_honest_accept"] == 3
    assert summary["target_gate_pass"] is False
    assert summary["thresholds_passed"] is True


def test_timestamp_evidence_relabel_uses_default_cli(payload):
    result = next(item for item in payload["results"] if item["id"] == "timestamp_evidence_relabel")
    assert result["x113"]["mode"] == "cli_default_timestamp"
    assert result["x113"]["returncode"] == 0
    assert result["x113"]["ok"] is True
    assert any("explicit expectation" in error for error in result["x127"]["errors"])


def test_timestamp_report_only_is_correctly_rejected(payload):
    result = next(item for item in payload["results"] if item["id"] == "timestamp_report_only")
    assert result["x113"]["ok"] is False
    assert result["x113_false_accept"] is False
    assert result["x127"]["ok"] is False


def test_manifest_duplicate_cases_fail_at_strict_manifest_load(payload):
    results = [item for item in payload["results"] if item["category"] == "manifest_duplicate_key"]
    assert len(results) == 5
    for result in results:
        assert result["x127"]["n_independent_checks"] == 1
        assert any("strict manifest load" in error for error in result["x127"]["errors"])


def test_report_duplicate_control_is_rejected_by_both_gates(payload):
    result = next(item for item in payload["results"] if item["id"] == "report_duplicate_physical_validation")
    assert result["x113"]["ok"] is False
    assert result["x127"]["ok"] is False
    assert any("strict report load" in error for error in result["x127"]["errors"])


def test_markdown_control_is_rejected_by_both_gates(payload):
    result = next(item for item in payload["results"] if item["id"] == "markdown_false_pass_append")
    assert result["x113"]["ok"] is False
    assert result["x127"]["ok"] is False
    assert any("Markdown does not match" in error for error in result["x127"]["errors"])


def test_nested_no_git_honest_control_is_accepted(payload):
    result = next(item for item in payload["results"] if item["id"] == "nested_no_git_archive_null_commit")
    assert result["x113"]["ok"] is True
    assert result["x127"]["ok"] is True
    assert result["x113_false_reject"] is False


def test_reference_requires_explicit_timestamp(payload):
    result = next(item for item in payload["results"] if item["id"] == "baseline_source_repo")
    assert result["x127"]["ok"] is True
    strict = x127.validate_reference(ROOT, expected_generated_utc="")
    assert strict["ok"] is False
    assert any("explicit string" in error for error in strict["errors"])


def test_reference_rejects_wrong_timestamp(payload):
    strict = x127.validate_reference(ROOT, expected_generated_utc="2000-01-01T00:00:00+00:00")
    assert strict["ok"] is False
    assert any("explicit expectation" in error for error in strict["errors"])


def test_reference_rejects_nonnull_commit_in_no_git_archive(payload):
    base_manifest = x127._load_json(ROOT / x127.X62_MANIFEST)
    base_report = x127._load_json_strict(ROOT / x127.X07_REPORT)
    with x127._archive(ROOT, base_manifest) as archive:
        manifest, report, x62 = x127._prepare_archive(ROOT, archive, base_manifest)
        report_path = archive / x127.X07_REPORT
        report["source_commit"] = "a" * 40
        report_path.write_text(x127._dump_json(report), encoding="utf-8")
        x127._refresh_report_hashes(manifest, archive, report_path, report, x62)
        (archive / x127.X62_MANIFEST).write_text(x127._dump_json(manifest), encoding="utf-8")
        strict = x127.validate_reference(
            archive,
            expected_generated_utc=base_report["generated_utc"],
        )
    assert strict["ok"] is False
    assert any("no own Git root" in error for error in strict["errors"])


def test_duplicate_render_is_ambiguous_but_last_key_wins():
    report = {"physical_validation": False, "schema": "original"}
    rendered = x127._render_report_with_duplicate(report, "physical_validation", True)
    assert rendered.count('"physical_validation"') == 2
    assert json.loads(rendered) == report
    with pytest.raises(x127.DuplicateKeyError):
        json.loads(rendered, object_pairs_hook=x127._reject_duplicate_keys)


def test_markdown_render_is_deterministic(payload):
    first = x127.render_markdown(payload)
    second = x127.render_markdown(payload)
    assert first == second
    assert "6" in first
    assert "request changes" in first


def test_audit_has_no_remote_or_solver_work(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["resource"]["remote_node_hours"] == 0.0
    assert payload["resource"]["gpu_jobs"] == 0


def test_cli_check_returns_one_for_real_target_defect():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "check", "--repo-root", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["n_x113_false_accept"] == 6
    assert summary["target_gate_pass"] is False


def test_reviewed_artifact_hashes_are_present(payload):
    artifacts = payload["reviewed_artifacts"]
    assert set(artifacts) == {
        "x113_tool",
        "x87_tool",
        "x62_tool",
        "x07_tool",
        "x07_report",
        "x07_markdown",
        "x62_manifest",
        "x113_evidence",
    }
    for artifact in artifacts.values():
        assert len(artifact["sha256"]) == 64
        assert artifact["path"].startswith(("tools/", "docs/"))
        assert artifact["sha256"] == x127._sha256(ROOT / artifact["path"])
