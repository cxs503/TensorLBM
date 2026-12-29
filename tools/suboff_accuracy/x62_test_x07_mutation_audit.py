"""Tests for the X62 adversarial audit of the X07 throughput ledger."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools/suboff_accuracy/x62_x07_mutation_audit.py"

SPEC = importlib.util.spec_from_file_location("x62_under_test", TOOL)
x62 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(x62)

SILENT_IDS = {
    "source_b1",
    "source_b0",
    "source_fast1",
    "source_ad",
    "source_gpu120",
    "source_gpu90",
    "source_tournament",
    "source_slow_both",
    "basis_b1",
    "basis_fast1",
    "basis_gpu120",
    "basis_gpu90",
    "procs_b1",
    "procs_b0",
    "batch_b1",
    "batch_b0",
    "cells_b1",
    "config_fast1",
}


@pytest.fixture(scope="module")
def x07():
    return x62._load_x07(REPO)


@pytest.fixture(scope="module")
def manifest():
    return x62.capture_manifest(REPO)


@pytest.fixture(scope="module")
def baseline_signature(x07):
    return x62._signature(x07.build_report(REPO)["summary"])


def _write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(x62._dump_json(manifest), encoding="utf-8")


def _copy_manifest_inputs(repo_root: Path, destination: Path, manifest: dict) -> Path:
    for entry in manifest["files"]:
        source = repo_root / entry["path"]
        target = destination / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    manifest_path = destination / x62.MANIFEST
    _write_manifest(manifest_path, manifest)
    return manifest_path


def _refresh_report_hashes(manifest: dict, repo_root: Path) -> None:
    report_path = repo_root / x62.X07_REPORT
    markdown_path = repo_root / x62.X07_MARKDOWN
    report = x62._load_json(report_path)
    manifest["x07_report"]["semantic_sha256"] = x62._semantic_hash(report)
    manifest["x07_report"]["raw_sha256"] = x62._sha256(report_path)
    manifest["x07_markdown"]["sha256"] = x62._sha256(markdown_path)
    for entry in manifest["files"]:
        if entry["path"] == x62.X07_REPORT:
            entry["sha256"] = x62._sha256(report_path)
            entry["bytes"] = report_path.stat().st_size
        elif entry["path"] == x62.X07_MARKDOWN:
            entry["sha256"] = x62._sha256(markdown_path)
            entry["bytes"] = markdown_path.stat().st_size


def test_mutation_catalogue_is_predeclared_and_unique():
    assert len(x62.MUTATIONS) == 24
    assert len({mutation["id"] for mutation in x62.MUTATIONS}) == 24
    assert SILENT_IDS == {mutation["id"] for mutation in x62.MUTATIONS[:18]}


def test_baseline_passes_independent_gate(tmp_path, manifest):
    manifest_path = _write_manifest_copy(tmp_path, manifest)
    result = x62.check(REPO, manifest_path)
    assert result["ok"], result["errors"]
    assert result["n_records"] == 9
    assert result["n_raw_checks"] == 18


def _write_manifest_copy(tmp_path: Path, manifest: dict) -> Path:
    path = tmp_path / "manifest.json"
    _write_manifest(path, manifest)
    return path


@pytest.mark.parametrize("mutation", x62.MUTATIONS, ids=lambda mutation: mutation["id"])
def test_predeclared_mutation_is_rejected_and_x07_outcome_matches(
    mutation, x07, manifest, baseline_signature
):
    result = x62._run_mutation(REPO, x07, mutation, baseline_signature, manifest)
    assert result["x62"]["rejected"], result
    assert result["x07"]["silent_accept"] == (mutation["id"] in SILENT_IDS), result


def test_pointer_resolver_distinguishes_root_and_empty_key():
    data = {"": 7, "a/b": {"~key": 11}}
    assert x62.resolve_pointer(data, "") is data
    assert x62.resolve_pointer(data, "/") == 7
    assert x62.resolve_pointer(data, "/a~1b/~0key") == 11
    with pytest.raises(ValueError):
        x62.resolve_pointer(data, "a/b")


def test_manifest_detects_input_tampering(tmp_path, manifest):
    _copy_manifest_inputs(REPO, tmp_path, manifest)
    analysis_path = tmp_path / x62.ANALYSIS
    analysis = x62._load_json(analysis_path)
    analysis["compute_budget"][0]["basis"] = "tampered"
    analysis_path.write_text(x62._dump_json(analysis), encoding="utf-8")
    result = x62.check(tmp_path, tmp_path / x62.MANIFEST)
    assert not result["ok"]
    assert any("input hash mismatch" in error for error in result["errors"])


def test_report_semantic_tampering_is_rejected(tmp_path, manifest):
    _copy_manifest_inputs(REPO, tmp_path, manifest)
    report_path = tmp_path / x62.X07_REPORT
    report = x62._load_json(report_path)
    report["summary"]["n_records"] = 10
    report_path.write_text(x62._dump_json(report), encoding="utf-8")
    result = x62.check(tmp_path, tmp_path / x62.MANIFEST)
    assert not result["ok"]
    assert any("input hash mismatch" in error or "semantic hash mismatch" in error for error in result["errors"])


def test_markdown_tampering_is_rejected(tmp_path, manifest):
    _copy_manifest_inputs(REPO, tmp_path, manifest)
    markdown_path = tmp_path / x62.X07_MARKDOWN
    markdown_path.write_text(markdown_path.read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")
    result = x62.check(tmp_path, tmp_path / x62.MANIFEST)
    assert not result["ok"]
    assert any("input hash mismatch" in error or "markdown hash mismatch" in error for error in result["errors"])


def test_independent_scaling_check_rejects_modified_efficiency(tmp_path, manifest):
    manifest = copy.deepcopy(manifest)
    _copy_manifest_inputs(REPO, tmp_path, manifest)
    report_path = tmp_path / x62.X07_REPORT
    report = x62._load_json(report_path)
    report["scaling_groups"][0]["efficiency"] *= 1.01
    report_path.write_text(x62._dump_json(report), encoding="utf-8")
    _refresh_report_hashes(manifest, tmp_path)
    _write_manifest(tmp_path / x62.MANIFEST, manifest)
    result = x62.check(tmp_path, tmp_path / x62.MANIFEST)
    assert not result["ok"]
    assert any("scaling efficiency mismatch" in error for error in result["errors"])


def test_independent_binding_check_rejects_source_relabel(tmp_path, manifest):
    manifest = copy.deepcopy(manifest)
    _copy_manifest_inputs(REPO, tmp_path, manifest)
    report_path = tmp_path / x62.X07_REPORT
    report = x62._load_json(report_path)
    report["records"][0]["source"] = x62.GPU_L90
    report_path.write_text(x62._dump_json(report), encoding="utf-8")
    _refresh_report_hashes(manifest, tmp_path)
    _write_manifest(tmp_path / x62.MANIFEST, manifest)
    result = x62.check(tmp_path, tmp_path / x62.MANIFEST)
    assert not result["ok"]
    assert any("source" in error for error in result["errors"])


def test_independent_summary_check_rejects_count_change(tmp_path, manifest):
    manifest = copy.deepcopy(manifest)
    _copy_manifest_inputs(REPO, tmp_path, manifest)
    report_path = tmp_path / x62.X07_REPORT
    report = x62._load_json(report_path)
    report["summary"]["n_raw_failed"] = 0
    report_path.write_text(x62._dump_json(report), encoding="utf-8")
    _refresh_report_hashes(manifest, tmp_path)
    _write_manifest(tmp_path / x62.MANIFEST, manifest)
    result = x62.check(tmp_path, tmp_path / x62.MANIFEST)
    assert not result["ok"]
    assert any("summary.n_raw_failed mismatch" in error for error in result["errors"])


def test_manifest_rejects_unsafe_path(tmp_path, manifest):
    tampered = copy.deepcopy(manifest)
    tampered["files"][0]["path"] = "../outside.json"
    path = tmp_path / "manifest.json"
    _write_manifest(path, tampered)
    result = x62.check(REPO, path)
    assert not result["ok"]
    assert any("unsafe manifest path" in error for error in result["errors"])


def test_cli_check_round_trip(tmp_path, manifest):
    manifest_path = _write_manifest_copy(tmp_path, manifest)
    completed = __import__("subprocess").run(
        [
            __import__("sys").executable,
            str(TOOL),
            "check",
            "--repo-root",
            str(REPO),
            "--manifest",
            str(manifest_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["ok"] is True
