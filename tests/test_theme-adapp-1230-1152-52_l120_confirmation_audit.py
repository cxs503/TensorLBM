"""Regression tests for the X183 L=120 confirmation-window selector audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools/theme-adapp-1230-1152-52_l120_confirmation_audit.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("x183_l120_confirmation_audit", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()


@pytest.fixture(scope="module")
def expected():
    return mod.recompute(REPO_ROOT)


@pytest.fixture(scope="module")
def original():
    return mod._load_json(REPO_ROOT / mod.AUDITED_RESULTS)


@pytest.fixture(scope="module")
def corrected(expected):
    return mod.build_corrected_results(REPO_ROOT, expected)


@pytest.fixture(scope="module")
def old_module():
    return mod._load_audited_module(REPO_ROOT)


def test_raw_record_count(expected):
    assert len(expected["records"]) == 20


def test_group_count(expected):
    assert len(expected["analysis"]) == 15


def test_rss_point_count(expected):
    assert sum(len(row["corrected_rss_grid"]) for row in expected["analysis"]) == 210


def test_recompute_matches_archived_groups(original, expected):
    ok, max_rel, mismatches = mod.compare_groups(original["groups"], expected["analysis"])
    assert ok, mismatches
    assert max_rel <= 1.0e-12


def test_cross_validation_recompute(expected):
    verdict = mod.cross_validate(REPO_ROOT, expected["analysis"])
    assert verdict["pass"] is True
    assert verdict["n_checked"] == 45
    assert verdict["max_relative_difference"] <= 1.0e-12


def test_original_old_checker_pass(original, old_module):
    assert old_module.check_results(original)["pass"] is True


def test_original_strict_checker_rejects(original, expected):
    verdict = mod.check_results(original, REPO_ROOT, expected)
    assert verdict["pass"] is False
    assert verdict["checks"]["selection_rule"] is False
    assert verdict["checks"]["recommendation_recompute"] is False


def test_three_false_recommendations(original, expected):
    rows = []
    for cap_row in original["corrected_recommendation"]["caps"]:
        cap = float(cap_row["cap_gib_per_rank"])
        selected = next(
            row for row in expected["analysis"] if row["key"] == cap_row["cheapest_path"]
        )
        rows.append(selected["max_feasible_window"][str(cap)])
    assert rows == [2, 4, 4]
    assert all(value < mod.MIN_CONFIRMATION_WINDOW for value in rows)


def test_no_confirmation_feasible_groups(expected):
    for cap in mod.MEMORY_CAPS_GIB:
        eligible = [
            row
            for row in expected["analysis"]
            if (row["max_feasible_window"][str(cap)] or 0) >= mod.MIN_CONFIRMATION_WINDOW
        ]
        assert eligible == []


def test_corrected_all_null(corrected):
    rows = corrected["corrected_recommendation"]["caps"]
    assert len(rows) == 3
    for row in rows:
        assert row["cheapest_path"] is None
        assert row["cheapest_form"] is None
        assert row["ad_step_s"] is None
        assert row["max_feasible_window"] is None
        assert row["confirmation_window_feasible"] is False
        assert row["n_groups_with_confirmation_window"] == 0


def test_corrected_strict_pass(corrected, expected):
    verdict = mod.check_results(corrected, REPO_ROOT, expected)
    assert verdict["pass"] is True
    assert verdict["passed"] == verdict["total"] == 13


def test_corrected_candidate_counts_zero(corrected):
    assert [row["n_candidates"] for row in corrected["corrected_recommendation"]["caps"]] == [0, 0, 0]


def test_selection_rule_contract(corrected):
    rule = corrected["corrected_recommendation"]["selection_rule"]
    assert ">= 20" in rule
    assert "if none, cheapest_path is null" in rule


@pytest.mark.parametrize("name,mutate", mod.MUTATIONS, ids=[item[0] for item in mod.MUTATIONS])
def test_predeclared_mutation_old_accepts_strict_rejects(
    name, mutate, corrected, expected, old_module
):
    candidate = copy.deepcopy(corrected)
    mutate(candidate)
    old = mod._safe_old_check(old_module, candidate)
    strict = mod.check_results(candidate, REPO_ROOT, expected)
    assert old["pass"] is True, name
    assert strict["pass"] is False, name


@pytest.mark.parametrize("name,mutate", mod.CONTROLS, ids=[item[0] for item in mod.CONTROLS])
def test_legal_control_strict_accepts(name, mutate, corrected, expected):
    candidate = copy.deepcopy(corrected)
    mutate(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, expected)
    assert verdict["pass"] is True, name


def test_extra_cap_rejected(corrected, expected):
    candidate = copy.deepcopy(corrected)
    extra = copy.deepcopy(candidate["corrected_recommendation"]["caps"][0])
    extra["cap_gib_per_rank"] = 16.0
    candidate["corrected_recommendation"]["caps"].append(extra)
    assert mod.check_results(candidate, REPO_ROOT, expected)["pass"] is False


def test_missing_cap_rejected(corrected, expected):
    candidate = copy.deepcopy(corrected)
    candidate["corrected_recommendation"]["caps"].pop()
    assert mod.check_results(candidate, REPO_ROOT, expected)["pass"] is False


def test_nonfinite_rejected(corrected, expected):
    candidate = copy.deepcopy(corrected)
    candidate["corrected_recommendation"]["caps"][0]["ad_step_s"] = float("nan")
    verdict = mod.check_results(candidate, REPO_ROOT, expected)
    assert verdict["checks"]["finite_numbers"] is False
    assert verdict["pass"] is False


def test_bad_schema_rejected(corrected, expected):
    candidate = copy.deepcopy(corrected)
    candidate["schema"] = "not-the-audited-schema"
    assert mod.check_results(candidate, REPO_ROOT, expected)["checks"]["schema_correct"] is False


def test_bad_source_hash_rejected(corrected, expected):
    candidate = copy.deepcopy(corrected)
    source = sorted(candidate["source_sha256"])[0]
    candidate["source_sha256"][source] = "f" * 64
    assert mod.check_results(candidate, REPO_ROOT, expected)["checks"]["source_hashes_match"] is False


def test_cli_original_rc1():
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--check",
            "--results",
            str(REPO_ROOT / mod.AUDITED_RESULTS),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 1
    assert '"pass": false' in completed.stdout


def test_cli_corrected_rc0(tmp_path, corrected):
    path = tmp_path / "corrected.json"
    path.write_text(json.dumps(corrected), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", "--results", str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0
    assert '"pass": true' in completed.stdout


def test_audit_report_counts(corrected, expected):
    report = mod.build_audit_report(REPO_ROOT, corrected, expected)
    assert report["defect_reproduction"]["false_recommendation_count"] == 3
    assert report["mutation_suite"]["predeclared"] == 18
    assert report["mutation_suite"]["old_false_accepts"] == 18
    assert report["mutation_suite"]["strict_rejects"] == 18
    assert report["legal_controls"]["strict_accepts"] == 4
    assert report["corrected_artifact_check"]["pass"] is True


def test_audit_report_limitations(corrected, expected):
    report = mod.build_audit_report(REPO_ROOT, corrected, expected)
    assert report["disposition"] == "request changes"
    assert "same executor" in report["independence_limitations"]
    assert "new L=120 solver execution" in report["checks_not_run"]
    assert report["resource_usage"] == {"remote_jobs": 0, "gpu_jobs": 0}
