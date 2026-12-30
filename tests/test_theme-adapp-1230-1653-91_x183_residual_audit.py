"""Regression tests for the X183 L=120 evidence-gate residual audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools/theme-adapp-1230-1653-91_x183_residual_audit.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("x183_residual_audit", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()


@pytest.fixture(scope="module")
def x183():
    return mod._load_x183(REPO_ROOT)


@pytest.fixture(scope="module")
def expected(x183):
    return x183.recompute(REPO_ROOT)


@pytest.fixture(scope="module")
def corrected(x183, expected):
    return mod.build_corrected_results(REPO_ROOT, x183, expected)


def test_canonical_sanitized_artifact_passes_both_gates(corrected, x183, expected):
    old = x183.check_results(corrected, REPO_ROOT, expected)
    strict = mod.check_results(corrected, REPO_ROOT, x183, expected)
    assert old["pass"] is True
    assert strict["pass"] is True, strict
    assert strict["passed"] == strict["total"] == 9


def test_original_x183_corrected_artifact_is_rejected_for_stale_fields(x183, expected):
    original = x183._load_json(REPO_ROOT / mod.X183_CORRECTED)
    assert x183.check_results(original, REPO_ROOT, expected)["pass"] is True
    strict = mod.check_results(original, REPO_ROOT, x183, expected)
    assert strict["pass"] is False
    assert strict["checks"]["stale_derived_fields_absent"] is False


@pytest.mark.parametrize("name,mutate", mod.MUTATIONS, ids=[item[0] for item in mod.MUTATIONS])
def test_predeclared_mutation_old_accepts_strict_rejects(
    name, mutate, corrected, x183, expected
):
    candidate = copy.deepcopy(corrected)
    mutate(candidate)
    old = mod._safe_x183_check(x183, candidate, REPO_ROOT, expected)
    strict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert old["pass"] is True, name
    assert strict["pass"] is False, name
    assert any(not value for value in strict["checks"].values())


@pytest.mark.parametrize("name,mutate", mod.CONTROLS, ids=[item[0] for item in mod.CONTROLS])
def test_legal_control_strict_accepts(name, mutate, corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    mutate(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["pass"] is True, (name, verdict)


@pytest.mark.parametrize("name,text", mod.STRICT_JSON_CASES, ids=[item[0] for item in mod.STRICT_JSON_CASES])
def test_strict_json_rejects_ambiguous_or_nonfinite(name, text):
    with pytest.raises((mod.StrictJSONError, json.JSONDecodeError)):
        mod.loads_json_strict(text)


def test_strict_json_accepts_canonical(tmp_path, corrected):
    path = tmp_path / "canonical.json"
    path.write_text(json.dumps(corrected), encoding="utf-8")
    assert mod.load_json_strict(path) == corrected


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {"corrected_recommendation": []},
        {"groups": [{"key": []}]},
        {"corrected_recommendation": {"caps": [None]}},
        {"cross_validation": {"checks": None}},
    ],
)
def test_malformed_inputs_fail_closed_without_exception(bad, x183, expected):
    verdict = mod.check_results(bad, REPO_ROOT, x183, expected)
    assert verdict["pass"] is False


def test_duplicate_group_row_is_not_silently_collapsed(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    mod._mutation_duplicate_group(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["groups_unique_schema"] is False
    assert "duplicate group key" in verdict["details"]["group_contract_errors"]


def test_duplicate_cap_row_is_not_silently_collapsed(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    mod._mutation_duplicate_cap(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["caps_unique_schema"] is False
    assert "duplicate cap row" in verdict["details"]["cap_contract_errors"]


def test_cross_validation_details_are_fully_bound(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    mod._mutation_cross_clear(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["cross_validation_binding"] is False
    assert "cross-validation detail row count differs" in verdict["details"]["cross_validation_errors"]


def test_boolean_wmax_alias_is_rejected(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    mod._mutation_bool_wmax(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["group_value_types"] is False


def test_float_window_alias_is_rejected(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    mod._mutation_float_window(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["group_value_types"] is False


def test_unbound_approval_claim_is_rejected(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    mod._mutation_unbound_approval(candidate)
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["caps_unique_schema"] is False


def test_float_config_window_alias_is_rejected(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    candidate["config"]["window_grid"][0] = 1.0
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["config_scalar_types"] is False


def test_extra_grid_row_claim_is_rejected(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    candidate["groups"][0]["corrected_rss_grid"][0]["engineering_approved"] = True
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["group_value_types"] is False


def test_float_record_count_alias_is_rejected(corrected, x183, expected):
    candidate = copy.deepcopy(corrected)
    candidate["l120_record_count"] = 20.0
    verdict = mod.check_results(candidate, REPO_ROOT, x183, expected)
    assert verdict["checks"]["config_scalar_types"] is False


def test_audit_report_counts(corrected, x183, expected):
    report = mod.build_audit_report(REPO_ROOT, corrected, x183, expected)
    assert report["mutation_suite"]["predeclared"] == 14
    assert report["mutation_suite"]["old_false_accepts"] == 14
    assert report["mutation_suite"]["strict_rejects"] == 14
    assert report["legal_controls"]["total"] == 6
    assert report["legal_controls"]["strict_accepts"] == 6
    assert report["strict_json_suite"]["predeclared"] == 4
    assert report["strict_json_suite"]["rejected"] == 4
    assert report["corrected_artifact_check"]["pass"] is True
    assert report["resource_usage"] == {"remote_jobs": 0, "gpu_jobs": 0}


def test_report_contains_required_sections_and_numbers(corrected, x183, expected):
    report = mod.build_audit_report(REPO_ROOT, corrected, x183, expected)
    text = mod.render_report(report)
    for heading in ("## 1. Case", "## 2. Method", "## 3. Results", "## 4. Figure", "## 5. Notes", "## 6. Error"):
        assert heading in text
    assert "14 / 14" in text
    assert "6 | 6" in text
    assert "4 | 4" in text
    assert "pending independent verification" in text


def test_cli_check_canonical_rc0(tmp_path, corrected):
    path = tmp_path / "canonical.json"
    path.write_text(json.dumps(corrected), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", "--results", str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert '"pass": true' in completed.stdout


def test_cli_check_original_x183_corrected_rc1():
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--check",
            "--results",
            str(REPO_ROOT / mod.X183_CORRECTED),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert '"pass": false' in completed.stdout


def test_cli_duplicate_json_key_rc1_without_traceback(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", "--results", str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 1
    assert "duplicate object key" in completed.stdout
    assert "Traceback" not in completed.stderr


def test_cli_audit_rc0_and_writes_artifacts(tmp_path):
    corrected_path = tmp_path / "corrected_results.json"
    audit_path = tmp_path / "audit.json"
    report_path = tmp_path / "REPORT.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--audit",
            "--corrected-output",
            str(corrected_path),
            "--audit-output",
            str(audit_path),
            "--report-output",
            str(report_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert corrected_path.exists() and audit_path.exists() and report_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["mutation_suite"]["strict_rejects"] == 14
    assert audit["legal_controls"]["strict_accepts"] == 6
