"""Regression tests for the X156 merged-summary provenance audit."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x156_chunk_merge_audit as x156  # noqa: E402


@pytest.fixture(scope="module")
def artifact():
    return x156.load_json(x156.REPO_ROOT / x156.ARTIFACT_REL)


@pytest.fixture(scope="module")
def evidence():
    return x156.build_evidence()


@pytest.fixture(scope="module")
def repaired(artifact):
    return x156.repair_artifact(artifact)


def test_real_defect_is_reproduced(evidence):
    assert evidence["defect"]["mixed_Ct_cv_and_error_provenance"] is True
    assert evidence["defect"]["stored_Ct_cv_is_trailing_300"] is True
    assert evidence["defect"]["stored_error_is_block_3"] is True
    assert evidence["stored"]["reference_error_matches_Ct_cv"] is False


def test_stored_ctcv_is_exactly_final_300_mean(evidence):
    assert evidence["stored"]["Ct_cv"] == pytest.approx(0.035875263147258175, rel=1e-15)
    assert evidence["provenance_matches"]["Ct_cv"] == ["block_4", "trailing_300"]


def test_stored_error_is_exactly_block_3_error(evidence):
    assert evidence["stored"]["reference_error_pct"] == pytest.approx(
        2506.030465213586, rel=1e-15
    )
    assert evidence["provenance_matches"]["reference_error_pct"] == ["block_3"]


def test_stored_ctcv_implies_different_error(evidence):
    assert evidence["stored"]["implied_reference_error_pct_from_Ct_cv"] == pytest.approx(
        878.3273288044226, rel=1e-15
    )


def test_full_series_and_post_warmup_means(evidence):
    assert evidence["defect"]["full_series_mean"] == pytest.approx(
        0.09648005418363108, rel=1e-15
    )
    assert evidence["defect"]["post_warmup_mean"] == pytest.approx(
        0.0657192001533202, rel=1e-15
    )


def test_other_summary_fields_also_come_from_block_3(evidence):
    assert evidence["provenance_matches"]["Ct_fric"] == ["block_3"]
    assert evidence["provenance_matches"]["Ct_wall_total"] == ["block_3"]
    assert evidence["provenance_matches"]["stationarity_mean"] == ["block_3"]
    assert evidence["stored"]["steps_completed"] == 900
    assert evidence["stored"]["stationarity_sample_count"] == 300


def test_source_path_confirms_summary_precedes_merge(evidence):
    source = evidence["source"]
    assert source["driver_merges_series_after_solver_return"] is True
    assert source["runner_computes_summary_before_return"] is True
    assert source["driver_recomputes_result_after_merge"] is False
    assert source["driver_merge_line"] is not None
    assert source["runner_summary_line"] is not None


def test_original_artifact_fails_strict_gate(evidence):
    errors = evidence["validation"]["original_errors"]
    assert any("Ct_cv" in error for error in errors)
    assert any("reference_error_pct" in error for error in errors)
    assert any("steps_completed" in error for error in errors)
    assert any("sample_count" in error for error in errors)


def test_repaired_artifact_passes_strict_gate(repaired):
    assert x156.validate_artifact(repaired) == []


def test_repair_recomputes_full_series_summary(repaired, evidence):
    result = repaired["result"]
    assert result["Ct_cv"] == pytest.approx(evidence["defect"]["full_series_mean"], rel=1e-15)
    assert result["Ct_fric"] == pytest.approx(
        evidence["windows"]["full_series"]["ct_fric"], rel=1e-15
    )
    assert result["Ct_wall_total"] == pytest.approx(
        evidence["windows"]["full_series"]["ct_wall_total"], rel=1e-15
    )
    assert result["reference_error_pct"] == pytest.approx(
        evidence["windows"]["full_series"]["reference_error_pct"], rel=1e-15
    )


def test_repair_updates_step_and_stationarity_counts(repaired):
    assert repaired["result"]["steps_completed"] == 1200
    assert repaired["configuration"]["steps"] == 1200
    assert repaired["benchmark_meta"]["steps"] == 1200
    assert repaired["benchmark_meta"]["n_series_samples"] == 1200
    assert repaired["result"]["drag_stationarity"]["sample_count"] == 1200


def test_repair_preserves_non_derivable_diagnostics(artifact, repaired):
    assert repaired["result"]["wall_stress_applicability"] == artifact["result"][
        "wall_stress_applicability"
    ]
    assert repaired["result"]["maximum_positivity_limited_fraction"] == artifact["result"][
        "maximum_positivity_limited_fraction"
    ]
    assert repaired["y_plus_history"] == artifact["y_plus_history"]


def test_repair_does_not_change_independent_post_warmup_value(artifact, repaired):
    def post_warmup_mean(blob):
        warm = blob["benchmark_meta"]["window_start_steps"]
        values = [row["ct_cv"] for row in blob["ct_time_series"] if row["step"] > warm]
        return sum(values) / len(values)

    assert post_warmup_mean(repaired) == pytest.approx(post_warmup_mean(artifact), rel=1e-15)


def _mutate(blob, name):
    value = copy.deepcopy(blob)
    if name == "stale_Ct_cv":
        value["result"]["Ct_cv"] = 0.035875263147258175
    elif name == "stale_reference_error":
        value["result"]["reference_error_pct"] = 2506.030465213586
    elif name == "stale_Ct_fric":
        value["result"]["Ct_fric"] = 0.0025314065641701983
    elif name == "stale_Ct_wall_total":
        value["result"]["Ct_wall_total"] = 0.01172570502728306
    elif name == "stale_steps_completed":
        value["result"]["steps_completed"] = 900
    elif name == "stale_stationarity_count":
        value["result"]["drag_stationarity"]["sample_count"] = 300
    elif name == "stale_stationarity_mean":
        value["result"]["drag_stationarity"]["mean"] = 0.09548458464931109
    elif name == "stale_meta_count":
        value["benchmark_meta"]["n_series_samples"] = 300
    elif name == "stale_meta_steps":
        value["benchmark_meta"]["steps"] = 900
    elif name == "stale_config_steps":
        value["configuration"]["steps"] = 900
    elif name == "stale_observer_difference":
        value["result"]["observer_difference_pct"] = 340.8964236606653
    elif name == "duplicate_step":
        value["ct_time_series"][1]["step"] = 1
    elif name == "step_gap":
        value["ct_time_series"][1]["step"] = 3
    elif name == "nonfinite_force":
        value["ct_time_series"][0]["ct_cv"] = math.inf
    elif name == "missing_series":
        value["ct_time_series"] = []
    elif name == "false_finite":
        value["result"]["finite"] = False
    else:  # pragma: no cover - test guard
        raise AssertionError(name)
    return value


@pytest.mark.parametrize(
    "name",
    [
        "stale_Ct_cv",
        "stale_reference_error",
        "stale_Ct_fric",
        "stale_Ct_wall_total",
        "stale_steps_completed",
        "stale_stationarity_count",
        "stale_stationarity_mean",
        "stale_meta_count",
        "stale_meta_steps",
        "stale_config_steps",
        "stale_observer_difference",
        "duplicate_step",
        "step_gap",
        "nonfinite_force",
        "missing_series",
        "false_finite",
    ],
)
def test_strict_gate_rejects_predeclared_mutations(repaired, name):
    assert x156.validate_artifact(_mutate(repaired, name))


def test_strict_gate_accepts_repaired_real_control(repaired):
    assert x156.validate_artifact(repaired) == []


def test_strict_gate_accepts_honest_extra_metadata(repaired):
    control = copy.deepcopy(repaired)
    control["benchmark_meta"]["repair_note"] = "summary recomputed from merged series"
    assert x156.validate_artifact(control) == []


def test_strict_json_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x156.load_json(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "1e999"])
def test_strict_json_rejects_nonfinite_numbers(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError):
        x156.load_json(path)


def test_cli_check_returns_expected_failure_code():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x156_chunk_merge_audit.py", "--check"],
        cwd=x156.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["defect_reproduced"] is True


def test_cli_check_evidence_returns_zero():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x156_chunk_merge_audit.py", "--check-evidence"],
        cwd=x156.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["evidence_reproduces"] is True


def test_evidence_files_exist_and_are_bounded():
    for rel in (x156.EVIDENCE_REL, x156.MARKDOWN_REL):
        path = x156.REPO_ROOT / rel
        assert path.is_file()
        assert path.stat().st_size < 5_000_000



def test_minimal_patch_applies_and_compiles(tmp_path):
    for rel in (x156.RUNNER_REL, x156.DRIVER_REL):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((x156.REPO_ROOT / rel).read_bytes())
    patch = x156.minimal_patch_text()
    checked = subprocess.run(
        ["git", "apply", "--check"],
        cwd=tmp_path,
        input=patch,
        text=True,
        capture_output=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr
    applied = subprocess.run(
        ["git", "apply"],
        cwd=tmp_path,
        input=patch,
        text=True,
        capture_output=True,
        check=False,
    )
    assert applied.returncode == 0, applied.stderr
    for rel in (x156.RUNNER_REL, x156.DRIVER_REL):
        compile((tmp_path / rel).read_text(encoding="utf-8"), str(rel), "exec")


def test_minimal_patch_contains_guard_and_call():
    patch = x156.minimal_patch_text()
    assert "def recompute_merged_artifact_summary(" in patch
    assert "merged force-sample steps must be contiguous from 1" in patch
    assert "artifact = recompute_merged_artifact_summary(artifact)" in patch


def test_patch_builders_fail_closed_when_already_patched():
    runner = (x156.REPO_ROOT / x156.RUNNER_REL).read_text(encoding="utf-8")
    driver = (x156.REPO_ROOT / x156.DRIVER_REL).read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        x156._patched_runner_source(x156._patched_runner_source(runner))
    with pytest.raises(ValueError):
        x156._patched_driver_source(x156._patched_driver_source(driver))


def test_evidence_embeds_minimal_patch(evidence):
    assert "def recompute_merged_artifact_summary(" in evidence["minimal_patch"]
    assert "artifact = recompute_merged_artifact_summary(artifact)" in evidence["minimal_patch"]
