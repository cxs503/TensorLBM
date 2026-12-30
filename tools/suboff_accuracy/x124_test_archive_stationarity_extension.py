"""Tests for the X124 archived stationarity and extension audit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools" / "suboff_accuracy" / "x124_archive_stationarity_extension.py"
SPEC = importlib.util.spec_from_file_location("x124_archive_stationarity_extension", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x124 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x124)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x124.build_payload()


@pytest.fixture(scope="module")
def runs_by_id(payload: dict) -> dict[str, dict]:
    return {run["run_unit_id"]: run for run in payload["runs"]}


def test_inventory_counts(payload: dict) -> None:
    assert payload["summary"]["n_unique_run_units"] == 28
    assert payload["summary"]["n_dense_histories"] == 8
    assert payload["summary"]["n_sparse_histories"] == 14
    assert payload["summary"]["n_summary_only_records"] == 6


def test_unique_ids(payload: dict) -> None:
    ids = [run["run_unit_id"] for run in payload["runs"]]
    assert len(ids) == len(set(ids)) == 28


def test_x49_exact_reproduction(payload: dict) -> None:
    assert payload["summary"]["max_x49_relative_difference"] == 0.0


def test_x49_all_four_runs_present(payload: dict) -> None:
    benchmark = [run for run in payload["runs"] if run["family"] == "BENCHMARK_DENSE"]
    assert {run["run_unit_id"] for run in benchmark} == {"S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"}
    assert all(len(run["x49_comparison"]["fields"]) == 11 for run in benchmark)


def test_benchmark_all_nonpositive(payload: dict) -> None:
    benchmark = [run for run in payload["runs"] if run["family"] == "BENCHMARK_DENSE"]
    assert all(run["nonpositive_samples"] > 0 for run in benchmark)
    assert all(not run["physical_valid"] for run in benchmark)


def test_benchmark_nonpositive_counts_exact(runs_by_id: dict[str, dict]) -> None:
    assert runs_by_id["S0-A1"]["nonpositive_samples"] == 260
    assert runs_by_id["S0-A3"]["nonpositive_samples"] == 231
    assert runs_by_id["S0-A5"]["nonpositive_samples"] == 134
    assert runs_by_id["S0-A1-G0"]["nonpositive_samples"] == 300


def test_amr_all_sparse(payload: dict) -> None:
    amr = [run for run in payload["runs"] if run["family"] in {"AMR_ARM", "AMR_RESLADDER"}]
    assert len(amr) == 14
    assert all(run["stationarity_status"] == "WITHHELD_NON_DENSE" for run in amr)
    assert all(not run["dense_history"] for run in amr)


def test_amr_sample_interval_100(payload: dict) -> None:
    amr = [run for run in payload["runs"] if run["family"] in {"AMR_ARM", "AMR_RESLADDER"}]
    assert all(run["sample_interval"] == 100 for run in amr)


def test_amr_ftt_ratio_3_5(payload: dict) -> None:
    amr = [run for run in payload["runs"] if run["family"] in {"AMR_ARM", "AMR_RESLADDER"}]
    assert all(run["x116_comparison"]["reported_over_correct_ratio"] == pytest.approx(3.5) for run in amr)


def test_amr_correct_ftt_first(runs_by_id: dict[str, dict]) -> None:
    assert runs_by_id["amr_arm:matched_re120_u0.050"]["flow_through_steps"] == pytest.approx(1920.0)
    assert runs_by_id["amr_arm:matched_re120_u0.060"]["flow_through_steps"] == pytest.approx(1600.0)
    assert runs_by_id["amr_arm:matched_re120_u0.070"]["flow_through_steps"] == pytest.approx(96.0 / 0.07)


def test_amr_resladder_correct_ftt(runs_by_id: dict[str, dict]) -> None:
    assert runs_by_id["amr_resladder:L64"]["flow_through_steps"] == pytest.approx(1280.0)
    assert runs_by_id["amr_resladder:L96"]["flow_through_steps"] == pytest.approx(1920.0)
    assert runs_by_id["amr_resladder:L128"]["flow_through_steps"] == pytest.approx(2560.0)
    assert runs_by_id["amr_resladder:L160"]["flow_through_steps"] == pytest.approx(3200.0)


def test_sail_status_corrections(payload: dict) -> None:
    sail = [run for run in payload["runs"] if run["family"] == "SAIL_E2_ARCHIVE"]
    assert len(sail) == 3
    assert all(run["x116_comparison"]["x116_status"] == "WITHHELD" for run in sail)
    assert all(run["stationarity_status"] == "未定常" for run in sail)
    assert all(run["x116_comparison"]["status_changed"] for run in sail)


def test_sail_ftt_ratio(payload: dict) -> None:
    sail = [run for run in payload["runs"] if run["family"] == "SAIL_E2_ARCHIVE"]
    assert all(run["x116_comparison"]["reported_over_correct_ratio"] == pytest.approx(1.0 / 6.0) for run in sail)


def test_sail_warmup_ratio(payload: dict) -> None:
    sail = [run for run in payload["runs"] if run["family"] == "SAIL_E2_ARCHIVE"]
    for run in sail:
        comparison = run["x116_comparison"]
        assert comparison["x116_warmup_ftt"] / comparison["correct_warmup_ftt"] == pytest.approx(6.0)


def test_re1000_status(runs_by_id: dict[str, dict]) -> None:
    run = runs_by_id["re1000:L80:mix50"]
    assert run["x116_comparison"]["x116_status"] == "WITHHELD"
    assert run["stationarity_status"] == "未定常"
    assert run["x116_comparison"]["status_changed"]


def test_re1000_ftt_exact(runs_by_id: dict[str, dict]) -> None:
    run = runs_by_id["re1000:L80:mix50"]
    assert run["flow_through_steps"] == pytest.approx(26136.0)
    assert run["warmup_ftt"] == pytest.approx(2000.0 / 26136.0)


def test_re1000_total_flow_passes(runs_by_id: dict[str, dict]) -> None:
    run = runs_by_id["re1000:L80:mix50"]
    assert run["total_flow_passes"] == pytest.approx(12000.0 / 26136.0)
    assert run["total_flow_passes"] < 0.5


def test_tau_ftt(runs_by_id: dict[str, dict]) -> None:
    assert runs_by_id["tau_ladder_L16:C"]["flow_through_steps"] == pytest.approx(320.0)
    assert runs_by_id["tau_ladder_L16:E"]["flow_through_steps"] == pytest.approx(320.0)


def test_all_structural_fail(payload: dict) -> None:
    assert payload["summary"]["n_structural_preconditions_failed"] == 28
    assert all(not run["structural_preconditions_met"] for run in payload["runs"])


def test_all_ineligible(payload: dict) -> None:
    assert payload["summary"]["n_ct_evidence_eligible"] == 0
    assert all(not run["ct_evidence_eligible"] for run in payload["runs"])


def test_extension_positive(payload: dict) -> None:
    assert all(run["extension_plan"]["min_additional_steps"] > 0 for run in payload["runs"])


def test_extension_closure(payload: dict) -> None:
    for run in payload["runs"]:
        plan = run["extension_plan"]
        assert plan["existing_total_steps"] + plan["min_additional_steps"] == plan["target_total_steps"]


def test_extension_targets(payload: dict) -> None:
    for run in payload["runs"]:
        plan = run["extension_plan"]
        assert plan["target_warmup_ftt"] >= 2.0
        assert plan["target_complete_ftt_blocks"] >= 8.0
        assert plan["target_sample_fraction"] >= 0.20
        assert plan["statistical_success_guaranteed"] is False


def test_extension_plan_benchmark_exact() -> None:
    plan = x124.extension_plan(1200, 600, 80.0 / 0.06)
    assert plan["target_warmup_steps"] == 2667
    assert plan["target_post_warmup_steps"] == 10667
    assert plan["min_additional_steps"] == 12134
    assert plan["target_total_steps"] == 13334


def test_extension_plan_warmup_sufficient() -> None:
    plan = x124.extension_plan(300, 30, 10.0)
    assert plan["target_warmup_steps"] == 30
    assert plan["target_post_warmup_steps"] == 270
    assert plan["reusable_post_warmup_steps_if_dense"] == 270
    assert plan["min_additional_steps"] == 0
    assert plan["target_total_steps"] == 300


def test_extension_plan_fractional_ftt() -> None:
    plan = x124.extension_plan(7, 0, 2.5)
    assert plan["target_warmup_steps"] == 5
    assert plan["target_post_warmup_steps"] == 20
    assert plan["min_additional_steps"] == 18
    assert plan["target_total_steps"] == 25


def test_extension_plan_rejects_bool() -> None:
    with pytest.raises(ValueError):
        x124.extension_plan(True, 0, 10.0)
    with pytest.raises(ValueError):
        x124.extension_plan(100, False, 10.0)


def test_extension_plan_rejects_nonfinite() -> None:
    with pytest.raises(ValueError):
        x124.extension_plan(100, 0, math.nan)
    with pytest.raises(ValueError):
        x124.extension_plan(100, 0, math.inf)


def test_extension_plan_rejects_unit_sample_fraction() -> None:
    with pytest.raises(ValueError):
        x124.extension_plan(100, 0, 10.0, min_window_fraction=1.0)


def test_extension_plan_rejects_bad_warmup() -> None:
    with pytest.raises(ValueError):
        x124.extension_plan(100, -1, 10.0)
    with pytest.raises(ValueError):
        x124.extension_plan(100, 100, 10.0)


def test_source_hashes_present(payload: dict) -> None:
    assert len(payload["source_files"]) >= 25
    for rel, digest in payload["source_files"].items():
        path = REPO_ROOT / rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_check_evidence_true() -> None:
    assert x124.check_evidence()


def test_markdown_contains_key_numbers(payload: dict) -> None:
    text = x124.render_markdown(payload)
    assert "28/28" in text
    assert "0/28" in text
    assert "249360" in text
    assert "WITHHELD_NON_DENSE" in text
    assert "未定常" in text


def test_no_site_or_mission_terms() -> None:
    text = TOOL_PATH.read_text(encoding="utf-8") + x124.render_markdown(x124.build_payload())
    for forbidden in ("m" + "36387", "do" + "nau", "sd" + "aa", "a" + "100", "x86" + "_64", "loong" + "64", "cj" + "169"):
        assert forbidden not in text


def test_findings_severity(payload: dict) -> None:
    assert [row["id"] for row in payload["findings"]] == ["X124-F1", "X124-F2", "X124-F3", "X124-F4"]
    assert payload["findings"][-1]["severity"] == "blocking_for_archived_C_T"


def test_disposition(payload: dict) -> None:
    assert payload["disposition"] == "request_changes_to_archived_stationarity_labels"


def test_verification_json_is_valid_json() -> None:
    path = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_archive_stationarity_extension.json"
    assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict)


def test_verification_json_matches_summary(payload: dict) -> None:
    path = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_verification.json"
    verification = json.loads(path.read_text(encoding="utf-8"))
    assert verification["summary"] == payload["summary"]
    assert verification["pytest"]["passed"] >= 37


def test_verification_site_gate_entries_empty() -> None:
    path = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_verification.json"
    verification = json.loads(path.read_text(encoding="utf-8"))
    assert verification["site_gate"]["results"]
    assert all(value == [] for value in verification["site_gate"]["results"].values())
