"""Tests for the X119 protocol-compliant confirmation-budget planner."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x119_confirm_budget", ROOT / "tools/suboff_accuracy/x119_confirm_budget.py"
)
assert SPEC is not None and SPEC.loader is not None
x119 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x119)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x119.build_payload(ROOT)


def _row(payload: dict, row_id: str) -> dict:
    return next(row for row in payload["evidence_rows"] if row["id"] == row_id)


def test_l240_flow_through_and_minimum_protocol_steps() -> None:
    assert x119.flow_through_steps(240.0) == 24_000
    plan = x119.protocol_plan(240.0)
    assert plan["total_steps"] == 240_000
    assert plan["warmup_steps"] == 48_000
    assert plan["sample_steps"] == 192_000
    assert plan["sample_fraction"] == pytest.approx(0.8)


def test_nonintegral_flow_through_is_rounded_conservatively() -> None:
    assert x119.flow_through_steps(1.0, u_in=0.3, nx_over_l=1.0) == 4


def test_five_flow_through_plan_is_rejected() -> None:
    plan = x119.protocol_plan(240.0)
    plan["total_flow_throughs"] = 5
    plan["sample_flow_through_blocks"] = 3
    with pytest.raises(ValueError, match="eight sampled"):
        x119.validate_protocol_plan(plan)


def test_insufficient_warmup_is_rejected() -> None:
    plan = x119.protocol_plan(240.0)
    plan["warmup_flow_throughs"] = 1
    with pytest.raises(ValueError, match="warmup"):
        x119.validate_protocol_plan(plan)


def test_insufficient_sample_fraction_is_rejected() -> None:
    plan = x119.protocol_plan(240.0)
    plan["sample_fraction"] = 0.5
    with pytest.raises(ValueError, match="sample window"):
        x119.validate_protocol_plan(plan)


def test_missing_protocol_field_is_rejected() -> None:
    plan = x119.protocol_plan(240.0)
    del plan["sample_flow_through_blocks"]
    with pytest.raises(ValueError, match="missing protocol fields"):
        x119.validate_protocol_plan(plan)


@pytest.mark.parametrize(
    "name,value",
    [
        ("L", True),
        ("L", 0),
        ("L", -1),
        ("L", math.nan),
        ("L", math.inf),
        ("L", "240"),
        ("u_in", False),
        ("u_in", 0),
        ("nx_over_l", -1),
    ],
)
def test_invalid_geometry_inputs_fail_closed(name: str, value: object) -> None:
    kwargs = {"L": 240.0, "u_in": 0.06, "nx_over_l": 6.0}
    kwargs[name] = value
    with pytest.raises(ValueError):
        x119.flow_through_steps(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s_per_step": True, "steps": 100},
        {"s_per_step": 0.0, "steps": 100},
        {"s_per_step": math.nan, "steps": 100},
        {"s_per_step": math.inf, "steps": 100},
        {"s_per_step": 1.0, "steps": True},
        {"s_per_step": 1.0, "steps": 0},
        {"s_per_step": 1.0, "steps": 1.5},
        {"s_per_step": 1.0, "steps": 100, "nodes": True},
        {"s_per_step": 1.0, "steps": 100, "nodes": 0},
        {"s_per_step": 1.0, "steps": 100, "procs": -1},
    ],
)
def test_invalid_budget_inputs_fail_closed(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        x119.budget_from_step_time(**kwargs)


def test_budget_separates_wall_time_and_node_hours() -> None:
    budget = x119.budget_from_step_time(0.384829, 240_000, nodes=2, procs=32)
    assert budget["wall_h"] == pytest.approx(25.65526666666667)
    assert budget["node_hours"] == pytest.approx(51.31053333333334)
    assert budget["rank_hours"] == pytest.approx(820.9685333333334)


def test_six_repeat_l240_mean_and_envelope(payload: dict) -> None:
    row = _row(payload, "l240_single_node_six_repeats")
    assert row["n_repeats"] == 6
    assert row["s_per_step"] == pytest.approx(0.615219)
    assert row["s_per_step_min"] == pytest.approx(0.584528)
    assert row["s_per_step_max"] == pytest.approx(0.648065)
    assert row["repeat_range_pct"] == pytest.approx(10.3275418997)
    assert row["budget"]["wall_h"] == pytest.approx(41.0146)
    assert row["budget_envelope"]["low_wall_h"] == pytest.approx(38.96853333333333)
    assert row["budget_envelope"]["high_wall_h"] == pytest.approx(43.20433333333333)


def test_two_node_l240_budget_is_wall_and_node_hour_distinct(payload: dict) -> None:
    row = _row(payload, "l240_two_node_carried_over")
    assert row["s_per_step"] == pytest.approx(0.384829)
    assert row["budget"]["wall_h"] == pytest.approx(25.65526666666667)
    assert row["budget"]["node_hours"] == pytest.approx(51.31053333333334)
    assert row["throughput_grade"] == "B"
    assert row["budget_grade"] == "B"


def test_fast_reference_remains_grade_c_failed_probe(payload: dict) -> None:
    row = _row(payload, "l240_fast_reference_failed_probe")
    assert row["s_per_step"] == pytest.approx(0.244847)
    assert row["budget"]["wall_h"] == pytest.approx(16.323133333333335)
    assert row["throughput_grade"] == "C"
    assert row["budget_grade"] == "C"
    assert row["completed_runs"] == 0
    assert row["rc"] == 255


def test_ad_l120_budget_has_no_invented_node_count(payload: dict) -> None:
    row = _row(payload, "l120_ad_timed_loop")
    assert row["budget"]["steps"] == 120_000
    assert row["budget"]["wall_h"] == pytest.approx(14.573066666666668)
    assert row["budget"]["node_hours"] is None
    assert row["nodes"] is None


def test_root_step_pilot_is_not_converted_to_lattice_budget(payload: dict) -> None:
    row = _row(payload, "l90_mixed_precision_pilot")
    assert row["step_semantics"] == "root_step"
    assert row["budget"] is None
    assert row["selection_status"] == "NOT_SUPPORTED"


def test_target_anchor_is_recomputed_from_checked_in_data(payload: dict) -> None:
    target = payload["target_anchor"]
    assert target["Re"] == pytest.approx(11_647_265.09120281)
    assert target["C_T_case_wsa"] == pytest.approx(0.0031420662705313055)
    assert target["resistance_n"] == pytest.approx(87.4)



def test_target_anchor_selection_is_order_independent(tmp_path: Path) -> None:
    rel = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
    (tmp_path / rel).parent.mkdir(parents=True)
    doc = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    doc["anchors"] = list(reversed(doc["anchors"]))
    (tmp_path / rel).write_text(json.dumps(doc), encoding="utf-8")
    target = x119.load_target_anchor(tmp_path)
    assert target["speed_kn"] == pytest.approx(5.92)
    assert target["Re"] == pytest.approx(11_647_265.09120281)


def test_fast_reference_l_is_withheld_when_raw_rung_does_not_record_it(payload: dict) -> None:
    row = _row(payload, "l240_fast_reference_failed_probe")
    assert row["coverage"]["L"]["status"] == "WITHHELD"
    assert row["coverage"]["L"]["value"] is None
    assert "L_not_recorded_in_raw_rung" in row["coverage"]["withheld_reasons"]
    assert "campaign context" in row["L_basis"]

def test_no_row_is_selection_eligible(payload: dict) -> None:
    assert payload["status"] == "NO_VALIDATED_CHEAPEST_PATH"
    assert payload["summary"]["n_selection_eligible"] == 0
    assert payload["summary"]["validated_cheapest"] is None
    assert payload["selection_gate"]["eligible_rows"] == []
    assert payload["selection_gate"]["cost_only_order_is_not_a_recommendation"] is True


def test_coverage_matrix_marks_missing_dimensions_withheld(payload: dict) -> None:
    matrix = payload["coverage_matrix"]
    assert matrix["L"]["REAL"] == 4
    assert matrix["L"]["WITHHELD"] == 1
    assert matrix["Ma"]["WITHHELD"] == 5
    assert matrix["lattice"]["WITHHELD"] == 5
    assert matrix["GEMM"]["WITHHELD"] == 5
    assert matrix["checkpoint"]["WITHHELD"] == 5
    assert matrix["Re"]["REAL"] == 3
    assert matrix["Re"]["WITHHELD"] == 2


def test_measured_source_hash_mismatch_is_exposed(payload: dict) -> None:
    row = _row(payload, "l240_single_node_six_repeats")
    assert row["source_hash_match"] is False
    assert row["measured_source_sha256"] != row["current_source_sha256"]
    assert "measured_source_hash_differs_from_current" in row["coverage"]["withheld_reasons"]


def test_selection_gate_requires_every_dimension_and_target_re() -> None:
    target_re = 11_647_265.09120281
    coverage = {
        dimension: {"status": "REAL", "value": 1.0}
        for dimension in x119.REQUIRED_SELECTION_DIMENSIONS
    }
    coverage["Re"]["value"] = target_re
    assert x119._selection_status(coverage, target_re, "A") == "ELIGIBLE"
    coverage["Ma"]["status"] = "WITHHELD"
    assert x119._selection_status(coverage, target_re, "A") == "WITHHELD"
    coverage["Ma"]["status"] = "REAL"
    coverage["Re"]["value"] = target_re * 2.0
    assert x119._selection_status(coverage, target_re, "A") == "WITHHELD"
    assert x119._selection_status(coverage, target_re, "C") == "WITHHELD"


def test_aggregate_coverage_rejects_unknown_status() -> None:
    row = {"coverage": {dimension: {"status": "REAL"} for dimension in x119.REQUIRED_SELECTION_DIMENSIONS}}
    row["coverage"]["Ma"]["status"] = "MAYBE"
    with pytest.raises(ValueError, match="unknown coverage status"):
        x119.aggregate_coverage([row])


def _copy_bench_tree(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "docs/evidence/bench_l2401", repo / "docs/evidence/bench_l2401")
    (repo / "src/tensorlbm").mkdir(parents=True)
    shutil.copy2(ROOT / "src/tensorlbm/suboff_fast_cpu.py", repo / "src/tensorlbm/suboff_fast_cpu.py")
    return repo


def test_bench_loader_rejects_inconsistent_repeat_geometry(tmp_path: Path) -> None:
    repo = _copy_bench_tree(tmp_path)
    path = repo / "docs/evidence/bench_l2401/node-A.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["repeats"][0]["sres"]["L"] = 239.0
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree on L"):
        x119.load_bench_l2401(repo)


def test_bench_loader_rejects_failed_repeat(tmp_path: Path) -> None:
    repo = _copy_bench_tree(tmp_path)
    path = repo / "docs/evidence/bench_l2401/node-A.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["repeats"][0]["returncode"] = 1
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="returncode zero"):
        x119.load_bench_l2401(repo)


def test_bench_numeric_tamper_changes_recomputed_mean(tmp_path: Path) -> None:
    repo = _copy_bench_tree(tmp_path)
    before = x119.load_bench_l2401(repo)
    path = repo / "docs/evidence/bench_l2401/node-A.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["repeats"][0]["sres"]["ms_per_step"] += 1.0
    path.write_text(json.dumps(doc), encoding="utf-8")
    after = x119.load_bench_l2401(repo)
    assert after["s_per_step"] != before["s_per_step"]


def test_two_node_loader_rejects_changed_return_code(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    rel = Path("docs/evidence/mn_r3/summary_mnr3a_17.json")
    (repo / rel).parent.mkdir(parents=True)
    shutil.copy2(ROOT / rel, repo / rel)
    rung_rel = Path("docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json")
    (repo / rung_rel).parent.mkdir(parents=True)
    shutil.copy2(ROOT / rung_rel, repo / rung_rel)
    doc = json.loads((repo / rel).read_text(encoding="utf-8"))
    doc["rc"] = 1
    (repo / rel).write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="one successful run"):
        x119.load_two_node_l240(repo)


def test_fast_reference_loader_rejects_provenance_change(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    for rel in (
        Path("docs/evidence/mn_r3/summary_mnr3a_4.json"),
        Path("docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"),
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, repo / rel)
    path = repo / "docs/evidence/mn_r3/summary_mnr3a_4.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["rc"] = 0
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance changed"):
        x119.load_fast_reference_l240(repo)


def test_markdown_contains_programmatic_key_numbers(payload: dict) -> None:
    text = x119.render_markdown(payload)
    assert "240000" in text
    assert "41.0146" in text
    assert "25.6553" in text
    assert "51.3105" in text
    assert "16.3231" in text
    assert "NO_VALIDATED_CHEAPEST_PATH" in text


def test_payload_has_no_vendor_codename_or_platform_identity(payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False) + x119.render_markdown(payload)
    assert "sdaa" not in text.lower()
    assert "m36364" not in text
    assert "/root/" not in text


def test_cli_check_passes_after_fresh_generation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_path = tmp_path / "budget.json"
    md_path = tmp_path / "budget.md"
    assert x119.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path)]) == 0
    capsys.readouterr()
    assert x119.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path), "--check"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_cli_check_rejects_tampered_committed_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_path = tmp_path / "budget.json"
    md_path = tmp_path / "budget.md"
    assert x119.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path)]) == 0
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    doc["summary"]["validated_cheapest"] = "l240_fast_reference_failed_probe"
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert x119.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path), "--check"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_check_rejects_tampered_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_path = tmp_path / "budget.json"
    md_path = tmp_path / "budget.md"
    assert x119.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path)]) == 0
    md_path.write_text(md_path.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    capsys.readouterr()
    assert x119.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path), "--check"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_deepcopy_does_not_mutate_fixture(payload: dict) -> None:
    cloned = copy.deepcopy(payload)
    cloned["evidence_rows"][0]["coverage"]["Ma"]["status"] = "REAL"
    assert payload["evidence_rows"][0]["coverage"]["Ma"]["status"] == "WITHHELD"
