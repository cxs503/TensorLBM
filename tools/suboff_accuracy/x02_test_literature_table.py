from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x02_literature_table", ROOT / "tools/suboff_accuracy/x02_literature_table.py"
)
assert SPEC is not None and SPEC.loader is not None
x02 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x02)


@pytest.fixture(scope="module")
def table():
    return x02.build_table()


def _row(table, row_id):
    return next(row for row in table["simulation_rows"] if row["row_id"] == row_id)


def test_counts_and_source_partition(table):
    summary = table["summary"]
    assert summary["n_simulation_rows"] == 26
    assert summary["n_simulation_sources"] == 15
    assert summary["n_experimental_anchors"] == 6
    assert summary["n_experimental_anchor_sources"] == 1
    assert len(table["experimental_anchors"]) == 6
    assert len({row["source"]["path"] for row in table["simulation_rows"]}) == 15


def test_every_ct_pointer_resolves_to_reported_value(table):
    for row in table["simulation_rows"]:
        source = row["source"]
        data = x02._load(source["path"])
        assert x02._get(data, source["pointer"]) == row["C_T"], row["row_id"]


def test_every_direct_field_provenance_resolves(table):
    for row in table["simulation_rows"]:
        for field, provenance in row["field_provenance"].items():
            if "derived_from" in provenance:
                continue
            data = x02._load(provenance["source"])
            assert x02._get(data, provenance["pointer"]) == row[field], (row["row_id"], field)


def test_error_arithmetic_uses_frozen_gate_reference(table):
    for row in table["simulation_rows"]:
        expected = (row["C_T"] - x02.GATE_CT) / x02.GATE_CT * 100.0
        assert math.isclose(row["rel_err_pct"], expected, rel_tol=0.0, abs_tol=1e-12)
        assert row["within_5pct_arithmetic"] == (abs(expected) <= 5.0)
        assert row["within_3pct_arithmetic"] == (abs(expected) <= 3.0)


def test_s0a1_primary_runner_discrepancy_is_reproduced(table):
    primary = _row(table, "bench:S0-A1:primary")
    runner = _row(table, "bench:S0-A1:runner_full_window")
    assert primary["C_T"] == 0.08798992992151564
    assert runner["C_T"] == 0.07815020425913304
    discrepancy = next(
        item for item in table["source_selection_hazards"]["primary_vs_runner"] if item["run_id"] == "S0-A1"
    )
    assert discrepancy["primary_minus_runner_pct"] == pytest.approx(12.590786877223906, abs=1e-12)


def test_benchmark_primary_rows_all_fail_stationarity(table):
    expected_warmup_ft = {"S0-A1": 0.9, "S0-A3": 0.9, "S0-A5": 0.9, "S0-A1-G0": 1.2}
    for run_id, warmup_ft in expected_warmup_ft.items():
        row = _row(table, f"bench:{run_id}:primary")
        stationarity = row["stationarity"]
        assert stationarity["status"] == "未定常"
        assert stationarity["warmup_flow_through"] == pytest.approx(warmup_ft, abs=1e-15)
        assert stationarity["sample_fraction"] == pytest.approx(0.5, abs=1e-15)
        assert stationarity["half_mean_drift_pct"] > 2.0
        assert stationarity["linear_trend_pct"] > 1.0
        assert stationarity["ci95_pct"] > 1.0
        assert row["declared_warmup_steps"] == 0
        assert row["warmup_steps"] == 600


def test_benchmark_normalization_area_is_consistent(table):
    benchmark = [row for row in table["simulation_rows"] if row["family"] == "LBM-SUBOFF-BENCH"]
    assert len(benchmark) == 8
    for row in benchmark:
        assert row["reference_area_m2"] == pytest.approx(5.991554683620842, abs=1e-12)
        assert row["normalization_class"] == "analytic_bare_wetted_area"
    assert table["summary"]["benchmark_reference_areas_m2"] == [5.991554683620842]


def test_inventory_selection_hazards_are_explicit(table):
    hazards = table["source_selection_hazards"]["sp0_inventory"]
    assert len(hazards) == 4
    s0a1 = next(item for item in hazards if item["run_id"] == "S0-A1")
    assert s0a1["inventory_C_T"] == 0.07815020425913304
    assert s0a1["results_primary_C_T"] == 0.08798992992151564
    assert s0a1["inventory_C_T_ref"] == 0.003667
    assert s0a1["results_AFF1_C_T_ref"] == 0.0031420662705313055


def test_main_anchor_gate_has_no_eligible_rows(table):
    summary = table["summary"]
    assert summary["n_comparable_main_anchor_rows"] == 4
    assert summary["n_comparable_main_anchor_configurations"] == 2
    assert summary["n_stationary_rows"] == 0
    assert summary["n_gate_eligible_rows"] == 0
    assert summary["n_arithmetic_within_5pct"] == 0
    assert summary["n_arithmetic_within_3pct"] == 0
    assert summary["closest_comparable_primary_row"]["row_id"] == "bench:S0-A1:primary"
    assert summary["closest_comparable_primary_row"]["rel_err_pct"] == pytest.approx(2700.443345687958, abs=1e-9)


def test_missing_stationarity_evidence_is_withheld_not_passed(table):
    for row in table["simulation_rows"]:
        status = row["stationarity"]["status"]
        if status == "定常":
            assert not row["stationarity"]["failed_checks"]
            assert not row["stationarity"]["missing_checks"]
        if status == "WITHHELD":
            assert row["stationarity"]["missing_checks"]
            assert not row["gate_eligible"]
    tournament = _row(table, "tournament:re1000_cumulant")
    assert tournament["stationarity"]["status"] == "WITHHELD"
    assert tournament["comparable_to_main_anchor"] is False


def test_experimental_anchor_reference_is_pointer_bound(table):
    anchors = table["experimental_anchors"]
    assert anchors[0]["C_T"] == 0.0031420662705313055
    assert anchors[0]["Re"] == 11647265.09120281
    source = anchors[0]["source"]
    data = x02._load(source["path"])
    point = x02._get(data, source["pointer"])
    assert point["C_T"] == anchors[0]["C_T"]
    assert table["reference"]["transcribed_P1_minus_gate_pct"] == pytest.approx(0.0021091830460103606, abs=1e-12)


def test_rendering_is_deterministic(table):
    assert x02.render_json(table) == x02.render_json(x02.build_table())
    assert x02.render_md(table) == x02.render_md(x02.build_table())
    assert "12.590786877224%" in x02.render_md(table)
    assert "过门 0 条" in x02.render_md(table)


def test_source_hashes_match_files(table):
    for source in table["sources"]:
        assert source["sha256"] == x02._sha256(source["path"])
