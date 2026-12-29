"""Tests for the hybrid compute demo three-column ledger closure audit.

The audit tool (``tools/theme_siteadapt_1229_1625_84_ledger_closure_audit.py``)
re-derives every ledger quantity of the archived node-filling rounds and checks
the closure of the waste column, the CPU accounting behind the busy column and
the numbers printed in the two reports.  These tests pin the behaviour of the
tool and the two material findings it reports, so that a future change of the
producer cannot silently reintroduce them:

* the stored waste components sum to ``waste + 2 * baseline_slack`` while the
  identity that closes is ``waste = idle + interference - baseline_slack``;
* the documented definition ``waste = idle + interference`` exceeds the stored
  column by exactly the baseline slack;
* the busy column is below the per-class CPU table and below the independent
  1 s process sampler, which agree with each other.

Everything is stdlib plus pytest; no solver is executed.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "theme_siteadapt_1229_1625_84_ledger_closure_audit.py"

_spec = importlib.util.spec_from_file_location("ledger_closure_audit", TOOL)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def report() -> dict:
    return mod.build_report(str(REPO))


@pytest.fixture(scope="module")
def measurement_rounds(report) -> list[dict]:
    return [r for f in report["files"] if not f["is_smoke"] for r in f["rounds"]]


@pytest.fixture(scope="module")
def all_rounds(report) -> list[dict]:
    return [r for f in report["files"] for r in f["rounds"]]


# --------------------------------------------------------------------------
# evidence discovery and reproduction
# --------------------------------------------------------------------------
def test_evidence_discovery(report):
    assert report["n_files"] == 9
    assert report["n_rounds"] == 20
    assert report["reproduction"]["n_checks"] == 220


def test_every_stored_value_is_reproduced_inside_the_rounding_envelope(report):
    assert report["reproduction"]["n_checks_ok"] == report["reproduction"]["n_checks"]
    assert report["reproduction"]["worst"]["dev_over_tolerance"] == 0.0


def test_domain_seconds_deviations_stay_below_0p15(all_rounds):
    fields = (
        "allocated_domain_s",
        "idle",
        "interference",
        "baseline_slack",
        "waste_domain_s",
        "t_serial_list_s",
    )
    for entry in all_rounds:
        for field in fields:
            check = entry["checks"][field]
            assert check["dev"] <= 0.15, (field, entry["pointer"], check)


# --------------------------------------------------------------------------
# closure of the waste column
# --------------------------------------------------------------------------
def test_closing_identity_holds_on_every_round(all_rounds):
    for entry in all_rounds:
        assert abs(entry["closure"]["closure_residual_domain_s"]) <= 0.15
        stored = entry["closure_from_stored_components"]
        assert abs(stored["closure_residual_domain_s"]) <= 0.15


def test_closure_summary_reports_the_stored_components_residual(report):
    closure = report["closure_summary"]
    assert closure["max_abs_closure_residual_domain_s"] <= 0.15
    assert closure["max_abs_closure_residual_from_stored_components_domain_s"] <= 0.15


def test_stored_components_overshoot_waste_by_two_slack(all_rounds):
    for entry in all_rounds:
        closure = entry["closure"]
        assert closure["components_sum_minus_waste_domain_s"] > 0.0
        assert closure["components_sum_minus_two_slack_abs_dev_domain_s"] <= 0.15


def test_documented_definition_exceeds_column_by_one_slack(all_rounds):
    for entry in all_rounds:
        closure = entry["closure"]
        gap = closure["documented_idle_plus_interference_minus_waste_domain_s"]
        assert gap > 0.0
        assert abs(gap - closure["two_baseline_slack_domain_s"] / 2.0) <= 0.15


def test_two_term_decomposition_sums_to_the_waste_column(all_rounds):
    for entry in all_rounds:
        two = entry["closure_two_term_decomposition_domain_s"]
        assert (
            abs(two["idle"] + two["concurrency_excess"] - entry["closure"]["waste_domain_s"])
            <= 0.15
        )


def test_measurement_rounds_overshoot_is_material(report):
    measured = report["findings"][0]["measurement_rounds_only"]
    assert measured["n_rounds"] == 19
    assert measured["min_overshoot_pct_of_allocated"] > 10.0
    assert measured["max_overshoot_pct_of_allocated"] < 40.0


# --------------------------------------------------------------------------
# CPU accounting behind the busy column
# --------------------------------------------------------------------------
def test_class_table_exceeds_rusage_on_almost_every_round(measurement_rounds):
    ratios = [r["diagnostics"]["class_over_rusage"] for r in measurement_rounds]
    assert sum(1 for x in ratios if x > 1.0 + 1e-6) == 18
    assert max(ratios) > 1.05


def test_sampler_agrees_with_the_class_table(measurement_rounds):
    ratios = [r["diagnostics"]["sampler_over_class"] for r in measurement_rounds]
    assert len(ratios) == 19
    assert min(ratios) > 0.99
    assert max(ratios) < 1.01


def test_corrected_utilisation_tracks_the_sampler(measurement_rounds):
    corrected = [
        abs(
            r["diagnostics"]["utilisation_from_class_table"]
            - r["diagnostics"]["utilisation_sampled"]
        )
        for r in measurement_rounds
    ]
    stored = [
        abs(r["checks"]["utilisation"]["recomputed"] - r["diagnostics"]["utilisation_sampled"])
        for r in measurement_rounds
    ]
    assert max(corrected) <= 0.01
    assert max(stored) >= 0.05


def test_gap_is_bounded_by_six_percent_of_allocated(measurement_rounds):
    gaps = [r["diagnostics"]["gap_pct_of_allocated"] for r in measurement_rounds]
    assert max(gaps) <= 6.5
    assert max(gaps) >= 5.0


# --------------------------------------------------------------------------
# target evaluation, report tables, evidence consistency
# --------------------------------------------------------------------------
def test_declared_utilisation_target_is_not_met(report):
    target = report["utilisation_target"]
    assert target["declared"] == 0.8
    assert target["n_meeting_whole_run"] == 0
    assert target["n_meeting_steady_window"] == 0
    assert target["n_meeting_whole_run_from_class_table"] == 0
    assert target["max_whole_run"] < 0.8
    assert target["max_whole_run_from_class_table"] < 0.8


def test_report_tables_are_reproduced_from_the_evidence(report):
    claims = report["doc_claims"]
    assert claims["n"] >= 80
    assert claims["n_not_reproduced"] == 0


def test_container_smoke_domain_count_mismatch_is_flagged(report):
    smoke = [f for f in report["files"] if f["is_smoke"]]
    assert len(smoke) == 1
    domains = smoke[0]["rounds"][0]["node_domains"]
    assert domains["mismatch"] is True
    assert domains["declared"] == 1
    assert domains["used"] == 2


# --------------------------------------------------------------------------
# synthetic cases: the audit must not flag a ledger that closes
# --------------------------------------------------------------------------
def _synthetic(solo_cpu_a: float, waste: float | None = None) -> tuple[dict, dict]:
    cores, n_domains, slots = 4, 2, 1
    solo = {
        "a": {"wall_mean_s": 10.0, "cpu_mean_s": solo_cpu_a},
        "b": {"wall_mean_s": 5.0, "cpu_mean_s": 20.0},
    }
    rec = {
        "round": 1,
        "wall_s": 20.0,
        "allocated_domain_s": 40.0,
        "busy_domain_s": 30.0,
        "t_serial_list_s": 15.0,
        "per_class": {
            "a": {"n": 1, "cpu_mean_s": 80.0, "wall_mean_s": 20.0},
            "b": {"n": 1, "cpu_mean_s": 40.0, "wall_mean_s": 10.0},
        },
        "waste_domain_s": 25.0 if waste is None else waste,
        "utilisation": 0.75,
        "effective_efficiency": 0.375,
        "speedup_vs_single_domain": 0.75,
        "waste_pct_of_allocated": 62.5,
    }
    return rec, {"cores": cores, "n_domains": n_domains, "slots": slots, "solo": solo}


def test_synthetic_closed_ledger_is_not_flagged():
    rec, cfg = _synthetic(solo_cpu_a=40.0)
    re_ = mod.recompute_round(rec, cfg["solo"], cfg["cores"], cfg["n_domains"], cfg["slots"])
    assert re_["baseline_slack"] == pytest.approx(0.0, abs=1e-9)
    closure = mod.closure_from_values(
        re_["idle"], re_["interference"], re_["baseline_slack"], re_["waste"], 40.0
    )
    assert abs(closure["closure_residual_domain_s"]) <= 1e-9
    assert abs(closure["components_sum_minus_waste_domain_s"]) <= 1e-9


def test_synthetic_open_ledger_shows_the_two_slack_overshoot():
    rec, cfg = _synthetic(solo_cpu_a=20.0)
    re_ = mod.recompute_round(rec, cfg["solo"], cfg["cores"], cfg["n_domains"], cfg["slots"])
    assert re_["baseline_slack"] == pytest.approx(5.0, abs=1e-9)
    closure = mod.closure_from_values(
        re_["idle"], re_["interference"], re_["baseline_slack"], re_["waste"], 40.0
    )
    assert abs(closure["closure_residual_domain_s"]) <= 1e-9
    assert closure["components_sum_minus_waste_domain_s"] == pytest.approx(10.0, abs=1e-9)


def test_synthetic_wrong_waste_column_is_detected():
    # a producer that stored idle + interference + slack as the waste column
    closure = mod.closure_from_values(10.0, 20.0, 5.0, 35.0, 40.0)
    assert abs(closure["closure_residual_domain_s"]) > 0.15
    # the components then sum to the column, so only the closing identity catches it
    assert abs(closure["components_sum_minus_waste_domain_s"]) <= 1e-9
    assert closure["components_sum_over_waste_ratio"] == pytest.approx(1.0, abs=1e-9)


def test_minimal_missing_items_recovers_a_known_gap():
    used, combo = mod.minimal_missing_items([100.0, 50.0], [10, 10], 250.0)
    assert used == 3
    assert combo == (2, 1)
    assert mod.minimal_missing_items([100.0, 50.0], [10, 10], -1.0)[0] is None


def test_value_cell_parsing():
    parsed = mod.parse_value_cell("0.6356 (0.6334 to 0.6377)")
    assert parsed["mean"] == 0.6356 and parsed["min"] == 0.6334 and parsed["max"] == 0.6377
    assert parsed["decimals"] == 4
    assert mod.parse_value_cell("0.7504")["mean"] == 0.7504
    assert mod.parse_value_cell("slow (565 GiB)") is None
    assert mod.parse_value_cell("`job_name`") is None


def test_boundary_comparison_is_not_a_failure():
    assert mod.within(0.1, 0.1)
    assert mod.within(0.1000000000004, 0.1)
    assert not mod.within(0.11, 0.1)


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
def test_cli_writes_json_and_exit_codes(tmp_path):
    out = tmp_path / "audit.json"
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(REPO), "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == mod.SCHEMA
    assert payload["n_rounds"] == 20
    strict = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(REPO), "--strict"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert strict.returncode == 1


def test_markdown_report_is_rendered_from_the_audit(report):
    text = mod.render_markdown(report)
    assert "F1" in text and "F4" in text
    assert text.count("\n| `docs/evidence/") == report["n_rounds"]
    measured = report["findings"][0]["measurement_rounds_only"]
    assert ("%.2f" % measured["max_overshoot_pct_of_allocated"]) in text
    assert ("%.4f" % report["utilisation_target"]["max_whole_run"]) in text
