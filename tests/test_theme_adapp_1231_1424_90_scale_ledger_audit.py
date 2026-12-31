"""Regression tests for the independent audit of the L=120 scale account.

The audit (``tools/theme_adapp_1231_1424_90_scale_ledger_audit.py``) re-derives
the committed scale ledger from the raw measurement table and the two container
calibration records, and then reports the defects the ledger's own gate does
not test.  These tests pin both halves: the recomputation stays exact, and the
defects stay reproducible (if a later change fixes them, the matching test
fails and has to be updated with the new numbers).
"""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import theme_adapp_1231_1424_90_scale_ledger_audit as audit  # noqa: E402

OUT = os.path.join(ROOT, "docs", "theme-adapp-1231-1424-90")
ART = os.path.join(ROOT, "docs", "theme-adapp-1231-0914-99", "scale_account.json")


@pytest.fixture(scope="module")
def res():
    return audit.build_audit()


def finding(res, fid):
    return next(f for f in res["findings"] if f["id"] == fid)


@pytest.fixture(scope="module")
def committed():
    with open(os.path.join(OUT, "audit_results.json"), encoding="utf-8") as fh:
        return json.load(fh)


def test_raw_table_reproduced(res):
    assert res["sources"]["table_rows"] == 20
    assert res["checks"]["paths_max_rel_diff"] <= 1e-12
    assert all(r["run_matches"] and r["threads_matches"] and r["ranks_matches"]
               for r in res["row_comparison"])
    assert all(r["fits_matches"] for r in res["row_comparison"])


def test_memory_fit_and_extrapolation_reproduced(res):
    assert res["checks"]["memory_fit_match"]
    e = res["extrapolation"]
    assert e["t_pred_implied_rel"] <= 1e-12
    assert e["mlups_2t_rel"] <= 1e-12
    assert abs(e["pred_over_meas_implied"] - 1.2141455775570964) <= 1e-9


def test_a1_l240_factor_is_two_not_the_files_own_l3_law(res):
    for g, v in res["l240"]["factor_backsolved"].items():
        assert abs(v["min"] - 2.0) <= 1e-9, (g, v)
        assert abs(v["max"] - 2.0) <= 1e-9, (g, v)
    assert res["l240"]["l3_factor"] == 8.0
    for g in ("W1S", "W4P"):
        for ranks, row in res["l240"]["comparison"][g].items():
            assert row["ratio_l3_over_artifact"] > 2.5, (g, ranks, row)
    # the disagreement flips four feasibility verdicts
    flips = res["l240"]["flipped_rows"]
    assert len(flips) == 4
    c = res["l240"]["comparison"]
    assert c["W1S"]["8"]["fits_artifact"] is True and c["W1S"]["8"]["fits_l3"] is False
    assert c["W4P"]["16"]["fits_artifact"] is True and c["W4P"]["16"]["fits_l3"] is False
    assert c["W1S"]["16"]["fits_l3"] is True
    # under the file's own L^3 law no W4P rank fits and only W1S 16 ranks does
    assert all(not v["fits_l3"] for v in c["W4P"].values())
    assert [k for k, v in c["W1S"].items() if v["fits_l3"]] == ["16"]


def test_a1_measured_l240_table_contradicts_the_prediction(res):
    lm = res["l240_measured"]
    assert lm["n_ok"] == 2 and lm["n_error"] == 3
    assert abs(lm["doc_cells"]["120"] - 45.7e6) < 1e5
    assert abs(lm["doc_cells"]["240"] - 366.0e6) < 1e5
    assert abs(lm["doc_n240_over_n120"] - 8.0) < 0.05
    # the matched W=1 16-rank run peaked at 21.5 GB, 2.7x the artifact prediction
    assert abs(lm["peak_rss_measured_w1s_w16_gb"] - 21.5) <= 0.05
    assert lm["measured_over_artifact_w1s_w16"] > 2.0
    assert 0.9 < lm["measured_over_l3_w1s_w16"] < 1.2
    # the 8-rank runs were killed by the out-of-memory killer
    assert any("w8" in r for r in lm["oom_runs"])


def test_a8_cell_count_chain_uses_the_ad_step_forward_time(res):
    cc = res["cell_count_chain"]
    assert abs(cc["doc_cells_L120"] - 45.7e6) < 1e5
    # fwd_step_s x MLUPS x 1e6 lands within 5% of the stated cell count
    assert abs(cc["fwd_step_col_over_doc"] - 1.0) < 0.05
    # the artifact's forward_s x MLUPS x 1e6 is 2.4x inflated
    assert 2.2 < cc["artifact_over_doc"] < 2.6
    assert 2.2 < cc["forward_s_over_fwd_step_s"] < 2.6
    assert abs(cc["l3_over_doc"] - 1.0) < 0.05
    assert cc["artifact_over_doc"] > 2.0
    f = finding(res, "A8")
    assert f["severity"] == "high"


def test_a2_resource_unit_changes_the_verdict(res):
    cu = res["cheapest_by_unit"]
    assert cu["artifact_rank_x_time_one_rank_per_node"]["run"] == "W1S_t24_w2"
    assert abs(cu["artifact_rank_x_time_one_rank_per_node"]["domain_hours_100"]
               - 0.5516666666666666) <= 1e-12
    whole = cu["whole_node_hours_single_node_job"]
    assert whole["run"] == "W1S_t24_w16"
    assert whole["node_hours_whole_100"] <= 0.08
    assert cu["thread_hours"]["run"] == "W1S_t24_w2"
    ratio = (cu["artifact_rank_x_time_one_rank_per_node"]["domain_hours_100"]
             / whole["node_hours_whole_100"])
    assert ratio > 7.0
    assert audit.DOMAINS_PER_NODE == 16


def test_a3_baselines_have_a_four_domain_budget(res):
    rows = finding(res, "A3")["evidence"]["baseline_rows"]
    assert len(rows) == 4
    for b in rows:
        assert b["domains"] == 4
        assert b["rss_per_domain_gb"] <= 32.0
        assert b["fits_32gb_per_domain"] is True
    cheapest_baseline = min(b["domain_hours_100"] for b in rows)
    assert cheapest_baseline > 0.5516666666666666


def test_a4_free_memory_column_is_ignored(res):
    viol = res["feasibility"]["free_violations"]
    names = {(v["run"], v["job"]) for v in viol}
    assert ("W4P_t24_w16", "p1u") in names
    row = next(v for v in viol if v["run"] == "W4P_t24_w16" and v["job"] == "p1u")
    assert row["artifact_fits"] is True
    assert row["over_free_gb"] > 0.0
    assert len(res["feasibility"]["contaminated_rows"]) == 3


def test_a5_fit_gate_holds_but_extrapolation_spread_is_finite(res):
    variants = res["memory_fit_variants"]
    for name, v in variants.items():
        for g in ("W1S", "W4P"):
            assert v[g]["r2"] >= 0.9, (name, g, v[g]["r2"])
    spread = res["l240_spread_across_fit_bases"]
    assert max(v["spread_over_min"] for v in spread.values()) < 0.1
    assert spread["W1S_rank16"]["fits_all_bases"] is True
    assert spread["W4P_rank16"]["fits_no_basis"] is True


def test_a6_two_opposing_factors_cancel(res):
    c = res["extrapolation"]["cancellation"]
    assert c["cell_count_factor_over"] > 2.0
    assert c["ad_over_fwd_factor_under"] > 1.5
    assert c["relative_gap"] < 0.05
    assert res["extrapolation"]["pred_over_meas_l3"] < 0.6


def test_findings_severity_ranked(res):
    sev = [f["severity"] for f in res["findings"]]
    assert sev == sorted(sev, key=lambda s: {"high": 0, "medium": 1, "low": 2}[s])
    assert {f["id"] for f in res["findings"]} == {"A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"}


def test_sensitivity_keeps_the_l120_verdict(res):
    sens = res["sensitivity"]
    for key in ("all_rows_domain_hours", "repeat_slowest", "repeat_fastest",
                "drop_load_gt_20", "feasible_by_measured_free", "no_sdf64_rows"):
        assert sens[key]["run"] == "W1S_t24_w2", (key, sens[key])
    whole = sens["whole_node_hours"]
    assert whole["run"] == "W1S_t24_w16"


def test_committed_audit_json_matches_recomputation(committed):
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools",
                                      "theme_adapp_1231_1424_90_scale_ledger_audit.py"),
         "--check", "--out", OUT],
        cwd=ROOT, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")),
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "max_rel_diff=0.000e+00" in out.stdout
    assert committed["checks"]["paths_max_rel_diff"] <= 1e-12
