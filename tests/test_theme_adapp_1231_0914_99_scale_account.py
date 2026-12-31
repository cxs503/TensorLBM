"""Invariants of the L=120 sharded-AD scale account (theme-adapp-1231-0914-99).

The account must (a) parse the in-repository measurement table without retyping,
(b) fit a memory model with R^2 >= 0.9, (c) keep the node-hour arithmetic
self-consistent, (d) pick the cheapest *feasible* path, and (e) pass the
L=12 -> L=120 time-extrapolation and N-scaling checks.
"""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import theme_adapp_1231_0914_99_l120_ad_scale_account as acct  # noqa: E402

DOC = os.path.join(ROOT, "docs", "suboff_ad_shard.md")
OUT = os.path.join(ROOT, "docs", "theme-adapp-1231-0914-99")


@pytest.fixture(scope="module")
def rows():
    return acct.parse_scaling_table(DOC)


@pytest.fixture(scope="module")
def account(rows):
    cals = {}
    for L in (12.0, 24.0):
        with open(os.path.join(OUT, "calibration_L%d.json" % int(L)), encoding="utf-8") as fh:
            cals[L] = json.load(fh)
    return acct.build_account(rows, cals[12.0], cals[24.0])


def test_table_parsed(rows):
    assert len(rows) >= 6
    for r in rows:
        assert r["run"].startswith(("W1S", "W4P"))
        assert r["ad_step_s"] > 0.0
        assert r["rss_max_gb"] >= r["rss_min_gb"] > 0.0
        assert r["ranks"] >= 1
        assert r["mlups"] > 0.0


def test_memory_model_r2(account):
    assert account["memory_model"]["overall_r2"] >= 0.9
    for g in ("W1S", "W4P"):
        m = account["memory_model"][g]
        assert m["r2"] >= 0.9
        assert m["n"] >= 3


def test_paths_complete_and_consistent(account):
    paths = account["paths"]
    assert len(paths) >= 6
    for p in paths:
        expect = p["ranks"] * 100.0 * p["ad_step_s"] / 3600.0
        assert abs(p["node_hours_per_100_steps"] - expect) < 1e-12
        assert p["fits_domain_32gb"] == (p["rss_max_gb"] <= acct.DOMAIN_GB)
        assert p["node_hours_per_100_steps_bf16"] == pytest.approx(
            p["node_hours_per_100_steps"] * acct.BF16_WALL_RATIO
        )


def test_cheapest_feasible_consistent(account):
    ch = account["cheapest_feasible"]
    feas = [p for p in account["paths"] if p["fits_domain_32gb"]]
    assert feas
    assert ch["node_hours_per_100_steps"] == min(
        p["node_hours_per_100_steps"] for p in feas
    )
    assert ch["rss_max_gb"] <= acct.DOMAIN_GB


def test_extrapolation_checks_pass(account):
    c = account["checks"]
    assert c["memory_r2_pass"]
    assert c["time_extrapolation_pass"]
    assert c["n_scaling_pass"]
    assert c["t120_pred_s"] > 0.0
    assert c["n24_over_n12"] == pytest.approx(8.0, rel=1e-9)


def test_artifacts_on_disk_match(account):
    for name in (
        "scale_account.json",
        "scale_account.md",
        "calibration_L12.json",
        "calibration_L24.json",
    ):
        assert os.path.exists(os.path.join(OUT, name))
    with open(os.path.join(OUT, "scale_account.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["cheapest_feasible"]["run"] == account["cheapest_feasible"]["run"]
    assert data["memory_model"]["overall_r2"] == pytest.approx(
        account["memory_model"]["overall_r2"], abs=1e-12
    )
    assert data["n_measured_rows"] == account["n_measured_rows"]
