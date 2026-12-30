from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if path not in sys.path:
        sys.path.insert(0, path)

import x146_inlet_profile_sensitivity as x  # noqa: E402

EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X146_inlet_profile_sensitivity.json"
PAYLOAD = json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_checked_in_evidence_validates() -> None:
    x.validate_payload(PAYLOAD)


def test_scope_is_micro_only() -> None:
    assert PAYLOAD["scope"]["remote_jobs"] == 0
    assert PAYLOAD["scope"]["gpu_jobs"] == 0
    assert PAYLOAD["scope"]["solver_steps"] == 800
    assert PAYLOAD["scope"]["Ls"] == [20, 30]


def test_run_order_and_count() -> None:
    assert [(run["L"], run["variant"], run["repeat"]) for run in PAYLOAD["runs"]] == x._expected_records()
    assert len(PAYLOAD["runs"]) == 10


@pytest.mark.parametrize("run", PAYLOAD["runs"], ids=[run["run_id"] for run in PAYLOAD["runs"]])
def test_every_run_is_finite_and_explicitly_unstationary(run: dict) -> None:
    assert run["finite"] is True
    assert run["steps_completed"] == 80
    assert all(math.isfinite(value) for value in run["ct_series"])
    assert run["stationarity"]["stationary"] is False
    assert run["stationarity"]["label"] == "未定常"
    assert run["stationarity"]["warmup_ftt"] < 2.0
    assert run["stationarity"]["n_complete_ftt_blocks"] == 0
    assert run["stationarity"]["ci95_pct"] is None


@pytest.mark.parametrize("L", x.DEFAULT_LS)
def test_domain_flow_through_is_two_hull_lengths(L: int) -> None:
    runs = [run for run in PAYLOAD["runs"] if run["L"] == L]
    assert all(run["flow_through_steps"] == pytest.approx(2.0 * L / x.DEFAULT_U_IN) for run in runs)


@pytest.mark.parametrize("L", x.DEFAULT_LS)
def test_geometry_gates_pass(L: int) -> None:
    geometry = x._geometry_record(L)
    assert geometry["all_geometry_gates_pass"] is True
    assert geometry["gates"]["Cb"]["rel_err_pct"] <= 3.0
    assert geometry["gates"]["L_over_D"]["rel_err_pct"] <= 1.0
    assert geometry["gates"]["D_over_L"]["rel_err_pct"] <= 1.0


@pytest.mark.parametrize("L", x.DEFAULT_LS)
def test_baseline_repeat_is_bitwise_identical(L: int) -> None:
    record = PAYLOAD["baseline_repeat"][str(L)]
    assert record["bitwise_identical"] is True
    assert record["max_abs_ct_delta"] == 0.0
    assert record["max_abs_force_delta"] == 0.0


@pytest.mark.parametrize("kind", x.VARIANTS[1:])
def test_profiles_have_fixed_bulk_mean(kind: str) -> None:
    profile = x.inlet_profile_2d(kind, 20, 20, x.DEFAULT_U_IN)
    assert float(profile.mean()) == pytest.approx(x.DEFAULT_U_IN, rel=1.0e-14)
    assert bool(torch.isfinite(profile).all())
    assert float(profile.min()) > 0.0


def test_nonuniform_profiles_are_shape_changes_not_bulk_changes() -> None:
    uniform = x.inlet_profile_2d("uniform", 20, 20, x.DEFAULT_U_IN)
    parabolic = x.inlet_profile_2d("parabolic", 20, 20, x.DEFAULT_U_IN)
    power7 = x.inlet_profile_2d("power7", 20, 20, x.DEFAULT_U_IN)
    assert float(parabolic[10, 10]) > float(uniform[10, 10])
    assert float(power7[10, 10]) > float(uniform[10, 10])
    assert float(parabolic[0, 10]) < float(uniform[0, 10])
    assert float(power7[0, 10]) < float(uniform[0, 10])


def test_synthetic_probe_contracts() -> None:
    probe = x.synthetic_probe()
    assert probe["all_nonbaseline_active"] is True
    assert probe["all_contracts_pass"] is True
    assert all(row["outgoing_unchanged"] for row in probe["rows"][1:])


def test_profile_comparison_count_and_windows() -> None:
    rows = PAYLOAD["profile_comparisons"]
    assert len(rows) == 4
    assert all(row["window_samples"] == 12 for row in rows)
    assert {row["profile"] for row in rows} == {"parabolic", "power7"}


def test_adjudication_recomputes_from_rows() -> None:
    rows = PAYLOAD["profile_comparisons"]
    adj = PAYLOAD["adjudication"]
    assert adj["max_tail_abs_delta_pct"] == pytest.approx(max(row["tail_abs_delta_pct"] for row in rows))
    assert adj["n_tail_gt_2pct"] == sum(row["tail_exceeds_2pct"] for row in rows)
    assert adj["n_persistent_ge_0p8"] == sum(row["persistent_ge_0p8"] for row in rows)
    assert adj["hypothesis_supported"] is bool(adj["n_tail_gt_2pct"] or adj["n_persistent_ge_0p8"])


def test_main_anchor_is_not_claimed() -> None:
    assert all(run["C_T_ref"] is None and run["rel_err"] is None for run in PAYLOAD["runs"])
    assert "not evaluated" in x.render_markdown(PAYLOAD)
    assert "待独立复核" in x.render_markdown(PAYLOAD)


def test_markdown_is_deterministic() -> None:
    assert x.render_markdown(PAYLOAD) == x.render_markdown(copy.deepcopy(PAYLOAD))


def test_checked_in_markdown_matches_renderer() -> None:
    md = REPO_ROOT / "docs" / "suboff_accuracy" / "X146_inlet_profile_sensitivity.md"
    assert md.read_text(encoding="utf-8") == x.render_markdown(PAYLOAD)


def test_figure_renders(tmp_path: Path) -> None:
    path = tmp_path / "x146.png"
    x.render_figure(PAYLOAD, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.stat().st_size > 10_000


@pytest.mark.parametrize("kind", ["unknown", "production", ""])
def test_invalid_profile_kind_is_rejected(kind: str) -> None:
    with pytest.raises(ValueError):
        x.inlet_profile_2d(kind, 20, 20, x.DEFAULT_U_IN)


@pytest.mark.parametrize("u_bulk", [0.0, -0.1, 0.2, math.nan, math.inf, True])
def test_invalid_bulk_speed_is_rejected(u_bulk) -> None:
    with pytest.raises((TypeError, ValueError)):
        x.inlet_profile_2d("uniform", 20, 20, u_bulk)


def test_boundary_rejects_wrong_rank() -> None:
    with pytest.raises(ValueError):
        x.apply_inlet_variant(torch.zeros(19, 4, 4), "uniform", x.DEFAULT_U_IN)


def test_boundary_rejects_nonfinite_state() -> None:
    state = x._synthetic_state()
    state[0, 0, 0, 0] = math.nan
    with pytest.raises(ValueError):
        x.apply_inlet_variant(state, "uniform", x.DEFAULT_U_IN)


def test_stationarity_helper_accepts_constant_long_series() -> None:
    result = x.diagnostic_stationarity(
        [0.1] * 80,
        total_steps=100,
        warmup_steps=20,
        flow_through_steps=5.0,
    )
    assert result["stationary"] is True
    assert result["n_complete_ftt_blocks"] == 16
    assert result["ci95_pct"] == pytest.approx(0.0)


def test_stationarity_helper_rejects_short_series() -> None:
    result = x.diagnostic_stationarity(
        [0.1] * 60,
        total_steps=80,
        warmup_steps=20,
        flow_through_steps=2.0 * 20 / x.DEFAULT_U_IN,
    )
    assert result["stationary"] is False
    assert "warmup_lt_2_ftt" in result["reasons"]
    assert "fewer_than_8_complete_ftt_blocks" in result["reasons"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p["runs"][0].__setitem__("C_T", 999.0),
        lambda p: p["runs"][0].__setitem__("flow_through_steps", 1.0),
        lambda p: p["runs"][0]["force_series"].__setitem__(0, 999.0),
        lambda p: p["runs"][0]["stationarity"].__setitem__("label", "定常"),
        lambda p: p["runs"][1]["profile"].__setitem__("bulk_mean", 0.12),
        lambda p: p["baseline_repeat"]["20"].__setitem__("bitwise_identical", False),
        lambda p: p["profile_comparisons"][0].__setitem__("tail_abs_delta_pct", 999.0),
        lambda p: p["scope"].__setitem__("u_in", 0.12),
        lambda p: p["scope"].__setitem__("remote_jobs", 1),
        lambda p: p["adjudication"].__setitem__("label", "FALSIFIED_MICRO"),
    ],
    ids=[
        "ct_mean",
        "flow_through",
        "force_series",
        "stationarity_label",
        "profile_bulk",
        "repeat_flag",
        "comparison",
        "scope_speed",
        "remote_jobs",
        "adjudication",
    ],
)
def test_predeclared_evidence_mutations_fail_closed(mutator) -> None:
    payload = copy.deepcopy(PAYLOAD)
    mutator(payload)
    with pytest.raises((TypeError, ValueError, KeyError)):
        x.validate_payload(payload)
