#!/usr/bin/env python3
"""Contract and adversarial tests for the X120 boundary-variant micro audit."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

from tools.suboff_accuracy import x120_boundary_variants as x

EVIDENCE = Path(__file__).resolve().parents[2] / "docs" / "suboff_accuracy" / "X120_boundary_variants.json"
PAYLOAD = json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _set(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(payload: dict[str, Any]) -> None:
        target: Any = payload
        parts = path.split(".")
        for part in parts[:-1]:
            if isinstance(target, list):
                target = target[int(part)]
            else:
                target = target[part]
        last = parts[-1]
        if isinstance(target, list):
            target[int(last)] = value
        else:
            target[last] = value

    return mutate


def _pop(path: str) -> Callable[[dict[str, Any]], None]:
    def mutate(payload: dict[str, Any]) -> None:
        target: Any = payload
        parts = path.split(".")
        for part in parts[:-1]:
            if isinstance(target, list):
                target = target[int(part)]
            else:
                target = target[part]
        last = parts[-1]
        if isinstance(target, list):
            target.pop(int(last))
        else:
            target.pop(last)

    return mutate


def _append_run(payload: dict[str, Any]) -> None:
    payload["runs"].append(copy.deepcopy(payload["runs"][0]))


MUTATIONS = [
    _set("schema", "wrong"),
    _set("prereg", "prereg/other.json"),
    _set("prereg_before_run", False),
    _set("scope.Ls", [20]),
    _set("scope.variants", list(reversed(x.VARIANTS))),
    _set("scope.steps", 79),
    _set("scope.remote_jobs", 1),
    _pop("runs.0"),
    _append_run,
    _set("runs.1.run_id", "x120_L20_baseline"),
    _set("runs.1.variant", "unknown"),
    _set("runs.1.steps", 79),
    _set("runs.1.steps_completed", 79),
    _set("runs.1.finite", False),
    _set("runs.1.ct_normalization", "wrong denominator"),
    _set("runs.1.C_T_ref", 0.003142),
    _set("runs.1.C_T", math.nan),
    _pop("runs.1.ct_series.0"),
    _pop("runs.1.force_series.0"),
    _set("runs.1.ct_series.0", math.nan),
    _set("runs.1.ct_series_sha256", "0" * 64),
    _set("runs.1.C_T", PAYLOAD["runs"][1]["C_T"] + 1.0),
    _set("runs.1.force_series.0", PAYLOAD["runs"][1]["force_series"][0] + 1.0),
    _set("runs.1.stationarity.stationary", True),
    _set("runs.1.stationarity.label", "定常"),
    _set("runs.1.stationarity.failed", None),
    _set("runs.1.geometry.all_geometry_gates_pass", False),
    _set("baseline_repeat.20.max_abs_ct_delta", 1.0),
    _set("baseline_repeat.20.bitwise_identical", False),
    _pop("pairwise.20.0"),
    _set("pairwise.20.0.max_abs_ct_delta", 1.0),
    _pop("synthetic_probe.rows.0"),
    _set("synthetic_probe.rows.1.variant", "baseline"),
    _set("synthetic_probe.rows.1.active", False),
    _set("synthetic_probe.rows.1.contract_pass", False),
    _set("synthetic_probe.rows.0.max_abs_population_delta", 1.0),
    _set("adjudication.production_max_abs_ct_delta", 1.0),
    _set("adjudication.hypothesis_supported", True),
    _set("adjudication.label", "SUPPORTED"),
    _pop("schema"),
]


def test_checked_in_evidence_validates() -> None:
    x.validate_payload(PAYLOAD)


def test_predeclared_zero_difference_prediction_is_falsified() -> None:
    adj = PAYLOAD["adjudication"]
    assert adj["hypothesis_supported"] is False
    assert adj["label"] == "FALSIFIED"
    assert adj["production_max_abs_ct_delta"] > 1.0e-3
    assert adj["production_max_abs_force_delta"] > 1.0e-4


@pytest.mark.parametrize("run", PAYLOAD["runs"], ids=[run["run_id"] for run in PAYLOAD["runs"]])
def test_every_production_run_is_explicitly_unstationary(run: dict[str, Any]) -> None:
    st = run["stationarity"]
    assert st["stationary"] is False
    assert st["label"] == "未定常"
    assert st["failed"] == "warmup_lt_2_ftt"
    assert st["warmup_ftt"] < 2.0
    assert st["sample_fraction"] == pytest.approx(0.75)
    assert st["ci95_pct"] is None
    assert st["half_mean_diff_pct"] > 2.0
    assert st["trend_pct"] > 1.0


@pytest.mark.parametrize("L", x.DEFAULT_LS)
def test_geometry_gates_pass(L: int) -> None:
    geometry = x._geometry_record(L)
    assert geometry["all_geometry_gates_pass"] is True
    assert geometry["gates"]["Cb"]["rel_err_pct"] <= 3.0
    assert geometry["gates"]["L_over_D"]["rel_err_pct"] <= 1.0
    assert geometry["gates"]["D_over_L"]["rel_err_pct"] <= 1.0
    assert geometry["nearest_boundary_cells"] > 0
    assert geometry["acoustic_round_trip_steps"] < x.DEFAULT_STEPS


@pytest.mark.parametrize("L", x.DEFAULT_LS)
def test_baseline_repeat_is_bitwise_identical(L: int) -> None:
    record = PAYLOAD["baseline_repeat"][str(L)]
    assert record["bitwise_identical"] is True
    assert record["max_abs_ct_delta"] == 0.0
    assert record["max_abs_force_delta"] == 0.0


@pytest.mark.parametrize("row", PAYLOAD["synthetic_probe"]["rows"], ids=[row["variant"] for row in PAYLOAD["synthetic_probe"]["rows"]])
def test_synthetic_operator_contracts(row: dict[str, Any]) -> None:
    assert row["contract_pass"] is True
    if row["variant"] == "baseline":
        assert row["active"] is False
        assert row["max_abs_population_delta"] == 0.0
    else:
        assert row["active"] is True
        assert row["max_abs_population_delta"] > 1.0e-6


def test_synthetic_probe_is_reproducible() -> None:
    assert x.synthetic_probe() == PAYLOAD["synthetic_probe"]


@pytest.mark.parametrize(
    "override",
    [
        {"L": True},
        {"L": 25},
        {"steps": 79},
        {"warmup": 80},
        {"u_in": math.nan},
        {"u_in": 0.2},
        {"reynolds": 0.0},
        {"resolved_reynolds": False},
        {"reynolds": "1000"},
    ],
)
def test_invalid_run_specs_are_rejected(override: dict[str, Any]) -> None:
    spec = {"L": 20, "steps": 80, "warmup": 20, "u_in": 0.06, "reynolds": 1000.0, "resolved_reynolds": 1000.0}
    spec.update(override)
    with pytest.raises((TypeError, ValueError)):
        x.validate_spec(**spec)


def test_unknown_boundary_variant_is_rejected() -> None:
    state = x._synthetic_state()
    with pytest.raises(ValueError):
        x.apply_boundary_variant(state, "unknown", 0.06)


def test_boundary_rejects_wrong_rank() -> None:
    with pytest.raises(ValueError):
        x.apply_boundary_variant(torch.zeros(19, 4, 4), "baseline", 0.06)


def test_boundary_rejects_wrong_lattice() -> None:
    with pytest.raises(ValueError):
        x.apply_boundary_variant(torch.zeros(27, 4, 4, 4), "baseline", 0.06)


def test_boundary_rejects_nonfinite_state() -> None:
    state = x._synthetic_state()
    state[0, 0, 0, 0] = math.nan
    with pytest.raises(ValueError):
        x.apply_boundary_variant(state, "baseline", 0.06)


@pytest.mark.parametrize("mutator", MUTATIONS, ids=[f"mutation_{i:02d}" for i in range(len(MUTATIONS))])
def test_predeclared_evidence_mutations_fail_closed(mutator: Callable[[dict[str, Any]], None]) -> None:
    payload = copy.deepcopy(PAYLOAD)
    mutator(payload)
    with pytest.raises((TypeError, ValueError)):
        x.validate_payload(payload)


def test_no_remote_or_gpu_work_is_claimed() -> None:
    assert PAYLOAD["scope"]["remote_jobs"] == 0
    assert PAYLOAD["scope"]["gpu_jobs"] == 0
    assert all(run["job_id"] is None for run in PAYLOAD["runs"])


def test_main_anchor_comparison_is_not_applicable() -> None:
    assert all(run["C_T_ref"] is None and run["rel_err"] is None for run in PAYLOAD["runs"])


def test_force_histories_reproduce_from_ct() -> None:
    for run in PAYLOAD["runs"]:
        assert run["force_series"] == pytest.approx([ct * run["denominator"] for ct in run["ct_series"]], rel=1.0e-14, abs=1.0e-15)
        assert run["force_mean"] == pytest.approx(sum(run["force_series"]) / len(run["force_series"]), rel=1.0e-14)


def test_all_series_hashes_reproduce() -> None:
    for run in PAYLOAD["runs"]:
        assert x._canonical_sha256(run["ct_series"]) == run["ct_series_sha256"]


def test_markdown_is_deterministic_and_reports_falsification() -> None:
    first = x.render_markdown(PAYLOAD)
    second = x.render_markdown(PAYLOAD)
    assert first == second
    assert "Adjudication: FALSIFIED" in first
    assert "0.02151988043" in first
    assert "Production variants are active within 80 steps" in first


def test_baseline_midplane_field_is_present() -> None:
    run = next(run for run in PAYLOAD["runs"] if run["L"] == 20 and run["variant"] == "baseline" and not run["repeat"])
    field = run["field_midplane"]
    assert field["step"] == 80
    assert len(field["speed"]) == 20
    assert len(field["speed"][0]) == 40
    assert len(field["solid"]) == 20
    assert len(field["solid"][0]) == 40


def test_comparison_figure_renders(tmp_path: Path) -> None:
    path = tmp_path / "x120_comparison.png"
    x.render_figure(PAYLOAD, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.stat().st_size > 10_000


def test_field_figure_renders(tmp_path: Path) -> None:
    path = tmp_path / "x120_field.png"
    x.render_field_figure(PAYLOAD, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.stat().st_size > 10_000
