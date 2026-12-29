"""Tests for the X58 adversarial viscosity-floor audit."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.suboff_accuracy import x58_viscosity_floor_audit as X

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/suboff_accuracy/X58_viscosity_floor_audit.json"


@pytest.fixture(scope="module")
def payload():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_schema_and_scope(payload):
    assert payload["schema"] == X.SCHEMA
    assert "no solver case and no C_T" in payload["scope"]
    assert "C_T" not in payload
    assert payload["all_checks_pass"] is True


def test_payload_digest_is_bound_to_raw_evidence(payload):
    body = dict(payload)
    digest = body.pop("payload_sha256")
    assert digest == X.payload_sha256(body)
    tampered = copy.deepcopy(body)
    tampered["dense_scan"]["rows"][0]["log_linear_e"] += 1.0e-6
    assert X.payload_sha256(tampered) != digest


def test_source_hashes_match_repository(payload):
    src = payload["source_sha256"]
    assert src["x17_tool_sha256"] == X._sha256(ROOT / "tools/suboff_accuracy/x17_fp32_viscosity_recovery.py")
    assert src["x17_evidence_sha256"] == X._sha256(ROOT / "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json")
    assert src["x58_tool_sha256"] == X._sha256(Path(X.__file__))


def test_published_x17_points_are_reproduced(payload):
    rows = payload["published_reproduction"]
    assert len(rows) == 2
    assert all(r["pass"] for r in rows)
    assert max(r["relative_difference"] for r in rows) <= 1.0e-3
    assert rows[0]["x58_log_linear_e"] == pytest.approx(-0.010655517358495237, rel=1.0e-12)
    assert rows[1]["x58_log_linear_e"] == pytest.approx(-0.047493169914992084, rel=1.0e-12)


def test_dense_scan_has_multiple_below_floor_passes(payload):
    rows = payload["dense_scan"]["rows"]
    assert len(rows) == 61
    assert rows == sorted(rows, key=lambda r: r["eps"])
    below = [r for r in rows if r["below_x17_floor"]]
    passes = [r for r in below if r["log_linear_decision"] == "PASS"]
    both = [r for r in below if r["log_linear_decision"] == r["endpoint_decision"] == "PASS"]
    assert len(below) == 54
    assert len(passes) >= 3
    assert len(both) >= 3
    assert all(r["eps"] < payload["x17_floor"] for r in both)


def test_nonmonotone_adjacent_pair_is_real(payload):
    pairs = payload["adjacent_below_floor_disagreements"]
    assert len(pairs) >= 1
    for r in pairs:
        assert r["eps_lo"] < r["eps_hi"] < payload["x17_floor"]
        assert r["decision_lo"] != r["decision_hi"]
        assert (r["decision_lo"] == "PASS") == (abs(r["e_lo"]) <= X.PASS_GATE)
        assert (r["decision_hi"] == "PASS") == (abs(r["e_hi"]) <= X.PASS_GATE)


def test_selected_counterexample_has_large_window_span(payload):
    selected = payload["selected_counterexample"]
    assert selected is not None
    assert selected["eps"] < payload["x17_floor"]
    assert selected["window_e_range"] >= 0.05
    assert [w["steps"] for w in selected["windows"]] == list(X.WINDOWS)
    assert {w["log_linear_decision"] for w in selected["windows"]} == {"PASS", "FAIL"}


def test_selected_estimators_agree_at_every_window(payload):
    selected = payload["selected_counterexample"]
    assert selected is not None
    for w in selected["windows"]:
        assert w["log_linear_decision"] == w["endpoint_decision"]
        assert len(w["trace"]) == w["steps"] + 1
        assert all(math.isfinite(x) for x in w["trace"])


def test_stored_counterexample_metrics_recompute_from_raw_trace(payload):
    selected = payload["selected_counterexample"]
    assert selected is not None
    for w in selected["windows"]:
        trace = np.asarray(w["trace"], dtype=np.float64)
        fit = X.fit_log_linear(trace, X.ANCHOR_TAU)
        end = X.fit_endpoint(trace, X.ANCHOR_TAU)
        assert fit["e"] == pytest.approx(w["log_linear_e"], rel=1.0e-12, abs=1.0e-15)
        assert end["e"] == pytest.approx(w["endpoint_e"], rel=1.0e-12, abs=1.0e-15)
        assert fit["decision"] == w["log_linear_decision"]
        assert end["decision"] == w["endpoint_decision"]


def test_production_micro_run_reproduces_selected_600_step_row(payload):
    selected = payload["selected_counterexample"]
    assert selected is not None
    stored = next(w for w in selected["windows"] if w["steps"] == 600)
    got = X.measure(X.ANCHOR_TAU, torch.float32, selected["eps"], 600)
    assert got["log_linear"]["e"] == pytest.approx(stored["log_linear_e"], rel=1.0e-12, abs=1.0e-15)
    assert got["endpoint"]["e"] == pytest.approx(stored["endpoint_e"], rel=1.0e-12, abs=1.0e-15)


def test_fp64_control_matches_closed_form(payload):
    control = payload["fp64_control"]
    assert control["max_relative_error"] <= 1.0e-12
    trace = np.asarray(control["trace"], dtype=np.float64)
    n = np.arange(len(trace), dtype=np.float64)
    expected = control["eps"] * control["c_exact"] ** n
    assert np.max(np.abs(trace - expected) / np.abs(expected)) == pytest.approx(
        control["max_relative_error"], rel=1.0e-12
    )


def test_stress_mode_is_normalized_and_conserved(payload):
    h = X.stress_mode_vector()
    moments = X.stress_mode_moments(h)
    assert moments == payload["stress_mode_moments"]
    assert abs(moments["mass"]) <= 1.0e-14
    assert max(abs(x) for x in moments["momentum"]) <= 1.0e-14
    assert moments["stress_xy"] == pytest.approx(1.0, abs=1.0e-14)
    assert moments["max_abs_entry"] == pytest.approx(0.25, abs=1.0e-14)


def test_exact_synthetic_decay_is_recovered_by_both_estimators():
    tau = X.ANCHOR_TAU
    c = 1.0 - 1.0 / tau
    n = np.arange(601, dtype=np.float64)
    trace = 0.01 * c ** n
    for fit in (X.fit_log_linear(trace, tau), X.fit_endpoint(trace, tau)):
        assert fit["status"] == "fitted"
        assert fit["c_eff"] == pytest.approx(c, rel=1.0e-12)
        assert abs(fit["e"]) <= 1.0e-10
        assert fit["decision"] == "PASS"


def test_stalled_and_vanished_traces_fail_closed():
    tau = X.ANCHOR_TAU
    stalled = np.full(601, 1.0e-3)
    vanished = np.full(601, 1.0e-3)
    vanished[10:] = 0.0
    assert X.fit_endpoint(stalled, tau)["decision"] == "FAIL"
    assert X.fit_log_linear(stalled, tau)["decision"] == "FAIL"
    assert X.fit_endpoint(vanished, tau)["decision"] in {"FAIL", "NOT_RUN"}
    assert X.fit_log_linear(vanished, tau)["status"] == "vanished"


def test_invalid_operator_inputs_are_rejected():
    with pytest.raises(ValueError, match="eps"):
        X.production_stress_trace(X.ANCHOR_TAU, torch.float32, 0.0, 20)
    with pytest.raises(ValueError, match="steps"):
        X.production_stress_trace(X.ANCHOR_TAU, torch.float32, 0.01, 3)


def test_nonfinite_trace_is_not_classified_as_pass():
    trace = np.linspace(1.0e-3, 2.0e-3, 601)
    trace[300] = float("nan")
    assert X.fit_log_linear(trace, X.ANCHOR_TAU)["decision"] == "NOT_RUN"
    assert X.fit_endpoint(trace, X.ANCHOR_TAU)["decision"] == "NOT_RUN"
