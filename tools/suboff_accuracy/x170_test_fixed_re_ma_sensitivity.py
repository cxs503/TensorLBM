"""Invariant and mutation tests for the X170 fixed-Re Mach experiment."""

from __future__ import annotations

import copy
import math

import pytest

from tools.suboff_accuracy import x170_fixed_re_ma_sensitivity as x170


def _fake_run(L: int, u_in: float, repeat: bool) -> dict:
    schedule = x170._schedule(L, u_in)
    steps = int(schedule["steps"])
    warmup = int(schedule["warmup_steps"])
    ct_all = [0.2 + 1.0e-5 * index + 1.0e-4 * math.sin(index / 7.0) for index in range(steps)]
    ct_series = ct_all[warmup:]
    area = 0.315764851302 * float(L) ** 2
    denominator = 0.5 * u_in**2 * area
    force = [value * denominator for value in ct_series]
    stationarity = x170.assess_stationarity(
        ct_all,
        total_steps=steps,
        warmup_steps=warmup,
        flow_through_steps=float(schedule["flow_through_steps"]),
    )
    artifact = {
        "configuration": {
            "tau": 0.5 + 3.0 * u_in * L / x170.DEFAULT_RE,
            "wall_nu": u_in * L / x170.DEFAULT_RE,
            "collision_nu": u_in * L / x170.DEFAULT_RE,
        },
        "result": {
            "finite": True,
            "diverged_at_step": None,
            "steps_completed": steps,
            "reference_area": area,
        },
        "ct_time_series": [{"ct_cv": value} for value in ct_all],
    }
    return {
        "run_id": f"x170_L{L}_u{u_in:.2f}" + ("_repeat" if repeat else ""),
        "L": L,
        "u_in": u_in,
        "Ma": u_in * math.sqrt(3.0),
        "Re": x170.DEFAULT_RE,
        "resolved_Re": x170.DEFAULT_RE,
        "repeat": repeat,
        "shape_zyx": [L, L, 2 * L],
        "cells_total": 2 * L**3,
        "tau": artifact["configuration"]["tau"],
        "wall_nu": artifact["configuration"]["wall_nu"],
        "collision_nu": artifact["configuration"]["collision_nu"],
        "flow_through_steps": float(schedule["flow_through_steps"]),
        "warmup_steps": warmup,
        "sample_steps": int(schedule["sample_steps"]),
        "steps": steps,
        "warmup_ftt": float(schedule["warmup_ftt"]),
        "sample_ftt": float(schedule["sample_ftt"]),
        "sample_fraction": float(schedule["sample_fraction"]),
        "reference_area": area,
        "denominator": denominator,
        "ct_normalization": x170.CT_NORMALIZATION,
        "ct_all": ct_all,
        "ct_series": ct_series,
        "force_series": force,
        "C_T": x170._mean(ct_series),
        "force_mean": x170._mean(force),
        "stationarity": stationarity,
        "geometry": {"all_geometry_gates_pass": True},
        "artifact": artifact,
        "finite": True,
        "steps_completed": steps,
        "wall_s": 1.0,
        "s_per_step": 1.0 / steps,
        "source_commit": "a" * 40,
        "date": "2026-12-30T00:00:00+00:00",
        "note": "synthetic invariant test; never used as physical evidence",
    }


def _payload() -> dict:
    runs = [
        _fake_run(L, u_in, repeat)
        for L in x170.DEFAULT_LS
        for u_in in x170.DEFAULT_U_IN
        for repeat in (False, True)
    ]
    return x170.assemble_payload(
        runs, source_commit="a" * 40, created_at="2026-12-30T00:00:00+00:00"
    )


def test_schedule_l20_u003_is_aligned_to_declared_ftt():
    row = x170._schedule(20, 0.03)
    assert row["flow_through_steps"] == pytest.approx(40.0 / 0.03)
    assert row["warmup_steps"] == 14
    assert row["sample_steps"] == 80
    assert row["steps"] == 94
    assert row["sample_ftt"] == pytest.approx(0.06, rel=1.0e-12)


def test_schedule_l30_u009_is_aligned_to_declared_ftt():
    row = x170._schedule(30, 0.09)
    assert row["warmup_steps"] == 7
    assert row["sample_steps"] == 40
    assert row["steps"] == 47
    assert row["sample_ftt"] == pytest.approx(0.06, rel=1.0e-12)


@pytest.mark.parametrize("L", x170.DEFAULT_LS)
@pytest.mark.parametrize("u_in", x170.DEFAULT_U_IN)
def test_every_schedule_samples_at_least_the_declared_window(L, u_in):
    row = x170._schedule(L, u_in)
    assert row["sample_ftt"] >= x170.SAMPLE_FTT - 1.0e-12
    assert row["sample_ftt"] < x170.SAMPLE_FTT + 1.0 / row["flow_through_steps"] + 1.0e-12
    assert row["warmup_ftt"] >= x170.WARMUP_FTT - 1.0e-12
    assert row["warmup_ftt"] < x170.WARMUP_FTT + 1.0 / row["flow_through_steps"] + 1.0e-12


def test_mach_ladder_matches_frozen_values():
    assert [value * math.sqrt(3.0) for value in x170.DEFAULT_U_IN] == pytest.approx(
        [0.05196152422706632, 0.10392304845413263, 0.15588457268119894]
    )


@pytest.mark.parametrize("L", x170.DEFAULT_LS)
def test_real_micro_geometry_passes_frozen_gates(L):
    geometry = x170._geometry_record(L)
    assert geometry["all_geometry_gates_pass"] is True
    assert geometry["nearest_boundary_cells"] > 0


def test_linear_fit_recovers_exact_line():
    fit = x170._linear_fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
    assert fit["slope"] == pytest.approx(2.0)
    assert fit["intercept"] == pytest.approx(1.0)
    assert fit["r2"] == pytest.approx(1.0)


def test_linear_fit_constant_series_has_zero_slope_and_unit_r2():
    fit = x170._linear_fit([0.0, 1.0, 2.0], [4.0, 4.0, 4.0])
    assert fit["slope"] == pytest.approx(0.0)
    assert fit["r2"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "span,expected",
    [
        (0.999, "NOT_DETECTED_MICRO"),
        (1.0, "INCONCLUSIVE_MICRO"),
        (5.0, "INCONCLUSIVE_MICRO"),
        (5.001, "DETECTED_MICRO"),
    ],
)
def test_predeclared_span_thresholds_are_exact(span, expected):
    assert x170._classify_span(span) == expected


def test_micro_stationarity_has_explicit_structural_failures():
    run = _fake_run(20, 0.06, False)
    stationarity = run["stationarity"]
    assert stationarity["stationary"] is False
    assert stationarity["warmup_ftt"] < 2.0
    assert stationarity["n_complete_ftt_blocks"] == 0
    assert stationarity["ci95_pct_ftt_blocks"] is None
    assert "warmup_lt_2_ftt" in stationarity["reasons"]
    assert "fewer_than_required_complete_ftt_blocks" in stationarity["reasons"]


def test_assemble_requires_all_twelve_predeclared_runs():
    runs = [_fake_run(20, 0.03, False)]
    with pytest.raises(ValueError, match="predeclared order"):
        x170.assemble_payload(runs, source_commit="a" * 40, created_at="now")


def test_assemble_rejects_nonidentical_repeat():
    runs = [
        _fake_run(L, u_in, repeat)
        for L in x170.DEFAULT_LS
        for u_in in x170.DEFAULT_U_IN
        for repeat in (False, True)
    ]
    runs[1]["ct_series"][0] += 1.0e-6
    with pytest.raises(ValueError, match="not bitwise identical"):
        x170.assemble_payload(runs, source_commit="a" * 40, created_at="now")


def test_canonical_payload_validates():
    payload = _payload()
    x170.validate_payload(payload)
    assert len(payload["repeat_checks"]) == 6
    assert len(payload["ledger_rows"]) == 12
    assert payload["adjudication"] == "NOT_DETECTED_MICRO"


def test_validation_rejects_reynolds_mutation():
    payload = _payload()
    payload["runs"][0]["Re"] = 999.0
    with pytest.raises(ValueError, match="Reynolds"):
        x170.validate_payload(payload)


def test_validation_rejects_schedule_mutation():
    payload = _payload()
    payload["runs"][0]["sample_steps"] += 1
    with pytest.raises(ValueError, match="schedule mismatch"):
        x170.validate_payload(payload)


def test_validation_rejects_mach_mutation():
    payload = _payload()
    payload["runs"][0]["Ma"] *= 2.0
    with pytest.raises(ValueError, match="Mach"):
        x170.validate_payload(payload)


def test_validation_rejects_ct_mean_mutation():
    payload = _payload()
    payload["runs"][0]["C_T"] += 1.0e-4
    with pytest.raises(ValueError, match="C_T mean"):
        x170.validate_payload(payload)


def test_validation_rejects_ct_hash_mutation():
    payload = _payload()
    payload["runs"][0]["ct_series_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="C_T series hash"):
        x170.validate_payload(payload)


def test_validation_rejects_nonfinite_series():
    payload = _payload()
    payload["runs"][0]["ct_series"][0] = math.nan
    with pytest.raises(ValueError, match="invalid C_T"):
        x170.validate_payload(payload)


def test_validation_rejects_force_normalization_mutation():
    payload = _payload()
    payload["runs"][0]["force_series"][0] *= 1.01
    with pytest.raises(ValueError, match="force series"):
        x170.validate_payload(payload)


def test_validation_rejects_raw_artifact_hash_mutation():
    payload = _payload()
    payload["runs"][0]["artifact_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="raw artifact hash"):
        x170.validate_payload(payload)


def test_validation_rejects_raw_history_rebinding():
    payload = _payload()
    payload["runs"][0]["artifact"]["ct_time_series"][0]["ct_cv"] += 1.0e-3
    with pytest.raises(ValueError, match="raw artifact"):
        x170.validate_payload(payload)


def test_validation_rejects_comparison_mutation():
    payload = _payload()
    payload["comparisons"][0]["max_rel_span_pct"] += 1.0
    with pytest.raises(ValueError, match="comparison table"):
        x170.validate_payload(payload)


def test_validation_rejects_adjudication_mutation():
    payload = _payload()
    payload["adjudication"] = "DETECTED_MICRO"
    with pytest.raises(ValueError, match="adjudication"):
        x170.validate_payload(payload)


def test_validation_rejects_ledger_mutation():
    payload = _payload()
    payload["ledger_rows"][0]["C_T"] += 1.0
    with pytest.raises(ValueError, match="ledger rows"):
        x170.validate_payload(payload)


def test_validation_rejects_stationary_micro_label():
    payload = _payload()
    payload["runs"][0]["stationarity"]["stationary"] = True
    with pytest.raises(ValueError, match="non-stationary"):
        x170.validate_payload(payload)


def test_validation_rejects_geometry_failure():
    payload = _payload()
    payload["runs"][0]["geometry"]["all_geometry_gates_pass"] = False
    with pytest.raises(ValueError, match="geometry gate"):
        x170.validate_payload(payload)


def test_markdown_contains_decision_and_limitations():
    text = x170.render_markdown(_payload())
    assert "Adjudication: NOT_DETECTED_MICRO" in text
    assert "non-stationary" in text
    assert "待独立复核" in text
    assert "验证通过" not in text


def test_deepcopy_mutation_does_not_change_source_runs():
    runs = [
        _fake_run(L, u_in, repeat)
        for L in x170.DEFAULT_LS
        for u_in in x170.DEFAULT_U_IN
        for repeat in (False, True)
    ]
    before = copy.deepcopy(runs)
    payload = x170.assemble_payload(runs, source_commit="a" * 40, created_at="now")
    payload["runs"][0]["ct_series"][0] += 1.0
    assert runs == before


def test_audit_record_is_bound_and_severity_ranked():
    payload = _payload()
    audit = payload["audit"]
    assert audit["reviewed_source_commit"] == payload["source_commit"]
    assert audit["disposition"] == "REQUEST_CHANGES_TO_CAUSAL_INTERPRETATION"
    assert [item["severity"] for item in audit["findings"]] == [
        "BLOCKING", "HIGH", "MEDIUM", "LOW"
    ]


def test_validation_rejects_unbound_audit_commit():
    payload = _payload()
    payload["audit"]["reviewed_source_commit"] = "b" * 40
    with pytest.raises(ValueError, match="audit source commit"):
        x170.validate_payload(payload)


def test_validation_rejects_unranked_audit_findings():
    payload = _payload()
    payload["audit"]["findings"].reverse()
    with pytest.raises(ValueError, match="severity-ranked"):
        x170.validate_payload(payload)


def test_validation_rejects_audit_evidence_value_mutation():
    payload = _payload()
    payload["audit"]["evidence_values"]["repeat_max_abs_ct_delta"] = 1.0
    with pytest.raises(ValueError, match="audit evidence values"):
        x170.validate_payload(payload)


def test_independent_standard_library_recompute_passes():
    from tools.suboff_accuracy import x170_independent_recompute as independent

    result = independent.recompute(_payload())
    assert result["passed"] is True
    assert result["hash_mismatches"] == 0
    assert result["repeat_mismatches"] == 0


def test_independent_recompute_detects_ct_mean_mutation():
    from tools.suboff_accuracy import x170_independent_recompute as independent

    payload = _payload()
    payload["runs"][0]["C_T"] += 1.0e-6
    assert independent.recompute(payload)["passed"] is False


def test_independent_recompute_detects_repeat_mutation():
    from tools.suboff_accuracy import x170_independent_recompute as independent

    payload = _payload()
    payload["runs"][1]["ct_series"][0] += 1.0e-6
    assert independent.recompute(payload)["passed"] is False
