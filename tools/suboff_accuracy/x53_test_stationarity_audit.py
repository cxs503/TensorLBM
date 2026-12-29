"""Tests for the X53 fail-closed stationarity gate and X06 audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x53_stationarity_audit as x53


@pytest.mark.parametrize("case", x53.synthetic_cases(), ids=lambda case: case["name"])
def test_x53_matches_preregistered_expectation(case):
    result = x53.assess_stationarity(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["stationary"] is case["expected_stationary"]


@pytest.mark.parametrize(
    "case",
    x53.synthetic_cases()[:3],
    ids=lambda case: case["name"],
)
def test_x06_fails_open_on_preregistered_counterexamples(case):
    result = x53._run_x06(case)
    assert bool(result["stationary"]) is True
    assert case["expected_stationary"] is False


def test_x06_positive_control_passes():
    case = x53.synthetic_cases()[3]
    assert bool(x53._run_x06(case)["stationary"]) is True


def test_x06_negative_controls_fail():
    for case in x53.synthetic_cases()[4:]:
        assert bool(x53._run_x06(case)["stationary"]) is False


def test_payload_summary_reproduces_three_defects():
    payload = x53.build_payload()
    assert payload["summary"] == {
        "n_x06_misclassified": 3,
        "n_x53_misclassified": 0,
        "n_x06_false_positives": 3,
        "n_benchmark_stationary_agree": 4,
        "n_benchmark_runs": 4,
        "max_benchmark_numeric_rel_diff": 0.0,
    }


def test_payload_is_deterministic():
    assert x53._canonical(x53.build_payload()) == x53._canonical(x53.build_payload())


def test_benchmark_crosscheck_has_four_agreeing_rows():
    rows = x53.benchmark_crosscheck()
    assert len(rows) == 4
    assert all(row["stationary_agree"] for row in rows)
    assert all(row["max_numeric_rel_diff"] <= 1e-12 for row in rows)
    assert all(row["comparisons"]["stationary"]["x46"] is False for row in rows)
    assert all(row["comparisons"]["stationary"]["x53"] is False for row in rows)


def test_benchmark_crosscheck_compares_all_required_fields():
    rows = x53.benchmark_crosscheck()
    expected = {
        "stationary",
        "half_mean_drift_pct",
        "trend_pct",
        "ci95_pct_ftt_blocks",
        "post_warmup_mean",
        "window_fraction",
        "warmup_ftt",
        "n_ftt_blocks",
    }
    assert all(set(row["comparisons"]) == expected for row in rows)


def test_evidence_round_trip_and_check(tmp_path: Path):
    payload = x53.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x53.write_evidence(payload, out, md_out)
    assert x53.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"].endswith("/v1")


def test_check_rejects_tampered_json(tmp_path: Path):
    payload = x53.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x53.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x06_misclassified"] = 0
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x53.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path):
    payload = x53.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x53.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x53.check_evidence(out, md_out)


def test_markdown_contains_key_numbers():
    text = x53.render_markdown(x53.build_payload())
    assert "X06 misclassifications: **3**" in text
    assert "X53 misclassifications: **0**" in text
    assert "Benchmark agreement: **4/4**" in text
    assert "maximum numeric relative difference: **0.000e+00**" in text


def test_scope_records_no_solver_or_remote_work():
    scope = x53.build_payload()["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert len(scope["x06_source_sha256"]) == 64
    assert len(scope["x46_source_sha256"]) == 64


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_steps": 0, "warmup_steps": 0, "flow_through_steps": 1.0},
        {"total_steps": True, "warmup_steps": 0, "flow_through_steps": 1.0},
        {"total_steps": 2, "warmup_steps": -1, "flow_through_steps": 1.0},
        {"total_steps": 2, "warmup_steps": 2, "flow_through_steps": 1.0},
        {"total_steps": 2, "warmup_steps": 0, "flow_through_steps": 0.0},
        {"total_steps": 2, "warmup_steps": 0, "flow_through_steps": math.nan},
    ],
)
def test_invalid_scalar_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        x53.assess_stationarity([1.0, 1.0], **kwargs)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="len\\(values\\)"):
        x53.assess_stationarity(
            [1.0, 1.0], total_steps=3, warmup_steps=0, flow_through_steps=1.0
        )


def test_nonfinite_values_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        x53.assess_stationarity(
            [1.0, math.nan], total_steps=2, warmup_steps=0, flow_through_steps=1.0
        )


def test_non_1d_values_are_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        x53.assess_stationarity(
            np.ones((2, 2)), total_steps=4, warmup_steps=0, flow_through_steps=1.0
        )


def test_invalid_block_and_window_thresholds_are_rejected():
    with pytest.raises(ValueError, match="min_blocks"):
        x53.assess_stationarity(
            [1.0, 1.0], total_steps=2, warmup_steps=0, flow_through_steps=1.0, min_blocks=1
        )
    with pytest.raises(ValueError, match="min_window_fraction"):
        x53.assess_stationarity(
            [1.0, 1.0], total_steps=2, warmup_steps=0, flow_through_steps=1.0,
            min_window_fraction=0.0,
        )


def test_exact_warmup_and_window_boundaries_satisfy_preconditions():
    result = x53.assess_stationarity(
        [0.003142] * 100,
        total_steps=100,
        warmup_steps=80,
        flow_through_steps=10.0,
    )
    assert result["precondition_warmup_ge_2ftt"] is True
    assert result["precondition_window_ge_20pct"] is True
    assert result["stationary"] is False  # only two FTT blocks exist


def test_seven_ftt_blocks_fail_but_eight_blocks_pass():
    common = {"flow_through_steps": 10.0}
    seven = x53.assess_stationarity(
        [0.003142] * 100, total_steps=100, warmup_steps=30, **common
    )
    eight = x53.assess_stationarity(
        [0.003142] * 100, total_steps=100, warmup_steps=20, **common
    )
    assert seven["n_ftt_blocks"] == 7
    assert seven["ci95_pct_ftt_blocks"] is None
    assert seven["stationary"] is False
    assert eight["n_ftt_blocks"] == 8
    assert eight["ci95_pct_ftt_blocks"] <= 1e-12
    assert eight["stationary"] is True


def test_nonunit_dt_case_has_protocol_blocks_and_x06_alias():
    case = x53.synthetic_cases()[2]
    result = x53.assess_stationarity(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert case["x06_dt"] == 2.0
    assert case["x06_flow_through_time"] / case["x06_dt"] == case["flow_through_steps"]
    assert result["n_ftt_blocks"] == 16
    assert result["ci95_pct_ftt_blocks"] > 1.0
    assert result["trend_pct"] == 0.0
    assert result["stationary"] is False


def test_relative_difference_null_and_boolean_semantics():
    assert x53._rel_diff(None, None) == 0.0
    assert x53._rel_diff(None, 1.0) is None
    assert x53._rel_diff(True, True) == 0.0
    assert math.isinf(x53._rel_diff(True, False))


def test_selftest_cli_returns_zero(capsys):
    assert x53.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero_after_write(tmp_path: Path, capsys):
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x53.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x53.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
