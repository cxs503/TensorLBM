from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x59_stationarity_gate as x59


@pytest.mark.parametrize(
    ("dof", "expected"),
    [
        (1, 12.706204736432095),
        (2, 4.302652729911275),
        (10, 2.2281388519649385),
        (31, 2.0395134463964064),
    ],
)
def test_student_t_quantiles_match_fixed_reference(dof: int, expected: float) -> None:
    assert x59.student_t_ppf975(dof) == pytest.approx(expected, rel=1.0e-9)


@pytest.mark.parametrize("dof", [0, -1, True, 1.5])
def test_student_t_rejects_invalid_dof(dof) -> None:
    with pytest.raises(ValueError):
        x59.student_t_ppf975(dof)


def test_fractional_ftt_counterexample_is_rejected() -> None:
    case = next(case for case in x59.build_cases() if case["name"] == "fractional_ftt_false_positive")
    result = x59._case_result(case)
    assert result["n_post_warmup_samples"] == 80
    assert result["n_complete_ftt_blocks"] == 7
    assert result["ci95_pct_ftt_blocks"] is None
    assert result["stationary"] is False
    assert "fewer_than_required_complete_ftt_blocks" in result["reasons"]


def test_large_dof_counterexample_uses_student_t() -> None:
    case = next(
        case
        for case in x59.build_cases()
        if case["name"] == "large_dof_normal_approx_false_positive"
    )
    result = x59._case_result(case)
    assert result["n_complete_ftt_blocks"] == 32
    assert result["t_critical_975"] == pytest.approx(2.0395134463964064, rel=1.0e-12)
    assert result["ci95_pct_normal_approx"] == pytest.approx(0.9800000000000024, rel=1.0e-12)
    assert result["ci95_pct_ftt_blocks"] == pytest.approx(1.0197567231982057, rel=1.0e-12)
    assert result["stationary"] is False
    assert "ci95_exceeds_threshold" in result["reasons"]


@pytest.mark.parametrize("case", x59.build_cases(), ids=lambda case: case["name"])
def test_regression_corpus_matches_predeclared_expectation(case) -> None:
    result = x59._case_result(case)
    assert result["stationary"] is case["expected_stationary"]


def test_fractional_block_bounds_use_ceiling_convention() -> None:
    assert x59._ftt_block_bounds(0, 10.5) == (0, 11)
    assert x59._ftt_block_bounds(1, 10.5) == (11, 21)
    assert x59._ftt_block_bounds(6, 10.5) == (63, 74)
    assert x59._complete_ftt_block_count(80, 10.5) == 7
    assert x59._complete_ftt_block_count(84, 10.5) == 8


def test_fractional_exact_boundary_passes_with_eight_blocks() -> None:
    result = x59.assess_stationarity(
        [0.003142] * 105,
        total_steps=105,
        warmup_steps=21,
        flow_through_steps=10.5,
    )
    assert result["n_complete_ftt_blocks"] == 8
    assert result["stationary"] is True


def test_integer_seven_and_eight_block_boundary() -> None:
    seven = x59.assess_stationarity(
        [0.003142] * 90, total_steps=90, warmup_steps=20, flow_through_steps=10.0
    )
    eight = x59.assess_stationarity(
        [0.003142] * 100, total_steps=100, warmup_steps=20, flow_through_steps=10.0
    )
    assert seven["n_complete_ftt_blocks"] == 7
    assert seven["stationary"] is False
    assert eight["n_complete_ftt_blocks"] == 8
    assert eight["stationary"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_steps": 0, "warmup_steps": 0, "flow_through_steps": 10.0},
        {"total_steps": True, "warmup_steps": 0, "flow_through_steps": 10.0},
        {"total_steps": 10, "warmup_steps": -1, "flow_through_steps": 10.0},
        {"total_steps": 10, "warmup_steps": 10, "flow_through_steps": 10.0},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": 0.0},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": math.nan},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": 0.5},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": 10.0, "min_blocks": 1},
        {
            "total_steps": 10,
            "warmup_steps": 0,
            "flow_through_steps": 10.0,
            "min_window_fraction": 0.0,
        },
    ],
)
def test_invalid_scalar_inputs_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        x59.assess_stationarity([0.003142] * 10, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ci_threshold_pct": -1.0},
        {"ci_threshold_pct": math.nan},
        {"half_window_diff_threshold_pct": math.inf},
        {"trend_threshold_pct": -0.1},
    ],
)
def test_invalid_thresholds_are_rejected(kwargs) -> None:
    base = {
        "total_steps": 10,
        "warmup_steps": 0,
        "flow_through_steps": 10.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        x59.assess_stationarity([0.003142] * 10, **base)


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"len\(values\)"):
        x59.assess_stationarity(
            [0.003142] * 9, total_steps=10, warmup_steps=0, flow_through_steps=10.0
        )


def test_nonfinite_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        x59.assess_stationarity(
            [0.003142, math.nan], total_steps=2, warmup_steps=0, flow_through_steps=1.0
        )


def test_non_1d_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        x59.assess_stationarity(
            np.ones((2, 2)), total_steps=4, warmup_steps=0, flow_through_steps=1.0
        )


def test_exact_warmup_and_window_boundaries_satisfy_preconditions() -> None:
    result = x59.assess_stationarity(
        [0.003142] * 100,
        total_steps=100,
        warmup_steps=80,
        flow_through_steps=10.0,
    )
    assert result["precondition_warmup_ge_2ftt"] is True
    assert result["precondition_window_ge_20pct"] is True
    assert result["stationary"] is False


def test_benchmark_audit_reproduces_x46_classifications() -> None:
    payload = x59.audit_benchmark()
    assert payload["n_runs"] == 4
    assert payload["n_stationary"] == 0
    assert payload["n_not_stationary"] == 4
    assert payload["n_classification_agreements"] == 4
    assert payload["max_shared_numeric_relative_difference"] <= 1.0e-12
    assert all(row["result"]["n_complete_ftt_blocks"] == 0 for row in payload["runs"].values())


def test_payload_reproduces_two_high_severity_repairs() -> None:
    payload = x59.build_payload()
    assert payload["summary"]["n_cases"] == 13
    assert payload["summary"]["n_x59_matches_expected"] == 13
    assert payload["summary"]["n_x53_false_positives"] == 2
    assert payload["summary"]["n_repaired_x53_false_positives"] == 2
    assert payload["summary"]["n_archived_classification_agreements"] == 4
    assert payload["summary"]["max_shared_numeric_relative_difference"] <= 1.0e-12
    assert payload["disposition"] == "pending_independent_review"


def test_payload_is_deterministic() -> None:
    assert x59._canonical(x59.build_payload()) == x59._canonical(x59.build_payload())


def test_evidence_round_trip_and_check(tmp_path: Path) -> None:
    payload = x59.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x59.write_evidence(payload, out, md_out)
    assert x59.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"].endswith("/v1")


def test_check_rejects_tampered_json(tmp_path: Path) -> None:
    payload = x59.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x59.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x59_matches_expected"] = 0
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x59.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path) -> None:
    payload = x59.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x59.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x59.check_evidence(out, md_out)


def test_markdown_contains_key_numbers() -> None:
    text = x59.render_markdown(x59.build_payload())
    assert "X59 expectation matches: **13/13**" in text
    assert "X53 false positives reproduced: **2**; repaired by X59: **2**" in text
    assert "1.0197567231982057%" in text
    assert "0.98000000000000242%" in text
    assert "Archived classification agreements: **4/4**" in text


def test_scope_records_no_solver_or_remote_work() -> None:
    scope = x59.build_payload()["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert len(scope["x59_source_sha256"]) == 64
    assert len(scope["x53_source_sha256"]) == 64
    assert len(scope["x46_evidence_sha256"]) == 64


def test_selftest_cli_returns_zero(capsys) -> None:
    assert x59.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero_after_write(tmp_path: Path, capsys) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x59.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x59.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
