"""Regression tests for the independent X49 numerical/provenance audit."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

TOOL = Path(__file__).with_name("x106_x49_numerical_provenance_audit.py")
SPEC = importlib.util.spec_from_file_location("x106_audit", TOOL)
assert SPEC and SPEC.loader
x106 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x106)
ROOT = TOOL.resolve().parents[2]


def _series(steps: int = 2000, warmup: int = 200, ftt: float = 100.0) -> list[dict[str, float | int]]:
    return [
        {"step": i + 1, "ct_cv": 0.003142 * (1.0 + 0.001 * math.sin(i / 7.0))}
        for i in range(steps)
    ]


def _assess(series, *, warmup=200, steps=2000, ftt=100.0):
    return x106.assess_run_independent(
        series, nx=ftt, lattice_speed=1.0, warmup_steps=warmup, total_steps=steps
    )


def test_strict_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(x106.DuplicateKeyError):
        x106.load_json_strict(path)


def test_strict_json_rejects_nonfinite_constants(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(x106.AuditError, match="non-finite"):
        x106.load_json_strict(path)


def test_payload_hash_verifies_and_detects_tamper() -> None:
    payload = {"a": 1, "b": [2, 3]}
    payload["payload_sha256"] = x106.payload_hash(payload)
    assert x106.verify_payload_hash(payload, "synthetic") == payload["payload_sha256"]
    payload["a"] = 2
    with pytest.raises(x106.AuditError, match="hash mismatch"):
        x106.verify_payload_hash(payload, "synthetic")


def test_x49_audit_hash_convention_is_exposed() -> None:
    audit = x106.load_json_strict(ROOT / x106.AUDIT_REL)
    results = x106.load_json_strict(ROOT / x106.RESULTS_REL)
    verdict = x106.load_json_strict(ROOT / x106.VERDICT_REL)
    info = x106.verify_x49_audit_hash(
        audit, results_hash=results["payload_sha256"], verdict_hash=verdict["payload_sha256"]
    )
    assert info["standard_verification_pass"] is False
    assert info["stored"] == info["x49_preoverwrite_body_hash"]
    assert info["standard_final_body_hash"] != info["stored"]


def test_stationary_synthetic_sequence_passes() -> None:
    result = _assess(_series())
    assert result["stationary"] is True
    assert result["n_ftt_blocks"] >= 8
    assert result["ci95_pct_ftt_blocks"] <= 1.0


def test_ramp_sequence_is_not_stationary() -> None:
    series = [{"step": i + 1, "ct_cv": 0.001 + 0.005 * i / 1999} for i in range(2000)]
    assert _assess(series)["stationary"] is False


def test_insufficient_warmup_is_not_stationary() -> None:
    result = _assess(_series(), warmup=100)
    assert result["warmup_ftt"] == 1.0
    assert result["precondition_warmup_ge_2ftt"] is False


def test_too_few_flow_through_blocks_is_not_stationary() -> None:
    result = _assess(_series(steps=900), warmup=200, steps=900)
    assert result["n_ftt_blocks"] == 7
    assert result["ci95_pct_ftt_blocks"] is None
    assert result["stationary"] is False


def test_sampling_window_below_twenty_percent_is_not_stationary() -> None:
    result = _assess(_series(), warmup=1900)
    assert result["window_fraction"] < 0.20
    assert result["precondition_window_ge_20pct"] is False


def test_trend_above_one_percent_is_not_stationary() -> None:
    series = [{"step": i + 1, "ct_cv": 0.003142 * 1.02} for i in range(1000)]
    series.extend({"step": 1001 + i, "ct_cv": 0.003142 * (0.98 + 0.08 * i / 999)} for i in range(1000))
    result = _assess(series)
    assert result["half_mean_drift_pct"] <= 2.0
    assert result["trend_pct"] > 1.0
    assert result["stationary"] is False


def test_block_ci_above_one_percent_is_not_stationary() -> None:
    series = []
    for block in range(20):
        value = 0.003142 * (1.03 if block % 2 == 0 else 0.97)
        series.extend({"step": block * 100 + i + 1, "ct_cv": value} for i in range(100))
    result = _assess(series)
    assert result["half_mean_drift_pct"] <= 2.0
    assert result["trend_pct"] <= 1.0
    assert result["ci95_pct_ftt_blocks"] > 1.0
    assert result["stationary"] is False


@pytest.mark.parametrize("nx,speed", [(0.0, 1.0), (100.0, 0.0), (math.nan, 1.0), (100.0, math.inf)])
def test_flow_through_rejects_invalid_inputs(nx: float, speed: float) -> None:
    with pytest.raises(x106.AuditError):
        x106.flow_through_steps(nx, speed)


def test_baseline_numeric_reproduction_passes() -> None:
    evidence = x106.build_evidence(ROOT)
    numeric = evidence["numeric_reproduction"]
    assert numeric["n_runs"] == 4
    assert numeric["pass"] is True
    assert numeric["max_C_T_relative_difference"] <= 1e-12
    assert numeric["max_stationarity_relative_difference"] <= 1e-12


def test_baseline_source_hashes_bind_omitted_tools() -> None:
    evidence = x106.build_evidence(ROOT)
    hashes = evidence["source_hashes"]
    for rel in (x106.X49_TOOL_REL, x106.X46_TOOL_REL, x106.X06_TOOL_REL, x106.REFERENCE_REL):
        assert rel in hashes
        assert len(hashes[rel]) == 64


def test_baseline_findings_include_hash_provenance_and_scope() -> None:
    evidence = x106.build_evidence(ROOT)
    ids = {finding["id"] for finding in evidence["findings"]}
    assert ids == {
        "F00_audit_hash_convention",
        "F01_provenance_gap",
        "F02_blocking_scope",
        "F03_strict_scope",
    }


def test_baseline_decision_is_fail_closed() -> None:
    evidence = x106.build_evidence(ROOT)
    decision = evidence["independent_decision"]
    assert decision["n_primary"] == 3
    assert decision["n_primary_stationary"] == 0
    assert decision["n_numerical_M1_pass"] == 0
    assert decision["S1_pass"] is False
    assert decision["overall_with_S1"] == "FAIL"
    assert decision["diagnostic_not_stationary"] == ["S0-A1-G0"]


def test_baseline_candidate_hashes_are_complete() -> None:
    evidence = x106.build_evidence(ROOT)
    assert set(evidence["candidate_hashes"]) == set(x106.CANDIDATE_RELS)
    assert set(evidence["x49_candidate_payload_hashes"]) == {"results", "verdict", "audit"}


def test_extra_candidate_file_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "docs/suboff_accuracy"
    directory.mkdir(parents=True)
    for rel in x106.CANDIDATE_RELS:
        (directory / Path(rel).name).write_text("{}", encoding="utf-8")
    (directory / "X49_stationarity_aware_extra.json").write_text("{}", encoding="utf-8")
    # _candidate_paths is intentionally repository-relative; this asserts the
    # exact glob contract without copying the full benchmark tree.
    repo = tmp_path
    assert len(x106._candidate_paths(repo)) == 5


def test_predeclared_mutation_matrix_rejects_all() -> None:
    evidence = x106.build_evidence(ROOT)
    mutation = x106.build_mutation_audit(ROOT, evidence)
    assert mutation["n_mutations"] == 20
    assert mutation["n_x106_reject"] == 20
    assert mutation["n_x49_silent_accept"] == 7
    assert mutation["pass"] is True


def test_unpredicted_coordinated_rewrite_is_recorded() -> None:
    evidence = x106.build_evidence(ROOT)
    mutation = x106.build_mutation_audit(ROOT, evidence)
    row = next(row for row in mutation["rows"] if row["mutation_id"] == "M17_coordinated_ct_rewrite")
    assert row["predicted_x49_silent_accept"] is False
    assert row["x49_silent_accept"] is True
    assert row["x106_reject"] is True
    assert mutation["predictions_match"] is False


def test_all_predicted_silent_mutations_are_silent() -> None:
    evidence = x106.build_evidence(ROOT)
    mutation = x106.build_mutation_audit(ROOT, evidence)
    predicted = [row for row in mutation["rows"] if row["predicted_x49_silent_accept"]]
    assert len(predicted) == 6
    assert all(row["x49_silent_accept"] for row in predicted)


def test_markdown_contains_key_numbers() -> None:
    evidence = x106.build_full_evidence(ROOT)
    markdown = x106.render_markdown(evidence)
    assert "4" in markdown
    assert "7/20" in markdown
    assert "20/20" in markdown
    assert "FAIL" in markdown
    assert "F00_audit_hash_convention" in markdown
