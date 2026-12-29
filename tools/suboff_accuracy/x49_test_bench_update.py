"""Tests for the X49 stationarity-aware benchmark candidate updater."""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import pytest

from tools.suboff_accuracy import x49_bench_update as x49


@pytest.fixture
def source_repo(tmp_path: Path) -> Path:
    for rel in (
        x49.CASE_REL,
        x49.REFS_REL,
        x49.PUBLISHED_RESULTS_REL,
        x49.PUBLISHED_VERDICT_REL,
        x49.X46_EVIDENCE_REL,
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(x49.REPO / rel, target)
    shutil.copytree(x49.REPO / x49.SOLVER_DIR_REL, tmp_path / x49.SOLVER_DIR_REL)
    return tmp_path


def _build(repo: Path):
    return x49.build_payloads(repo=repo)


def _rewrite(path: Path, mutate) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _stationary_series(*, steps: int = 2000, ftt: float = 100.0, warmup: int = 200) -> list[dict]:
    rng = random.Random(1234)
    return [
        {"step": i + 1, "ct_cv": 0.003142 * (1.0 + 0.005 * rng.uniform(-1.0, 1.0))}
        for i in range(steps)
    ]


def _assess(series: list[dict], *, ftt: float = 100.0, warmup: int = 200, steps: int | None = None):
    return x49.assess_run(
        series,
        nx=ftt,
        lattice_speed=1.0,
        warmup_steps=warmup,
        total_steps=steps if steps is not None else len(series),
    )


def _primary_row(*, stationary: bool, numerical_pass: bool) -> dict:
    return {
        "stationarity": {"stationary": stationary},
        "C_T": {"numerical_pass_5pct": numerical_pass},
        "eligible_M1_pass": stationary and numerical_pass,
    }


def test_real_build_recomputes_four_runs_and_fails_closed(source_repo: Path) -> None:
    results, verdict, audit = _build(source_repo)
    assert audit["all_checks_pass"] is True
    assert len(results["solver_runs"]) == 4
    assert len(results["primary_runs"]) == 3
    assert len(results["diagnostic_runs"]) == 1
    assert verdict["overall"] == "FAIL"
    assert verdict["overall_without_S1"] == "FAIL"
    assert verdict["criteria"]["S1_protocol_stationarity"]["pass"] is False
    assert audit["metrics"]["n_stationary"] == 0
    assert audit["metrics"]["n_primary_stationary"] == 0
    assert audit["metrics"]["n_numerical_M1_pass"] == 0


def test_post_warmup_ct_matches_published_exactly(source_repo: Path) -> None:
    results, _, audit = _build(source_repo)
    assert audit["metrics"]["max_C_T_relative_difference"] == 0.0
    for row in results["solver_runs"]:
        assert row["C_T"]["relative_difference"] == 0.0
        assert row["C_T"]["post_warmup_mean"] == row["C_T"]["published_primary"]


def test_stationarity_matches_x46_exactly(source_repo: Path) -> None:
    results, _, audit = _build(source_repo)
    assert audit["metrics"]["max_stationarity_relative_difference"] == 0.0
    assert all(row["stationarity_matches_X46"] for row in results["solver_runs"])


def test_reference_is_bare_hull_not_appendage(source_repo: Path) -> None:
    results, _, _ = _build(source_repo)
    primary = results["primary_runs"]
    assert primary[0]["C_T"]["reference"] == pytest.approx(0.0031420662705313055, rel=0.0, abs=1e-18)
    assert all(row["C_T"]["reference"] != pytest.approx(0.003667, rel=0.0, abs=1e-12) for row in primary)


def test_all_warmup_conflicts_are_exposed_and_resolved(source_repo: Path) -> None:
    results, verdict, _ = _build(source_repo)
    assert results["summary"]["warmup_metadata_conflicts"] == [
        "S0-A1",
        "S0-A3",
        "S0-A5",
        "S0-A1-G0",
    ]
    for row in results["solver_runs"]:
        meta = row["warmup_metadata"]
        assert meta["declared_warmup_steps"] == 0
        assert meta["window_start_steps"] == 600
        assert meta["effective_warmup_steps"] == 600
        assert meta["conflict"] is True
    assert verdict["honest_flags"]["warmup_metadata_conflicts"] == results["summary"]["warmup_metadata_conflicts"]


def test_payload_hashes_are_deterministic(source_repo: Path) -> None:
    first = _build(source_repo)
    second = _build(source_repo)
    assert first[0]["payload_sha256"] == second[0]["payload_sha256"]
    assert first[1]["payload_sha256"] == second[1]["payload_sha256"]
    assert first[2]["payload_sha256"] == second[2]["payload_sha256"]


def test_source_hashes_are_recorded(source_repo: Path) -> None:
    results, _, _ = _build(source_repo)
    assert len(results["source_files"]) == 9
    assert all(len(value) == 64 for value in results["source_files"].values())


def test_missing_solver_artifact_is_an_error(source_repo: Path) -> None:
    (source_repo / x49.SOLVER_DIR_REL / "S0-A3.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing solver artifact"):
        _build(source_repo)


def test_tampered_force_history_is_detected(source_repo: Path) -> None:
    path = source_repo / x49.SOLVER_DIR_REL / "S0-A1.json"
    _rewrite(path, lambda blob: blob["ct_time_series"][700].__setitem__("ct_cv", 0.2))
    with pytest.raises(ValueError, match="stationarity|C_T"):
        _build(source_repo)


def test_nonfinite_force_history_is_rejected(source_repo: Path) -> None:
    path = source_repo / x49.SOLVER_DIR_REL / "S0-A1.json"
    _rewrite(path, lambda blob: blob["ct_time_series"][700].__setitem__("ct_cv", math.nan))
    with pytest.raises(ValueError, match="non-finite ct_cv"):
        _build(source_repo)


def test_duplicate_step_is_rejected(source_repo: Path) -> None:
    path = source_repo / x49.SOLVER_DIR_REL / "S0-A1.json"
    _rewrite(path, lambda blob: blob["ct_time_series"][700].__setitem__("step", 700))
    with pytest.raises(ValueError, match="step mismatch"):
        _build(source_repo)


def test_tampered_anchor_speed_is_rejected(source_repo: Path) -> None:
    path = source_repo / x49.SOLVER_DIR_REL / "S0-A1.json"
    _rewrite(path, lambda blob: blob["benchmark_meta"].__setitem__("anchor_speed_mps", 3.1))
    with pytest.raises(ValueError, match="anchor_speed_mps mismatch"):
        _build(source_repo)


def test_tampered_grid_shape_is_rejected(source_repo: Path) -> None:
    path = source_repo / x49.SOLVER_DIR_REL / "S0-A1.json"
    _rewrite(path, lambda blob: blob["benchmark_meta"].__setitem__("grid_shape", [81, 40, 40]))
    with pytest.raises(ValueError, match="grid_shape mismatch"):
        _build(source_repo)


def test_tampered_published_ct_is_detected(source_repo: Path) -> None:
    path = source_repo / x49.PUBLISHED_RESULTS_REL
    _rewrite(path, lambda blob: blob["solver_runs"][0].__setitem__("Ct_sim_primary", 0.09))
    with pytest.raises(ValueError, match="C_T does not reproduce"):
        _build(source_repo)


def test_tampered_x46_evidence_is_detected(source_repo: Path) -> None:
    path = source_repo / x49.X46_EVIDENCE_REL
    _rewrite(path, lambda blob: blob["runs"]["S0-A1"].__setitem__("half_mean_drift_pct", 1.0))
    with pytest.raises(ValueError, match="stationarity does not reproduce X46"):
        _build(source_repo)


def test_check_mode_detects_saved_candidate_tamper(source_repo: Path, capsys: pytest.CaptureFixture) -> None:
    results, verdict, audit = _build(source_repo)
    out = source_repo / "candidate"
    x49.write_payloads(out, results, verdict, audit)
    assert x49.main(["--check", "--out-dir", str(out)]) == 0
    _rewrite(out / x49.RESULTS_NAME, lambda blob: blob.__setitem__("case_id", "tampered"))
    assert x49.main(["--check", "--out-dir", str(out)]) == 1
    assert "candidate mismatch" in capsys.readouterr().err


def test_stationary_synthetic_sequence_passes() -> None:
    result = _assess(_stationary_series())
    assert result["stationary"] is True
    assert result["n_ftt_blocks"] >= 8
    assert result["ci95_pct_ftt_blocks"] <= 1.0


def test_ramp_sequence_is_not_stationary() -> None:
    series = [{"step": i + 1, "ct_cv": 0.001 + 0.005 * i / 1999} for i in range(2000)]
    result = _assess(series)
    assert result["stationary"] is False
    assert result["item2_split_half_le_2pct"] is False


def test_insufficient_warmup_is_not_stationary() -> None:
    result = _assess(_stationary_series(), warmup=100)
    assert result["warmup_ftt"] == 1.0
    assert result["precondition_warmup_ge_2ftt"] is False
    assert result["stationary"] is False


def test_too_few_flow_through_blocks_is_not_stationary() -> None:
    series = _stationary_series(steps=900, warmup=200)
    result = _assess(series, steps=900)
    assert result["n_ftt_blocks"] == 7
    assert result["ci95_pct_ftt_blocks"] is None
    assert result["stationary"] is False


def test_sampling_window_below_20_percent_is_not_stationary() -> None:
    series = _stationary_series(steps=2000, warmup=1900)
    result = _assess(series, ftt=1.0, warmup=1900)
    assert result["window_fraction"] < 0.20
    assert result["precondition_window_ge_20pct"] is False
    assert result["stationary"] is False


def test_trend_above_one_percent_is_not_stationary() -> None:
    series = [{"step": i + 1, "ct_cv": 0.003142 * 1.02} for i in range(1000)]
    series.extend(
        {"step": 1001 + i, "ct_cv": 0.003142 * (0.98 + 0.08 * i / 999)}
        for i in range(1000)
    )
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


def test_adjudication_requires_two_numerical_passes_and_all_stationary() -> None:
    rows = [_primary_row(stationary=True, numerical_pass=True) for _ in range(3)]
    decision = x49.adjudicate_primary(rows, g1_pass=True, g2_pass=True)
    assert decision["overall_without_S1"] is True
    assert decision["overall_with_S1"] is True


def test_adjudication_fails_closed_when_one_primary_is_not_stationary() -> None:
    rows = [
        _primary_row(stationary=True, numerical_pass=True),
        _primary_row(stationary=True, numerical_pass=True),
        _primary_row(stationary=False, numerical_pass=True),
    ]
    decision = x49.adjudicate_primary(rows, g1_pass=True, g2_pass=True)
    assert decision["n_numerical_M1_pass"] == 3
    assert decision["overall_without_S1"] is True
    assert decision["s1_pass"] is False
    assert decision["overall_with_S1"] is False


def test_adjudication_accepts_exactly_two_numerical_passes_if_all_stationary() -> None:
    rows = [
        _primary_row(stationary=True, numerical_pass=True),
        _primary_row(stationary=True, numerical_pass=True),
        _primary_row(stationary=True, numerical_pass=False),
    ]
    decision = x49.adjudicate_primary(rows, g1_pass=True, g2_pass=True)
    assert decision["n_numerical_M1_pass"] == 2
    assert decision["overall_with_S1"] is True


@pytest.mark.parametrize("g1_pass,g2_pass", [(False, True), (True, False), (False, False)])
def test_adjudication_honors_inherited_geometry_and_reference_gates(g1_pass: bool, g2_pass: bool) -> None:
    rows = [_primary_row(stationary=True, numerical_pass=True) for _ in range(3)]
    decision = x49.adjudicate_primary(rows, g1_pass=g1_pass, g2_pass=g2_pass)
    assert decision["overall_with_S1"] is False


def test_adjudication_rejects_empty_primary_set() -> None:
    decision = x49.adjudicate_primary([], g1_pass=True, g2_pass=True)
    assert decision["s1_pass"] is False
    assert decision["overall_without_S1"] is False
    assert decision["overall_with_S1"] is False


def test_noninteger_step_is_rejected(source_repo: Path) -> None:
    path = source_repo / x49.SOLVER_DIR_REL / "S0-A1.json"
    _rewrite(path, lambda blob: blob["ct_time_series"][700].__setitem__("step", 701.5))
    with pytest.raises(ValueError, match="must be an integer"):
        _build(source_repo)


def test_audit_separates_reproduction_from_preregistered_expectations(source_repo: Path) -> None:
    _, _, audit = _build(source_repo)
    assert audit["reproduction_all_pass"] is True
    assert audit["all_checks_pass"] is True
    assert set(audit["reproduction_checks"]).isdisjoint(audit["preregistered_expectations"])
    assert audit["preregistered_expectations"]["overall_remains_FAIL"] is True
