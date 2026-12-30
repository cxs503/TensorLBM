#!/usr/bin/env python3
"""Tests for the X116 stationarity-aware benchmark integration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tools.suboff_accuracy import x116_bench_integration as x116

STATIONARITY_KEYS = (
    "flow_through_steps",
    "warmup_steps",
    "warmup_ftt",
    "window_fraction",
    "n_post_warmup_samples",
    "n_ftt_blocks",
    "half_mean_drift_pct",
    "trend_pct",
    "ci95_pct_ftt_blocks",
    "ci95_pct_equal_blocks",
    "post_warmup_mean",
    "stationary",
    "stationarity_verdict",
    "precondition_warmup_ge_2ftt",
    "precondition_window_ge_20pct",
    "item2_split_half_le_2pct",
    "item3_ci95_ftt_le_1pct",
)


@pytest.fixture
def source_repo(tmp_path: Path) -> Path:
    """Copy all required files to a temp directory."""
    # Copy main benchmark files
    for rel in (
        x116.CASE_REL,
        x116.RESULTS_REL,
        x116.VERDICT_REL,
        x116.X46_EVIDENCE_REL,
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(x116.REPO / rel, target)

    # Copy solver runs
    shutil.copytree(
        x116.REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_runs",
        tmp_path / "benchmarks/LBM-SUBOFF-BENCH/solver_runs",
    )

    # Copy refs_lock (needed by X49)
    refs_src = x116.REPO / "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
    if refs_src.exists():
        refs_dst = tmp_path / "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
        refs_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(refs_src, refs_dst)

    return tmp_path


def _build(repo: Path) -> tuple[dict, dict, dict]:
    return x116.build_integration(repo=repo, dry_run=False)


def test_all_solver_runs_have_protocol_stationarity(source_repo: Path) -> None:
    """Every solver run in results.json must have protocol_stationarity fields."""
    results, _, audit = _build(source_repo)
    assert audit["checks"]["all_solver_runs_have_stationarity"] is True
    for row in results["solver_runs"]:
        assert "protocol_stationarity" in row
        ps = row["protocol_stationarity"]
        for key in STATIONARITY_KEYS:
            assert key in ps, f"Missing key {key} in protocol_stationarity for {row['run_id']}"


def test_S1_gate_present_in_verdict(source_repo: Path) -> None:
    """verdict.json must contain S1_protocol_stationarity gate."""
    _, verdict, audit = _build(source_repo)
    assert audit["checks"]["S1_gate_present"] is True
    assert "S1_protocol_stationarity" in verdict["criteria"]
    s1 = verdict["criteria"]["S1_protocol_stationarity"]
    assert "pass" in s1
    assert "n_anchors" in s1
    assert "n_stationary" in s1
    assert "not_stationary_runs" in s1
    assert "per_anchor" in s1


def test_M1_per_anchor_has_stationary_field(source_repo: Path) -> None:
    """Each anchor in M1_primary_anchor_error must have a 'stationary' field."""
    _, verdict, audit = _build(source_repo)
    assert audit["checks"]["M1_per_anchor_has_stationary"] is True
    for anchor in verdict["criteria"]["M1_primary_anchor_error"]["per_anchor"]:
        assert "stationary" in anchor
        assert "eligible_pass" in anchor


def test_overall_is_FAIL_when_S1_fails(source_repo: Path) -> None:
    """Overall verdict must be FAIL when S1 stationarity gate fails."""
    _, verdict, audit = _build(source_repo)
    assert audit["checks"]["overall_consistent"] is True
    assert verdict["overall"] == "FAIL"
    s1 = verdict["criteria"]["S1_protocol_stationarity"]
    assert s1["pass"] is False
    assert s1["n_stationary"] == 0
    assert len(s1["not_stationary_runs"]) == s1["n_anchors"]


def test_stationarity_values_match_X46(source_repo: Path) -> None:
    """Protocol stationarity values must match X46 evidence exactly."""
    results, _, _ = _build(source_repo)
    x49_results, _, _ = __import__(
        "tools.suboff_accuracy.x49_bench_update", fromlist=["build_payloads"]
    ).build_payloads(repo=source_repo)
    x49_runs = {r["run_id"]: r for r in x49_results["solver_runs"]}
    for row in results["solver_runs"]:
        run_id = row["run_id"]
        if run_id not in x49_runs:
            continue
        x49_stat = x49_runs[run_id]["stationarity"]
        ps = row["protocol_stationarity"]
        for key in STATIONARITY_KEYS:
            x49_val = x49_stat.get(key)
            ps_val = ps.get(key)
            if x49_val is None and ps_val is None:
                continue
            if isinstance(x49_val, float) and isinstance(ps_val, float):
                assert abs(x49_val - ps_val) < 1e-12, (
                    f"{run_id}.{key}: X46={x49_val}, merged={ps_val}"
                )
            else:
                assert x49_val == ps_val, f"{run_id}.{key}: X46={x49_val}, merged={ps_val}"


def test_warmup_metadata_recorded(source_repo: Path) -> None:
    """Warmup metadata conflicts must be recorded."""
    results, _, _ = _build(source_repo)
    for row in results["solver_runs"]:
        assert "warmup_metadata" in row
        meta = row["warmup_metadata"]
        assert "declared_warmup_steps" in meta
        assert "window_start_steps" in meta
        assert "effective_warmup_steps" in meta
        assert "conflict" in meta


def test_valid_for_M1_flags(source_repo: Path) -> None:
    """valid_for_M1 and eligible_M1_pass must be set per run."""
    results, _, _ = _build(source_repo)
    for row in results["solver_runs"]:
        assert "valid_for_M1" in row
        assert "eligible_M1_pass" in row
        # All primary runs are not stationary, so valid_for_M1 should be False
        if row["role"] == "primary":
            assert row["valid_for_M1"] is False
            assert row["eligible_M1_pass"] is False


def test_dry_run_does_not_write(source_repo: Path) -> None:
    """Dry run should not modify the source files."""
    import hashlib

    original_results_hash = hashlib.sha256(
        (source_repo / x116.RESULTS_REL).read_bytes()
    ).hexdigest()
    original_verdict_hash = hashlib.sha256(
        (source_repo / x116.VERDICT_REL).read_bytes()
    ).hexdigest()

    x116.build_integration(repo=source_repo, dry_run=True)

    new_results_hash = hashlib.sha256(
        (source_repo / x116.RESULTS_REL).read_bytes()
    ).hexdigest()
    new_verdict_hash = hashlib.sha256(
        (source_repo / x116.VERDICT_REL).read_bytes()
    ).hexdigest()

    assert original_results_hash == new_results_hash
    assert original_verdict_hash == new_verdict_hash


def test_audit_has_source_hashes(source_repo: Path) -> None:
    """Audit must record SHA-256 of all source files."""
    _, _, audit = _build(source_repo)
    assert "source_files" in audit
    assert len(audit["source_files"]) >= 4
    for path_str, sha in audit["source_files"].items():
        assert len(sha) == 64  # SHA-256 hex digest


def test_payload_sha256_is_deterministic(source_repo: Path) -> None:
    """Running twice produces the same payload hash."""
    _, _, a1 = _build(source_repo)
    _, _, a2 = _build(source_repo)
    assert a1["payload_sha256"] == a2["payload_sha256"]
