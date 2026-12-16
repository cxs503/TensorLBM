"""Invariants for the m19475 board audit of mission m19252 (TensorLBM).

These tests do not re-assert the delivery's own claims; they pin the audit's
machine-checkable findings so a later reviewer cannot silently "fix" the verdict
by editing prose. The KPI check replays the archived force histories. The other
checks read the original audit output and query the platform database where needed.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "m19475_audit" / "verify_output.json"
WT = Path("/srv/tensor/agent/work/m19252")
ANCHOR = "XVAL-LBM-ROUND2-METHOD-SELECTION-CONTENT-ADDRESSE"


@pytest.fixture(scope="module")
def audit() -> dict:
    assert OUT.exists(), "run artifacts/m19475_audit/verify_m19252.py first"
    return json.loads(OUT.read_text())


def psql(sql: str) -> str:
    r = subprocess.run(
        ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform", "-tA", "-c", sql],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"},
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_impl_and_artifacts_are_real(audit):
    assert audit["C1_impl_files"]["ok"] is True
    assert all(f["sha_match"] for f in audit["C1_impl_files"]["files"])
    assert audit["C2_run_artifacts"]["ok"] is True
    # A6 carries no KPI record -> the 2x2 factorial is not closed
    assert "xval/benchmark_method_selection/runs/A6_D10" in audit["C2_run_artifacts"]["incomplete"]


def test_kpi_replay_is_bit_exact():
    """Recompute the five archived KPIs per arm from the original force traces."""
    from development.verification.benchmark_method_selection.run_arm import analyze

    receipt = (
        REPO
        / "benchmarks"
        / "case_pool"
        / "xval_method_selection"
        / "evidence"
        / "m19252"
        / "2026-12-06-offline-kpi-replay.json"
    )
    records = json.loads(receipt.read_text())["records"]
    arms = {record["arm"]: record for record in records}
    assert len(records) == 3 and set(arms) == {"A1_D10", "A2_D10", "A4_D10"}

    archive = REPO / "development" / "verification" / "benchmark_method_selection" / "runs"
    for arm, record in arms.items():
        case = archive / arm
        for name in ("result.json", "trace.npz"):
            key = f"xval/benchmark_method_selection/runs/{arm}/{name}"
            assert hashlib.sha256((case / name).read_bytes()).hexdigest() == record["inputs"][key]

        result = json.loads((case / "result.json").read_text())
        with np.load(case / "trace.npz", allow_pickle=False) as trace:
            replay = analyze(
                trace["fx"], trace["fy"], D=result["D"], u_in=result["u_in"], warmup_frac=0.30
            )
        assert replay["warmup_samples"] == result["warmup_samples"]
        for kpi in ("cd_mean", "cd_mean_last50", "cl_amp", "st_fft", "st_zc"):
            assert replay[kpi] == result[kpi] == record["calculated"][kpi], (arm, kpi)

    a1 = arms["A1_D10"]["calculated"]
    assert a1["cd_mean"] == 1.6143262481245584
    assert a1["st_fft"] == 0.16899580031695963


def test_no_benchmark_row_for_anchor(audit):
    """The board's only judge table has no row for this anchor -> L4 unadjudicable."""
    assert audit["C5_benchmark_rows"]["rows_for_anchor"] == 0
    assert audit["C5_benchmark_rows"]["machine_judge_possible"] is False
    assert psql("select count(*) from tensor_benchmark_cases "
                f"where anchor_slug='{ANCHOR}'") == "0"


def test_oss_row_is_nan_but_marked_pass(audit):
    """Reproduced defect: external kernel comparison renders NaN and passes hardcoded."""
    c4 = audit["C4_oss_kernel"]
    assert c4["measured_rel_l2_collision"] == pytest.approx(1.1757884876259976e-07, rel=1e-6)
    assert c4["key_mismatch_k1_vs_k1_collision"] is True
    assert c4["benchmark_reports_nan_but_marks_pass"] is True
    assert c4["benchmark_row_within_15pct"] is True


def test_closure_and_delivery_and_report_gaps(audit):
    assert audit["C7_closure"]["ok"] is False
    assert audit["C7_closure"]["runs_A1_D14_present"] is False
    assert audit["C7_closure"]["determinism"] is None
    assert audit["C7_closure"]["factorial"] == []
    assert audit["C8_delivery_git"]["ok"] is False
    assert any("run_round2_entry.py" in p
               for p in audit["C8_delivery_git"]["delivery_files_uncommitted"])
    assert psql("select count(*) from tensor_reports where mission_id=19252") == "0"


def test_verdict_level_is_3(audit):
    assert audit["level_matrix"]["L2"].startswith("PASS")
    assert audit["level_matrix"]["L3"].startswith("PASS")
    assert audit["level_matrix"]["L4"].startswith("BLOCKED")
    assert audit["level_matrix"]["verdict_level"] == 3