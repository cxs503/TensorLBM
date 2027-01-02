"""Tests for the T13 wheel smoke suite (theme-siteadapt-0102-0920-40).

Run:  python -m pytest tests/test_theme_siteadapt_0102_0920_40_wheel_smoke.py -v
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import theme_siteadapt_0102_0920_40_wheel_smoke as smoke  # noqa: E402

EXPECTED_IDS = [
    "c1_import",
    "c2_import_solver3d",
    "c3_mrt_rank",
    "c4_mrt_inverse",
    "c5_gemm_path",
    "c6_one_step",
    "c7_no_lapack_fallback",
]


def _by_id(results: dict) -> dict:
    return {c["id"]: c for c in results["checks"]}


def test_suite_all_pass_and_schema(tmp_path):
    rc, results = smoke.run_suite(tmp_path / "ledger.json")
    assert rc == 0
    assert results["schema"] == "wheel-smoke/v1"
    assert results["task_key"] == "theme-siteadapt-0102-0920-40"
    assert [c["id"] for c in results["checks"]] == EXPECTED_IDS
    assert results["summary"] == {"total": 7, "pass": 7, "fail": 0, "skip": 0}
    assert results["wall_s"] <= 60.0
    ledger = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["summary"]["fail"] == 0
    assert ledger["torch_version"]
    assert ledger["numpy_version"]


def test_no_lapack_fallback_recorded(tmp_path):
    rc, results = smoke.run_suite(tmp_path / "ledger.json")
    assert rc == 0
    c7 = _by_id(results)["c7_no_lapack_fallback"]
    assert c7["status"] == "pass"
    calls = c7["extra"]["fallback_calls"]
    assert calls["inv"] >= 1, "pure-torch inverse fallback was not exercised"
    assert calls["svd"] >= 1, "pure-torch SVD fallback was not exercised"
    assert c7["extra"]["rank"] == 19
    assert c7["extra"]["residual"] <= 1e-10


def test_gemm_path_bound(tmp_path):
    rc, results = smoke.run_suite(tmp_path / "ledger.json")
    assert rc == 0
    c5 = _by_id(results)["c5_gemm_path"]
    assert c5["status"] == "pass"
    assert c5["extra"]["rel_err"] <= 1e-12
    assert c5["extra"]["rel_err_moments"] <= 1e-12
    assert c5["extra"]["rel_err_populations"] <= 1e-12


def test_one_step_finite_and_mass(tmp_path):
    rc, results = smoke.run_suite(tmp_path / "ledger.json")
    assert rc == 0
    c6 = _by_id(results)["c6_one_step"]
    assert c6["status"] == "pass"
    assert c6["extra"]["mass_drift"] <= 1e-12


def test_fail_closed_on_broken_fallback(tmp_path):
    """Break the pure-torch inverse fallback under a no-LAPACK simulation:
    the suite must report failures (fail-closed), never a silent pass."""
    import torch

    import tensorlbm.linalg_safe as ls
    import tensorlbm.solver3d as s3d

    def _missing(*_a, **_k):
        raise RuntimeError("simulated missing LAPACK")

    def _broken_inverse(matrix):
        return np.full((matrix.shape[0], matrix.shape[1]), 1e300)

    orig_t_inv = torch.linalg.inv
    orig_np_inv = np.linalg.inv
    orig_pure_inv = ls._inverse_f64_pure_torch
    saved_cache = s3d._MRT3D_CACHE
    torch.linalg.inv = _missing
    np.linalg.inv = _missing
    ls._inverse_f64_pure_torch = _broken_inverse
    s3d._MRT3D_CACHE = None
    try:
        rc, results = smoke.run_suite(tmp_path / "ledger.json")
    finally:
        torch.linalg.inv = orig_t_inv
        np.linalg.inv = orig_np_inv
        ls._inverse_f64_pure_torch = orig_pure_inv
        s3d._MRT3D_CACHE = saved_cache

    assert rc == 1, "suite must exit non-zero when the fallback is broken"
    by_id = _by_id(results)
    assert by_id["c4_mrt_inverse"]["status"] == "fail"
    assert by_id["c7_no_lapack_fallback"]["status"] == "fail"
    assert results["summary"]["fail"] >= 2


def test_cli_exit_code_and_ledger(tmp_path):
    out = tmp_path / "cli" / "ledger.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "theme_siteadapt_0102_0920_40_wheel_smoke.py"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    ledger = json.loads(out.read_text(encoding="utf-8"))
    assert ledger["schema"] == "wheel-smoke/v1"
    assert ledger["summary"]["fail"] == 0
    assert ledger["summary"]["total"] == 7


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
