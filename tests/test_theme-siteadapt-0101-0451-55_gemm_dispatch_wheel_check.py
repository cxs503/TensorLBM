"""Fail-closed pytest gate for the GEMM dispatch wheel check (T13 residual).

Runs the standalone check (tools/theme-siteadapt-0101-0451-55_gemm_dispatch_wheel_check.py)
in-process and via CLI, and proves the validator rejects tampered reports:
witness/derived inconsistency, missing arm, doctored summary, and a status
that contradicts the raw kernel witness.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "tools" / "theme-siteadapt-0101-0451-55_gemm_dispatch_wheel_check.py"
SCHEMA = "gemm-dispatch-wheel-check/v1"


def _load_tool():
    spec = importlib.util.spec_from_file_location("gemm_dispatch_wheel_check", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    return _load_tool()


@pytest.fixture(scope="module")
def report(tool):
    rep = tool.run_check()
    tool.validate_report(rep)  # the fresh report must validate
    return rep


def test_cli_exit_zero_and_schema(tool):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(TOOL)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    data = json.loads(proc.stdout)
    assert data["schema"] == SCHEMA
    tool.validate_report(data)
    assert data["overall"] in ("PASS",)
    assert [a["name"] for a in data["arms"]] == list(tool.ARM_NAMES)


def test_default_arm_witness(report):
    arm = next(a for a in report["arms"] if a["name"] == "arm_default")
    assert arm["requested"] == "torch"
    assert arm["kernel_calls"] == 0, "default dispatch must never touch the small-K kernel"
    assert arm["actual_backend"] == "torch"
    assert arm["status"] == "PASS"
    assert arm["relative_max_error"] <= report["tolerance"]


def test_smallk_arm_honest(report):
    arm = next(a for a in report["arms"] if a["name"] == "arm_smallk")
    assert arm["requested"] == "smallk"
    # The witness must decide the reported backend; a silent fallback is
    # reported as FALLBACK, never as a silent PASS.
    if arm["kernel_hits"] >= 1:
        assert arm["actual_backend"] == "smallk"
        assert arm["status"] == "PASS"
    else:
        assert arm["actual_backend"] == "torch_fallback"
        assert arm["status"] == "FALLBACK"
    assert arm["relative_max_error"] <= report["tolerance"]


def test_unsupported_arm_honest_fallback(report):
    arm = next(a for a in report["arms"] if a["name"] == "arm_smallk_unsupported")
    assert arm["kernel_calls"] == 0, "K=64 is outside the kernel contract; it must not even be called"
    assert arm["actual_backend"] == "torch_fallback"
    assert arm["status"] == "PASS"
    assert arm["relative_max_error"] <= report["tolerance"]


def test_unknown_backend_fail_closed(report):
    arm = next(a for a in report["arms"] if a["name"] == "arm_unknown")
    assert arm["raised"] == "ValueError"
    assert arm["actual_backend"] is None
    assert arm["status"] == "PASS"


def test_result_sha256_bound_to_numerics(report):
    # Recompute the default-arm result independently (same seed, plain fp64
    # matmul) and bind the reported digest to the actual bytes.
    arm = next(a for a in report["arms"] if a["name"] == "arm_default")
    r, k, n = arm["shape"]
    torch.manual_seed(45155 + sum((r, k, n)))
    a = torch.randn(r, k, dtype=torch.float64)
    x = torch.randn(k, n, dtype=torch.float64)
    ref = torch.matmul(a, x)
    digest = hashlib.sha256(ref.contiguous().numpy().tobytes()).hexdigest()
    assert arm["result_sha256"] == digest


def test_fail_closed_witness_tamper(tool, report):
    # Flip the derived backend while the raw witness is untouched.
    tampered = copy.deepcopy(report)
    arm = next(a for a in tampered["arms"] if a["name"] == "arm_smallk")
    arm["actual_backend"] = "torch_fallback" if arm["actual_backend"] == "smallk" else "smallk"
    with pytest.raises(ValueError):
        tool.validate_report(tampered)


def test_fail_closed_missing_arm(tool, report):
    tampered = copy.deepcopy(report)
    tampered["arms"] = [a for a in tampered["arms"] if a["name"] != "arm_unknown"]
    with pytest.raises(ValueError):
        tool.validate_report(tampered)


def test_fail_closed_summary_tamper(tool, report):
    tampered = copy.deepcopy(report)
    tampered["max_relative_error"] = 0.0
    if report["max_relative_error"] == 0.0:
        # Force a detectable discrepancy via an arm row instead.
        arm = next(a for a in tampered["arms"] if a["name"] == "arm_default")
        arm["relative_max_error"] = 1e-13
    with pytest.raises(ValueError):
        tool.validate_report(tampered)


def test_fail_closed_status_contradicts_witness(tool, report):
    # Default arm that touched the kernel (witness says so) but claims PASS.
    tampered = copy.deepcopy(report)
    arm = next(a for a in tampered["arms"] if a["name"] == "arm_default")
    arm["kernel_calls"] = 1
    arm["kernel_hits"] = 1
    arm["actual_backend"] = "smallk"
    arm["status"] = "PASS"
    with pytest.raises(ValueError):
        tool.validate_report(tampered)


def test_fail_closed_tolerance_doctor(tool, report):
    # Widen the tolerance after the fact: rows that were within the original
    # tolerance must not be re-validated against a doctored wider one.
    tampered = copy.deepcopy(report)
    tampered["tolerance"] = 1.0
    arm = next(a for a in tampered["arms"] if a["name"] == "arm_smallk")
    arm["relative_max_error"] = 0.5
    with pytest.raises(ValueError):
        tool.validate_report(tampered)
