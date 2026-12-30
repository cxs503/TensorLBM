"""Regression tests for the D3Q19 MRT GEMM relaxation-rate order defect."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tensorlbm.gemm_collision import collide_mrt_gemm
from tensorlbm.solver3d import collide_mrt3d
from tools.theme_adapp_1230_1443_33_mrt_rate_order_audit import (
    SCHEMA,
    _legacy_collide_mrt_gemm,
    _relative_error,
    _run_kernel,
    _state,
    _weights,
    main,
    run_audit,
    verify_payload,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def payload() -> dict:
    return run_audit()


def test_fixed_kernel_matches_eager_on_all_predeclared_cases(payload: dict) -> None:
    assert payload["schema"] == SCHEMA
    assert payload["summary"]["case_count"] == 12
    assert payload["summary"]["fixed_forward_pass_count"] == 12
    assert payload["summary"]["fixed_gradients_pass_count"] == 12
    assert payload["summary"]["pass"] is True
    assert payload["verdict"]["pass"] is True
    assert "independent engineering review remains pending" in payload["verdict"]["interpretation"].lower()


def test_legacy_order_is_detected_by_forward_and_weighted_gradients(payload: dict) -> None:
    assert payload["summary"]["legacy_forward_detected_count"] == 12
    assert payload["summary"]["legacy_gradients_detected_count"] == 12
    assert payload["summary"]["min_legacy_forward_relative_error"] > 1.0e-4
    assert payload["summary"]["max_legacy_gradient_relative_error"] > 1.0


def test_old_sum_loss_gradient_is_blind_to_the_defect(payload: dict) -> None:
    assert payload["summary"]["legacy_sum_loss_false_accept_count"] == 12
    assert payload["summary"]["max_legacy_sum_loss_relative_error"] <= 1.0e-6


@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_direct_nonvacuous_state_gradient_regression(dtype_name: str) -> None:
    import torch

    dtype = getattr(torch, dtype_name)
    f0 = _state(dtype)
    weights = _weights(dtype)
    eager = _run_kernel(collide_mrt3d, f0, weights, 0.8, 1.7)
    fixed = _run_kernel(collide_mrt_gemm, f0, weights, 0.8, 1.7)
    legacy = _run_kernel(_legacy_collide_mrt_gemm, f0, weights, 0.8, 1.7)
    tolerance = 1.0e-4 if dtype_name == "float32" else 1.0e-9
    assert _relative_error(fixed["weighted_gradients"][0], eager["weighted_gradients"][0]) <= tolerance
    assert _relative_error(legacy["weighted_gradients"][0], eager["weighted_gradients"][0]) > tolerance


def test_every_active_rate_gradient_matches_eager(payload: dict) -> None:
    for row in payload["rows"]:
        threshold = row["thresholds"]["gradient_rel"]
        for record in row["gradients"]:
            assert record["fixed_relative_error"] <= threshold
            assert record["legacy_relative_error"] >= 0.0


def test_verifier_rejects_tampered_summary(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["fixed_forward_pass_count"] -= 1
    with pytest.raises(ValueError, match="summary does not match"):
        verify_payload(tampered)


def test_verifier_rejects_tampered_metric(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["forward"]["fixed_relative_error"] = 1.0
    with pytest.raises(ValueError, match="metric mismatch"):
        verify_payload(tampered)


def test_verifier_rejects_deleted_row_even_with_summary_rewritten(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"].pop()
    tampered["summary"]["case_count"] = 11
    with pytest.raises(ValueError, match="row coverage"):
        verify_payload(tampered)


def test_verifier_rejects_nonfinite_metric(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["forward"]["fixed_relative_error"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        verify_payload(tampered)


def test_verifier_does_not_mutate_input(payload: dict) -> None:
    original = copy.deepcopy(payload)
    verify_payload(payload)
    assert payload == original


def test_cli_generation_and_check_roundtrip(payload: dict, tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"
    assert main(["--output", str(output), "--markdown", str(markdown)]) == 0
    generated = json.loads(output.read_text(encoding="utf-8"))
    assert verify_payload(generated)["ok"] is True
    assert markdown.read_text(encoding="utf-8").startswith("# MRT GEMM")
    assert main(["--check", "--output", str(output)]) == 0


def test_cli_check_rejects_tampered_report(payload: dict, tmp_path: Path) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["max_fixed_forward_relative_error"] = 1.0
    output = tmp_path / "tampered.json"
    output.write_text(json.dumps(tampered), encoding="utf-8")
    assert main(["--check", "--output", str(output)]) == 1


def test_subprocess_entrypoint_uses_src_import_path(tmp_path: Path) -> None:
    output = tmp_path / "subprocess.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "theme_adapp_1230_1443_33_mrt_rate_order_audit.py"),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["ok"] is True
