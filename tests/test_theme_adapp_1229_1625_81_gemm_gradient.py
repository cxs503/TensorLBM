"""Contract tests for the minimal differentiable GEMM example."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "theme_adapp_1229_1625_81_gemm_gradient.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_1625_81_gemm_gradient", EXAMPLE)
assert SPEC is not None and SPEC.loader is not None
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


@pytest.fixture(scope="module")
def result() -> dict:
    return example.run_example()


def test_schema_and_predeclared_config(result: dict) -> None:
    assert result["schema"] == "tensorlbm.adapp.gemm-gradient/v1"
    assert result["provenance"]["device"] == "cpu"
    assert len(result["provenance"]["input_field_sha256"]) == 64
    assert result["provenance"]["torch_version"]
    assert result["provenance"]["gemm_mm_backend"] == os.environ.get("TENSORLBM_GEMM_MM", "torch")
    assert result["config"] == {
        "shape_nzyx": [8, 10, 12],
        "steps": 4,
        "dtype": "float64",
        "tau": 0.85,
        "target_ux": 0.04,
        "fd_epsilon": 1.0e-5,
        "forms": ["split", "packed"],
    }
    assert result["thresholds"] == {
        "forward_relative_error": 1.0e-12,
        "gradient_relative_error": 1.0e-6,
        "form_gradient_relative_error": 1.0e-12,
        "negative_control_min_loss_delta": 1.0e-12,
    }


def test_forward_forms_match_within_gate(result: dict) -> None:
    comparison = result["forward_comparison"]
    assert comparison["pass"]
    assert comparison["max_relative_difference"] <= example.FORWARD_RTOL
    assert comparison["max_abs_difference"] <= example.FORWARD_RTOL


def test_ad_matches_central_difference_for_both_forms(result: dict) -> None:
    assert [row["form"] for row in result["forms"]] == ["split", "packed"]
    for row in result["forms"]:
        assert row["gradient_pass"]
        assert row["gradient_nonzero"]
        assert row["gradient_relative_error"] <= example.GRADIENT_RTOL
        assert row["gradient_ad"] != 0.0
        assert row["gradient_fd"] != 0.0


def test_forms_have_matching_gradients(result: dict) -> None:
    comparison = result["form_gradient_comparison"]
    assert comparison["pass"]
    assert comparison["relative_error"] <= example.FORM_GRADIENT_RTOL


def test_negative_control_confirms_tau_is_active(result: dict) -> None:
    control = result["negative_control"]
    assert control["pass"]
    assert control["absolute_loss_delta"] > example.NEGATIVE_CONTROL_MIN_DELTA
    assert control["perturbed_loss"] != control["base_loss"]


def test_result_is_finite_and_hashes_are_well_formed(result: dict) -> None:
    assert result["summary"] == {"all_passed": True, "exit_code": 0}
    for row in result["forms"]:
        assert len(row["final_field_sha256"]) == 64
        int(row["final_field_sha256"], 16)
        for key in ("loss", "gradient_ad", "gradient_fd", "gradient_relative_error"):
            assert torch.isfinite(torch.tensor(row[key], dtype=torch.float64))
    json.dumps(result, allow_nan=False)


def test_cli_writes_reproducible_json(tmp_path: Path, result: dict) -> None:
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--output", str(output)],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0
    assert json.loads(completed.stdout) == result
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_failed_gate_returns_nonzero_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(example, "FORWARD_RTOL", -1.0)
    failed = example.run_example()
    assert not failed["forward_comparison"]["pass"]
    assert failed["summary"] == {"all_passed": False, "exit_code": 1}


def test_invalid_form_is_rejected() -> None:
    with pytest.raises(ValueError, match="form must be one of"):
        example.rollout(example.TAU, "unknown")


@pytest.mark.parametrize("tau", [float("nan"), float("inf"), 0.5, -0.1])
def test_invalid_tau_is_rejected(tau: float) -> None:
    with pytest.raises(ValueError, match="tau must be"):
        example.rollout(tau)


def test_non_scalar_tau_tensor_is_rejected() -> None:
    with pytest.raises(ValueError, match="scalar or a 0-dim tensor"):
        example.rollout(torch.tensor([0.85], dtype=torch.float64))
