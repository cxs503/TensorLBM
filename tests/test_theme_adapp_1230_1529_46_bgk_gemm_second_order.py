"""Regression tests for the BGK GEMM second-order AD evidence harness."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "theme_adapp_1230_1529_46_bgk_gemm_second_order.py"
SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1230_1529_46_bgk_gemm_second_order", EXAMPLE
)
assert SPEC is not None and SPEC.loader is not None
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


@pytest.fixture(scope="module")
def result() -> dict:
    return example.run_example()


def test_schema_config_and_provenance(result: dict) -> None:
    assert result["schema"] == example.SCHEMA
    assert result["provenance"]["device"] == "cpu"
    assert result["provenance"]["dtype"] == "float64"
    assert result["provenance"]["torch_version"]
    assert len(result["provenance"]["harness_sha256"]) == 64
    assert set(result["provenance"]["source_sha256"]) == {
        "autograd_path.py",
        "gemm_step.py",
        "soft_geometry.py",
    }
    assert all(len(value) == 64 for value in result["provenance"]["source_sha256"].values())
    assert result["config"] == {
        "shape_nzyx": [6, 8, 10],
        "steps": 2,
        "seed": 46,
        "probe_mix": 0.17,
        "fd_epsilon": 1.0e-4,
        "fd_method": "central-gradient-h, central-gradient-h/2, Richardson",
        "scopes": ["periodic", "soft-band", "boundaries"],
        "forms": ["split", "packed"],
    }


@pytest.mark.parametrize("scope", example.SCOPES)
@pytest.mark.parametrize("form", example.FORMS)
def test_main_combination_meets_predeclared_gates(result: dict, scope: str, form: str) -> None:
    row = next(row for row in result["rows"] if row["scope"] == scope and row["form"] == form)
    assert row["finite"]
    assert row["pass"]
    assert row["forward_relative_error"] <= example.THRESHOLDS["forward_relative_error"]
    assert row["gradient_relative_error"] <= example.THRESHOLDS["gradient_relative_error"]
    assert row["hvp_eager_relative_error"] <= example.THRESHOLDS["hvp_eager_relative_error"]
    assert row["hvp_fd_relative_error"] <= example.THRESHOLDS["hvp_fd_relative_error"]
    assert row["form_hvp_relative_error"] <= example.THRESHOLDS["form_hvp_relative_error"]


@pytest.mark.parametrize("form", example.FORMS)
def test_full_band_weight_branch_meets_fd_and_form_gates(result: dict, form: str) -> None:
    row = next(
        row for row in result["supplemental_full_band"] if row["form"] == form
    )
    assert row["band_full"]
    assert row["finite"]
    assert row["pass"]
    assert row["hvp_fd_relative_error"] <= example.THRESHOLDS["hvp_fd_relative_error"]
    assert row["form_hvp_relative_error"] <= example.THRESHOLDS["form_hvp_relative_error"]


def test_summary_is_complete_and_finite(result: dict) -> None:
    summary = result["summary"]
    assert summary["main_combinations"] == 6
    assert summary["main_passed"] == 6
    assert summary["supplemental_passed"] == 2
    assert summary["all_passed"]
    assert summary["exit_code"] == 0
    assert summary["max_hvp_eager_relative_error"] <= 1.0e-10
    assert summary["max_hvp_fd_relative_error"] <= 1.0e-6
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


def test_failed_gate_returns_nonzero_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(example.THRESHOLDS, "hvp_eager_relative_error", -1.0)
    failed = example.run_example()
    assert not failed["summary"]["all_passed"]
    assert failed["summary"]["exit_code"] == 1
    assert failed["summary"]["main_passed"] == 0


def test_unknown_scope_is_rejected() -> None:
    import torch

    with pytest.raises(ValueError, match="unknown scope"):
        example._scope_kwargs("unknown", torch.tensor(0.0, dtype=torch.float64))
