"""Tests for the convective-outlet history tensor contract."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme_adapp_1230_0050_46_outlet_history_contract.py"
EVIDENCE = ROOT / "docs" / "evidence" / "theme_adapp_1230_0050_46" / "results.json"
BASELINE = ROOT / "docs" / "evidence" / "theme_adapp_1230_0050_46" / "baseline.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("outlet_history_contract_audit", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


TOOL = _load_tool()


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("dtype", TOOL.DTYPES, ids=str)
@pytest.mark.parametrize("case", TOOL.INVALID_CASES)
@pytest.mark.parametrize("path", TOOL.PATHS)
def test_invalid_history_fails_closed_on_every_public_path(dtype, case, path) -> None:
    f = TOOL._state(dtype)
    history = TOOL._invalid_histories(f)[case]
    with pytest.raises((TypeError, ValueError), match="outlet_prev"):
        TOOL._public_path(path, f, TOOL._outlet(), history)


@pytest.mark.parametrize("dtype", TOOL.DTYPES, ids=str)
@pytest.mark.parametrize("variant", TOOL.HISTORY_VARIANTS)
@pytest.mark.parametrize("path", TOOL.PATHS)
def test_valid_history_matches_independent_reference_bitwise(dtype, variant, path) -> None:
    f = TOOL._state(dtype)
    history = TOOL._history_variant(f[..., -1:].clone(), variant)
    actual = TOOL._public_path(path, f, TOOL._outlet(), history)
    expected = TOOL._references()[path](f, TOOL._outlet(), history)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("direction", TOOL.GRADIENT_DIRECTIONS)
@pytest.mark.parametrize("path", TOOL.PATHS)
def test_history_directional_gradient_matches_centered_difference(path, direction) -> None:
    fn = lambda f, outlet, history: TOOL._public_path(path, f, outlet, history)
    row = TOOL._gradient_row(path, fn, direction)
    assert row["finite"] is True
    assert row["nonzero"] is True
    assert row["relative_error"] <= TOOL.FD_LIMIT
    assert row["pass"] is True


@pytest.mark.parametrize("path", TOOL.PATHS)
def test_invalid_history_is_rejected_before_outlet_recursion(monkeypatch, path) -> None:
    import tensorlbm.autograd_path as autograd_path

    def forbidden(*args, **kwargs):
        raise AssertionError("outlet recursion must not run for invalid history")

    monkeypatch.setattr(autograd_path, "_apply_outlet", forbidden)
    f = TOOL._state(torch.float64)
    history = TOOL._invalid_histories(f)["complex"]
    with pytest.raises(ValueError, match="real floating-point"):
        TOOL._public_path(path, f, TOOL._outlet(), history)


def test_validation_preserves_history_identity_and_graph() -> None:
    f = TOOL._state(torch.float64)
    history = f[..., -1:].clone().requires_grad_(True)
    result = TOOL._public_path("eager", f, TOOL._outlet(), history)
    assert history.requires_grad is True
    assert history.grad is None
    (gradient,) = torch.autograd.grad(result.square().sum(), history)
    assert torch.isfinite(gradient).all()
    assert float(gradient.abs().sum()) > 0.0


def test_fixed_evidence_is_complete_and_verified(payload: dict) -> None:
    assert TOOL.verify_payload(payload, "fixed") == []
    assert payload["summary"] == {
        "invalid_total": 60,
        "invalid_rejected": 60,
        "invalid_contract_rejected": 60,
        "invalid_accepted": 0,
        "invalid_noncontract_errors": 0,
        "valid_total": 18,
        "valid_bitwise_equal": 18,
        "gradient_total": 6,
        "gradient_pass": 6,
        "max_gradient_relative_error": payload["summary"]["max_gradient_relative_error"],
        "pass": True,
    }
    assert payload["summary"]["max_gradient_relative_error"] <= TOOL.FD_LIMIT


def test_committed_baseline_reproduces_the_defect() -> None:
    payload = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert TOOL.verify_payload(payload, "baseline") == []
    assert payload["summary"]["invalid_accepted"] == 30
    assert payload["summary"]["invalid_noncontract_errors"] == 24
    assert payload["summary"]["invalid_contract_rejected"] == 6
    assert payload["summary"]["pass"] is False


def _mutate(payload: dict, name: str) -> dict:
    value = copy.deepcopy(payload)
    if name == "accept_invalid":
        value["invalid"][0].update(accepted=True, error_type=None, error_class=None)
    elif name == "noncontract_error":
        value["invalid"][0]["error_class"] = "noncontract"
    elif name == "valid_flag":
        value["valid"][0]["bitwise_equal"] = False
    elif name == "valid_hash":
        value["valid"][0]["reference_sha256"] = "0" * 64
    elif name == "gradient_error":
        value["gradients"][0].update(relative_error=1.0, **{"pass": False})
    elif name == "gradient_zero":
        value["gradients"][0].update(ad_directional=0.0, nonzero=False, **{"pass": False})
    elif name == "summary_count":
        value["summary"]["invalid_rejected"] -= 1
    elif name == "summary_pass":
        value["summary"]["pass"] = False
    elif name == "drop_row":
        value["invalid"].pop()
    elif name == "mode":
        value["mode"] = "baseline"
    else:
        raise ValueError(name)
    return value


@pytest.mark.parametrize(
    "mutation",
    (
        "accept_invalid",
        "noncontract_error",
        "valid_flag",
        "valid_hash",
        "gradient_error",
        "gradient_zero",
        "summary_count",
        "summary_pass",
        "drop_row",
        "mode",
    ),
)
def test_verifier_rejects_predeclared_evidence_mutations(payload: dict, mutation: str) -> None:
    assert TOOL.verify_payload(_mutate(payload, mutation), "fixed")


def test_one_click_check_passes() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '"problems": []' in proc.stdout


def test_markdown_is_generated_from_raw_evidence(payload: dict) -> None:
    markdown = TOOL.render_markdown(payload)
    assert "rejected: 60/60" in markdown
    assert "bitwise equal: 18/18" in markdown
    assert "AD/FD pass: 6/6" in markdown
    assert "No field map is applicable" in markdown
