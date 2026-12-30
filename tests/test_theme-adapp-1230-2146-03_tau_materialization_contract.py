"""Regression tests for the differentiable GEMM tau materialization gate."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-adapp-1230-2146-03_tau_materialization_contract.py"
EVIDENCE_DIR = ROOT / "docs" / "theme-adapp-1230-2146-03"
BASELINE_PATH = EVIDENCE_DIR / "theme-adapp-1230-2146-03_baseline.json"
RESULTS_PATH = EVIDENCE_DIR / "theme-adapp-1230-2146-03_results.json"
SPEC = importlib.util.spec_from_file_location("tau_materialization_contract", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
BASELINE = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
RESULTS = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", tuple(TOOL._invalid_cases()))
@pytest.mark.parametrize("entry", TOOL.ENTRYPOINTS)
def test_invalid_tau_fails_closed_at_every_entrypoint(name: str, entry: str) -> None:
    tau = TOOL._invalid_cases()[name]
    with pytest.raises(ValueError, match="tau"):
        TOOL._call(entry, tau)


@pytest.mark.parametrize("dtype", TOOL.VALID_DTYPES, ids=str)
@pytest.mark.parametrize("entry", TOOL.ENTRYPOINTS)
def test_valid_tau_forward_is_bitwise_unchanged(dtype: torch.dtype, entry: str) -> None:
    tau_value = 1 if dtype == torch.int64 else TOOL.TAU
    tau = torch.tensor(tau_value, dtype=dtype)
    actual = TOOL._output_hashes(TOOL._call(entry, tau))
    key = f"{str(dtype).split('.')[-1]}/{entry}"
    expected = next(
        row["output_sha256"]
        for row in BASELINE["valid"]
        if f"{row['dtype']}/{row['entry']}" == key
    )
    assert actual == expected


@pytest.mark.parametrize("dtype", TOOL.VALID_DTYPES[:-1], ids=str)
@pytest.mark.parametrize("entry", TOOL.ENTRYPOINTS)
def test_valid_tau_gradient_is_bitwise_unchanged(dtype: torch.dtype, entry: str) -> None:
    tau = torch.tensor(TOOL.TAU, dtype=dtype, requires_grad=True)
    actual = TOOL._tensor_hash(TOOL._gradient(entry, tau))
    key = f"{str(dtype).split('.')[-1]}/{entry}"
    expected = next(
        row["gradient_sha256"]
        for row in BASELINE["gradients"]
        if f"{row['dtype']}/{row['entry']}" == key
    )
    assert actual == expected


@pytest.mark.parametrize("entry", TOOL.ENTRYPOINTS)
def test_fp64_tau_gradient_matches_centered_difference(entry: str) -> None:
    tau = torch.tensor(TOOL.TAU, dtype=torch.float64, requires_grad=True)
    gradient = TOOL._gradient(entry, tau)
    ad = float(gradient.detach())
    fd = TOOL._finite_difference(entry, TOOL.TAU)
    relative_error = TOOL._relative_error(ad, fd)
    assert relative_error <= TOOL.FD_LIMIT
    recorded = next(row for row in RESULTS["ad_fd"] if row["entry"] == entry)
    assert relative_error == recorded["relative_error"]


def test_validation_preserves_valid_tau_identity_and_graph() -> None:
    tau = torch.tensor(TOOL.TAU, dtype=torch.float64, requires_grad=True)
    before = tau.detach().clone()
    differentiable_step_gemm(TOOL._state(), tau=tau, collision="mrt")
    assert torch.equal(tau.detach(), before)
    assert tau.grad is None
    assert tau.requires_grad is True


def test_committed_baseline_reproduces_backend_exceptions() -> None:
    assert TOOL.verify_payload(BASELINE, "baseline") == []
    assert BASELINE["summary"]["invalid_backend_errors"] == 20
    assert BASELINE["summary"]["invalid_contract_rejected"] == 0
    assert BASELINE["summary"]["pass"] is False


def test_fixed_evidence_is_complete_and_verified() -> None:
    assert TOOL.verify_payload(RESULTS, "fixed") == []
    assert RESULTS["summary"] == {
        "invalid_total": 20,
        "invalid_contract_rejected": 20,
        "invalid_backend_errors": 0,
        "invalid_accepted": 0,
        "valid_total": 25,
        "valid_finite": True,
        "gradient_total": 20,
        "gradients_finite": True,
        "ad_fd_total": 5,
        "ad_fd_pass": True,
        "max_ad_fd_relative_error": RESULTS["summary"]["max_ad_fd_relative_error"],
        "pass": True,
    }
    assert RESULTS["summary"]["max_ad_fd_relative_error"] <= TOOL.FD_LIMIT


@pytest.mark.parametrize(
    "mutation",
    [
        "accept_invalid",
        "backend_error",
        "wrong_error_type",
        "valid_nonfinite",
        "gradient_nonfinite",
        "ad_fd_failure",
        "summary_pass",
        "drop_row",
        "source_hash",
    ],
)
def test_fixed_evidence_rejects_tampering(mutation: str) -> None:
    payload = copy.deepcopy(RESULTS)
    if mutation == "accept_invalid":
        payload["invalid"][0].update(accepted=True, error_class=None, error_type=None)
    elif mutation == "backend_error":
        payload["invalid"][0].update(error_class="backend", error_type="RuntimeError")
    elif mutation == "wrong_error_type":
        payload["invalid"][0]["error_type"] = "RuntimeError"
    elif mutation == "valid_nonfinite":
        payload["valid"][0]["finite"] = False
    elif mutation == "gradient_nonfinite":
        payload["gradients"][0]["finite"] = False
    elif mutation == "ad_fd_failure":
        payload["ad_fd"][0].update(**{"pass": False, "relative_error": 1.0})
    elif mutation == "summary_pass":
        payload["summary"]["pass"] = False
    elif mutation == "drop_row":
        payload["invalid"].pop()
    elif mutation == "source_hash":
        payload["source_sha256"] = "0" * 64
    assert TOOL.verify_payload(payload, "fixed")
