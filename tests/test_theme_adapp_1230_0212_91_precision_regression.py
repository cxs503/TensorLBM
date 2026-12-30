"""Regression tests for the differentiable GEMM precision-selector contract."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from tensorlbm import gemm_step
from tensorlbm import theme_adapp_1229_2056_93_forced_step as forced_step
from tools import theme_adapp_1230_0212_91_precision_regression as contract


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1729)
    return torch.randn(19, 3, 4, 5, generator=generator, dtype=dtype).abs() + 0.1


def _forbidden(*args, **kwargs):
    del args, kwargs
    raise AssertionError("collision or force execution ran before precision validation")


@pytest.mark.parametrize("collision", ["mrt", "cumulant"])
@pytest.mark.parametrize("mode", ["float32", "bfloat16", "magic"])
def test_non_bgk_rejects_mixed_or_unknown_precision_before_collision(
    monkeypatch: pytest.MonkeyPatch, collision: str, mode: str
) -> None:
    monkeypatch.setattr(gemm_step, "_collide_step", _forbidden)
    with pytest.raises(ValueError, match="backward_precision"):
        gemm_step.differentiable_step_gemm(
            _state(), 0.8, collision=collision, backward_precision=mode
        )


@pytest.mark.parametrize("mode", ["magic", None, 7])
def test_bgk_rejects_unknown_precision_before_collision(
    monkeypatch: pytest.MonkeyPatch, mode
) -> None:
    monkeypatch.setattr(gemm_step, "_collide_step", _forbidden)
    with pytest.raises(ValueError, match="backward_precision"):
        gemm_step.differentiable_step_gemm(_state(), 0.8, backward_precision=mode)


@pytest.mark.parametrize("mode", ["float32", "bfloat16"])
def test_mixed_precision_rejects_fp32_state_before_collision(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(gemm_step, "_collide_step", _forbidden)
    with pytest.raises(ValueError, match="requires float64 populations"):
        gemm_step.differentiable_step_gemm(
            _state(torch.float32), 0.8, backward_precision=mode
        )


@pytest.mark.parametrize("collision", ["mrt", "cumulant"])
def test_non_bgk_precision_error_precedes_force_path(
    monkeypatch: pytest.MonkeyPatch, collision: str
) -> None:
    monkeypatch.setattr(gemm_step, "_collide_step", _forbidden)
    monkeypatch.setattr(forced_step, "validate_force", _forbidden)
    monkeypatch.setattr(forced_step, "collide_gemm_forced", _forbidden)
    with pytest.raises(ValueError, match="backward_precision"):
        gemm_step.differentiable_step_gemm(
            _state(),
            0.8,
            collision=collision,
            backward_precision="float32",
            force=torch.zeros(3, dtype=torch.float64),
        )


def test_bgk_unknown_precision_error_precedes_force_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forced_step, "validate_force", _forbidden)
    monkeypatch.setattr(forced_step, "collide_gemm_forced", _forbidden)
    with pytest.raises(ValueError, match="backward_precision"):
        gemm_step.differentiable_step_gemm(
            _state(), 0.8, backward_precision="magic", force=torch.zeros(3)
        )


@pytest.mark.parametrize("collision", ["bgk", "mrt", "cumulant"])
def test_default_float64_path_is_bitwise_explicit_float64(collision: str) -> None:
    state = _state()
    default = gemm_step.differentiable_step_gemm(state, 0.8, collision=collision)
    explicit = gemm_step.differentiable_step_gemm(
        state, 0.8, collision=collision, backward_precision="float64"
    )
    assert torch.equal(default, explicit)
    assert bool(torch.isfinite(explicit).all())


def test_evidence_verifier_accepts_real_run(tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    payload = contract.run_audit()
    output.write_text(json.dumps(payload), encoding="utf-8")
    assert contract.verify_payload(payload) == []
    assert payload["summary"]["invalid_rejected"] == 14
    assert payload["summary"]["legal_passed"] == 4
    assert payload["summary"]["max_gradient_relative_error"] <= contract.GRADIENT_RTOL


def test_verifier_rejects_tampered_rejection_count() -> None:
    payload = contract.run_audit()
    payload["summary"]["invalid_rejected"] -= 1
    assert any("rejection count" in problem for problem in contract.verify_payload(payload))


def test_verifier_rejects_row_failure_with_unchanged_summary() -> None:
    payload = contract.run_audit()
    payload["invalid_cases"][0]["rejected_as_contract_error"] = False
    assert any("not every invalid case" in problem for problem in contract.verify_payload(payload))


def test_verifier_rejects_tampered_gradient_error() -> None:
    payload = contract.run_audit()
    payload["legal_cases"][0]["gradient_relative_error"] += 1.0e-3
    assert any("maximum gradient error" in problem for problem in contract.verify_payload(payload))


def test_verifier_rejects_duplicate_case_name() -> None:
    payload = contract.run_audit()
    payload["invalid_cases"][1]["name"] = payload["invalid_cases"][0]["name"]
    assert any("predeclared case" in problem for problem in contract.verify_payload(payload))


def test_verifier_rejects_nonzero_execution_count() -> None:
    payload = contract.run_audit()
    payload["invalid_cases"][0]["collision_calls"] = 1
    assert any("raw contract-rejection evidence" in problem for problem in contract.verify_payload(payload))


def test_verifier_rejects_inconsistent_legal_pass_flag() -> None:
    payload = contract.run_audit()
    payload["legal_cases"][0]["pass"] = False
    assert any("pass flag is inconsistent" in problem for problem in contract.verify_payload(payload))


def test_verifier_rejects_source_hash_change() -> None:
    payload = contract.run_audit()
    payload["provenance"]["source_sha256"] = "0" * 64
    assert any("source hash" in problem for problem in contract.verify_payload(payload))


def test_cli_check_accepts_real_evidence(tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    payload = contract.run_audit()
    output.write_text(json.dumps(payload), encoding="utf-8")
    assert contract.main(["--check", str(output)]) == 0


def test_cli_check_rejects_tampered_evidence(tmp_path: Path, capsys) -> None:
    output = tmp_path / "results.json"
    payload = copy.deepcopy(contract.run_audit())
    payload["summary"]["all_passed"] = False
    output.write_text(json.dumps(payload), encoding="utf-8")
    assert contract.main(["--check", str(output)]) == 1
    assert '"pass": false' in capsys.readouterr().out
