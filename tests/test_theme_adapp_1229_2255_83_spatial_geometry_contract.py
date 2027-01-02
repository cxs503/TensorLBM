"""Regression tests for the differentiable GEMM spatial-geometry contract."""

from __future__ import annotations

import builtins
import copy
from pathlib import Path

import pytest
import torch

from tensorlbm import gemm_step
from tools import theme_adapp_1229_2255_83_spatial_geometry_contract as contract

BASELINE = contract.BASELINE


@pytest.mark.parametrize("spec", contract._invalid_specs(), ids=lambda row: row["name"])
def test_invalid_geometry_fails_before_collision_and_band_planning(
    spec: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_collision(*args, **kwargs):
        del args, kwargs
        raise AssertionError("collision ran before geometry validation")

    def forbidden_band(*args, **kwargs):
        del args, kwargs
        raise AssertionError("band planning ran before geometry validation")

    monkeypatch.setattr(gemm_step, "_collide_step", forbidden_collision)
    monkeypatch.setattr(gemm_step, "band_plan", forbidden_band)
    expected = getattr(builtins, spec["error"])
    with pytest.raises(expected, match=spec["message"]):
        contract.differentiable_step_gemm(
            contract._state(), contract.TAU, **contract._kwargs_for(spec)
        )


@pytest.mark.parametrize("spec", contract._valid_specs(), ids=lambda row: row["name"])
def test_valid_geometry_forward_is_bitwise_pre_fix(spec: dict) -> None:
    out = contract.differentiable_step_gemm(
        contract._state(), contract.TAU, **contract._valid_kwargs(spec)
    )
    with contract._legacy_geometry_validation():
        legacy = contract.differentiable_step_gemm(
            contract._state(), contract.TAU, **contract._valid_kwargs(spec)
        )
    assert torch.equal(out, legacy)
    assert bool(torch.isfinite(out).all())


def test_valid_fp64_weight_gradient_is_bitwise_and_matches_fd() -> None:
    gradient, finite_difference = contract._gradient_probe()
    assert gradient["legacy_bitwise_equal"] is True
    assert gradient["gradient_finite"] is True
    assert gradient["gradient_nonzero"] is True
    assert finite_difference["relative_error"] <= contract.FD_LIMIT
    assert finite_difference["pass"] is True


def test_evidence_verifier_accepts_real_post_fix_run(tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    payload = contract.run_verify(BASELINE, output)
    assert contract.verify_payload(payload) == []
    assert payload["summary"] == {
        "pre_fix_accepted": 14,
        "invalid_total": 20,
        "rejected_before_collision_and_band": 20,
        "valid_total": 10,
        "valid_bitwise_equal": 10,
        "pass": True,
    }
    assert all(not row["warnings"] for row in payload["invalid"])


def test_verifier_rejects_tampered_rejection_count(tmp_path: Path) -> None:
    payload = contract.run_verify(BASELINE, tmp_path / "results.json")
    tampered = copy.deepcopy(payload)
    tampered["summary"]["rejected_before_collision_and_band"] = 19
    assert any(
        "rejection count does not match summary" in problem
        for problem in contract.verify_payload(tampered)
    )


def test_verifier_rejects_tampered_valid_parity(tmp_path: Path) -> None:
    payload = contract.run_verify(BASELINE, tmp_path / "results.json")
    tampered = copy.deepcopy(payload)
    tampered["valid"][0]["bitwise_equal"] = False
    tampered["summary"]["valid_bitwise_equal"] = 9
    assert any("valid forward parity" in problem for problem in contract.verify_payload(tampered))


def test_verifier_rejects_tampered_gradient_hash(tmp_path: Path) -> None:
    payload = contract.run_verify(BASELINE, tmp_path / "results.json")
    tampered = copy.deepcopy(payload)
    tampered["gradient"]["bitwise_equal"] = False
    assert any("valid gradient changed" in problem for problem in contract.verify_payload(tampered))


def test_verifier_rejects_tampered_fd_gate(tmp_path: Path) -> None:
    payload = contract.run_verify(BASELINE, tmp_path / "results.json")
    tampered = copy.deepcopy(payload)
    tampered["finite_difference"]["pass"] = False
    assert any("finite-difference gate" in problem for problem in contract.verify_payload(tampered))


def test_verifier_rejects_row_level_failure_with_unchanged_summary(tmp_path: Path) -> None:
    payload = contract.run_verify(BASELINE, tmp_path / "results.json")
    tampered = copy.deepcopy(payload)
    tampered["invalid"][0]["pass_"] = False
    assert any("not every invalid case" in problem for problem in contract.verify_payload(tampered))


def test_verifier_rejects_unchanged_source_hash(tmp_path: Path) -> None:
    payload = contract.run_verify(BASELINE, tmp_path / "results.json")
    tampered = copy.deepcopy(payload)
    tampered["source_sha256"] = tampered["baseline_source_sha256"]
    assert any("source hash matches" in problem for problem in contract.verify_payload(tampered))
