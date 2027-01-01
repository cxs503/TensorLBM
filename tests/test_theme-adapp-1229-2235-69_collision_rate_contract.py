"""Contract tests for real scalar MRT/cumulant collision rates."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

from tensorlbm import gemm_step
from tensorlbm.gemm_step import differentiable_step_gemm

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-adapp-1229-2235-69_collision_rate_contract.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_2235_69_contract", TOOL)
assert SPEC is not None and SPEC.loader is not None
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)

BEFORE = contract.BEFORE
AFTER = contract.AFTER
VALID_BASELINE = {(row["collision"], row["key"], row["dtype"]): row for row in AFTER["valid"]}


def _state() -> tuple[torch.Tensor, torch.Tensor]:
    return contract._inputs()


def _hash(value: torch.Tensor | None) -> str | None:
    if value is None:
        return None
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    import hashlib

    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


@pytest.mark.parametrize(
    ("collision", "key"),
    [(collision, key) for collision, keys in contract.COLLISIONS.items() for key in keys],
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.bool])
def test_invalid_tensor_rate_fails_closed_without_warning(collision, key, dtype) -> None:
    f, _ = _state()
    value = contract._invalid_value(dtype)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="real-valued"):
            differentiable_step_gemm(
                f, tau=contract.TAU, collision=collision, collision_rates={key: value}
            )
    assert caught == []


@pytest.mark.parametrize(
    ("collision", "key"),
    [(collision, key) for collision, keys in contract.COLLISIONS.items() for key in keys],
)
@pytest.mark.parametrize("value", [True, 1.0 + 0.2j])
def test_invalid_python_rate_fails_closed(collision, key, value) -> None:
    f, _ = _state()
    with pytest.raises(ValueError, match="scalar tensor or float"):
        differentiable_step_gemm(
            f, tau=contract.TAU, collision=collision, collision_rates={key: value}
        )


@pytest.mark.parametrize(
    ("collision", "key", "dtype"),
    [
        (collision, key, dtype)
        for collision, keys in contract.COLLISIONS.items()
        for key in keys
        for dtype in contract.VALID_DTYPES
    ],
)
def test_valid_real_scalar_forward_and_gradient_are_bitwise_unchanged(
    collision, key, dtype
) -> None:
    f, probe = _state()
    value = torch.tensor(1, dtype=dtype, requires_grad=dtype.is_floating_point)
    out = differentiable_step_gemm(
        f, tau=contract.TAU, collision=collision, collision_rates={key: value}
    )
    grad = None
    gradient_state = "not_applicable_integer"
    if value.requires_grad:
        if out.requires_grad:
            (grad,) = torch.autograd.grad((out * probe).sum(), value, allow_unused=True)
            gradient_state = "active" if grad is not None else "unused"
        else:
            gradient_state = "inert_parameter"
    baseline = VALID_BASELINE[(collision, key, str(dtype).split(".")[-1])]
    assert _hash(out) == baseline["output_sha256"]
    assert _hash(grad) == baseline["gradient_sha256"]
    assert gradient_state == baseline["gradient_state"]
    assert out.dtype == torch.float64
    assert bool(torch.isfinite(out).all())


@pytest.mark.parametrize(("collision", "key"), [("mrt", "s_e"), ("cumulant", "omega_b")])
def test_active_rate_gradient_matches_centered_difference(collision, key) -> None:
    f, probe = _state()
    value = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(
        f, tau=contract.TAU, collision=collision, collision_rates={key: value}
    )
    (grad,) = torch.autograd.grad((out * probe).sum(), value)
    eps = 1.0e-5
    plus = differentiable_step_gemm(
        f, tau=contract.TAU, collision=collision, collision_rates={key: 1.0 + eps}
    )
    minus = differentiable_step_gemm(
        f, tau=contract.TAU, collision=collision, collision_rates={key: 1.0 - eps}
    )
    fd = ((plus - minus) * probe).sum() / (2.0 * eps)
    relative = abs(float(grad.detach()) - float(fd.detach())) / max(
        abs(float(fd.detach())), 1.0e-30
    )
    assert abs(float(grad.detach())) > 0.0
    assert relative <= 1.0e-6


@pytest.mark.parametrize("value", [1, 1.0])
def test_valid_python_real_scalar_remains_accepted(value) -> None:
    f, _ = _state()
    out = differentiable_step_gemm(
        f, tau=contract.TAU, collision="mrt", collision_rates={"s_e": value}
    )
    assert out.dtype == torch.float64
    assert bool(torch.isfinite(out).all())


def test_invalid_rate_is_rejected_before_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_collision(*args, **kwargs):
        raise AssertionError("collision kernel must not run for an invalid rate")

    monkeypatch.setattr(gemm_step, "_collide_step", forbidden_collision)
    f, _ = _state()
    with pytest.raises(ValueError, match="real-valued"):
        differentiable_step_gemm(
            f,
            tau=contract.TAU,
            collision="mrt",
            collision_rates={"s_e": torch.tensor(1.0 + 0.2j, dtype=torch.complex128)},
        )


def test_invalid_complex_rate_does_not_create_gradient() -> None:
    f, _ = _state()
    value = torch.tensor(1.0 + 0.2j, dtype=torch.complex128, requires_grad=True)
    with pytest.raises(ValueError, match="real-valued"):
        differentiable_step_gemm(
            f, tau=contract.TAU, collision="cumulant", collision_rates={"omega_b": value}
        )
    assert value.grad is None


def test_archived_before_and_after_evidence_pass_verifiers() -> None:
    assert contract.verify_before(BEFORE) == []
    assert contract.verify_after(AFTER, BEFORE) == []


def test_verifier_rejects_tampered_after_summary() -> None:
    payload = copy.deepcopy(AFTER)
    payload["summary"]["value_errors"] = 20
    assert any(
        "value_errors mismatch" in problem for problem in contract.verify_after(payload, BEFORE)
    )


def test_verifier_rejects_tampered_after_acceptance() -> None:
    payload = copy.deepcopy(AFTER)
    payload["invalid"][0]["raised"] = None
    assert any(
        "not rejected with ValueError" in problem
        for problem in contract.verify_after(payload, BEFORE)
    )


def test_verifier_rejects_tampered_after_warning() -> None:
    payload = copy.deepcopy(AFTER)
    payload["invalid"][0]["warning_count"] = 1
    assert any("emitted a warning" in problem for problem in contract.verify_after(payload, BEFORE))


def test_verifier_rejects_tampered_valid_forward_hash() -> None:
    payload = copy.deepcopy(AFTER)
    payload["valid"][0]["output_sha256"] = "0" * 64
    assert any(
        "forward hash changed" in problem for problem in contract.verify_after(payload, BEFORE)
    )


def test_archived_gradient_fd_evidence_passes() -> None:
    assert len(AFTER["gradient_fd"]) == 2
    assert all(row["nonzero"] and row["pass"] for row in AFTER["gradient_fd"])
    assert max(row["relative_error"] for row in AFTER["gradient_fd"]) <= 1.0e-6


def test_verifier_rejects_tampered_gradient_fd() -> None:
    payload = copy.deepcopy(AFTER)
    payload["gradient_fd"][0]["pass"] = False
    assert any(
        "finite-difference gate failed" in problem
        for problem in contract.verify_after(payload, BEFORE)
    )


def test_verifier_rejects_tampered_before_summary() -> None:
    payload = copy.deepcopy(BEFORE)
    payload["summary"]["accepted_invalid"] = 18
    assert any(
        "accepted_invalid mismatch" in problem for problem in contract.verify_before(payload)
    )


def test_verifier_does_not_mutate_inputs() -> None:
    before = copy.deepcopy(BEFORE)
    after = copy.deepcopy(AFTER)
    contract.verify_after(after, before)
    assert before == BEFORE
    assert after == AFTER


def test_cli_check_passes() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--phase", "check"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads(completed.stdout)
    assert result["problems"] == []
    assert result["summary"]["pass"] is True
