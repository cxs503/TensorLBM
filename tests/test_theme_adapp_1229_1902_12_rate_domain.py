"""Contract tests for differentiable-GEMM MRT/cumulant relaxation rates."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme_adapp_1229_1902_12_rate_domain.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_1902_12_rate_domain", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.mark.parametrize(
    ("collision", "key", "value"),
    [
        (collision, key, value)
        for collision, keys in audit.COLLISION_KEYS.items()
        for key in keys
        for _, value in audit.INVALID_VALUES
    ],
)
def test_invalid_rate_is_rejected(collision: str, key: str, value: float) -> None:
    f = audit._state()
    reason = (
        "must be finite" if not math.isfinite(value) else "must be greater than 0 and less than 2"
    )
    with pytest.raises(ValueError, match=rf"{key} {reason}"):
        differentiable_step_gemm(
            f,
            tau=audit.TAU,
            collision=collision,
            collision_rates={key: value},
        )


@pytest.mark.parametrize(
    ("collision", "key", "value"),
    [
        (collision, key, value)
        for collision, keys in audit.COLLISION_KEYS.items()
        for key in keys
        for value in (-0.1, 0.0, 2.0, 2.1)
    ],
)
def test_invalid_tensor_rate_is_rejected(collision: str, key: str, value: float) -> None:
    f = audit._state()
    rate = torch.tensor(value, dtype=torch.float64)
    with pytest.raises(ValueError, match=rf"{key} must be greater than 0 and less than 2"):
        differentiable_step_gemm(
            f,
            tau=audit.TAU,
            collision=collision,
            collision_rates={key: rate},
        )


@pytest.mark.parametrize(
    ("collision", "key", "value"),
    [
        (collision, key, value)
        for collision, keys in audit.COLLISION_KEYS.items()
        for key in keys
        for value in audit.VALID_VALUES
    ],
)
def test_valid_rate_ad_matches_central_difference(collision: str, key: str, value: float) -> None:
    f = audit._state()
    ad = audit._gradient(f, collision, key, value)
    fd = audit._finite_difference(f, collision, key, value)
    relative_error = abs(ad - fd) / max(abs(fd), 1.0e-12)
    assert relative_error <= audit.GRADIENT_RTOL
    if key == "omega_odd":
        # D3Q19 has no active odd ghost subspace in this operator.
        assert ad == 0.0
        assert fd == 0.0


@pytest.mark.parametrize("value", [True, 1 + 2j, "1.0", torch.tensor(True)])
def test_non_real_rate_types_are_rejected(value) -> None:
    f = audit._state()
    reason = (
        "must be real-valued"
        if isinstance(value, torch.Tensor)
        else "must be a scalar tensor or float"
    )
    with pytest.raises(ValueError, match=f"s_e {reason}"):
        differentiable_step_gemm(
            f,
            tau=audit.TAU,
            collision="mrt",
            collision_rates={"s_e": value},
        )


def test_complex_tensor_rate_is_rejected() -> None:
    f = audit._state()
    rate = torch.tensor(1.0 + 0.0j, dtype=torch.complex128)
    with pytest.raises(ValueError, match="s_e must be real-valued"):
        differentiable_step_gemm(
            f,
            tau=audit.TAU,
            collision="mrt",
            collision_rates={"s_e": rate},
        )


def test_audit_summary_recomputes_from_raw_rows() -> None:
    result = audit.run_audit()
    summary = result["summary"]
    assert summary["invalid_cases"] == len(result["invalid_cases"]) == 42
    assert summary["invalid_fail_closed"] == sum(
        row["error_type"] == "ValueError" and not row["accepted"] for row in result["invalid_cases"]
    )
    assert summary["invalid_silent_accept"] == sum(
        row["accepted"] for row in result["invalid_cases"]
    )
    assert summary["valid_gradient_cases"] == len(result["valid_gradient_cases"]) == 21
    assert summary["valid_gradient_pass"] == sum(
        row["pass"] for row in result["valid_gradient_cases"]
    )
    assert summary["max_gradient_relative_error"] == max(
        row["relative_error"] for row in result["valid_gradient_cases"]
    )
    assert summary["contract_pass"] is True
    json.dumps(result, allow_nan=False)
