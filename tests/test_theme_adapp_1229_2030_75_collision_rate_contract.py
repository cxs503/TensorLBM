"""Contract tests for fail-closed MRT/cumulant collision-rate validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.theme_adapp_1229_2030_75_collision_rate_contract import (
    AD_RTOL,
    INVALID_CASES,
    SCHEMA,
    TASK_KEY,
    evaluate_valid,
    main,
    verify,
)
from tensorlbm.gemm_step import differentiable_step_gemm


@pytest.fixture(scope="module")
def state() -> torch.Tensor:
    from tools.theme_adapp_1229_2030_75_collision_rate_contract import _inputs

    f, _ = _inputs()
    return f


@pytest.mark.parametrize("case", INVALID_CASES, ids=lambda case: case.name)
def test_core_invalid_rates_fail_closed(case, state: torch.Tensor) -> None:
    value = {
        "bool_tensor": torch.tensor(True),
        "complex_tensor": torch.tensor(1.0 + 0.0j, dtype=torch.complex128),
        "zero": 0.0,
        "negative": -0.1,
        "two": 2.0,
        "above_two": 2.1,
    }[case.kind]
    with pytest.raises(ValueError, match=case.key):
        differentiable_step_gemm(
            state,
            tau=0.8,
            collision=case.collision,
            collision_rates={case.key: value},
        )


EXTRA_INVALID = (
    ("python_bool", True),
    ("python_complex", 1.0 + 0.0j),
    ("nan", float("nan")),
    ("positive_inf", float("inf")),
    ("negative_inf", float("-inf")),
    ("tensor_nan", torch.tensor(float("nan"), dtype=torch.float64)),
    ("tensor_inf", torch.tensor(float("inf"), dtype=torch.float64)),
    ("wrong_shape", torch.ones(1, dtype=torch.float64)),
    ("meta_device", torch.tensor(1.0, dtype=torch.float64, device="meta")),
    ("string", "1.0"),
    ("none", None),
)


@pytest.mark.parametrize("collision,key", (("mrt", "s_e"), ("cumulant", "omega_b")))
@pytest.mark.parametrize("name,value", EXTRA_INVALID, ids=[row[0] for row in EXTRA_INVALID])
def test_additional_invalid_rates_fail_closed(
    collision: str, key: str, name: str, value, state: torch.Tensor
) -> None:
    with pytest.raises(ValueError, match=key):
        differentiable_step_gemm(
            state,
            tau=0.8,
            collision=collision,
            collision_rates={key: value},
        )


@pytest.mark.parametrize(
    "collision,key",
    (
        ("mrt", "s_e"),
        ("mrt", "s_eps"),
        ("mrt", "s_q"),
        ("mrt", "s_pi"),
        ("cumulant", "omega_b"),
        ("cumulant", "omega_odd"),
        ("cumulant", "omega_even"),
    ),
)
@pytest.mark.parametrize(
    "value",
    (
        torch.tensor(True),
        torch.tensor(1.0 + 0.0j, dtype=torch.complex128),
        0.0,
        2.0,
    ),
)
def test_every_allowed_rate_key_uses_the_fail_closed_contract(
    collision: str, key: str, value, state: torch.Tensor
) -> None:
    with pytest.raises(ValueError, match=key):
        differentiable_step_gemm(
            state,
            tau=0.8,
            collision=collision,
            collision_rates={key: value},
        )


VALID_CASES = tuple(
    (collision, key, value)
    for collision, keys in {
        "mrt": ("s_e", "s_eps", "s_q", "s_pi"),
        "cumulant": ("omega_b", "omega_even"),
    }.items()
    for key in keys
    for value in (0.2, 1.0, 1.8)
)


@pytest.mark.parametrize("collision,key,value", VALID_CASES)
def test_valid_fp64_rates_keep_forward_and_ad_fd(collision: str, key: str, value: float) -> None:
    row = evaluate_valid(collision, key, value)
    assert row["finite"]
    assert row["forward_bitwise_tensor_vs_float"]
    assert abs(row["ad_gradient"]) > 0.0
    assert row["relative_error"] <= AD_RTOL


def test_archived_baseline_replay_is_fully_green() -> None:
    root = Path(__file__).resolve().parents[1]
    baseline = json.loads(
        (root / "docs/theme_adapp_1229_2030_75/baseline.json").read_text(encoding="utf-8")
    )
    result = verify(baseline)
    assert result["schema"] == SCHEMA
    assert result["task_key"] == TASK_KEY
    assert result["summary"]["invalid_value_error_rejections"] == 12
    assert result["summary"]["valid_pass"] == 18
    assert result["summary"]["valid_baseline_output_matches"] == 18
    assert result["summary"]["valid_baseline_gradient_matches"] == 18
    assert result["summary"]["valid_max_relative_error"] <= AD_RTOL
    assert result["summary"]["pass"] is True


def test_cli_verify_reproduces_machine_readable_evidence(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"
    rc = main(
        [
            "verify",
            "--baseline",
            str(root / "docs/theme_adapp_1229_2030_75/baseline.json"),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ]
    )
    assert rc == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["pass"] is True
    assert "overall pass: true" in markdown.read_text(encoding="utf-8")


@pytest.mark.parametrize("collision,key", (("mrt", "s_e"), ("cumulant", "omega_b")))
def test_validation_does_not_mutate_rate_or_create_grad(
    collision: str, key: str, state: torch.Tensor
) -> None:
    rate = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(
        state,
        tau=0.8,
        collision=collision,
        collision_rates={key: rate},
    )
    assert torch.isfinite(out).all()
    assert float(rate.detach()) == 1.0
    assert rate.grad is None


@pytest.mark.parametrize("collision,key", (("mrt", "s_e"), ("cumulant", "omega_b")))
@pytest.mark.parametrize("value", (np.float32(1.0), np.float64(1.2), torch.tensor(1)))
def test_real_scalar_compatibility_is_preserved(
    collision: str, key: str, value, state: torch.Tensor
) -> None:
    out = differentiable_step_gemm(
        state,
        tau=0.8,
        collision=collision,
        collision_rates={key: value},
    )
    assert torch.isfinite(out).all()
