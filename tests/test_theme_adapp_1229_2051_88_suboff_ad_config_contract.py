"""Contract tests for the SUBOFF AD physical-configuration validation fix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tools.theme_adapp_1229_2051_88_config_contract_probe import (
    INVALID_CASES,
    _valid_float_case,
    run_probe,
)


@pytest.mark.parametrize(
    "name,kwargs",
    INVALID_CASES,
    ids=[name for name, _ in INVALID_CASES],
)
def test_invalid_physical_configuration_fails_at_construction(name: str, kwargs: dict) -> None:
    """Every predeclared invalid domain is rejected before a grid or solver is created."""
    with pytest.raises(ValueError) as excinfo:
        SuboffAdConfig(**kwargs)
    assert str(excinfo.value)


def test_invalid_case_inventory_is_unique_and_covers_the_contract() -> None:
    names = [name for name, _ in INVALID_CASES]
    assert len(names) == len(set(names))
    assert len(names) >= 50
    fields = {name.split("_", 1)[0] for name in names}
    expected = {
        "L",
        "re",
        "u",
        "rho0",
        "epsilon",
        "n",
        "probe",
        "dtype",
        "wall",
        "device",
        "checkpoint",
        "mults",
    }
    assert expected <= fields


def test_valid_physical_configuration_keeps_expected_derived_values() -> None:
    cfg = SuboffAdConfig(L=4.0, n_steps=2, re=100.0, u_in=0.06, device="cpu", dtype="float64")
    assert (cfg.grid.nx, cfg.grid.ny, cfg.grid.nz) == (24, 8, 8)
    assert cfg.tau == pytest.approx(0.5 + 3.0 * 0.06 * 4.0 / 100.0)
    assert cfg.specs[0].ux == 0.06
    assert cfg.specs[0].rho0 == 1.0
    assert cfg.specs[2].method == "free-slip"


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_floating_dtypes_are_accepted(dtype: str) -> None:
    cfg = SuboffAdConfig(L=4.0, n_steps=1, device="cpu", dtype=dtype)
    assert cfg.dt == getattr(torch, dtype)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_valid_device_names_are_accepted_without_allocating(device: str) -> None:
    cfg = SuboffAdConfig(L=4.0, n_steps=1, device=device, dtype="float32")
    assert cfg.device == device


def test_tensor_physical_parameters_keep_their_autograd_graph() -> None:
    re = torch.tensor(100.0, dtype=torch.float64, requires_grad=True)
    u_in = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    rho0 = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    epsilon = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    cfg = SuboffAdConfig(
        L=4.0,
        n_steps=2,
        re=re,
        u_in=u_in,
        rho0=rho0,
        epsilon=epsilon,
        device="cpu",
        dtype="float64",
    )
    assert cfg.tau.requires_grad
    assert cfg.specs[0].ux is u_in
    assert cfg.specs[0].rho0 is rho0
    assert cfg.epsilon is epsilon


def test_tensor_inlet_speed_gradient_matches_central_difference() -> None:
    u_in = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)

    def loss_at(value: float | torch.Tensor) -> torch.Tensor:
        cfg = SuboffAdConfig(
            L=4.0,
            n_steps=2,
            re=100.0,
            u_in=value,
            device="cpu",
            dtype="float64",
            checkpoint=False,
        )
        geom = SuboffAdGeometry(
            cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=torch.float64
        )
        run = suboff_bare_hull_rollout(geom, cfg, n_steps=2)
        return suboff_drag_loss(run, cfg)

    loss = loss_at(u_in)
    loss.backward()
    g_ad = float(u_in.grad.detach())
    h = 1e-5
    with torch.no_grad():
        g_fd = (float(loss_at(0.06 + h)) - float(loss_at(0.06 - h))) / (2.0 * h)
    assert abs(g_ad - g_fd) / max(abs(g_ad), abs(g_fd), 1e-300) <= 1e-6


def test_valid_float_micro_case_is_bitwise_unchanged() -> None:
    baseline_path = (
        Path(__file__).resolve().parents[1]
        / "docs/theme_adapp_1229_2051_88/theme_adapp_1229_2051_88_baseline.json"
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["valid_float"]
    assert _valid_float_case() == baseline


def test_probe_integration_rejects_all_invalid_cases_and_passes_gradient() -> None:
    data = run_probe()
    assert data["invalid_summary"] == {
        "total": 50,
        "accepted": 0,
        "accepted_names": [],
        "value_error_rejected": 50,
        "other_error_rejected": 0,
    }
    assert data["tensor_u_in_gradient"]["passed"] is True
    assert data["tensor_u_in_gradient"]["relative_error"] <= 1e-6
    assert data["contract"] == {
        "all_invalid_rejected_with_value_error": True,
        "gradient_passed": True,
        "valid_case_finite": True,
        "passed": True,
    }
