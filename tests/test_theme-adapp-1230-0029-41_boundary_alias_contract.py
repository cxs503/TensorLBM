"""Regression tests for alias-aware differentiable boundary scalar validation."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

import tensorlbm.autograd_path as autograd_path
from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, apply_boundaries

TASK_KEY = "theme-adapp-1230-0029-41"
_AUDIT_PATH = Path(__file__).resolve().parents[1] / "tools" / f"{TASK_KEY}_boundary_alias_audit.py"
_SPEC = importlib.util.spec_from_file_location("boundary_alias_audit", _AUDIT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(AUDIT)


@pytest.mark.parametrize("case", AUDIT._adversarial_cases(), ids=lambda case: case["name"])
def test_adversarial_alias_and_overflow_fail_closed(case) -> None:
    f, outlet_prev, _weights = AUDIT._tensors()
    row = AUDIT._run_adversarial(case, f, outlet_prev)
    assert row["accepted"] is False
    assert row["exception"] == "ValueError", row


@pytest.mark.parametrize(
    "name,scalar_kwargs,tensor_kwargs",
    AUDIT._legal_pairs(),
    ids=[row[0] for row in AUDIT._legal_pairs()],
)
def test_legal_scalar_tensor_pairs_are_bitwise_equal(name, scalar_kwargs, tensor_kwargs) -> None:
    f, outlet_prev, _weights = AUDIT._tensors()
    scalar_out = apply_boundaries(f, outlet_prev=outlet_prev, **scalar_kwargs)
    tensor_out = apply_boundaries(f, outlet_prev=outlet_prev, **tensor_kwargs)
    assert torch.equal(scalar_out, tensor_out), name


@pytest.mark.parametrize(
    "name,initial,factory",
    AUDIT._gradient_cases(),
    ids=[row[0] for row in AUDIT._gradient_cases()],
)
def test_boundary_gradients_match_central_differences(name, initial, factory) -> None:
    f, outlet_prev, weights = AUDIT._tensors()
    row = AUDIT._gradient_row(name, initial, factory, f, outlet_prev, weights)
    assert row["finite"] is True
    assert row["nonzero"] is True
    assert row["relative_error"] <= 1e-6, row


def test_data_alias_does_not_bypass_inlet_validation() -> None:
    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    ux.data.fill_(math.nan)
    f = torch.ones(19, 2, 3, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="finite"):
        apply_boundaries(f, inlet=inlet)


def test_numpy_alias_does_not_bypass_wall_override_validation() -> None:
    rho0 = torch.tensor(1.0, dtype=torch.float64)
    walls = WallSpec(
        method="free-slip",
        overrides={"+z": WallSpec(method="freestream", rho0=rho0)},
    )
    rho0.numpy()[...] = -1.0
    f = torch.ones(19, 2, 3, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive"):
        apply_boundaries(f, walls=walls)


def test_data_assignment_shape_change_is_rejected() -> None:
    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    ux.data = torch.tensor([math.nan], dtype=torch.float64)
    f = torch.ones(19, 2, 3, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="real scalar"):
        apply_boundaries(f, inlet=inlet)


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: InletSpec(ux=value),
        lambda value: OutletSpec(method="convective", u_conv=value),
        lambda value: WallSpec(rho0=value),
    ],
    ids=["inlet", "outlet", "wall"],
)
def test_huge_integer_is_normalized_to_value_error(factory) -> None:
    with pytest.raises(ValueError, match="finite real scalar"):
        factory(10**10000)


def test_valid_unversioned_mutation_refreshes_snapshot(monkeypatch) -> None:
    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    ux.data.fill_(0.06)
    f, outlet_prev, _weights = AUDIT._tensors()
    mutated = apply_boundaries(f, inlet=inlet)
    fresh = apply_boundaries(f, inlet=InletSpec(method="zouhe", ux=0.06))
    assert torch.equal(mutated, fresh)

    def fail_full_validation(*args, **kwargs):
        raise AssertionError("unchanged refreshed snapshot repeated full validation")

    monkeypatch.setattr(autograd_path, "_real_scalar_value", fail_full_validation)
    assert torch.equal(apply_boundaries(f, inlet=inlet), mutated)


def test_unchanged_tensor_cache_avoids_full_scalar_validation(monkeypatch) -> None:
    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    f = torch.ones(19, 2, 3, 4, dtype=torch.float64)

    def fail_full_validation(*args, **kwargs):
        raise AssertionError("unchanged snapshot repeated full validation")

    monkeypatch.setattr(autograd_path, "_real_scalar_value", fail_full_validation)
    assert bool(torch.isfinite(apply_boundaries(f, inlet=inlet)).all())


def test_validation_preserves_tensor_identity_and_graph() -> None:
    ux = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    inlet = InletSpec(method="zouhe", ux=ux)
    assert inlet.ux is ux
    f, outlet_prev, weights = AUDIT._tensors()
    out = apply_boundaries(f, inlet=inlet)
    grad = torch.autograd.grad((out * weights).sum(), ux)[0]
    assert torch.isfinite(grad)
    assert float(grad.detach()) != 0.0


@pytest.mark.parametrize("target", ["inlet", "outlet", "wall", "override"])
def test_spec_validation_itself_rejects_unversioned_alias_mutation(target) -> None:
    if target == "inlet":
        tensor = torch.tensor(0.05, dtype=torch.float64)
        spec = InletSpec(method="zouhe", ux=tensor)
        tensor.data.fill_(math.nan)
    elif target == "outlet":
        tensor = torch.tensor(0.06, dtype=torch.float64)
        spec = OutletSpec(method="convective", u_conv=tensor)
        tensor.data.fill_(1.0)
    elif target == "wall":
        tensor = torch.tensor(1.0, dtype=torch.float64)
        spec = WallSpec(method="freestream", rho0=tensor)
        tensor.data.fill_(0.0)
    else:
        tensor = torch.tensor(0.05, dtype=torch.float64)
        spec = WallSpec(
            method="free-slip",
            overrides={"+z": WallSpec(method="freestream", ux=tensor)},
        )
        tensor.data.fill_(math.inf)
    with pytest.raises(ValueError):
        spec._validate()


def test_refreshed_snapshot_still_rejects_later_alias_mutation() -> None:
    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    f = torch.ones(19, 2, 3, 4, dtype=torch.float64)
    ux.data.fill_(0.06)
    assert bool(torch.isfinite(apply_boundaries(f, inlet=inlet)).all())
    ux.data.fill_(math.nan)
    with pytest.raises(ValueError, match="finite"):
        apply_boundaries(f, inlet=inlet)


def test_one_click_audit_passes() -> None:
    result = AUDIT.run_audit()
    summary = result["summary"]
    assert summary["fixed_pass"] is True
    assert summary["controls_pass"] is True
    assert summary["adversarial_fixed"] == summary["adversarial_total"] == 16
    assert summary["false_accepts"] == 0
    assert summary["unexpected_exceptions"] == 0
    assert summary["bitwise_pairs_equal"] == summary["bitwise_pairs"] == 8
    assert summary["gradient_cases_pass"] == summary["gradient_cases"] == 6
