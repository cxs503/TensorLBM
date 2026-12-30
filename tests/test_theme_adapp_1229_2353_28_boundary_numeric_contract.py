"""Regression tests for differentiable boundary-spec numeric validation."""

from __future__ import annotations

import importlib.util
import math
import warnings
from pathlib import Path

import pytest
import torch

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, apply_boundaries
from tensorlbm.gemm_step import differentiable_step_gemm

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "theme_adapp_1229_2353_28_boundary_contract.py"
_SPEC = importlib.util.spec_from_file_location("boundary_contract_audit", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(AUDIT)


@pytest.mark.parametrize(
    "name,spec_type,kwargs",
    AUDIT.invalid_cases(),
    ids=[case[0] for case in AUDIT.invalid_cases()],
)
def test_invalid_boundary_numbers_fail_at_construction(name, spec_type, kwargs) -> None:
    """Every predeclared malformed value is rejected before any tensor math."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            spec_type(**kwargs)
    assert caught == [], name


@pytest.mark.parametrize(
    "name,spec",
    AUDIT.valid_specs(),
    ids=[case[0] for case in AUDIT.valid_specs()],
)
def test_valid_boundary_specs_still_construct(name, spec) -> None:
    """Legal Python scalars, tensors, defaults, and overrides remain accepted."""
    assert spec is not None, name


@pytest.mark.parametrize(
    "name,scalar_kwargs,tensor_kwargs",
    AUDIT.valid_pairs(),
    ids=[case[0] for case in AUDIT.valid_pairs()],
)
def test_scalar_and_tensor_forms_are_bitwise_equal(name, scalar_kwargs, tensor_kwargs) -> None:
    """The validation must not change any legal forward value."""
    f_str, outlet_prev, _weights = AUDIT._tensors()
    scalar_out = apply_boundaries(f_str, outlet_prev=outlet_prev, **scalar_kwargs)
    tensor_out = apply_boundaries(f_str, outlet_prev=outlet_prev, **tensor_kwargs)
    assert torch.equal(scalar_out, tensor_out), name


@pytest.mark.parametrize(
    "name,initial,factory",
    AUDIT.gradient_cases(),
    ids=[case[0] for case in AUDIT.gradient_cases()],
)
def test_boundary_parameter_gradients_match_central_difference(name, initial, factory) -> None:
    """Valid 0-dim tensors keep their graph and match an independent FD witness."""
    f_str, outlet_prev, weights = AUDIT._tensors()
    error, ad_value = AUDIT._gradient_error(factory, initial, f_str, outlet_prev, weights)
    assert ad_value != 0.0, name
    assert error <= AUDIT.GRADIENT_TOLERANCE, (name, error)


def test_validation_preserves_tensor_identity_and_requires_grad() -> None:
    """Detached validation reads must not replace or detach legal tensor fields."""
    ux = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    rho0 = torch.tensor(1.02, dtype=torch.float64, requires_grad=True)
    u_conv = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    wall_ux = torch.tensor(0.04, dtype=torch.float64, requires_grad=True)
    inlet = InletSpec(method="zouhe", ux=ux, rho0=rho0)
    outlet = OutletSpec(method="convective", u_conv=u_conv)
    walls = WallSpec(method="freestream", ux=wall_ux)
    assert inlet.ux is ux
    assert inlet.rho0 is rho0
    assert outlet.u_conv is u_conv
    assert walls.ux is wall_ux
    assert all(value.requires_grad for value in (ux, rho0, u_conv, wall_ux))


def test_unchanged_tensor_revalidation_does_not_read_item(monkeypatch) -> None:
    """Cached version checks avoid a scalar read on every unchanged boundary use."""
    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    f = torch.ones(19, 2, 2, 3, dtype=torch.float64)

    def fail_item(*args, **kwargs):
        raise AssertionError("unchanged spec performed a scalar read")

    monkeypatch.setattr(torch.Tensor, "item", fail_item)
    assert bool(torch.isfinite(apply_boundaries(f, inlet=inlet)).all())
    assert bool(torch.isfinite(apply_boundaries(f, inlet=inlet)).all())


def test_wall_overrides_must_be_a_mapping() -> None:
    """Malformed override containers fail with the public ValueError contract."""
    with pytest.raises(ValueError, match="must be a mapping"):
        WallSpec(overrides=[])


def test_inference_tensor_fields_are_revalidated_without_version_cache() -> None:
    """Unversioned tensors remain legal and cannot bypass use-time validation."""
    with torch.inference_mode():
        ux = torch.tensor(0.05, dtype=torch.float64)
        inlet = InletSpec(method="zouhe", ux=ux)
        f = torch.ones(19, 2, 2, 3, dtype=torch.float64)
        assert bool(torch.isfinite(apply_boundaries(f, inlet=inlet)).all())
        ux.fill_(1.0)
        with pytest.raises(ValueError, match="less than 1"):
            apply_boundaries(f, inlet=inlet)


def test_copy_outlet_accepts_but_ignores_a_valid_explicit_speed() -> None:
    """A legal u_conv remains harmless for the zero-gradient copy closure."""
    f_str, outlet_prev, _weights = AUDIT._tensors()
    default = apply_boundaries(f_str, outlet_prev=outlet_prev, outlet=OutletSpec())
    explicit = apply_boundaries(
        f_str,
        outlet_prev=outlet_prev,
        outlet=OutletSpec(method="copy", u_conv=torch.tensor(0.2, dtype=torch.float64)),
    )
    assert torch.equal(default, explicit)


def test_gemm_step_keeps_valid_boundary_parameter_graphs() -> None:
    """The GEMM fast path receives the same validated, graph-connected specs."""
    generator = torch.Generator().manual_seed(7)
    f = torch.randn(19, 4, 4, 4, generator=generator, dtype=torch.float64)
    ux = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    u_conv = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    wall_ux = torch.tensor(0.04, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(
        f,
        0.8,
        inlet=InletSpec(method="zouhe", ux=ux),
        outlet=OutletSpec(method="convective", u_conv=u_conv),
        walls=WallSpec(method="freestream", ux=wall_ux),
    )
    weights = torch.randn(out.shape, generator=generator, dtype=torch.float64)
    grads = torch.autograd.grad((out * weights).sum(), (ux, u_conv, wall_ux))
    assert bool(torch.isfinite(out).all())
    assert all(bool(torch.isfinite(grad).all()) and float(grad.detach()) != 0.0 for grad in grads)


@pytest.mark.parametrize("path", ["apply", "eager", "gemm"])
def test_mutated_inlet_tensor_is_rejected_at_use_time(path) -> None:
    """A tensor changed after spec construction cannot bypass the numeric contract."""
    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    ux.fill_(1.0)
    f = torch.ones(19, 2, 2, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="less than 1"):
        if path == "apply":
            apply_boundaries(f, inlet=inlet)
        elif path == "eager":
            from tensorlbm.autograd_path import differentiable_step

            differentiable_step(f, 0.8, inlet=inlet)
        else:
            differentiable_step_gemm(f, 0.8, inlet=inlet)


def test_mutated_outlet_and_wall_override_tensors_are_rejected() -> None:
    """Use-time validation reaches explicit outlet speeds and nested wall values."""
    f_str, outlet_prev, _weights = AUDIT._tensors()
    u_conv = torch.tensor(0.06, dtype=torch.float64)
    outlet = OutletSpec(method="convective", u_conv=u_conv)
    u_conv.fill_(1.0)
    with pytest.raises(ValueError, match="Courant"):
        apply_boundaries(f_str, outlet=outlet, outlet_prev=outlet_prev)

    override_ux = torch.tensor(0.05, dtype=torch.float64)
    walls = WallSpec(
        method="free-slip",
        overrides={"+z": WallSpec(method="freestream", ux=override_ux)},
    )
    override_ux.fill_(math.nan)
    with pytest.raises(ValueError, match="finite"):
        apply_boundaries(f_str, walls=walls, outlet_prev=outlet_prev)


def test_one_click_audit_passes() -> None:
    """The standalone evidence producer exercises the same public contract."""
    result = AUDIT.run_audit()
    assert result["summary"]["pass"] is True
    assert result["summary"]["invalid_rejected"] == result["summary"]["invalid_total"] == 48
    assert result["summary"]["bitwise_pairs_equal"] == result["summary"]["bitwise_pairs"] == 6
    assert result["summary"]["mutation_cases_rejected"] == result["summary"]["mutation_cases"] == 4
    assert result["summary"]["gradient_cases_pass"] == result["summary"]["gradient_cases"] == 6
