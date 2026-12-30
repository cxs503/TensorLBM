"""Bitwise and finite-difference contracts for the roll-stream GEMM step."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm, stream_
from tensorlbm.soft_geometry import SoftGeometry
from tensorlbm.theme_adapp_1230_0850_71_roll_step import (
    differentiable_step_gemm_roll,
    roll_stream,
)

DTYPES = (torch.float32, torch.float64)
SHAPES = ((5, 6, 7), (8, 8, 8))
SCOPES = ("periodic", "band", "full")


def _state(shape=(6, 6, 6), dtype=torch.float64, seed=71):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((19, *shape), generator=generator, dtype=dtype) + 1.0


def _weight(scope: str, shape=(6, 6, 6), dtype=torch.float64):
    if scope == "periodic":
        return None
    center = tuple((n - 1) / 2.0 for n in shape)
    if scope == "band":
        geometry = SoftGeometry(kind="sphere", center=center, size=(1.2,), epsilon=0.2)
    elif scope == "full":
        geometry = SoftGeometry(kind="sphere", center=center, size=(2.0,), epsilon=1.0)
    else:  # pragma: no cover - test helper guard
        raise ValueError(scope)
    return geometry.fluid_weight(*shape, dtype=dtype, device="cpu")


def _loss(out, probe):
    return (out * probe).sum() + 1.0e-3 * out.square().sum()


def _forward_backward(fn, f0, weight, *, dtype=torch.float64, create_graph=False):
    f = f0.clone().requires_grad_(True)
    w = None if weight is None else weight.clone().requires_grad_(True)
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    kwargs = {} if w is None else {"weight": w}
    out, probe = fn(f, tau, return_probe=True, **kwargs)
    loss = _loss(out, probe)
    inputs = [f, tau] if w is None else [f, tau, w]
    grads = torch.autograd.grad(loss, inputs, create_graph=create_graph)
    return out, probe, grads


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_roll_stream_forward_is_bitwise(shape, dtype):
    f = _state(shape, dtype)
    assert torch.equal(roll_stream(f), stream_(f))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_roll_stream_gradient_is_bitwise(shape, dtype):
    f = _state(shape, dtype).requires_grad_(True)
    upstream = torch.rand_like(f)
    ref = torch.autograd.grad(stream_(f), f, upstream, retain_graph=True)[0]
    got = torch.autograd.grad(roll_stream(f), f, upstream)[0]
    assert torch.equal(got, ref)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_roll_stream_hvp_is_bitwise(shape, dtype):
    f = _state(shape, dtype).requires_grad_(True)
    vector = torch.rand_like(f)
    outputs = []
    for fn in (stream_, roll_stream):
        grad = torch.autograd.grad(fn(f).square().sum(), f, create_graph=True)[0]
        outputs.append(torch.autograd.grad((grad * vector).sum(), f)[0])
    assert torch.equal(outputs[0], outputs[1])


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_step_forward_and_first_order_gradients_are_bitwise(scope, dtype):
    f0 = _state(dtype=dtype)
    weight = _weight(scope, dtype=dtype)
    ref = _forward_backward(differentiable_step_gemm, f0, weight, dtype=dtype)
    got = _forward_backward(differentiable_step_gemm_roll, f0, weight, dtype=dtype)
    assert torch.equal(ref[0], got[0])
    assert torch.equal(ref[1], got[1])
    for expected, actual in zip(ref[2], got[2], strict=True):
        assert torch.equal(expected, actual)


@pytest.mark.parametrize("scope", SCOPES)
def test_step_hvp_is_bitwise(scope):
    f0 = _state()
    weight = _weight(scope)
    vector = torch.rand_like(f0)
    outputs = []
    for fn in (differentiable_step_gemm, differentiable_step_gemm_roll):
        f = f0.clone().requires_grad_(True)
        kwargs = {} if weight is None else {"weight": weight}
        out, probe = fn(f, 0.8, return_probe=True, **kwargs)
        grad = torch.autograd.grad(_loss(out, probe), f, create_graph=True)[0]
        outputs.append(torch.autograd.grad((grad * vector).sum(), f)[0])
    assert torch.equal(outputs[0], outputs[1])


@pytest.mark.parametrize("scope", SCOPES)
def test_directional_derivative_matches_central_difference(scope):
    f0 = _state(seed=170)
    weight = _weight(scope)
    kwargs = {} if weight is None else {"weight": weight}
    f = f0.clone().requires_grad_(True)
    out, probe = differentiable_step_gemm_roll(f, 0.8, return_probe=True, **kwargs)
    grad = torch.autograd.grad(_loss(out, probe), f)[0]
    direction = torch.randn_like(f0)
    ad = float((grad * direction).sum())
    h = 1.0e-6
    with torch.no_grad():
        plus, probe_plus = differentiable_step_gemm_roll(
            f0 + h * direction, 0.8, return_probe=True, **kwargs
        )
        minus, probe_minus = differentiable_step_gemm_roll(
            f0 - h * direction, 0.8, return_probe=True, **kwargs
        )
        fd = float((_loss(plus, probe_plus) - _loss(minus, probe_minus)) / (2.0 * h))
    assert abs(ad) > 1.0e-12
    assert abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30) <= 1.0e-6


@pytest.mark.parametrize("scope", ("band", "full"))
def test_precomputed_band_path_is_bitwise(scope):
    from tensorlbm.gemm_step import band_plan

    f = _state().requires_grad_(True)
    weight = _weight(scope)
    plan = band_plan(1.0 - weight)
    ref = differentiable_step_gemm(f, 0.8, weight=weight, band=plan)
    got = differentiable_step_gemm_roll(f, 0.8, weight=weight, band=plan)
    assert torch.equal(ref, got)


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"tau": 0.5}, ValueError),
        ({"tau": float("nan")}, ValueError),
        ({"weight": torch.full((6, 6, 6), float("nan"), dtype=torch.float64)}, ValueError),
        ({"collision": "mrt", "form": "packed"}, ValueError),
    ],
)
def test_invalid_static_contract_is_rejected(kwargs, exception):
    f = _state()
    with pytest.raises(exception):
        differentiable_step_gemm_roll(f, **kwargs)


def test_invalid_population_is_rejected():
    with pytest.raises(ValueError):
        differentiable_step_gemm_roll(torch.zeros((18, 6, 6, 6), dtype=torch.float64), 0.8)


def test_suboff_drag_and_geometry_gradients_are_bitwise():
    from tensorlbm.autograd_path import obstacle_force, rollout
    from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, initial_field

    def run(step_fn):
        config = SuboffAdConfig(
            L=12.0, n_steps=2, device="cpu", dtype="float64", mults={}, checkpoint=False
        )
        geometry = SuboffAdGeometry(
            config.grid, config.mults, device="cpu", dtype=torch.float64, weight_dtype="float64"
        )
        weight = geometry.fluid_weight(
            config.grid.nz, config.grid.ny, config.grid.nx, dtype=torch.float64, device="cpu"
        )
        f0 = initial_field(weight, config)
        inlet, outlet, walls = config.specs
        final, probes = rollout(
            f0,
            config.n_steps,
            config.tau,
            step_fn=step_fn,
            step_kwargs={"weight": weight, "form": "split"},
            return_probes=True,
            inlet=inlet,
            outlet=outlet,
            walls=walls,
        )
        solid = 1.0 - weight
        force = torch.stack([obstacle_force(probe, solid)[0] for probe in probes]).mean()
        drag = config.drag_coefficient(force, r_over_l=geometry.params.r_over_l)
        params = [getattr(geometry.params, name) for name in DIFF_PARAM_NAMES]
        grads = torch.autograd.grad(drag, params, allow_unused=True)
        return (
            drag.detach(),
            final.detach(),
            tuple(probe.detach() for probe in probes),
            tuple(None if grad is None else grad.detach() for grad in grads),
        )

    reference = run(differentiable_step_gemm)
    roll = run(differentiable_step_gemm_roll)
    assert torch.equal(reference[0], roll[0])
    assert torch.equal(reference[1], roll[1])
    for expected, actual in zip(reference[2], roll[2], strict=True):
        assert torch.equal(expected, actual)
    for expected, actual in zip(reference[3], roll[3], strict=True):
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(expected, actual)
