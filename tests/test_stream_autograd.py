"""Streaming and the post-collision phase must stay cheap under autograd.

Filling a fresh buffer with ``out[q] = ...`` turns every assignment into a ``CopySlices`` node whose
backward clones the whole ``(Q, nz, ny, nx)`` gradient; a D3Q19 step then pays 19 (roll) to 61
(slice pieces) full-gradient clones for the streaming alone, and the in-place band mix, closures and
bounce-back of the differentiable GEMM step add 19 + 6 + 1 more.  The functional streaming functions do
the permutation as one pass of slice copies forward and one pass of the inverse copies backward, and
the post-collision phase runs as one custom autograd Function with a hand-written adjoint:
bit-identical forward and gradient, nothing cloned.  The legacy in-place forms are kept here as the
reference.
"""

from __future__ import annotations

import os

import pytest
import torch

from tensorlbm import diff3d
from tensorlbm._lattice3d_primitives import roll_stream_3d, stream_permute
from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec
from tensorlbm.gemm_step import SHIFTS as GEMM_SHIFTS
from tensorlbm.gemm_step import (
    _post_stream_mix,
    apply_boundaries_,
    band_plan,
    collide_gemm,
    differentiable_step_gemm,
    kernels,
    soft_bounce_into,
    stream_into,
)
from tensorlbm.gemm_step import stream_ as gemm_stream
from tensorlbm.solver3d import _D3Q19_SHIFTS, _rollcat, stream3d, stream3d_cat, stream3d_roll

# TENSORLBM_TEST_DEVICE overrides the default (CUDA when present, else the CPU), e.g. "sdaa".
DEVICE = torch.device(
    os.environ.get("TENSORLBM_TEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
)
SHAPE = (19, 6, 5, 8)


def legacy_roll_stream(f: torch.Tensor, shifts) -> torch.Tensor:
    out = torch.empty_like(f)
    for q, (sx, sy, sz) in enumerate(shifts):
        out[q] = (
            f[q]
            if (sx, sy, sz) == (0, 0, 0)
            else torch.roll(f[q], shifts=(sz, sy, sx), dims=(0, 1, 2))
        )
    return out


def legacy_cat_stream(f: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(f)
    out[0].copy_(f[0])
    for q in range(1, f.shape[0]):
        sx, sy, sz = _D3Q19_SHIFTS[q]
        d = f[q]
        if sz:
            d = _rollcat(d, sz, 0)
        if sy:
            d = _rollcat(d, sy, 1)
        if sx:
            d = _rollcat(d, sx, 2)
        out[q] = d
    return out


def legacy_diff3d_stream(f: torch.Tensor, c) -> torch.Tensor:
    out = torch.empty_like(f)
    out[0] = f[0]
    for i in range(1, f.shape[0]):
        cx, cy, cz = int(c[i, 0]), int(c[i, 1]), int(c[i, 2])
        out[i] = torch.roll(f[i], shifts=(-cz, -cy, -cx), dims=(0, 1, 2))
    return out


def legacy_gemm_stream(fp: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(fp)
    stream_into(out, fp, dirs=range(19))
    return out


def legacy_roll_stack(f: torch.Tensor, shifts) -> torch.Tensor:
    return torch.stack(
        [
            f[q] if not any(shifts[q]) else torch.roll(f[q], shifts[q], (0, 1, 2))
            for q in range(f.shape[0])
        ],
        dim=0,
    )


def graph_nodes(out: torch.Tensor) -> list:
    seen, nodes, stack = {}, [], [out.grad_fn]
    while stack:
        n = stack.pop()
        if n is None or id(n) in seen:
            continue
        seen[id(n)] = n
        nodes.append(n)
        stack.extend(f for f, _ in n.next_functions if f is not None)
    return nodes


def clone_nodes(*outs: torch.Tensor) -> list[str]:
    names = set()
    for out in outs:
        names.update(
            type(n).__name__
            for n in graph_nodes(out)
            if type(n).__name__ in ("CopySlices", "CloneBackward0")
        )
    return sorted(names)


def forward_backward(fn, f: torch.Tensor, g: torch.Tensor):
    x = f.clone().requires_grad_(True)
    out = fn(x)
    (out * g).sum().backward()
    return out.detach(), x.grad, graph_nodes(out)


def assert_matches_legacy(name, fn, legacy, f, g):
    y, gx, nodes = forward_backward(fn, f, g)
    y_ref, gx_ref, _ = forward_backward(legacy, f, g)
    assert torch.equal(y, y_ref), name
    assert torch.equal(gx, gx_ref), name
    assert not clone_nodes(y), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_streaming_functions_match_the_legacy_in_place_forms(dtype, monkeypatch) -> None:
    gen = torch.Generator().manual_seed(3)
    f = torch.rand(SHAPE, generator=gen, dtype=dtype).to(DEVICE)
    g = torch.rand(SHAPE, generator=gen, dtype=dtype).to(DEVICE)
    c, _ = diff3d.constants(device=DEVICE, dtype=dtype)
    d3q19 = _D3Q19_SHIFTS
    cases = [
        ("gemm_step.stream_", gemm_stream, legacy_gemm_stream),
        (
            "stream_permute",
            lambda x: stream_permute(x, GEMM_SHIFTS),
            lambda x: legacy_roll_stream(x, d3q19),
        ),
        (
            "roll_stream_3d",
            lambda x: roll_stream_3d(x, d3q19),
            lambda x: legacy_roll_stream(x, d3q19),
        ),
        ("solver3d.stream3d_roll", stream3d_roll, lambda x: legacy_roll_stream(x, d3q19)),
        ("solver3d.stream3d_cat", stream3d_cat, legacy_cat_stream),
        ("diff3d.stream3d", lambda x: diff3d.stream3d(x, c), lambda x: legacy_diff3d_stream(x, c)),
    ]
    for mode, legacy in (
        ("cat", legacy_cat_stream),
        ("roll", lambda x: legacy_roll_stream(x, d3q19)),
    ):
        monkeypatch.setenv("TL_STREAM_MODE", mode)
        cases.append((f"solver3d.stream3d[{mode}]", stream3d, legacy))
    for name, fn, legacy in cases:
        assert_matches_legacy(name, fn, legacy, f, g)


def test_stream_permute_matches_torch_roll_for_every_shift_sign() -> None:
    shifts = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    gen = torch.Generator().manual_seed(11)
    f = torch.rand((27, 5, 7, 6), generator=gen, dtype=torch.float64).to(DEVICE)
    g = torch.rand(f.shape, generator=gen, dtype=torch.float64).to(DEVICE)
    assert_matches_legacy(
        "27 shifts",
        lambda x: stream_permute(x, shifts),
        lambda x: legacy_roll_stack(x, shifts),
        f,
        g,
    )


def test_stream_permute_passes_gradcheck_and_double_backward() -> None:
    gen = torch.Generator().manual_seed(13)
    f = torch.rand(SHAPE, generator=gen, dtype=torch.float64).to(DEVICE)
    x = f.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: stream_permute(t, GEMM_SHIFTS), (x,))

    def second_order(fn):
        x = f.clone().requires_grad_(True)
        w = torch.rand(f.shape, generator=gen, dtype=torch.float64).to(DEVICE).requires_grad_(True)
        gx, _ = torch.autograd.grad((fn(x) * w).sum(), (x, w), create_graph=True)
        (g2,) = torch.autograd.grad((gx * f).sum(), (w,))
        return g2

    assert torch.equal(
        second_order(lambda t: stream_permute(t, GEMM_SHIFTS)),
        second_order(lambda t: legacy_roll_stack(t, GEMM_SHIFTS)),
    )


def test_gemm_stream_gradient_is_the_inverse_permutation() -> None:
    f = torch.rand(SHAPE, generator=torch.Generator().manual_seed(5), dtype=torch.float64).to(
        DEVICE
    )
    g = torch.rand(SHAPE, generator=torch.Generator().manual_seed(6), dtype=torch.float64).to(
        DEVICE
    )
    x = f.clone().requires_grad_(True)
    (gemm_stream(x) * g).sum().backward()
    expected = torch.stack(
        [torch.roll(g[q], tuple(-s for s in GEMM_SHIFTS[q]), (0, 1, 2)) for q in range(19)]
    )
    assert torch.equal(x.grad, expected)


# ---------------------------------------------------------------------------
# the post-collision phase: band mix, closures, soft bounce-back
# ---------------------------------------------------------------------------
SOFT_SHAPE = (19, 6, 7, 9)
TAU = 0.9
CLOSURES = {  # (inlet, outlet, walls)
    "suboff": (True, True, True),
    "periodic": (False, False, False),
    "inlet only": (True, False, False),
    "outlet only": (False, True, False),
    "walls only": (False, False, True),
}


def legacy_soft_step(f, tau, weight, inlet, outlet, walls):
    """The chain the step ran before the adjoint: in-place mix, in-place closures, bounce into a
    clone (every phase an autograd ``CopySlices``)."""

    k = kernels(tau, dtype=f.dtype, device=f.device)
    f_col = collide_gemm(f, k.P, k.M, split=True)
    plan = band_plan(1.0 - weight)
    if plan.empty:
        out = legacy_gemm_stream(f_col)
    elif plan.full:
        out = legacy_gemm_stream(weight * f_col + (1.0 - weight) * f)
    else:
        out = legacy_gemm_stream(f_col)
        _post_stream_mix(out, f, f_col, plan)
    out = apply_boundaries_(out, inlet=inlet, outlet=outlet, walls=walls, k=k)
    if plan.empty:
        return out, out
    return soft_bounce_into(out.clone(), out, plan, k.opp), out


def new_step(f, tau, weight, inlet, outlet, walls):
    return differentiable_step_gemm(
        f, tau, weight=weight, inlet=inlet, outlet=outlet, walls=walls, return_probe=True
    )


def fluid_weight(case: str, dtype: torch.dtype) -> torch.Tensor:
    """Fluid weight (1 in the fluid, < 1 in the solid) of each geometry case."""

    gen = torch.Generator().manual_seed(23)
    s = torch.zeros(SOFT_SHAPE[1:], dtype=dtype)
    if case == "band":  # a soft solid strictly inside the domain
        s[1:4, 2:5, 3:6] = 0.2 + 0.6 * torch.rand((3, 3, 3), generator=gen, dtype=dtype)
    elif case == "hard":  # a hard solid strictly inside the domain
        s[1:4, 2:5, 3:6] = 1.0
    elif case == "full":  # the band reaches the domain edge
        s[0:3, 0:4, 0:5] = 0.2 + 0.6 * torch.rand((3, 4, 5), generator=gen, dtype=dtype)
    return 1.0 - s


def closure_specs(ux, closures):
    inlet, outlet, walls = closures
    return (
        InletSpec(ux=ux, rho0=1.0, method="equilibrium") if inlet else None,
        OutletSpec(method="copy") if outlet else None,
        WallSpec(method="free-slip") if walls else None,
    )


def step_inputs(dtype, case, closures, seed=29):
    gen = torch.Generator().manual_seed(seed)
    f = (0.5 + 0.1 * torch.rand(SOFT_SHAPE, generator=gen, dtype=dtype)).to(DEVICE)
    weight = fluid_weight(case, dtype).to(DEVICE)
    ux = torch.tensor(0.05, dtype=dtype, device=DEVICE)
    g1 = torch.rand(SOFT_SHAPE, generator=gen, dtype=dtype).to(DEVICE)
    g2 = torch.rand(SOFT_SHAPE, generator=gen, dtype=dtype).to(DEVICE)
    return f, weight, ux, g1, g2


def step_loss(step, f, weight, ux, closures, g1, g2):
    f_new, probe = step(f, TAU, weight, *closure_specs(ux, closures))
    return (f_new * g1).sum() + (probe * g2).sum()


def autograd_grads(step, dtype, case, closures, g1, g2, create_graph=False, seed=29):
    f, weight, ux, _, _ = step_inputs(dtype, case, closures, seed)
    f = f.requires_grad_(True)
    weight = weight.clone().requires_grad_(True)
    ux = ux.clone().requires_grad_(True)
    loss = step_loss(step, f, weight, ux, closures, g1, g2)
    grads = torch.autograd.grad(loss, (f, weight, ux), create_graph=create_graph, allow_unused=True)
    return (f, weight, ux), loss, grads


def same_gradient(got, ref, rtol=0.0, atol=0.0):
    """Equal gradients; ``None`` (input unused) and an explicit zero are the same gradient."""

    if got is None or ref is None:
        return (got is None or not bool(got.any())) and (ref is None or not bool(ref.any()))
    if rtol:
        return torch.allclose(got, ref, rtol=rtol, atol=atol)
    return torch.equal(got, ref)


# Where the adjoint sums in another order than autograd (the inlet gradient over the planes before
# the inlet kernel; the full-field pre-mix over one difference instead of two products) the
# gradients agree to rounding; everywhere else they are compared bitwise.
TOL = {torch.float32: (1e-4, 1e-5), torch.float64: (1e-12, 1e-14)}


def gradient_tolerance(case, name, dtype):
    if name == "ux" or (case == "full" and name == "weight"):
        return TOL[dtype]
    return (0.0, 0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("closures", list(CLOSURES))
@pytest.mark.parametrize("case", ["band", "hard", "full", "empty"])
def test_soft_step_matches_the_legacy_in_place_chain(dtype, case, closures) -> None:
    cl = CLOSURES[closures]
    f, weight, ux, g1, g2 = step_inputs(dtype, case, cl)
    leaves, _, grads = autograd_grads(new_step, dtype, case, cl, g1, g2)
    used = [g for g in grads if g is not None]
    assert not clone_nodes(*used), clone_nodes(*used)

    leaves_ref, _, grads_ref = autograd_grads(legacy_soft_step, dtype, case, cl, g1, g2)
    for got, ref, name in zip(grads, grads_ref, ("f", "weight", "ux"), strict=True):
        tol = gradient_tolerance(case, name, dtype)
        assert same_gradient(got, ref, *tol), (case, closures, name)
    for got, ref, name in zip(leaves, leaves_ref, ("f", "weight", "ux"), strict=True):
        assert torch.equal(got, ref), (case, closures, name)

    specs = closure_specs(leaves[2].detach(), cl)
    f_new, probe = new_step(leaves[0].detach(), TAU, leaves[1].detach(), *specs)
    f_new_ref, probe_ref = legacy_soft_step(leaves[0].detach(), TAU, leaves[1].detach(), *specs)
    assert torch.equal(f_new, f_new_ref), (case, closures, "f_new")
    assert torch.equal(probe, probe_ref), (case, closures, "probe")


@pytest.mark.parametrize("case", ["band", "full", "hard"])
def test_soft_step_gradients_agree_with_finite_differences(case) -> None:
    """A witness independent of autograd: central differences of the float64 loss along random
    directions.

    The loss is a plain sum over the cells, so its rounding (a few 1e-12 absolute on devices whose
    reduction is not compensated) is amplified by 1/(2 eps): a 1e-4 perturbation and a 1e-5
    tolerance keep the witness above that floor on every device, while a wrong gradient is off by
    orders of magnitude."""

    dtype = torch.float64
    closures = CLOSURES["suboff"]
    f, weight, ux, g1, g2 = step_inputs(dtype, case, closures)
    _, _, grads = autograd_grads(new_step, dtype, case, closures, g1, g2)
    gen = torch.Generator().manual_seed(31)
    eps = 1e-4
    for i, (x, grad, name) in enumerate(
        zip((f, weight, ux), grads, ("f", "weight", "ux"), strict=True)
    ):
        d = (
            2.0 * torch.rand(x.shape, generator=gen, dtype=dtype).to(DEVICE) - 1.0
            if x.dim()
            else torch.ones((), dtype=dtype, device=DEVICE)
        )
        if (
            name == "weight"
        ):  # the band box is a function of the sign pattern: perturb inside it only
            d = d * (weight < 1).to(dtype)
        args_plus, args_minus = [f, weight, ux], [f, weight, ux]
        args_plus[i] = x + eps * d
        args_minus[i] = x - eps * d
        fd = (
            step_loss(new_step, *args_plus, closures, g1, g2)
            - step_loss(new_step, *args_minus, closures, g1, g2)
        ) / (2 * eps)
        assert torch.allclose((grad * d).sum(), fd, rtol=1e-5, atol=1e-6), (case, name)


@pytest.mark.parametrize("case", ["band", "full"])
def test_soft_step_double_backward_matches_the_legacy_chain(case) -> None:
    dtype = torch.float64
    closures = CLOSURES["suboff"]
    f, weight, ux, g1, g2 = step_inputs(dtype, case, closures)
    gen = torch.Generator().manual_seed(37)
    v_f = torch.rand(f.shape, generator=gen, dtype=dtype).to(DEVICE)
    v_w = torch.rand(weight.shape, generator=gen, dtype=dtype).to(DEVICE)

    def second_order(step):
        x = f.clone().requires_grad_(True)
        w = weight.clone().requires_grad_(True)
        u = ux.clone().requires_grad_(True)
        loss = step_loss(step, x, w, u, closures, g1, g2)
        gx, gw, gu = torch.autograd.grad(loss, (x, w, u), create_graph=True)
        v = torch.autograd.grad((gx * v_f).sum() + (gw * v_w).sum() + gu, (w, u), allow_unused=True)
        return gx, gw, v

    for got, ref, name in zip(
        second_order(new_step), second_order(legacy_soft_step), ("gx", "gw", "second"), strict=True
    ):
        for g, r in zip(got, ref, strict=True):
            assert (g is None and r is None) or torch.allclose(g, r, rtol=1e-9, atol=1e-12), (
                case,
                name,
            )
