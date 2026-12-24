"""Tests for ``tensorlbm.gemm_step`` — the GEMM-form D3Q19 BGK step shared by the SUBOFF solvers.

Pinned contracts:

1. lattice tables against ``tensorlbm.d3q19`` and the production selector sets;
2. the GEMM collision against ``collide_bgk3d`` (packed and split form, fp32 and fp64,
   float and tensor ``tau``);
3. ``stream_`` against ``stream3d`` (a pure permutation: bit-identical);
4. the step against ``differentiable_step`` — periodic, hard mask with Zou-He / convective
   closures (spec fallback), hard mask with the SUBOFF closures (in-place plane overwrites),
   soft sphere — states, probes and forces; the fixed-weight form against the per-step SDF form;
5. gradients d(drag)/d(radius), d/d(tau), d/d(f0), d/d(weight): eager vs GEMM;
6. ``rollout(step_fn=...)`` with and without checkpointing;
7. the band plan: shifted weights equal full-field rolls, the ``empty`` / ``full`` flags;
8. the executor kernels (``stream_into`` with halos in both modes, ``soft_mix_into``,
   ``soft_bounce_into``, ``band_momentum``) against the full-field formulas under ``no_grad``;
9. argument validation.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from tensorlbm import gemm_collision
from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    apply_boundaries,
    differentiable_step,
    obstacle_force,
    rollout,
)
from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import OPPOSITE, C, equilibrium3d
from tensorlbm.gemm_step import (
    FLIP_Y,
    FLIP_Z,
    IN_Y_NEG,
    IN_Y_POS,
    IN_Z_NEG,
    IN_Z_POS,
    OPP,
    OUTGOING_X,
    SHIFTS,
    apply_boundaries_,
    band_momentum,
    band_plan,
    build_mats,
    collide_gemm,
    differentiable_step_gemm,
    kernels,
    roll_into,
    soft_bounce_into,
    soft_force,
    soft_mix_into,
    stream_,
    stream_into,
)
from tensorlbm.soft_geometry import SoftGeometry
from tensorlbm.solver3d import collide_bgk3d, stream3d

# TENSORLBM_TEST_DEVICE overrides the default (CUDA when present, else the CPU), e.g. "sdaa".
DEVICE = torch.device(
    os.environ.get("TENSORLBM_TEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
)

# The bounded-case grid of tests/test_autograd_path.py.
BNZ, BNY, BNX = 8, 10, 20
BCX, BCY, BCZ = 6.0, 5.0, 4.0
BR = 2.3  # non-integer: no node sits on the surface
U_IN = 0.08
TAU = 0.5036
EPS_OPT = 0.25  # the band saturates the test grid: the step takes the full-field form
EPS_THIN = 0.02  # band inside the grid: the step takes the banded form
STEPS = 3


def sphere_geometry(radius, epsilon) -> SoftGeometry:
    return SoftGeometry(kind="sphere", center=(BCX, BCY, BCZ), size=(radius,), epsilon=epsilon)


def sphere_hard_mask(dtype: torch.dtype = torch.bool) -> torch.Tensor:
    return sphere_mask(BNX, BNY, BNZ, BCX, BCY, BCZ, BR, DEVICE).to(dtype)


def off_equilibrium_f0(dtype: torch.dtype, seed: int = 23) -> torch.Tensor:
    """Uniform equilibrium flow plus deterministic off-equilibrium noise."""
    ones = torch.ones(BNZ, BNY, BNX, dtype=dtype)
    zeros = torch.zeros_like(ones)
    gen = torch.Generator().manual_seed(seed)
    noise = torch.rand((19, BNZ, BNY, BNX), generator=gen, dtype=torch.float64).to(dtype) - 0.5
    f0 = equilibrium3d(ones, U_IN * ones, zeros, zeros) + 0.02 * noise
    return f0.to(DEVICE)


def zouhe_convective_specs() -> tuple[InletSpec, OutletSpec, WallSpec]:
    """Zou-He inlet, convective outlet, free-slip walls (production fallback path)."""
    return (
        InletSpec(ux=U_IN, method="zouhe"),
        OutletSpec(method="convective"),
        WallSpec(method="free-slip"),
    )


def suboff_specs() -> tuple[InletSpec, OutletSpec, WallSpec]:
    """The production SUBOFF closures (in-place plane-overwrite path)."""
    return (
        InletSpec(ux=U_IN, rho0=1.0, method="equilibrium"),
        OutletSpec(method="copy"),
        WallSpec(method="free-slip"),
    )


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def roll_pair(
    f0: torch.Tensor,
    geometry: SoftGeometry | None,
    mask: torch.Tensor | None,
    specs,
    *,
    weight: torch.Tensor | None = None,
    checkpoint: bool = False,
    form: str = "split",
):
    """Production rollout and GEMM rollout of one case: ``((f, probes), (f_gemm, probes_gemm))``."""
    inlet, outlet, walls = specs
    common = dict(
        soft=geometry,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        return_probes=True,
        checkpoint=checkpoint,
    )
    ref = rollout(f0, STEPS, TAU, mask, **common)
    step_kwargs = {"weight": weight} if weight is not None else None
    if form != "split":
        step_kwargs = {**(step_kwargs or {}), "form": form}
    got = rollout(
        f0,
        STEPS,
        TAU,
        mask,
        step_fn=differentiable_step_gemm,
        step_kwargs=step_kwargs,
        **common,
    )
    return ref, got


def drag(probes: list[torch.Tensor], solid: torch.Tensor) -> torch.Tensor:
    return torch.stack([obstacle_force(p, solid)[0] for p in probes]).mean()


def rollout_drag(f0, tau, geometry, specs, *, gemm: bool):
    """Mean streamwise drag over a short rollout (graph-connected to f0, tau and the geometry)."""
    inlet, outlet, walls = specs
    step = differentiable_step_gemm if gemm else differentiable_step
    x, probes = f0, []
    for _ in range(STEPS):
        x, p = step(
            x, tau, None, return_probe=True, soft=geometry, inlet=inlet, outlet=outlet, walls=walls
        )
        probes.append(p)
    solid = geometry.solid_weight(BNZ, BNY, BNX, dtype=f0.dtype, device=f0.device)
    return drag(probes, solid)


# ---------------------------------------------------------------------------
# 1. tables
# ---------------------------------------------------------------------------
def test_lattice_tables_match_d3q19_and_selectors() -> None:
    cl = [list(c) for c in C]
    assert OPP == [cl.index([-c[0], -c[1], -c[2]]) for c in C] == list(OPPOSITE)
    assert FLIP_Y == [cl.index([c[0], -c[1], c[2]]) for c in C]
    assert FLIP_Z == [cl.index([c[0], c[1], -c[2]]) for c in C]
    assert SHIFTS == [(c[2], c[1], c[0]) for c in C]
    assert IN_Y_POS == [q for q in range(19) if C[q][1] == 1]
    assert IN_Y_NEG == [q for q in range(19) if C[q][1] == -1]
    assert IN_Z_POS == [q for q in range(19) if C[q][2] == 1]
    assert IN_Z_NEG == [q for q in range(19) if C[q][2] == -1]
    assert OUTGOING_X == [q for q in range(19) if C[q][0] == -1]


# ---------------------------------------------------------------------------
# 2. collision
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("split", [False, True])
def test_collide_gemm_matches_collide_bgk3d(dtype, split) -> None:
    f = off_equilibrium_f0(dtype)
    k = kernels(TAU, dtype=dtype, device=DEVICE)
    got = collide_gemm(f, k.P, k.M, split=split)
    assert rel(got, collide_bgk3d(f, TAU)) < (2e-5 if dtype == torch.float32 else 1e-12)


def test_collide_gemm_tensor_tau_keeps_gradient() -> None:
    f = off_equilibrium_f0(torch.float64)
    tau = torch.tensor(TAU, dtype=torch.float64, device=DEVICE, requires_grad=True)
    k = kernels(tau, dtype=torch.float64, device=DEVICE)
    assert k.M.requires_grad
    collide_gemm(f, k.P, k.M, split=True).sum().backward()
    assert tau.grad is not None and torch.isfinite(tau.grad)
    assert rel(k.M.detach(), kernels(TAU, dtype=torch.float64, device=DEVICE).M) < 1e-15


def test_matrices_are_the_common_bgk_backend() -> None:
    """P and M are the D3Q19 matrices of tensorlbm.gemm_collision (one source for all lattices)."""
    p, a = gemm_collision._matrices("D3Q19", "cpu", torch.float64)
    P, M = build_mats(0.8, np.float64)
    torch.testing.assert_close(torch.from_numpy(P), p, rtol=0, atol=0)
    fused = gemm_collision._fused_matrix("D3Q19", "cpu", torch.float64, 0.8)
    torch.testing.assert_close(torch.from_numpy(M), fused, rtol=1e-14, atol=1e-15)
    expected = torch.cat([(1.0 - 1.0 / 0.8) * torch.eye(19, dtype=torch.float64), a / 0.8], dim=1)
    torch.testing.assert_close(torch.from_numpy(M), expected, rtol=0, atol=0)
    assert (
        rel(kernels(0.8, dtype=torch.float64, device=DEVICE).M.cpu(), torch.from_numpy(M)) < 1e-15
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("split", [False, True])
def test_collide_gemm_matches_common_bgk_backend(dtype, split) -> None:
    f = off_equilibrium_f0(dtype)
    k = kernels(TAU, dtype=dtype, device=DEVICE)
    got = collide_gemm(f, k.P, k.M, split=split)
    if split:
        ref = gemm_collision.collide_bgk_gemm(f, TAU, lattice="D3Q19")
    else:
        ref = gemm_collision.collide_bgk_gemm_fused(f, TAU, lattice="D3Q19")
    assert rel(got, ref) < (2e-6 if dtype == torch.float32 else 1e-13)


# ---------------------------------------------------------------------------
# 3. streaming
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def test_stream_equals_stream3d_bitwise() -> None:
    f = off_equilibrium_f0(torch.float32)
    assert torch.equal(stream_(f), stream3d(f))


# ---------------------------------------------------------------------------
# 4. step equivalence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("form", ["split", "packed"])
def test_periodic_step_matches_production(form) -> None:
    f0 = off_equilibrium_f0(torch.float32)
    (f, probes), (g, probes_g) = roll_pair(f0, None, None, (None, None, None), form=form)
    assert rel(g, f) < 1e-5
    assert rel(probes_g[-1], probes[-1]) < 1e-5


def test_hard_mask_zouhe_convective_matches_production() -> None:
    f0 = off_equilibrium_f0(torch.float32)
    mask = sphere_hard_mask()
    (f, probes), (g, probes_g) = roll_pair(f0, None, mask, zouhe_convective_specs())
    assert rel(g, f) < 1e-5
    assert rel(probes_g[-1], probes[-1]) < 1e-5
    solid = mask.to(torch.float32)
    assert rel(obstacle_force(probes_g[-1], solid), obstacle_force(probes[-1], solid)) < 1e-5


def test_hard_mask_suboff_closures_match_production() -> None:
    f0 = off_equilibrium_f0(torch.float32)
    (f, probes), (g, probes_g) = roll_pair(f0, None, sphere_hard_mask(), suboff_specs())
    assert rel(g, f) < 1e-5
    assert rel(probes_g[-1], probes[-1]) < 1e-5


@pytest.mark.parametrize("epsilon", [EPS_OPT, EPS_THIN])
def test_soft_sphere_matches_production_and_fixed_weight_equals_sdf_path(epsilon) -> None:
    f0 = off_equilibrium_f0(torch.float32)
    geom = sphere_geometry(BR, epsilon)
    w = geom.fluid_weight(BNZ, BNY, BNX, dtype=torch.float32, device=DEVICE)
    assert band_plan(1.0 - w).full == (epsilon == EPS_OPT)
    (f, probes), (g, probes_g) = roll_pair(f0, geom, None, suboff_specs())
    assert rel(g, f) < 1e-5
    assert rel(probes_g[-1], probes[-1]) < 1e-5
    (g2, probes_2) = rollout(
        f0,
        STEPS,
        TAU,
        None,
        inlet=suboff_specs()[0],
        outlet=suboff_specs()[1],
        walls=suboff_specs()[2],
        return_probes=True,
        step_fn=differentiable_step_gemm,
        step_kwargs={"weight": w},
    )
    assert rel(g2, g) < 1e-6
    solid = 1.0 - w
    assert rel(obstacle_force(probes_2[-1], solid), obstacle_force(probes_g[-1], solid)) < 1e-5
    # ``soft`` + ``weight``: the given weight is used instead of the per-step SDF evaluation
    f_str = stream_(off_equilibrium_f0(torch.float32))
    a = differentiable_step_gemm(f_str, TAU, None, weight=w)
    b = differentiable_step_gemm(f_str, TAU, None, soft=geom, weight=w)
    assert torch.equal(a, b)


def test_in_place_closures_match_production_apply_boundaries() -> None:
    f_str = stream_(off_equilibrium_f0(torch.float32))
    inlet, outlet, walls = suboff_specs()
    ref = apply_boundaries(f_str.clone(), inlet=inlet, outlet=outlet, walls=walls)
    got = apply_boundaries_(
        f_str.clone(), inlet=inlet, outlet=outlet, walls=walls, k=kernels(TAU, device=DEVICE)
    )
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-7)


def test_spec_fallback_equals_production() -> None:
    f_str = stream_(off_equilibrium_f0(torch.float32))
    inlet, outlet, walls = zouhe_convective_specs()
    prev = f_str[..., -1:]
    ref = apply_boundaries(f_str.clone(), inlet=inlet, outlet=outlet, walls=walls, outlet_prev=prev)
    got = apply_boundaries_(
        f_str.clone(),
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        k=kernels(TAU, device=DEVICE),
        outlet_prev=prev,
    )
    assert torch.equal(got, ref)
    with pytest.raises(ValueError, match="slab mode"):
        apply_boundaries_(
            f_str.clone(),
            inlet=inlet,
            outlet=outlet,
            walls=walls,
            k=kernels(TAU, device=DEVICE),
            close_z=(True, False),
        )


# ---------------------------------------------------------------------------
# 5. gradients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype, tol", [(torch.float64, 1e-8), (torch.float32, 1e-3)])
def test_gradients_f0_and_tau_match_production(dtype, tol) -> None:
    geom = sphere_geometry(BR, EPS_OPT)
    outs = []
    for gemm in (False, True):
        f0 = off_equilibrium_f0(dtype).requires_grad_(True)
        tau = torch.tensor(TAU, dtype=dtype, device=DEVICE, requires_grad=True)
        loss = rollout_drag(f0, tau, geom, suboff_specs(), gemm=gemm)
        loss.backward()
        outs.append((loss.detach(), f0.grad, tau.grad))
    (l0, g0, t0), (l1, g1, t1) = outs
    assert rel(l1, l0) < 1e-6
    assert rel(g1, g0) < tol
    assert abs(float(t1) - float(t0)) / abs(float(t0)) < tol


def test_radius_gradient_matches_production() -> None:
    outs = []
    for gemm in (False, True):
        radius = torch.tensor(BR, dtype=torch.float64, device=DEVICE, requires_grad=True)
        loss = rollout_drag(
            off_equilibrium_f0(torch.float64),
            TAU,
            sphere_geometry(radius, EPS_OPT),
            suboff_specs(),
            gemm=gemm,
        )
        loss.backward()
        outs.append((loss.detach(), radius.grad))
    assert rel(outs[1][0], outs[0][0]) < 1e-10
    assert rel(outs[1][1], outs[0][1]) < 1e-8


def test_fixed_weight_gradient_chains_to_radius() -> None:
    """d(loss)/d(w) of the fixed-weight path, pushed through d(w)/d(r), is the SDF-path gradient."""
    dtype = torch.float64
    f0 = off_equilibrium_f0(dtype)
    radius_ref = torch.tensor(BR, dtype=dtype, device=DEVICE, requires_grad=True)
    rollout_drag(
        f0, TAU, sphere_geometry(radius_ref, EPS_OPT), suboff_specs(), gemm=True
    ).backward()

    radius = torch.tensor(BR, dtype=dtype, device=DEVICE, requires_grad=True)
    w = sphere_geometry(radius, EPS_OPT).fluid_weight(BNZ, BNY, BNX, dtype=dtype, device=DEVICE)
    w_fixed = w.detach().requires_grad_(True)
    inlet, outlet, walls = suboff_specs()
    x, probes = f0, []
    for _ in range(STEPS):
        x, p = differentiable_step_gemm(
            x, TAU, None, return_probe=True, weight=w_fixed, inlet=inlet, outlet=outlet, walls=walls
        )
        probes.append(p)
    drag(probes, 1.0 - w_fixed).backward()
    w.backward(w_fixed.grad)
    assert rel(radius.grad, radius_ref.grad) < 1e-6


# ---------------------------------------------------------------------------
# 6. rollout wiring
# ---------------------------------------------------------------------------
def test_rollout_step_fn_with_checkpoint() -> None:
    f0 = off_equilibrium_f0(torch.float32)
    (f, probes), (g, probes_g) = roll_pair(
        f0, sphere_geometry(BR, EPS_OPT), None, suboff_specs(), checkpoint=True
    )
    assert rel(g, f) < 1e-5
    assert rel(probes_g[-1], probes[-1]) < 1e-5


# ---------------------------------------------------------------------------
# 7. band plan
# ---------------------------------------------------------------------------
def test_band_plan_shifted_weights_equal_full_rolls() -> None:
    s = torch.zeros(12, 10, 20)
    s[3:8, 2:7, 5:14] = torch.rand(5, 5, 9, generator=torch.Generator().manual_seed(3))
    plan = band_plan(s)
    assert not plan.empty and not plan.full
    assert plan.bb == (slice(3, 8), slice(2, 7), slice(5, 14))
    for q in range(19):
        cz, cy, cx = C[q][2], C[q][1], C[q][0]
        rolled = torch.roll(s, (cz, cy, cx), (0, 1, 2))
        assert torch.equal(plan.s_shift[q], rolled[plan.dst[q]])


def test_band_plan_empty_and_full_flags() -> None:
    empty = band_plan(torch.zeros(4, 5, 6))
    assert empty.empty and not empty.full
    edge = torch.zeros(4, 5, 6)
    edge[0, 2, 3] = 0.5
    plan = band_plan(edge)
    assert not plan.empty and plan.full and all(d is None for d in plan.dst)
    interior = torch.zeros(4, 5, 6)
    interior[1:3, 1:4, 1:5] = 0.3
    assert not band_plan(interior).full


def test_band_plan_boxes_stay_graph_connected() -> None:
    base = torch.rand(6, 6, 10, dtype=torch.float64, requires_grad=True)
    s = torch.zeros(6, 6, 10, dtype=torch.float64)
    s[1:5, 1:5, 1:9] = (0.5 * base * (base.detach() > 0.5).double())[1:5, 1:5, 1:9]
    plan = band_plan(s)
    assert not plan.full
    (plan.w_bb.sum() + plan.s_bb.sum() + plan.s_shift[0].sum()).backward()
    assert base.grad is not None and torch.isfinite(base.grad).all()
    assert base.grad[0].eq(0).all() and base.grad[1:5, 1:5, 1:9].abs().sum() > 0


# ---------------------------------------------------------------------------
# 8. executor kernels under no_grad
# ---------------------------------------------------------------------------
def test_executor_kernels_match_full_field_formulas() -> None:
    s = torch.zeros(12, 10, 20)
    s[3:8, 2:7, 5:14] = 0.4
    w = 1.0 - s
    gen = torch.Generator().manual_seed(5)
    f = torch.rand(19, 12, 10, 20, generator=gen)
    fpost = torch.rand(19, 12, 10, 20, generator=gen)
    plan = band_plan(s)
    k = kernels(TAU)
    with torch.no_grad():
        fp = fpost.clone()
        soft_mix_into(fp, f, plan)
        assert torch.equal(fp, w * fpost + s * f)

        probe = stream_(torch.rand(19, 12, 10, 20, generator=gen))
        f_new = soft_bounce_into(probe.clone(), probe, plan, k.opp)
        assert torch.equal(f_new, w * probe + s * probe[OPPOSITE])
        force = soft_force(probe, plan, k.c)
        assert torch.equal(force, 2.0 * torch.matmul(band_momentum(probe, plan), k.c))
        torch.testing.assert_close(force, obstacle_force(probe, s), rtol=1e-5, atol=1e-5)


def test_stream_into_single_process_matches_torch_roll() -> None:
    fp = torch.rand(19, 12, 10, 20, generator=torch.Generator().manual_seed(11))
    rolled = torch.stack([torch.roll(fp[d], SHIFTS[d], (0, 1, 2)) for d in range(19)])
    for mode in ("slice", "roll"):
        out = torch.empty_like(fp)
        stream_into(out, fp, mode=mode)
        assert torch.equal(out, rolled)


@pytest.mark.parametrize("mode", ["slice", "roll"])
def test_stream_into_halos_match_global_roll(mode) -> None:
    fp = torch.rand(19, 12, 10, 20, generator=torch.Generator().manual_seed(11))
    rolled = torch.stack([torch.roll(fp[d], SHIFTS[d], (0, 1, 2)) for d in range(19)])
    slabs = []
    for z0, z1 in ((0, 6), (6, 12)):
        hlo = fp[:, (z0 - 1) % 12]
        hhi = fp[:, z1 % 12]
        out = torch.empty_like(fp[:, z0:z1])
        stream_into(out, fp[:, z0:z1], hlo, hhi, mode=mode)
        slabs.append(out)
    assert torch.equal(torch.cat(slabs, dim=1), rolled)


@pytest.mark.parametrize("shift", [(-1, 2, -3), (0, -4, 5), (3, 0, 0), (0, 0, 0)])
def test_roll_into_matches_torch_roll(shift) -> None:
    src = torch.rand(5, 7, 9, generator=torch.Generator().manual_seed(12))
    dst = torch.empty_like(src)
    roll_into(dst, src, *shift)
    assert torch.equal(dst, torch.roll(src, shift, (0, 1, 2)))
    # wrap0=False leaves the axis-0 wrap plane alone (a neighbour slab's plane goes there)
    dst = torch.empty_like(src[2:5])
    roll_into(dst, src[2:5], 1, 0, 0, wrap0=False)
    assert torch.equal(dst[1:], torch.roll(src[2:5], (1, 0, 0), (0, 1, 2))[1:])


# ---------------------------------------------------------------------------
# 9. validation
# ---------------------------------------------------------------------------
def test_argument_validation() -> None:
    f0 = off_equilibrium_f0(torch.float32)
    with pytest.raises(ValueError, match="collide"):
        differentiable_step_gemm(f0, TAU, None, collide=lambda x: x)
    with pytest.raises(ValueError, match="not both"):
        differentiable_step_gemm(f0, TAU, sphere_hard_mask(), soft=sphere_geometry(BR, EPS_OPT))
    with pytest.raises(ValueError, match="not both"):
        differentiable_step_gemm(
            f0, TAU, sphere_hard_mask(), weight=torch.ones(BNZ, BNY, BNX, device=DEVICE)
        )
    with pytest.raises(ValueError, match="form"):
        differentiable_step_gemm(f0, TAU, None, form="magic")
