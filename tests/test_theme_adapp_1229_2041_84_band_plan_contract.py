"""Fail-closed contract for precomputed soft-solid band plans."""

from dataclasses import replace

import pytest
import torch

from tensorlbm.gemm_step import BandPlan, band_plan, differentiable_step_gemm

GRID = (4, 5, 6)
TAU = 0.9


def _case():
    generator = torch.Generator().manual_seed(2041)
    f = torch.rand(19, *GRID, generator=generator, dtype=torch.float64) + 0.1
    solid = torch.zeros(GRID, dtype=torch.float64)
    solid[1:3, 1:3, 1:3] = 0.4
    weight = 1.0 - solid
    return f, solid, weight, band_plan(solid)


def _cross_grid_plan():
    solid = torch.zeros((8, 9, 10), dtype=torch.float64)
    solid[1:3, 1:3, 1:3] = 0.8
    return band_plan(solid)


def _invalid_plan(name, plan):
    if name == "cross_grid_same_box":
        return _cross_grid_plan()
    if name == "empty_with_stale_weights":
        return BandPlan(
            None,
            None,
            torch.ones(1, 1, 1, 1, dtype=torch.float64),
            torch.ones(1, 1, 1, dtype=torch.float64),
            (None,) * 19,
            (None,) * 19,
        )
    if name == "w_bb_broadcast":
        return replace(plan, w_bb=torch.ones(1, 1, 1, 1, dtype=torch.float64))
    if name == "s_bb_broadcast":
        return replace(plan, s_bb=torch.ones(1, 1, dtype=torch.float64))
    if name == "dtype_mismatch":
        return band_plan((1.0 - _case()[2]).float())
    if name == "negative_bb":
        bb = (slice(-3, 3), slice(1, 3), slice(1, 3))
        return replace(plan, bb=bb, bb4=(slice(None),) + bb)
    if name == "w_bb_scalar":
        return replace(plan, w_bb=torch.tensor(1.0, dtype=torch.float64))
    if name == "s_bb_scalar":
        return replace(plan, s_bb=torch.tensor(0.4, dtype=torch.float64))
    if name == "s_shift_dtype":
        shifted = list(plan.s_shift)
        shifted[0] = shifted[0].float()
        return replace(plan, s_shift=tuple(shifted))
    if name == "dst_relocated":
        dst = list(plan.dst)
        dst[0] = (slice(2, 4), slice(1, 3), slice(1, 3))
        return replace(plan, dst=tuple(dst))
    if name == "bb4_relocated":
        return replace(plan, bb4=(slice(None), slice(2, 4), slice(1, 3), slice(1, 3)))
    if name == "w_bb_dtype":
        return replace(plan, w_bb=plan.w_bb.float())
    raise KeyError(name)


INVALID_CASES = (
    "cross_grid_same_box",
    "empty_with_stale_weights",
    "w_bb_broadcast",
    "s_bb_broadcast",
    "dtype_mismatch",
    "negative_bb",
    "w_bb_scalar",
    "s_bb_scalar",
    "s_shift_dtype",
    "dst_relocated",
    "bb4_relocated",
    "w_bb_dtype",
)


@pytest.mark.parametrize("name", INVALID_CASES)
def test_invalid_precomputed_plans_fail_closed(name):
    f, _, weight, plan = _case()
    bad = _invalid_plan(name, plan)
    with pytest.raises((TypeError, ValueError)):
        differentiable_step_gemm(f, TAU, weight=weight, band=bad)


def test_band_type_contract():
    f, _, weight, _ = _case()
    with pytest.raises(ValueError, match="band must be"):
        differentiable_step_gemm(f, TAU, weight=weight, band="magic")
    with pytest.raises(TypeError, match="band must be"):
        differentiable_step_gemm(f, TAU, weight=weight, band=object())


def test_shape_metadata_type_contract():
    f, _, weight, plan = _case()
    with pytest.raises(TypeError, match="band.shape"):
        differentiable_step_gemm(f, TAU, weight=weight, band=replace(plan, shape=(4, 5)))


def test_dst_must_be_all_boxes_or_all_none():
    f, _, weight, plan = _case()
    dst = list(plan.dst)
    dst[0] = None
    with pytest.raises(ValueError, match="either 19 boxes"):
        differentiable_step_gemm(f, TAU, weight=weight, band=replace(plan, dst=tuple(dst)))


def test_full_plan_must_not_carry_shifted_weights():
    f, _, weight, plan = _case()
    full = replace(plan, dst=(None,) * 19)
    with pytest.raises(ValueError, match="full band plan"):
        differentiable_step_gemm(f, TAU, weight=weight, band=replace(full, s_shift=plan.s_shift))


def test_s_shift_length_contract():
    f, _, weight, plan = _case()
    with pytest.raises(ValueError, match="band.s_shift"):
        differentiable_step_gemm(
            f, TAU, weight=weight, band=replace(plan, s_shift=plan.s_shift[:-1])
        )


def test_valid_precomputed_plan_is_bitwise_auto():
    f, _, weight, plan = _case()
    auto = differentiable_step_gemm(f, TAU, weight=weight, band="auto")
    precomputed = differentiable_step_gemm(f, TAU, weight=weight, band=plan)
    assert torch.equal(precomputed, auto)


def test_valid_precomputed_plan_gradient_is_bitwise_auto():
    f, _, weight, _ = _case()
    probe = torch.linspace(0.1, 1.0, f.numel(), dtype=torch.float64).reshape_as(f)
    grads = []
    for mode in ("auto", "precomputed"):
        w = weight.detach().clone().requires_grad_(True)
        plan = "auto" if mode == "auto" else band_plan(1.0 - w)
        out, sampled = differentiable_step_gemm(
            f, TAU, weight=w, band=plan, return_probe=True
        )
        (out * probe + sampled * (1.0 - probe)).sum().backward()
        grads.append(w.grad)
    assert torch.equal(grads[0], grads[1])


def test_manual_plan_without_shape_metadata_remains_valid():
    f, _, weight, plan = _case()
    manual = BandPlan(plan.bb, plan.bb4, plan.w_bb, plan.s_bb, plan.dst, plan.s_shift)
    auto = differentiable_step_gemm(f, TAU, weight=weight, band="auto")
    assert torch.equal(differentiable_step_gemm(f, TAU, weight=weight, band=manual), auto)


def test_empty_and_full_plans_remain_valid():
    f, _, _, _ = _case()
    for solid in (torch.zeros(GRID, dtype=torch.float64), torch.ones(GRID, dtype=torch.float64)):
        weight = 1.0 - solid
        plan = band_plan(solid)
        auto = differentiable_step_gemm(f, TAU, weight=weight, band="auto")
        assert torch.equal(differentiable_step_gemm(f, TAU, weight=weight, band=plan), auto)


def test_precomputed_plan_ad_matches_centred_fd():
    f, solid, _, _ = _case()
    probe = torch.linspace(0.2, 1.2, f.numel(), dtype=torch.float64).reshape_as(f)

    def loss(scale):
        weight = 1.0 - 0.4 * solid * scale
        plan = band_plan(1.0 - weight)
        out, sampled = differentiable_step_gemm(
            f, TAU, weight=weight, band=plan, return_probe=True
        )
        return (out * probe + 0.3 * sampled).sum()

    scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    loss(scale).backward()
    ad = float(scale.grad)
    h = 1e-6
    fd = float((loss(1.0 + h) - loss(1.0 - h)) / (2.0 * h))
    assert abs(ad) > 0.0
    assert abs(ad - fd) / max(abs(fd), 1e-300) <= 1e-6
