"""Roll-stream variant of the differentiable D3Q19 GEMM step.

The reference :func:`tensorlbm.gemm_step.differentiable_step_gemm` performs
periodic pull streaming with 61 Python slice assignments in the forward pass
and the same number in its hand-written adjoint.  This module keeps the
collision, soft-solid, boundary, and adjoint equations unchanged, but replaces
those slice loops with 19 ``torch.roll`` calls followed by one ``stack``.

The change is intentionally opt-in.  ``torch.roll`` copies exactly the same
values as the slice permutation, while its backward is the inverse roll.  The
soft-step adjoint below is the reference adjoint with only its streaming call
replaced, so first- and second-order gradients can be compared bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import gemm_step as _gs
from .autograd_path import InletSpec, OutletSpec, WallSpec
from .soft_geometry import SoftGeometry

__all__ = ["differentiable_step_gemm_roll", "roll_stream"]


def roll_stream(fp: torch.Tensor, shifts=_gs.SHIFTS) -> torch.Tensor:
    """Periodic pull streaming as 19 rolls and one stack.

    ``fp`` has shape ``(19, nz, ny, nx)`` and ``shifts`` contains ``(sz, sy,
    sx)`` pull shifts in lattice-direction order.  The result is
    ``out[q] = torch.roll(fp[q], shifts[q], (0, 1, 2))``.
    """
    return torch.stack(
        [torch.roll(fp[q], shifts=shift, dims=(0, 1, 2)) for q, shift in enumerate(shifts)],
        dim=0,
    )


@dataclass(frozen=True)
class _RollSoftStepSpec:
    dst: tuple[tuple[slice, slice, slice], ...]
    bb: tuple[slice, slice, slice]
    bb4: tuple[slice, ...]
    mix: bool
    full: bool
    bounce: bool
    inlet: InletSpec | None
    outlet: OutletSpec | None
    walls: WallSpec | None
    close_z: tuple[bool, bool]
    k: _gs.GemmKernels


class _RollSoftStreamStep(torch.autograd.Function):
    """Reference soft-step autograd function with roll-stream permutation."""

    @staticmethod
    def forward(ctx, f, f_col, w_bb, s_bb, s_shift, inlet_plane, w_full, spec):
        ctx.set_materialize_grads(False)
        ctx.spec = spec
        if spec.full:
            out = roll_stream(w_full * f_col + (1.0 - w_full) * f)
        else:
            out = roll_stream(f_col)
            if spec.mix:
                d = f[spec.bb4] - f_col[spec.bb4]
                for q in range(19):
                    out[q][spec.dst[q]] += s_shift[q] * d[q]
        out = _gs.apply_boundaries_(
            out,
            inlet=spec.inlet,
            outlet=spec.outlet,
            walls=spec.walls,
            k=spec.k,
            close_z=spec.close_z,
        )
        ctx.save_for_backward(f, f_col, w_bb, s_bb, s_shift, inlet_plane, w_full, out)
        if not spec.bounce:
            return out
        p = out[spec.bb4]
        f_new = out.clone()
        f_new[spec.bb4] = w_bb * p + s_bb.unsqueeze(0) * p[spec.k.opp]
        return f_new, out

    @staticmethod
    def backward(ctx, g_new, g_probe=None):
        needs = ctx.needs_input_grad
        if not any(needs) or (g_new is None and g_probe is None):
            return (None,) * 8
        spec = ctx.spec
        if not spec.bounce:
            g_probe, g_new = g_new, None
        f, f_col, w_bb, s_bb, s_shift, inlet_plane, w_full, out = ctx.saved_tensors
        bb4, k = spec.bb4, spec.k
        bounce = spec.bounce and g_new is not None
        closures = spec.inlet is not None or spec.outlet is not None or spec.walls is not None
        if bounce:
            gnb = g_new[bb4]
            G = g_new.clone() if g_probe is None else g_new + g_probe
            gb = w_bb * gnb + s_bb.unsqueeze(0) * gnb[k.opp]
            if g_probe is not None:
                gb = gb + g_probe[bb4]
            G[bb4] = gb
        else:
            G = g_probe.clone() if closures else g_probe
        zero = torch.zeros((), dtype=G.dtype, device=G.device)
        if spec.outlet is not None:
            gl = G[..., -1:]
            G[..., -2:-1] += torch.where(k.sel_out, gl, zero)
            G[..., -1:] = torch.where(k.sel_out, zero, gl)
        g_inlet = None
        if spec.inlet is not None:
            if needs[5]:
                g_inlet = G[..., :1].sum(dim=(1, 2, 3), keepdim=True)
            G[..., :1] = 0
        if spec.walls is not None:
            if spec.close_z[1]:
                _gs._wall_adjoint_(G, (slice(None), slice(-1, None)), k.sel_in_z_neg, k.flip_z)
            if spec.close_z[0]:
                _gs._wall_adjoint_(G, (slice(None), slice(0, 1)), k.sel_in_z_pos, k.flip_z)
            _gs._wall_adjoint_(G, (slice(None), slice(None), slice(-1, None)), k.sel_in_y_neg, k.flip_y)
            _gs._wall_adjoint_(G, (slice(None), slice(None), slice(0, 1)), k.sel_in_y_pos, k.flip_y)
        gf = gcol = gw = gs = gss = gw_full = None
        if spec.full:
            if needs[0] or needs[1] or needs[6]:
                g_pre = roll_stream(G, _gs.INV_SHIFTS)
                if needs[6]:
                    gw_full = (g_pre * (f_col - f)).sum(dim=0)
                if needs[1]:
                    gcol = w_full * g_pre
                if needs[0]:
                    gf = (1.0 - w_full) * g_pre
        elif needs[1]:
            gcol = roll_stream(G, _gs.INV_SHIFTS)
        if spec.mix:
            gd = torch.stack([G[q][dst] for q, dst in enumerate(spec.dst)])
            gmix = s_shift * gd
            if gcol is not None:
                gcol[bb4] -= gmix
            if needs[0]:
                gf = torch.zeros_like(f)
                gf[bb4] += gmix
            if needs[4]:
                gss = (f[bb4] - f_col[bb4]) * gd
        if bounce:
            p = out[bb4]
            po = p[k.opp]
            if needs[2]:
                gw = (gnb * p).sum(dim=0, keepdim=True)
            if needs[3]:
                gs = (gnb * po).sum(dim=0)
        return gf, gcol, gw, gs, gss, g_inlet, gw_full, None


def differentiable_step_gemm_roll(
    f: torch.Tensor,
    tau: float | torch.Tensor = 0.9,
    mask: torch.Tensor | None = None,
    *,
    collide=None,
    soft: SoftGeometry | None = None,
    weight: torch.Tensor | None = None,
    inlet: InletSpec | None = None,
    outlet: OutletSpec | None = None,
    walls: WallSpec | None = None,
    outlet_prev: torch.Tensor | None = None,
    band: str | _gs.BandPlan = "auto",
    return_probe: bool = False,
    form: str = "split",
    collision: str = "bgk",
    collision_rates: dict | None = None,
    backward_precision: str = "float64",
    C_s: float | torch.Tensor = 0.0,
    C_w: float | torch.Tensor = 0.0,
    C_v: float | torch.Tensor = 0.0,
    force: torch.Tensor | None = None,
):
    """Roll-stream drop-in for :func:`differentiable_step_gemm`.

    Argument validation and numerical operations are kept in the same order as
    the reference implementation.  Only periodic streaming and the soft-step
    streaming adjoint differ.
    """
    _gs._validate_boundary_specs(inlet=inlet, outlet=outlet, walls=walls)
    _gs._validate_population(f)
    if collide is not None:  # pragma: no cover - kept for signature-compatible rejection
        raise ValueError("pass collide=None; select the built-in operator with collision=")
    if mask is not None and (soft is not None or weight is not None):
        raise ValueError("pass either mask (hard solid) or a soft solid weight, not both")
    if mask is not None:
        _gs._validate_mask(mask, f)
    if form not in ("split", "packed"):
        raise ValueError(f"form must be 'split' or 'packed', got {form!r}")
    if collision not in ("bgk", "mrt", "cumulant"):
        raise ValueError(f"collision must be 'bgk', 'mrt' or 'cumulant', got {collision!r}")
    if backward_precision not in ("float64", "float32", "bfloat16"):
        raise ValueError(
            "backward_precision must be 'float64', 'float32' or 'bfloat16', "
            f"got {backward_precision!r}"
        )
    if collision != "bgk" and backward_precision != "float64":
        raise ValueError(
            "backward_precision must be 'float64' for collision='mrt' or 'cumulant'; "
            "mixed precision is only implemented for the BGK GEMM collision"
        )
    if backward_precision != "float64" and f.dtype != torch.float64:
        raise ValueError("mixed backward_precision requires float64 populations")
    if collision == "bgk":
        if collision_rates is not None:
            raise ValueError(
                "collision_rates is only accepted for the 'mrt' and 'cumulant' collisions"
            )
        rates: dict = {}
    elif collision == "mrt":
        rates = _gs._collision_rates(collision_rates, _gs._MRT_RATE_KEYS, "MRT")
    else:
        rates = _gs._collision_rates(collision_rates, _gs._CUMULANT_RATE_KEYS, "cumulant")
    rates.update(
        _gs._cumulant_sgs_coefficients(
            collision, C_s, C_w, C_v, device=f.device, dtype=f.dtype
        )
    )
    if collision != "bgk" and form == "packed":
        raise ValueError(
            "form='packed' selects the BGK GEMM form; use form='split' with collision="
        )
    if force is not None:
        if collision != "bgk":
            raise ValueError("force is supported only with the 'bgk' collision")
        from .theme_adapp_1229_2056_93_forced_step import collide_gemm_forced, validate_force

        force = validate_force(force, tuple(f.shape[1:]), f.dtype, f.device)
    k = _gs.kernels(tau, dtype=f.dtype, device=f.device)
    if force is None:
        f_col = _gs._collide_step(
            f,
            tau,
            k,
            collision=collision,
            rates=rates,
            form=form,
            backward_precision=backward_precision,
        )
    else:
        f_col = collide_gemm_forced(
            f,
            k.P,
            k.M,
            force,
            tau,
            split=form == "split",
            backward_precision=backward_precision,
        )
    w = None
    if weight is not None:
        _gs._validate_fluid_weight_tensor(weight, f)
        w = weight.to(dtype=f.dtype, device=f.device)
    elif soft is not None:
        w = soft.fluid_weight(f.shape[1], f.shape[2], f.shape[3], dtype=f.dtype, device=f.device)
        _gs._validate_fluid_weight_tensor(w, f)
    elif mask is not None:
        w = 1.0 - mask.to(dtype=f.dtype)
    if w is not None and (weight is not None or soft is not None):
        _gs._validate_fluid_weight(w)
    if isinstance(band, str):
        if band != "auto":
            raise ValueError(f"band must be 'auto' or a BandPlan, got {band!r}")
        plan = (
            _gs.BandPlan(None, None, None, None, (None,) * 19, (None,) * 19, shape=tuple(f.shape[1:]))
            if w is None
            else _gs.band_plan(1.0 - w)
        )
    elif isinstance(band, _gs.BandPlan):
        plan = band
        _gs._validate_band_plan(plan, f)
    else:
        raise TypeError(f"band must be 'auto' or a BandPlan, got {type(band).__name__}")
    if outlet is not None and outlet.method == "convective" and outlet_prev is None:
        outlet_prev = f[..., -1:]
    if plan.empty and inlet is None and outlet is None and walls is None:
        probe = roll_stream(f_col)
        return (probe, probe) if return_probe else probe
    if not _gs._simple_closures(inlet, outlet, walls):
        if plan.full:
            out = roll_stream(w * f_col + (1.0 - w) * f)
        else:
            out = roll_stream(f_col)
            if not plan.empty:
                _gs._post_stream_mix(out, f, f_col, plan)
        out = _gs.apply_boundaries_(
            out, inlet=inlet, outlet=outlet, walls=walls, k=k, outlet_prev=outlet_prev
        )
        if plan.empty:
            return (out, out) if return_probe else out
        f_new = _gs.soft_bounce_into(out.clone(), out, plan, k.opp)
        return (f_new, out) if return_probe else f_new
    spec = _RollSoftStepSpec(
        dst=plan.dst,
        bb=plan.bb,
        bb4=plan.bb4,
        mix=not plan.empty and not plan.full,
        full=plan.full,
        bounce=not plan.empty,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        close_z=(True, True),
        k=k,
    )
    outs = _RollSoftStreamStep.apply(
        f,
        f_col,
        plan.w_bb,
        plan.s_bb,
        torch.stack(plan.s_shift) if spec.mix else None,
        None if inlet is None else _gs.inlet_plane(inlet, f.dtype, f.device),
        w,
        spec,
    )
    if not spec.bounce:
        return (outs, outs) if return_probe else outs
    f_new, probe = outs
    return (f_new, probe) if return_probe else f_new
