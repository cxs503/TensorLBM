#!/usr/bin/env python3
"""Multi-step AD/FD cross-validation with a float32 finite-difference floor criterion.

The earlier single-step harness (``theme_adapp_1229_1538_50_ad_fd_harness.py``)
compares reverse-mode autodiff with central finite differences for one periodic
streaming step of five collision families.  This tool extends that comparison
to *multi-step rollouts with boundary closures and soft solids*, and turns the
observation "AD32 != FD32" into a falsifiable criterion.

Unified interface
-----------------
Every direction is a callable ``loss(theta) -> scalar`` built for one dtype, a
base point ``theta0`` and a fixed direction ``d``.  The harness measures

* ``ad``    -- reverse-mode directional derivative ``<grad loss(theta0), d>``;
* ``fd(h)`` -- central difference ``(loss(theta0 + s) - loss(theta0 - s)) / (2 s)``
  with ``s = h * max|theta0|`` over a step sweep, evaluated in FP64 and in FP32.

Predeclared gates
-----------------
G1  FP64 accuracy: ``min_h |fd64(h) - ad64| / |ad64| <= 1e-7`` (validates the
    FP64 adjoint that is used as the reference).
G2  FP32 adjoint accuracy: ``|ad32 - ad64| / |ad64| <= 1e-4``.
G3  Floor criterion: for every FP32 step ``h``,

        |fd32(h) - ad32| / |ad64|  <=  4 * floor(h)

    with ``floor(h) = noise(h) + truncation(h)``,

        noise(h)      = sigma_f / (h * max|theta0| * |ad64|)
        truncation(h) = |fd64(h) - ad64| / |ad64|

    and ``sigma_f`` the root-mean-square of ``|loss32 - loss64|`` over five
    points of the FP32 arm (base point and the two largest steps, both signs),
    each FP64 loss evaluated at exactly the FP32 coordinates.  ``noise`` is the
    measured evaluation roundoff of the FP32 loss divided by the step, and
    ``truncation`` is measured on the FP64 arm.  A violation means the FP32
    AD/FD disagreement is *not* explained by rounding and truncation.

    Two refined variants are reported next to the predeclared floor (they are
    diagnostics, not gates): ``floor_measured_only`` adds the FP32 adjoint
    error ``|ad32 - ad64| / |ad64|``, and ``floor_full`` additionally adds the
    rounding of the FP32 perturbation itself, ``eps32 / (2 h)``.
G4  Detection power: a relative defect ``delta`` injected into the FP32
    adjoint must be flagged by the AD32-vs-AD64 gate (1e-4) for every
    ``delta`` in {1e-2, 1e-3, 3e-4}, while the FD32 gate with the legacy
    tolerance (1e-2) at the legacy step rule ``h = eps32**(1/3)`` must miss
    every ``delta <= 1e-3``.  A direction whose *unperturbed* FD32 discrepancy
    at the legacy step already exceeds the tolerance is reported as
    ``saturated``: the gate flags the correct adjoint there, so it cannot
    discriminate and is excluded from the miss requirement (the all-direction
    count is reported next to the calibrated count).  The best-over-sweep FD32
    discrepancy is reported as a diagnostic only.

The JSON output stores every raw value (losses at every perturbed point,
adjoints, realised perturbations); :func:`verify` recomputes every derived
number from those raw rows and returns the mismatches, so a tampered summary
cannot pass.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import torch

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, obstacle_force, rollout
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.soft_geometry import SoftGeometry
from tensorlbm.solver3d import collide_mrt3d
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

SCHEMA = "theme-adapp-1229-1738-40-ad-fd-rollout-v1"
SEED = 20261229
THREADS = 4

# Predeclared gates (do not relax to pass).
FP64_RTOL = 1e-7
AD32_RTOL = 1e-4
FLOOR_KAPPA = 4.0
FD32_LEGACY_RTOL = 1e-2
INJECTED_DEFECTS = (3e-2, 1e-2, 1e-3, 3e-4, 1e-5)
REQUIRED_CATCH = (1e-2, 1e-3, 3e-4)
REQUIRED_MISS = (1e-3, 3e-4)

FP64_STEPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7, 1e-8)
FP32_STEPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)

# Scenario constants.
NOISE_AMPLITUDE = 0.05
WEAK_AMPLITUDE = 0.01
TAU0 = 0.8
U_IN = 0.05
PERIODIC_SHAPE = (6, 6, 6)
CHANNEL_SHAPE = (4, 6, 10)
SPHERE_SHAPE = (8, 8, 8)
SPHERE_RADIUS = 1.5
SUBOFF_L = 4.0
SUBOFF_R_OVER_L = 0.02
PERIODIC_STEPS = 6
CHANNEL_STEPS = 6
SPHERE_STEPS = 6
SUBOFF_STEPS = 4

LossFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Scenario:
    """One parameter direction of one rollout objective."""

    name: str
    param: str
    kind: str  # "scalar" or "state"
    steps: int
    shape: tuple[int, int, int]
    builder: Callable[[torch.dtype], tuple[LossFn, torch.Tensor, torch.Tensor]]
    informational: bool = False
    note: str = ""


# --------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------


def _generator(offset: int = 0) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(SEED + offset)


def _base_field(
    dtype: torch.dtype,
    shape: tuple[int, int, int],
    *,
    u0: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset: int = 0,
    amplitude: float = NOISE_AMPLITUDE,
) -> torch.Tensor:
    """Non-equilibrium D3Q19 field ``(19, nz, ny, nx)`` built in FP64 and cast."""
    gen = _generator(1 + offset)
    nz, ny, nx = shape
    rho = 1.0 + 0.02 * torch.randn((nz, ny, nx), generator=gen, dtype=torch.float64)
    comps = [
        u0[k] + 0.01 * torch.randn((nz, ny, nx), generator=gen, dtype=torch.float64)
        for k in range(3)
    ]
    feq = equilibrium3d(rho, *comps)
    field = feq * (1.0 + amplitude * torch.randn(feq.shape, generator=gen, dtype=torch.float64))
    return field.to(dtype)


def _probe(dtype: torch.dtype, shape: tuple[int, int, int], offset: int = 100) -> torch.Tensor:
    gen = _generator(offset)
    return torch.randn((19,) + tuple(shape), generator=gen, dtype=torch.float64).to(dtype)


def _probe_loss(f: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (f * probe).sum() / probe[0].numel()


def _scalar_base(dtype: torch.dtype, value: float) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor(value, dtype=dtype), torch.ones((), dtype=dtype)


# --------------------------------------------------------------------------
# scenario builders: (loss, theta0, direction)
# --------------------------------------------------------------------------


def _periodic_tau(dtype: torch.dtype, *, amplitude: float = NOISE_AMPLITUDE):
    shape = PERIODIC_SHAPE
    f0 = _base_field(dtype, shape, amplitude=amplitude)
    probe = _probe(dtype, shape)

    def loss(tau: torch.Tensor) -> torch.Tensor:
        return _probe_loss(rollout(f0, PERIODIC_STEPS, tau), probe)

    theta0, direction = _scalar_base(dtype, TAU0)
    return loss, theta0, direction


def _periodic_state(dtype: torch.dtype):
    shape = PERIODIC_SHAPE
    probe = _probe(dtype, shape)
    gen = _generator(7)
    direction = torch.randn((19,) + shape, generator=gen, dtype=torch.float64)
    direction = direction / direction.abs().max()

    def loss(f0: torch.Tensor) -> torch.Tensor:
        return _probe_loss(rollout(f0, PERIODIC_STEPS, TAU0), probe)

    return loss, _base_field(dtype, shape), direction.to(dtype)


def _periodic_mrt_tau(dtype: torch.dtype):
    shape = PERIODIC_SHAPE
    f0 = _base_field(dtype, shape)
    probe = _probe(dtype, shape)

    def loss(tau: torch.Tensor) -> torch.Tensor:
        return _probe_loss(rollout(f0, PERIODIC_STEPS, tau, collide=collide_mrt3d), probe)

    theta0, direction = _scalar_base(dtype, TAU0)
    return loss, theta0, direction


def _gemm_tau(dtype: torch.dtype, *, backward_precision: str, collision: str = "bgk"):
    shape = PERIODIC_SHAPE
    f0 = _base_field(dtype, shape)
    probe = _probe(dtype, shape)

    def loss(tau: torch.Tensor) -> torch.Tensor:
        f = rollout(
            f0,
            PERIODIC_STEPS,
            tau,
            step_fn=differentiable_step_gemm,
            step_kwargs={"backward_precision": backward_precision, "collision": collision},
        )
        return _probe_loss(f, probe)

    theta0, direction = _scalar_base(dtype, TAU0)
    return loss, theta0, direction


def _inlet_ux(dtype: torch.dtype):
    shape = CHANNEL_SHAPE
    f0 = _base_field(dtype, shape, u0=(U_IN, 0.0, 0.0), offset=10)
    probe = _probe(dtype, shape, offset=110)
    walls = WallSpec(method="free-slip")
    outlet = OutletSpec(method="copy")

    def loss(ux: torch.Tensor) -> torch.Tensor:
        f = rollout(f0, CHANNEL_STEPS, TAU0, inlet=InletSpec(ux=ux), outlet=outlet, walls=walls)
        return _probe_loss(f, probe)

    theta0, direction = _scalar_base(dtype, U_IN)
    return loss, theta0, direction


def _outlet_u_conv(dtype: torch.dtype):
    shape = CHANNEL_SHAPE
    f0 = _base_field(dtype, shape, u0=(U_IN, 0.0, 0.0), offset=10)
    probe = _probe(dtype, shape, offset=110)
    walls = WallSpec(method="free-slip")
    inlet = InletSpec(ux=U_IN)

    def loss(u_conv: torch.Tensor) -> torch.Tensor:
        outlet = OutletSpec(method="convective", u_conv=u_conv)
        f = rollout(f0, CHANNEL_STEPS, TAU0, inlet=inlet, outlet=outlet, walls=walls)
        return _probe_loss(f, probe)

    theta0, direction = _scalar_base(dtype, U_IN)
    return loss, theta0, direction


def _sphere_radius(dtype: torch.dtype):
    shape = SPHERE_SHAPE
    f0 = _base_field(dtype, shape, u0=(U_IN, 0.0, 0.0), offset=20)
    center = tuple((n - 1) / 2.0 for n in shape)

    def loss(radius: torch.Tensor) -> torch.Tensor:
        soft = SoftGeometry(kind="sphere", center=center, size=(radius,), epsilon=0.5)
        _, probes = rollout(f0, SPHERE_STEPS, TAU0, soft=soft, return_probes=True)
        solid = 1.0 - soft.fluid_weight(*shape, dtype=dtype)
        return torch.stack([obstacle_force(p, solid)[0] for p in probes]).mean()

    theta0, direction = _scalar_base(dtype, SPHERE_RADIUS)
    return loss, theta0, direction


def _suboff_r_over_l(dtype: torch.dtype, *, weight_dtype: str | None):
    dtype_name = "float64" if dtype == torch.float64 else "float32"

    def loss(r_over_l: torch.Tensor) -> torch.Tensor:
        cfg = SuboffAdConfig(
            L=SUBOFF_L,
            n_steps=SUBOFF_STEPS,
            device="cpu",
            dtype=dtype_name,
            solver="eager",
            checkpoint=False,
            mults={"r_over_l": r_over_l},
        )
        geom = SuboffAdGeometry(
            cfg.grid,
            {"r_over_l": r_over_l},
            device="cpu",
            dtype=dtype,
            weight_dtype=weight_dtype,
        )
        run = suboff_bare_hull_rollout(geom, cfg, n_steps=SUBOFF_STEPS)
        return suboff_drag_loss(run, cfg)

    theta0, direction = _scalar_base(dtype, SUBOFF_R_OVER_L)
    return loss, theta0, direction


def _quadratic_toy(dtype: torch.dtype):
    """Closed-form objective ``1 + 2x + 3x^2`` (derivative ``2 + 6x``); no rollout."""

    def loss(theta: torch.Tensor) -> torch.Tensor:
        return 1.0 + 2.0 * theta + 3.0 * theta * theta

    theta0, direction = _scalar_base(dtype, TAU0)
    return loss, theta0, direction


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("periodic_tau", "tau", "scalar", PERIODIC_STEPS, PERIODIC_SHAPE, _periodic_tau),
    Scenario("periodic_state", "f0", "state", PERIODIC_STEPS, PERIODIC_SHAPE, _periodic_state),
    Scenario("periodic_mrt_tau", "tau", "scalar", PERIODIC_STEPS, PERIODIC_SHAPE, _periodic_mrt_tau),
    Scenario(
        "gemm_tau",
        "tau",
        "scalar",
        PERIODIC_STEPS,
        PERIODIC_SHAPE,
        # The GEMM step's mixed VJP accepts no trainable left matrix, so a
        # relaxation-time direction uses the plain backward (FP32 arithmetic
        # in the FP32 arm).
        lambda dtype: _gemm_tau(dtype, backward_precision="float64"),
    ),
    Scenario(
        "gemm_cumulant_tau",
        "tau",
        "scalar",
        PERIODIC_STEPS,
        PERIODIC_SHAPE,
        lambda dtype: _gemm_tau(dtype, backward_precision="float64", collision="cumulant"),
    ),
    Scenario("inlet_ux", "ux", "scalar", CHANNEL_STEPS, CHANNEL_SHAPE, _inlet_ux),
    Scenario("outlet_u_conv", "u_conv", "scalar", CHANNEL_STEPS, CHANNEL_SHAPE, _outlet_u_conv),
    Scenario("sphere_radius", "radius", "scalar", SPHERE_STEPS, SPHERE_SHAPE, _sphere_radius),
    Scenario(
        "suboff_r_over_l",
        "r_over_l",
        "scalar",
        SUBOFF_STEPS,
        (8, 8, 24),
        lambda dtype: _suboff_r_over_l(dtype, weight_dtype="float64"),
        note="production map: weight map backward in FP64",
    ),
    Scenario(
        "suboff_r_over_l_legacy_map",
        "r_over_l",
        "scalar",
        SUBOFF_STEPS,
        (8, 8, 24),
        lambda dtype: _suboff_r_over_l(dtype, weight_dtype=None),
        note="legacy map: weight map backward in the forward dtype",
    ),
    Scenario(
        "quadratic_toy",
        "x",
        "scalar",
        0,
        (1, 1, 1),
        _quadratic_toy,
        informational=True,
        note=(
            "closed-form objective with an exactly known derivative; probes the regime "
            "where the rounding of the FP32 perturbation dominates the loss roundoff"
        ),
    ),
    Scenario(
        "periodic_tau_weak",
        "tau",
        "scalar",
        PERIODIC_STEPS,
        PERIODIC_SHAPE,
        lambda dtype: _periodic_tau(dtype, amplitude=WEAK_AMPLITUDE),
        informational=True,
        note=(
            "near-null relaxation-time direction (1% non-equilibrium amplitude); "
            "reported, not gated"
        ),
    ),
)


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------


@contextlib.contextmanager
def _threads(count: int) -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _finite(value: torch.Tensor, label: str) -> float:
    number = float(value.detach())
    if not math.isfinite(number):
        raise FloatingPointError(f"non-finite loss at {label}: {number}")
    return number


def _ad_directional(loss: LossFn, theta0: torch.Tensor, direction: torch.Tensor) -> tuple[float, float]:
    theta = theta0.detach().clone().requires_grad_(True)
    value = loss(theta)
    number = _finite(value, "base point")
    (grad,) = torch.autograd.grad(value, theta)
    if not bool(torch.isfinite(grad).all()):
        raise FloatingPointError("non-finite gradient at the base point")
    return number, float((grad * direction).sum())


def _fd_row(
    loss: LossFn,
    theta0: torch.Tensor,
    direction: torch.Tensor,
    h_rel: float,
    base_loss: float,
) -> dict:
    """One central-difference sample in the dtype of ``loss`` and ``theta0``."""
    scale = theta0.abs().max()
    if not float(scale) > 0.0 or not float((direction * direction).sum()) > 0.0:
        raise ValueError("degenerate base point or direction")
    delta = h_rel * scale * direction
    with torch.no_grad():
        plus_point = theta0 + delta
        minus_point = theta0 - delta
        plus = _finite(loss(plus_point), f"+{h_rel:g}")
        minus = _finite(loss(minus_point), f"-{h_rel:g}")
    base64 = theta0.to(torch.float64)
    a = plus_point.to(torch.float64) - base64
    b = base64 - minus_point.to(torch.float64)
    d64 = direction.to(torch.float64)
    denom = float((d64 * d64).sum())
    a_par = float((a * d64).sum()) / denom
    b_par = float((b * d64).sum()) / denom
    step = h_rel * float(scale)
    fd = (plus - minus) / (2.0 * step)
    if a_par > 0.0 and b_par > 0.0:
        # Three-point formula for unequal realised steps (exact for quadratics).
        fd_realised = (
            b_par**2 * plus - a_par**2 * minus + (a_par**2 - b_par**2) * base_loss
        ) / (a_par * b_par * (a_par + b_par))
    else:
        fd_realised = float("nan")
    return {
        "h": h_rel,
        "step": step,
        "loss_plus": plus,
        "loss_minus": minus,
        "fd": fd,
        "a_par": a_par,
        "b_par": b_par,
        "fd_realised": fd_realised,
    }


def _rel(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1e-300)


def _floor_terms(
    h_rel: float,
    scale: float,
    ad64: float,
    ad32: float,
    fd32: float,
    fd64: float,
    sigma_f: float,
    eps32: float,
) -> dict:
    """Floor terms and the observed discrepancy, all relative to ``|ad64|``."""
    noise = sigma_f / (h_rel * scale * abs(ad64))
    truncation = _rel(fd64, ad64)
    adjoint = _rel(ad32, ad64)
    representability = eps32 / (2.0 * h_rel)
    floor_predeclared = noise + truncation
    floor_measured_only = floor_predeclared + adjoint
    floor_full = floor_measured_only + representability
    error = abs(fd32 - ad32) / max(abs(ad64), 1e-300)

    def ratio(floor: float) -> float:
        return error / floor if floor > 0.0 else float("inf")

    return {
        "noise": noise,
        "truncation": truncation,
        "adjoint": adjoint,
        "representability": representability,
        "floor": floor_predeclared,
        "floor_measured_only": floor_measured_only,
        "floor_full": floor_full,
        "error": error,
        "ratio": ratio(floor_predeclared),
        "ratio_measured_only": ratio(floor_measured_only),
        "ratio_full": ratio(floor_full),
        "pass": bool(error <= FLOOR_KAPPA * floor_predeclared),
    }


def _injection_rows(
    ad32: float, ad64: float, rows32: list[dict], legacy_fd: float
) -> list[dict]:
    rows = []
    for delta in INJECTED_DEFECTS:
        perturbed = ad32 * (1.0 + delta)
        best = min(abs(row["fd"] - perturbed) / max(abs(perturbed), 1e-300) for row in rows32)
        legacy = abs(legacy_fd - perturbed) / max(abs(perturbed), 1e-300)
        rows.append(
            {
                "delta": delta,
                "ad32_perturbed": perturbed,
                "rel_vs_ad64": _rel(perturbed, ad64),
                "ad32_gate_flags": bool(_rel(perturbed, ad64) > AD32_RTOL),
                "fd32_legacy_rel": legacy,
                "fd32_gate_flags": bool(legacy > FD32_LEGACY_RTOL),
                "fd32_best_rel": best,
                "fd32_best_gate_flags": bool(best > FD32_LEGACY_RTOL),
            }
        )
    return rows


def measure(scenario: Scenario) -> dict:
    """Measure one direction in both dtypes and derive every gated quantity."""
    loss64, theta64, dir64 = scenario.builder(torch.float64)
    loss32, _, _ = scenario.builder(torch.float32)
    theta32 = theta64.to(torch.float32)
    dir32 = dir64.to(torch.float32)
    if theta32.shape != theta64.shape:
        raise ValueError(f"{scenario.name}: base point shape mismatch between dtypes")
    scale64 = float(theta64.abs().max())
    scale32 = float(theta32.abs().max())
    if not scale64 > 0.0 or not float((dir64 * dir64).sum()) > 0.0:
        raise ValueError(f"{scenario.name}: degenerate base point or direction")
    eps32 = float(torch.finfo(torch.float32).eps)
    legacy_h = eps32 ** (1.0 / 3.0)

    loss64_base, ad64 = _ad_directional(loss64, theta64, dir64)
    loss32_base, ad32 = _ad_directional(loss32, theta32, dir32)

    rows64 = [_fd_row(loss64, theta64, dir64, h, loss64_base) for h in FP64_STEPS]
    rows32 = [_fd_row(loss32, theta32, dir32, h, loss32_base) for h in FP32_STEPS]
    legacy_row = _fd_row(loss32, theta32, dir32, legacy_h, loss32_base)

    # Evaluation roundoff of the FP32 loss, sampled at FP32 coordinates.
    samples = []
    points = [("base", theta32)]
    for h_rel in FP32_STEPS[:2]:
        delta = h_rel * theta32.abs().max() * dir32
        points.append((f"+{h_rel:g}", theta32 + delta))
        points.append((f"-{h_rel:g}", theta32 - delta))
    for label, point in points:
        with torch.no_grad():
            value32 = _finite(loss32(point), f"sample {label} fp32")
            value64 = _finite(loss64(point.to(torch.float64)), f"sample {label} fp64")
        samples.append(
            {
                "point": label,
                "loss32": value32,
                "loss64": value64,
                "abs_diff": abs(value32 - value64),
            }
        )
    sigma_f = math.sqrt(sum(s["abs_diff"] ** 2 for s in samples) / len(samples))

    best64 = min(_rel(row["fd"], ad64) for row in rows64)
    best64_h = min(rows64, key=lambda row: _rel(row["fd"], ad64))["h"]
    ad32_rel = _rel(ad32, ad64)
    natural_scale = eps32 * abs(loss64_base) / (scale64 * abs(ad64))

    points_out = []
    for row32, row64 in zip(rows32, rows64):
        terms = _floor_terms(
            row32["h"], scale32, ad64, ad32, row32["fd"], row64["fd"], sigma_f, eps32
        )
        entry = {"h": row32["h"], **terms}
        entry["fd32_realised_rel"] = _rel(row32["fd_realised"], ad32)
        points_out.append(entry)

    best32_row = min(rows32, key=lambda row: _rel(row["fd"], ad32))
    return {
        "name": scenario.name,
        "param": scenario.param,
        "kind": scenario.kind,
        "steps": scenario.steps,
        "shape": list(scenario.shape),
        "informational": scenario.informational,
        "note": scenario.note,
        "scale64": scale64,
        "scale32": scale32,
        "eps32": eps32,
        "loss64_base": loss64_base,
        "loss32_base": loss32_base,
        "ad64": ad64,
        "ad32": ad32,
        "sigma_f": sigma_f,
        "natural_fp32_scale": natural_scale,
        "ad32_error_in_natural_units": (
            ad32_rel / natural_scale if natural_scale > 0.0 else float("inf")
        ),
        "fp64_rows": rows64,
        "fp32_rows": rows32,
        "noise_samples": samples,
        "fp64_best_rel": best64,
        "fp64_best_h": best64_h,
        "fp64_gate_pass": bool(best64 <= FP64_RTOL),
        "ad32_rel": ad32_rel,
        "ad32_gate_pass": bool(ad32_rel <= AD32_RTOL),
        "fd32_best_rel": _rel(best32_row["fd"], ad32),
        "fd32_best_h": best32_row["h"],
        "fd32_legacy": {
            "h": legacy_h,
            "step": legacy_row["step"],
            "loss_plus": legacy_row["loss_plus"],
            "loss_minus": legacy_row["loss_minus"],
            "fd": legacy_row["fd"],
            "rel_vs_ad32": _rel(legacy_row["fd"], ad32),
            "saturated": bool(_rel(legacy_row["fd"], ad32) > FD32_LEGACY_RTOL),
        },
        "floor_points": points_out,
        "floor_max_ratio": max(p["ratio"] for p in points_out),
        "floor_gate_pass": bool(all(p["pass"] for p in points_out)),
        "floor_measured_only_max_ratio": max(p["ratio_measured_only"] for p in points_out),
        "floor_measured_only_pass": bool(
            all(p["ratio_measured_only"] <= FLOOR_KAPPA for p in points_out)
        ),
        "floor_full_max_ratio": max(p["ratio_full"] for p in points_out),
        "floor_full_pass": bool(all(p["ratio_full"] <= FLOOR_KAPPA for p in points_out)),
        "injected": _injection_rows(ad32, ad64, rows32, legacy_row["fd"]),
    }


def summarize(directions: list[dict]) -> dict:
    gated = [d for d in directions if not d["informational"]]
    points = [p for d in gated for p in d["floor_points"]]
    catch_required = [
        row for d in gated for row in d["injected"] if row["delta"] in REQUIRED_CATCH
    ]
    miss_required = [
        row for d in gated for row in d["injected"] if row["delta"] in REQUIRED_MISS
    ]
    calibrated = [d for d in gated if not d["fd32_legacy"]["saturated"]]
    miss_calibrated = [
        row for d in calibrated for row in d["injected"] if row["delta"] in REQUIRED_MISS
    ]
    large = [row for d in gated for row in d["injected"] if row["delta"] == 3e-2]
    summary = {
        "directions": len(directions),
        "gated_directions": len(gated),
        "fp64_gate_pass": sum(d["fp64_gate_pass"] for d in gated),
        "fp64_best_max_rel": max(d["fp64_best_rel"] for d in gated),
        "ad32_gate_pass": sum(d["ad32_gate_pass"] for d in gated),
        "ad32_max_rel": max(d["ad32_rel"] for d in gated),
        "floor_points": len(points),
        "floor_gate_pass_points": sum(p["pass"] for p in points),
        "floor_max_ratio": max(p["ratio"] for p in points),
        "floor_measured_only_pass_points": sum(
            p["ratio_measured_only"] <= FLOOR_KAPPA for p in points
        ),
        "floor_measured_only_max_ratio": max(p["ratio_measured_only"] for p in points),
        "floor_full_pass_points": sum(p["ratio_full"] <= FLOOR_KAPPA for p in points),
        "floor_full_max_ratio": max(p["ratio_full"] for p in points),
        "fd32_best_rel_max": max(d["fd32_best_rel"] for d in gated),
        "fd32_best_rel_min": min(d["fd32_best_rel"] for d in gated),
        "fd32_legacy_rel_max": max(d["fd32_legacy"]["rel_vs_ad32"] for d in gated),
        "injection_rows": len(catch_required) + len(miss_required),
        "ad32_gate_catches_required": sum(row["ad32_gate_flags"] for row in catch_required),
        "ad32_gate_required_rows": len(catch_required),
        "fd32_gate_misses_required": sum(not row["fd32_gate_flags"] for row in miss_required),
        "fd32_gate_required_rows": len(miss_required),
        "fd32_gate_saturated_directions": sum(d["fd32_legacy"]["saturated"] for d in gated),
        "fd32_gate_calibrated_directions": len(calibrated),
        "fd32_gate_misses_calibrated": sum(not row["fd32_gate_flags"] for row in miss_calibrated),
        "fd32_gate_calibrated_rows": len(miss_calibrated),
        "fd32_gate_best_sweep_misses_required": sum(
            not row["fd32_best_gate_flags"] for row in miss_required
        ),
        "fd32_gate_flags_large_defect": sum(row["fd32_gate_flags"] for row in large),
        "fd32_gate_large_defect_rows": len(large),
    }
    summary["verdict"] = (
        "PASS"
        if summary["fp64_gate_pass"] == summary["gated_directions"]
        and summary["ad32_gate_pass"] == summary["gated_directions"]
        and summary["floor_gate_pass_points"] == summary["floor_points"]
        and summary["ad32_gate_catches_required"] == summary["ad32_gate_required_rows"]
        and summary["fd32_gate_misses_calibrated"] == summary["fd32_gate_calibrated_rows"]
        else "FAIL"
    )
    return summary


def assemble(directions: list[dict], threads: int = THREADS) -> dict:
    """Wrap measured directions into the JSON payload (config + summary)."""
    return {
        "schema": SCHEMA,
        "config": {
            "seed": SEED,
            "threads": threads,
            "device_type": "cpu",
            "torch_version": torch.__version__,
            "fp64_steps": list(FP64_STEPS),
            "fp32_steps": list(FP32_STEPS),
            "legacy_fd32_step_rule": "eps32**(1/3)",
            "noise_amplitude": NOISE_AMPLITUDE,
            "weak_amplitude": WEAK_AMPLITUDE,
            "tau0": TAU0,
            "u_in": U_IN,
            "periodic_shape": list(PERIODIC_SHAPE),
            "channel_shape": list(CHANNEL_SHAPE),
            "sphere_shape": list(SPHERE_SHAPE),
            "sphere_radius": SPHERE_RADIUS,
            "suboff_l": SUBOFF_L,
            "suboff_r_over_l": SUBOFF_R_OVER_L,
        },
        "thresholds": {
            "fp64_rtol": FP64_RTOL,
            "ad32_rtol": AD32_RTOL,
            "floor_kappa": FLOOR_KAPPA,
            "fd32_legacy_rtol": FD32_LEGACY_RTOL,
            "injected_defects": list(INJECTED_DEFECTS),
            "required_catch": list(REQUIRED_CATCH),
            "required_miss": list(REQUIRED_MISS),
        },
        "directions": directions,
        "summary": summarize(directions),
    }


def run_harness(threads: int = THREADS) -> dict:
    with _threads(threads):
        directions = [measure(scenario) for scenario in SCENARIOS]
    return assemble(directions, threads)



# --------------------------------------------------------------------------
# evidence contract (fail closed before numerical re-derivation)
# --------------------------------------------------------------------------

_TOP_LEVEL_KEYS = {"schema", "config", "thresholds", "directions", "summary"}
_OPTIONAL_TOP_LEVEL_KEYS = {"verify_mismatches"}
_CONFIG_KEYS = {
    "channel_shape",
    "device_type",
    "fp32_steps",
    "fp64_steps",
    "legacy_fd32_step_rule",
    "noise_amplitude",
    "periodic_shape",
    "seed",
    "sphere_radius",
    "sphere_shape",
    "suboff_l",
    "suboff_r_over_l",
    "tau0",
    "threads",
    "torch_version",
    "u_in",
    "weak_amplitude",
}
_THRESHOLD_KEYS = {
    "ad32_rtol",
    "fd32_legacy_rtol",
    "floor_kappa",
    "fp64_rtol",
    "injected_defects",
    "required_catch",
    "required_miss",
}
_DIRECTION_KEYS = {
    "ad32",
    "ad32_error_in_natural_units",
    "ad32_gate_pass",
    "ad32_rel",
    "ad64",
    "eps32",
    "fd32_best_h",
    "fd32_best_rel",
    "fd32_legacy",
    "floor_full_max_ratio",
    "floor_full_pass",
    "floor_gate_pass",
    "floor_max_ratio",
    "floor_measured_only_max_ratio",
    "floor_measured_only_pass",
    "floor_points",
    "fp32_rows",
    "fp64_best_h",
    "fp64_best_rel",
    "fp64_gate_pass",
    "fp64_rows",
    "informational",
    "injected",
    "kind",
    "loss32_base",
    "loss64_base",
    "name",
    "natural_fp32_scale",
    "noise_samples",
    "note",
    "param",
    "scale32",
    "scale64",
    "shape",
    "sigma_f",
    "steps",
}
_FD_ROW_KEYS = {"h", "step", "loss_plus", "loss_minus", "fd", "a_par", "b_par", "fd_realised"}
_LEGACY_KEYS = {"h", "step", "loss_plus", "loss_minus", "fd", "rel_vs_ad32", "saturated"}
_NOISE_SAMPLE_KEYS = {"point", "loss32", "loss64", "abs_diff"}
_FLOOR_POINT_KEYS = {
    "h",
    "noise",
    "truncation",
    "adjoint",
    "representability",
    "floor",
    "floor_measured_only",
    "floor_full",
    "error",
    "ratio",
    "ratio_measured_only",
    "ratio_full",
    "pass",
    "fd32_realised_rel",
}
_INJECTED_KEYS = {
    "delta",
    "ad32_perturbed",
    "rel_vs_ad64",
    "ad32_gate_flags",
    "fd32_legacy_rel",
    "fd32_gate_flags",
    "fd32_best_rel",
    "fd32_best_gate_flags",
}
_SUMMARY_KEYS = {
    "ad32_gate_catches_required",
    "ad32_gate_pass",
    "ad32_gate_required_rows",
    "ad32_max_rel",
    "directions",
    "fd32_best_rel_max",
    "fd32_best_rel_min",
    "fd32_gate_best_sweep_misses_required",
    "fd32_gate_calibrated_directions",
    "fd32_gate_calibrated_rows",
    "fd32_gate_flags_large_defect",
    "fd32_gate_large_defect_rows",
    "fd32_gate_misses_calibrated",
    "fd32_gate_misses_required",
    "fd32_gate_required_rows",
    "fd32_gate_saturated_directions",
    "fd32_legacy_rel_max",
    "floor_full_max_ratio",
    "floor_full_pass_points",
    "floor_gate_pass_points",
    "floor_max_ratio",
    "floor_measured_only_max_ratio",
    "floor_measured_only_pass_points",
    "floor_points",
    "fp64_best_max_rel",
    "fp64_gate_pass",
    "gated_directions",
    "injection_rows",
    "verdict",
}
_SUMMARY_INT_KEYS = {
    "ad32_gate_catches_required",
    "ad32_gate_pass",
    "ad32_gate_required_rows",
    "directions",
    "fd32_gate_best_sweep_misses_required",
    "fd32_gate_calibrated_directions",
    "fd32_gate_calibrated_rows",
    "fd32_gate_flags_large_defect",
    "fd32_gate_large_defect_rows",
    "fd32_gate_misses_calibrated",
    "fd32_gate_misses_required",
    "fd32_gate_required_rows",
    "fd32_gate_saturated_directions",
    "floor_full_pass_points",
    "floor_gate_pass_points",
    "floor_measured_only_pass_points",
    "floor_points",
    "fp64_gate_pass",
    "gated_directions",
    "injection_rows",
}
_SUMMARY_FLOAT_KEYS = _SUMMARY_KEYS - _SUMMARY_INT_KEYS - {"verdict"}
_DIRECTION_NUMBER_KEYS = {
    "ad32",
    "ad32_error_in_natural_units",
    "ad32_rel",
    "ad64",
    "eps32",
    "fd32_best_h",
    "fd32_best_rel",
    "floor_full_max_ratio",
    "floor_max_ratio",
    "floor_measured_only_max_ratio",
    "loss32_base",
    "loss64_base",
    "natural_fp32_scale",
    "fp64_best_h",
    "fp64_best_rel",
    "scale32",
    "scale64",
    "sigma_f",
}
_DIRECTION_BOOL_KEYS = {
    "ad32_gate_pass",
    "floor_full_pass",
    "floor_gate_pass",
    "floor_measured_only_pass",
    "fp64_gate_pass",
    "informational",
}


def _is_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _same_json(left: object, right: object) -> bool:
    """Type-sensitive JSON equality (``0`` must not silently equal ``False``)."""
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return set(left) == set(right) and all(_same_json(left[key], right[key]) for key in right)
    return bool(left == right)


def _json_type_problems(value: object, path: str = "payload") -> list[str]:
    if value is None or isinstance(value, (str, bool, int)):
        return []
    if isinstance(value, float):
        return [] if math.isfinite(value) else [f"{path}: non-finite number"]
    if isinstance(value, list):
        problems: list[str] = []
        for index, item in enumerate(value):
            problems.extend(_json_type_problems(item, f"{path}[{index}]"))
        return problems
    if isinstance(value, dict):
        problems = []
        for key, item in value.items():
            if not isinstance(key, str):
                problems.append(f"{path}: object key must be a string")
            else:
                problems.extend(_json_type_problems(item, f"{path}.{key}"))
        return problems
    return [f"{path}: unsupported JSON type {type(value).__name__}"]


def _has_exact_keys(value: object, expected: set[str], label: str, problems: list[str]) -> bool:
    if not isinstance(value, dict):
        problems.append(f"{label}: must be an object")
        return False
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing:
        problems.append(f"{label}: missing keys {missing}")
    if extra:
        problems.append(f"{label}: unknown keys {extra}")
    return not missing and not extra


def _contract_problems(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return ["payload: must be an object"]
    problems = _json_type_problems(payload)
    if problems:
        return problems
    allowed = _TOP_LEVEL_KEYS | _OPTIONAL_TOP_LEVEL_KEYS
    extra = sorted(set(payload) - allowed)
    missing = sorted(_TOP_LEVEL_KEYS - set(payload))
    if extra:
        problems.append(f"payload: unknown keys {extra}")
    if missing:
        problems.append(f"payload: missing keys {missing}")
    if extra or missing:
        return problems
    if payload.get("schema") != SCHEMA:
        return [f"schema mismatch: {payload.get('schema')!r}"]
    if "verify_mismatches" in payload:
        declared = payload["verify_mismatches"]
        if not isinstance(declared, list) or not all(isinstance(item, str) for item in declared):
            problems.append("verify_mismatches: must be a list of strings")
        elif declared:
            problems.append("verify_mismatches: prior verification failures are declared")

    config = payload["config"]
    if _has_exact_keys(config, _CONFIG_KEYS, "config", problems):
        expected_config = {
            "channel_shape": list(CHANNEL_SHAPE),
            "device_type": "cpu",
            "fp32_steps": list(FP32_STEPS),
            "fp64_steps": list(FP64_STEPS),
            "legacy_fd32_step_rule": "eps32**(1/3)",
            "noise_amplitude": NOISE_AMPLITUDE,
            "periodic_shape": list(PERIODIC_SHAPE),
            "seed": SEED,
            "sphere_radius": SPHERE_RADIUS,
            "sphere_shape": list(SPHERE_SHAPE),
            "suboff_l": SUBOFF_L,
            "suboff_r_over_l": SUBOFF_R_OVER_L,
            "tau0": TAU0,
            "u_in": U_IN,
            "weak_amplitude": WEAK_AMPLITUDE,
        }
        for key, expected in expected_config.items():
            if not _same_json(config[key], expected):
                if key == "fp32_steps":
                    problems.append("fp32 step list differs from the predeclared sweep")
                elif key == "fp64_steps":
                    problems.append("fp64 step list differs from the predeclared sweep")
                else:
                    problems.append(f"config {key} differs from the predeclared value")
        if not _is_int(config["threads"]) or config["threads"] <= 0:
            problems.append("config threads: must be a positive integer")
        if not isinstance(config["torch_version"], str) or not config["torch_version"]:
            problems.append("config torch_version: must be a non-empty string")

    thresholds = payload["thresholds"]
    if _has_exact_keys(thresholds, _THRESHOLD_KEYS, "thresholds", problems):
        expected_thresholds = {
            "fp64_rtol": FP64_RTOL,
            "ad32_rtol": AD32_RTOL,
            "floor_kappa": FLOOR_KAPPA,
            "fd32_legacy_rtol": FD32_LEGACY_RTOL,
            "injected_defects": list(INJECTED_DEFECTS),
            "required_catch": list(REQUIRED_CATCH),
            "required_miss": list(REQUIRED_MISS),
        }
        for key, expected in expected_thresholds.items():
            if not _same_json(thresholds[key], expected):
                problems.append(f"threshold {key} differs from the predeclared constant")

    directions = payload["directions"]
    if not isinstance(directions, list):
        problems.append("directions: must be a list")
    elif len(directions) != len(SCENARIOS):
        problems.append(f"directions: expected {len(SCENARIOS)} entries, got {len(directions)}")
    else:
        for index, (direction, scenario) in enumerate(zip(directions, SCENARIOS)):
            label = f"directions[{index}]"
            if not _has_exact_keys(direction, _DIRECTION_KEYS, label, problems):
                continue
            identity = {
                "name": scenario.name,
                "param": scenario.param,
                "kind": scenario.kind,
                "steps": scenario.steps,
                "shape": list(scenario.shape),
                "informational": scenario.informational,
                "note": scenario.note,
            }
            for key, expected in identity.items():
                if not _same_json(direction[key], expected):
                    problems.append(f"{label} {key} differs from the scenario manifest")
            for key in _DIRECTION_NUMBER_KEYS:
                if not _is_number(direction[key]):
                    problems.append(f"{label} {key}: must be a finite number")
            for key in _DIRECTION_BOOL_KEYS:
                if not isinstance(direction[key], bool):
                    problems.append(f"{label} {key}: must be boolean")
            if not _is_int(direction["steps"]):
                problems.append(f"{label} steps: must be an integer")
            if not isinstance(direction["shape"], list) or not all(_is_int(v) for v in direction["shape"]):
                problems.append(f"{label} shape: must be a list of integers")

            for row_key, expected_steps in (("fp64_rows", FP64_STEPS), ("fp32_rows", FP32_STEPS)):
                rows = direction[row_key]
                if not isinstance(rows, list) or len(rows) != len(expected_steps):
                    problems.append(f"{label} {row_key}: wrong row count")
                    continue
                for row_index, row in enumerate(rows):
                    row_label = f"{label}.{row_key}[{row_index}]"
                    if _has_exact_keys(row, _FD_ROW_KEYS, row_label, problems):
                        for key in _FD_ROW_KEYS:
                            if not _is_number(row[key]):
                                problems.append(f"{row_label} {key}: must be a finite number")

            samples = direction["noise_samples"]
            if not isinstance(samples, list) or len(samples) != 5:
                problems.append(f"{label} noise_samples: expected 5 rows")
            else:
                for sample_index, sample in enumerate(samples):
                    sample_label = f"{label}.noise_samples[{sample_index}]"
                    if _has_exact_keys(sample, _NOISE_SAMPLE_KEYS, sample_label, problems):
                        if not isinstance(sample["point"], str):
                            problems.append(f"{sample_label} point: must be a string")
                        for key in ("loss32", "loss64", "abs_diff"):
                            if not _is_number(sample[key]):
                                problems.append(f"{sample_label} {key}: must be a finite number")

            legacy = direction["fd32_legacy"]
            if _has_exact_keys(legacy, _LEGACY_KEYS, f"{label}.fd32_legacy", problems):
                for key in _LEGACY_KEYS - {"saturated"}:
                    if not _is_number(legacy[key]):
                        problems.append(f"{label}.fd32_legacy {key}: must be a finite number")
                if not isinstance(legacy["saturated"], bool):
                    problems.append(f"{label}.fd32_legacy saturated: must be boolean")

            floor_points = direction["floor_points"]
            if not isinstance(floor_points, list) or len(floor_points) != len(FP32_STEPS):
                problems.append(f"{label} floor_points: wrong row count")
            else:
                for point_index, point in enumerate(floor_points):
                    point_label = f"{label}.floor_points[{point_index}]"
                    if _has_exact_keys(point, _FLOOR_POINT_KEYS, point_label, problems):
                        for key in _FLOOR_POINT_KEYS - {"pass"}:
                            if not _is_number(point[key]):
                                problems.append(f"{point_label} {key}: must be a finite number")
                        if not isinstance(point["pass"], bool):
                            problems.append(f"{point_label} pass: must be boolean")

            injected = direction["injected"]
            if not isinstance(injected, list) or len(injected) != len(INJECTED_DEFECTS):
                problems.append(f"{label} injected: wrong row count")
            else:
                for row_index, row in enumerate(injected):
                    row_label = f"{label}.injected[{row_index}]"
                    if _has_exact_keys(row, _INJECTED_KEYS, row_label, problems):
                        for key in _INJECTED_KEYS - {"ad32_gate_flags", "fd32_gate_flags", "fd32_best_gate_flags"}:
                            if not _is_number(row[key]):
                                problems.append(f"{row_label} {key}: must be a finite number")
                        for key in ("ad32_gate_flags", "fd32_gate_flags", "fd32_best_gate_flags"):
                            if not isinstance(row[key], bool):
                                problems.append(f"{row_label} {key}: must be boolean")

    summary = payload["summary"]
    if _has_exact_keys(summary, _SUMMARY_KEYS, "summary", problems):
        for key in _SUMMARY_INT_KEYS:
            if not _is_int(summary[key]):
                problems.append(f"summary {key}: must be an integer")
        for key in _SUMMARY_FLOAT_KEYS:
            if not _is_number(summary[key]):
                problems.append(f"summary {key}: must be a finite number")
        if not isinstance(summary["verdict"], str):
            problems.append("summary verdict: must be a string")
    return problems


# --------------------------------------------------------------------------
# independent re-derivation from the raw rows
# --------------------------------------------------------------------------


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


def _verify_direction(d: dict) -> list[str]:
    problems: list[str] = []
    name = d["name"]
    ad64, ad32 = d["ad64"], d["ad32"]
    rows64, rows32 = d["fp64_rows"], d["fp32_rows"]
    if len(rows64) != len(FP64_STEPS) or len(rows32) != len(FP32_STEPS):
        return [f"{name}: sweep length mismatch"]
    for row, h in zip(rows64, FP64_STEPS):
        if row["h"] != h:
            problems.append(f"{name}: fp64 step order mismatch")
        fd = (row["loss_plus"] - row["loss_minus"]) / (2.0 * row["step"])
        if not _close(fd, row["fd"]):
            problems.append(f"{name}: fp64 fd at h={h:g} does not match its losses")
        if not _close(row["step"], h * d["scale64"]):
            problems.append(f"{name}: fp64 step size at h={h:g} does not match scale64")
    for row, h in zip(rows32, FP32_STEPS):
        if row["h"] != h:
            problems.append(f"{name}: fp32 step order mismatch")
        fd = (row["loss_plus"] - row["loss_minus"]) / (2.0 * row["step"])
        if not _close(fd, row["fd"]):
            problems.append(f"{name}: fp32 fd at h={h:g} does not match its losses")
        if not _close(row["step"], h * d["scale32"]):
            problems.append(f"{name}: fp32 step size at h={h:g} does not match scale32")

    legacy = d["fd32_legacy"]
    if not _close(legacy["h"], d["eps32"] ** (1.0 / 3.0)):
        problems.append(f"{name}: legacy step does not follow eps32**(1/3)")
    legacy_fd = (legacy["loss_plus"] - legacy["loss_minus"]) / (2.0 * legacy["step"])
    if not _close(legacy_fd, legacy["fd"]):
        problems.append(f"{name}: legacy fd does not match its losses")
    if not _close(legacy["step"], legacy["h"] * d["scale32"]):
        problems.append(f"{name}: legacy step size does not match scale32")
    if not _close(_rel(legacy["fd"], ad32), legacy["rel_vs_ad32"]):
        problems.append(f"{name}: legacy rel_vs_ad32 mismatch")
    if bool(_rel(legacy["fd"], ad32) > FD32_LEGACY_RTOL) != bool(legacy["saturated"]):
        problems.append(f"{name}: legacy saturation flag mismatch")

    sigma = math.sqrt(
        sum(s["abs_diff"] ** 2 for s in d["noise_samples"]) / len(d["noise_samples"])
    )
    for sample in d["noise_samples"]:
        if not _close(abs(sample["loss32"] - sample["loss64"]), sample["abs_diff"]):
            problems.append(f"{name}: noise sample {sample['point']} abs_diff mismatch")
    if not _close(sigma, d["sigma_f"]):
        problems.append(f"{name}: sigma_f does not match its samples")

    best64 = min(_rel(row["fd"], ad64) for row in rows64)
    if not _close(best64, d["fp64_best_rel"]):
        problems.append(f"{name}: fp64_best_rel mismatch")
    if bool(best64 <= FP64_RTOL) != d["fp64_gate_pass"]:
        problems.append(f"{name}: fp64 gate flag mismatch")
    ad32_rel = _rel(ad32, ad64)
    if not _close(ad32_rel, d["ad32_rel"]):
        problems.append(f"{name}: ad32_rel mismatch")
    if bool(ad32_rel <= AD32_RTOL) != d["ad32_gate_pass"]:
        problems.append(f"{name}: ad32 gate flag mismatch")
    natural = d["eps32"] * abs(d["loss64_base"]) / (d["scale64"] * abs(ad64))
    if not _close(natural, d["natural_fp32_scale"]):
        problems.append(f"{name}: natural_fp32_scale mismatch")

    if len(d["floor_points"]) != len(rows32):
        problems.append(f"{name}: floor point count mismatch")
        return problems
    for point, row32, row64 in zip(d["floor_points"], rows32, rows64):
        terms = _floor_terms(
            point["h"],
            d["scale32"],
            ad64,
            ad32,
            row32["fd"],
            row64["fd"],
            sigma,
            d["eps32"],
        )
        for key, value in terms.items():
            stored = point[key]
            if isinstance(value, bool):
                if bool(stored) != value:
                    problems.append(f"{name}: floor {key} flag mismatch at h={point['h']:g}")
            elif not _close(float(stored), value):
                problems.append(f"{name}: floor {key} mismatch at h={point['h']:g}")
        if not _close(_rel(row32["fd_realised"], ad32), point["fd32_realised_rel"]):
            problems.append(f"{name}: fd32_realised_rel mismatch at h={point['h']:g}")
    if not _close(max(p["ratio"] for p in d["floor_points"]), d["floor_max_ratio"]):
        problems.append(f"{name}: floor_max_ratio mismatch")
    if bool(all(p["pass"] for p in d["floor_points"])) != d["floor_gate_pass"]:
        problems.append(f"{name}: floor gate flag mismatch")
    if not _close(
        max(p["ratio_measured_only"] for p in d["floor_points"]),
        d["floor_measured_only_max_ratio"],
    ):
        problems.append(f"{name}: floor_measured_only_max_ratio mismatch")
    if not _close(max(p["ratio_full"] for p in d["floor_points"]), d["floor_full_max_ratio"]):
        problems.append(f"{name}: floor_full_max_ratio mismatch")

    expected_injected = _injection_rows(ad32, ad64, rows32, legacy["fd"])
    if len(expected_injected) != len(d["injected"]):
        problems.append(f"{name}: injected row count mismatch")
        return problems
    for stored, expected in zip(d["injected"], expected_injected):
        if stored["delta"] != expected["delta"]:
            problems.append(f"{name}: injected delta mismatch")
        for key in ("ad32_perturbed", "rel_vs_ad64", "fd32_legacy_rel", "fd32_best_rel"):
            if not _close(stored[key], expected[key]):
                problems.append(f"{name}: injected {key} mismatch at delta={expected['delta']:g}")
        for key in ("ad32_gate_flags", "fd32_gate_flags", "fd32_best_gate_flags"):
            if bool(stored[key]) != expected[key]:
                problems.append(f"{name}: injected {key} mismatch at delta={expected['delta']:g}")
    return problems


def verify(payload: dict) -> list[str]:
    """Validate the evidence contract, then recompute every derived number.

    Contract failures are returned as mismatches rather than raised.  Numerical
    re-derivation only runs after the scenario manifest, configuration,
    thresholds, row schemas and JSON value types have been validated.
    """
    problems = _contract_problems(payload)
    if problems:
        return problems
    try:
        thresholds = payload["thresholds"]
        predeclared = {
            "fp64_rtol": FP64_RTOL,
            "ad32_rtol": AD32_RTOL,
            "floor_kappa": FLOOR_KAPPA,
            "fd32_legacy_rtol": FD32_LEGACY_RTOL,
            "injected_defects": list(INJECTED_DEFECTS),
            "required_catch": list(REQUIRED_CATCH),
            "required_miss": list(REQUIRED_MISS),
        }
        for key, value in predeclared.items():
            if not _same_json(thresholds[key], value):
                problems.append(f"threshold {key} differs from the predeclared constant")
        if not _same_json(payload["config"]["fp32_steps"], list(FP32_STEPS)):
            problems.append("fp32 step list differs from the predeclared sweep")
        if not _same_json(payload["config"]["fp64_steps"], list(FP64_STEPS)):
            problems.append("fp64 step list differs from the predeclared sweep")

        for index, direction in enumerate(payload["directions"]):
            try:
                problems.extend(_verify_direction(direction))
            except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
                problems.append(f"directions[{index}]: malformed numerical evidence ({type(exc).__name__}: {exc})")

        expected_summary = summarize(payload["directions"])
        stored_summary = payload["summary"]
        for key, value in expected_summary.items():
            stored = stored_summary[key]
            if isinstance(value, str):
                if not isinstance(stored, str) or stored != value:
                    problems.append(f"summary {key}: {stored!r} != {value!r}")
            elif isinstance(value, int):
                if not _is_int(stored) or stored != value:
                    problems.append(f"summary {key}: {stored!r} != {value!r}")
            elif not _is_number(stored) or not _close(stored, value):
                problems.append(f"summary {key}: {stored!r} != {value!r}")
        if stored_summary["verdict"] != "PASS":
            problems.append(f"summary verdict is not PASS: {stored_summary['verdict']!r}")
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"malformed evidence ({type(exc).__name__}: {exc})")
    return problems


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def markdown_tables(payload: dict) -> str:
    lines = [
        "| direction | param | steps | ad64 | ad32 | fp64 best rel (h) | ad32 vs ad64 | "
        "sigma_f | fd32 best rel (h) | fd32 legacy rel | floor max ratio | G1 | G2 | G3 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for d in payload["directions"]:
        flag = "info" if d["informational"] else ("pass" if d["fp64_gate_pass"] else "FAIL")
        flag2 = "info" if d["informational"] else ("pass" if d["ad32_gate_pass"] else "FAIL")
        flag3 = "info" if d["informational"] else ("pass" if d["floor_gate_pass"] else "FAIL")
        lines.append(
            f"| {d['name']} | {d['param']} | {d['steps']} | {d['ad64']:.9e} | {d['ad32']:.9e} | "
            f"{d['fp64_best_rel']:.3e} ({d['fp64_best_h']:g}) | {d['ad32_rel']:.3e} | "
            f"{d['sigma_f']:.3e} | {d['fd32_best_rel']:.3e} ({d['fd32_best_h']:g}) | "
            f"{d['fd32_legacy']['rel_vs_ad32']:.3e} | {d['floor_max_ratio']:.3f} | "
            f"{flag} | {flag2} | {flag3} |"
        )
    lines.append("")
    lines.append(
        "| direction | delta | perturbed ad32 vs ad64 | AD32 gate flags | "
        "FD32 legacy-step rel | FD32 gate flags | FD32 best-sweep rel |"
    )
    lines.append("|---|---:|---:|---|---:|---|---:|")
    for d in payload["directions"]:
        if d["informational"]:
            continue
        for row in d["injected"]:
            lines.append(
                f"| {d['name']} | {row['delta']:g} | {row['rel_vs_ad64']:.3e} | "
                f"{'yes' if row['ad32_gate_flags'] else 'no'} | {row['fd32_legacy_rel']:.3e} | "
                f"{'yes' if row['fd32_gate_flags'] else 'no'} | {row['fd32_best_rel']:.3e} |"
            )
    summary = payload["summary"]
    lines.append("")
    lines.append(
        f"verdict {summary['verdict']}; gated directions {summary['gated_directions']}; "
        f"G1 {summary['fp64_gate_pass']}/{summary['gated_directions']} "
        f"(max {summary['fp64_best_max_rel']:.3e}); "
        f"G2 {summary['ad32_gate_pass']}/{summary['gated_directions']} "
        f"(max {summary['ad32_max_rel']:.3e}); "
        f"G3 {summary['floor_gate_pass_points']}/{summary['floor_points']} points "
        f"(max ratio {summary['floor_max_ratio']:.3f}); "
        f"measured-only floor {summary['floor_measured_only_pass_points']}/{summary['floor_points']} "
        f"(max ratio {summary['floor_measured_only_max_ratio']:.3f}); "
        f"full floor {summary['floor_full_pass_points']}/{summary['floor_points']} "
        f"(max ratio {summary['floor_full_max_ratio']:.3f}); "
        f"AD32 gate catches {summary['ad32_gate_catches_required']}/{summary['ad32_gate_required_rows']}; "
        f"FD32 gate misses {summary['fd32_gate_misses_required']}/{summary['fd32_gate_required_rows']} "
        f"all directions, {summary['fd32_gate_misses_calibrated']}/{summary['fd32_gate_calibrated_rows']} "
        f"calibrated ({summary['fd32_gate_saturated_directions']} saturated), "
        f"{summary['fd32_gate_best_sweep_misses_required']}/{summary['fd32_gate_required_rows']} "
        f"best-over-sweep; "
        f"FD32 gate flags the 3e-2 defect "
        f"{summary['fd32_gate_flags_large_defect']}/{summary['fd32_gate_large_defect_rows']}"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/theme_adapp_1229_1738_40/results.json"),
        help="JSON output path",
    )
    parser.add_argument("--markdown", type=Path, help="optional Markdown table output path")
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--verify", type=Path, help="re-derive an existing JSON and exit")
    args = parser.parse_args()

    if args.verify is not None:
        payload = json.loads(args.verify.read_text(encoding="utf-8"))
        problems = verify(payload)
        for problem in problems[:40]:
            print(problem)
        print(f"verify: {len(problems)} mismatches")
        raise SystemExit(1 if problems else 0)

    payload = run_harness(threads=args.threads)
    problems = verify(payload)
    payload["verify_mismatches"] = problems
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown_tables(payload), encoding="utf-8")
    print(markdown_tables(payload))
    print(f"verify: {len(problems)} mismatches")
    if problems or payload["summary"]["verdict"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
