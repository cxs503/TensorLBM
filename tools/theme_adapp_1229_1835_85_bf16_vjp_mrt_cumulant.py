#!/usr/bin/env python3
"""BF16-backward error bounds for BGK, MRT, and cumulant D3Q19 AD chains.

The forward pass is always the exact FP64 solver chain.  Two backward
references are compared with FP64 AD:

* matrix-product VJPs quantize both operands to one, two, or three BF16 terms
  and accumulate in FP64 or FP32;
* non-matrix operators quantize each intermediate gradient tensor to one, two,
  or three BF16 terms, with an FP32 storage control.

The second mechanism is required by the D3Q19 cumulant collision, whose
production implementation is an elementwise/reduction chain rather than a
matrix product.  It is a numerical reference on a CPU runner, not a hardware
throughput or hardware-rounding claim.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import weakref
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable
from torch.overrides import TorchFunctionMode

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SCHEMA = "tensorlbm.ad.bf16_vjp_mrt_cumulant/v1"
TASK_KEY = "theme_adapp_1229_1835_85"
SEED = 20261229
DTYPE = torch.float64
BF16_EPS = 2.0**-8
SINGLE_BOUND = 2.0 * BF16_EPS + BF16_EPS**2
SPLIT_BOUND = 2.0 * BF16_EPS**2 + BF16_EPS**4
TRIPLE_BOUND = 2.0 * BF16_EPS**3 + BF16_EPS**6
ROLLOUT_GRADIENT_LIMIT = 5.0e-3
ACCUMULATION_DELTA_LIMIT = 1.0e-5
MATRIX_ACCUMULATION_DELTA_LIMIT = 1.0e-6
SINGLE_CONTROL_LIMIT = 5.0e-2
REVIEW_STATUS = "pending_independent_review"

VARIANTS = (
    "reference",
    "single_bf16_fp64",
    "single_bf16_fp32",
    "split_bf16_fp64",
    "split_bf16_fp32",
    "triple_bf16_fp64",
    "triple_bf16_fp32",
    "split_gemm_only_fp64",
    "triple_gemm_only_fp64",
)


@dataclass(frozen=True)
class Scenario:
    name: str
    collision: str
    solid: str = "none"
    closures: bool = False
    steps: int = 40
    grid: tuple[int, int, int] = (6, 6, 6)

    def __post_init__(self) -> None:
        if self.collision not in ("bgk", "mrt", "cumulant"):
            raise ValueError(f"unknown collision: {self.collision}")
        if self.solid not in ("none", "weight"):
            raise ValueError(f"unknown solid mode: {self.solid}")
        if self.steps < 1 or any(n < 3 for n in self.grid):
            raise ValueError("scenario requires positive steps and grid dimensions >= 3")

    @property
    def kinds(self) -> tuple[str, ...]:
        kinds = ["state", "tau"]
        if self.collision != "bgk":
            kinds.extend(("rate1", "rate2"))
        if self.solid == "weight":
            kinds.append("weight")
        if self.closures:
            kinds.append("inlet")
        return tuple(kinds)


def _scenarios(steps: int, grid: tuple[int, int, int]) -> tuple[Scenario, ...]:
    rows = []
    for collision in ("bgk", "mrt", "cumulant"):
        rows.extend(
            (
                Scenario(f"{collision}_periodic", collision, steps=steps, grid=grid),
                Scenario(f"{collision}_soft_weight", collision, solid="weight", steps=steps, grid=grid),
                Scenario(f"{collision}_closures", collision, closures=True, steps=steps, grid=grid),
            )
        )
    return tuple(rows)


SCENARIOS = _scenarios(40, (6, 6, 6))


@dataclass(frozen=True)
class ProblemData:
    state: torch.Tensor
    probe: torch.Tensor
    weight: torch.Tensor


@functools.lru_cache(maxsize=16)
def _problem_data(grid: tuple[int, int, int], seed: int) -> ProblemData:
    generator = torch.Generator().manual_seed(seed)
    nz, ny, nx = grid
    rho = torch.ones(grid, dtype=DTYPE)
    ux = torch.full(grid, 0.02, dtype=DTYPE)
    zero = torch.zeros(grid, dtype=DTYPE)
    noise = 1.0e-4 * torch.randn((19,) + grid, generator=generator, dtype=DTYPE)
    state = equilibrium3d(rho, ux, zero, zero) + noise
    probe = torch.randn((19,) + grid, generator=generator, dtype=DTYPE)
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, dtype=DTYPE),
        torch.arange(ny, dtype=DTYPE),
        torch.arange(nx, dtype=DTYPE),
        indexing="ij",
    )
    center = tuple((n - 1.0) / 2.0 for n in grid)
    phase = (xx - center[2]) + 0.7 * (yy - center[1]) + 0.3 * (zz - center[0])
    weight = 0.5 + 0.2 * torch.tanh(phase)
    return ProblemData(state=state, probe=probe, weight=weight)


def _quantize_bf16(x: torch.Tensor, terms: int) -> torch.Tensor:
    if terms < 1:
        raise ValueError("terms must be >= 1")
    total = x.to(torch.bfloat16).to(torch.float64)
    residual = x - total
    for _ in range(terms - 1):
        part = residual.to(torch.bfloat16).to(torch.float64)
        total = total + part
        residual = residual - part
    return total


def _store_gradient(g: torch.Tensor, terms: int, accumulation: str) -> torch.Tensor:
    value = _quantize_bf16(g, terms)
    if accumulation == "fp32":
        value = value.to(torch.float32).to(torch.float64)
    elif accumulation != "fp64":
        raise ValueError("accumulation must be 'fp64' or 'fp32'")
    return value


def _product(a: torch.Tensor, b: torch.Tensor, accumulation: str) -> torch.Tensor:
    if accumulation == "fp64":
        return torch.mm(a, b)
    if accumulation == "fp32":
        return torch.mm(a.float(), b.float()).to(torch.float64)
    raise ValueError("accumulation must be 'fp64' or 'fp32'")


class _QuantizedMM(torch.autograd.Function):
    """Exact FP64 forward with BF16-quantized VJPs for both operands."""

    @staticmethod
    def forward(ctx, a, x, accumulation, terms):  # type: ignore[override]
        ctx.save_for_backward(a, x)
        ctx.accumulation = accumulation
        ctx.terms = terms
        return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):  # type: ignore[override]
        a, x = ctx.saved_tensors
        qa = _quantize_bf16(a, ctx.terms)
        qg = _quantize_bf16(g, ctx.terms)
        qx = _quantize_bf16(x, ctx.terms)
        da = _product(qg, qx.t().contiguous(), ctx.accumulation)
        dx = _product(qa.t().contiguous(), qg, ctx.accumulation)
        return da, dx, None, None


def _quantized_mm(
    a: torch.Tensor,
    x: torch.Tensor,
    *,
    accumulation: str,
    terms: int,
) -> torch.Tensor:
    if accumulation not in ("fp64", "fp32"):
        raise ValueError("accumulation must be 'fp64' or 'fp32'")
    if terms < 1:
        raise ValueError("terms must be >= 1")
    if a.dtype != DTYPE or x.dtype != DTYPE:
        raise ValueError("the quantized VJP reference requires FP64 operands")
    if a.ndim != 2 or x.ndim != 2 or a.shape[1] != x.shape[0]:
        raise ValueError("expected compatible 2-D matrix operands")
    return _QuantizedMM.apply(a, x, accumulation, terms)


class _BF16BackwardMode(TorchFunctionMode):
    """Quantize matrix VJPs and non-matrix intermediate gradients."""

    def __init__(self, *, accumulation: str, terms: int, quantize_non_matmul: bool = True) -> None:
        if accumulation not in ("fp64", "fp32"):
            raise ValueError("accumulation must be 'fp64' or 'fp32'")
        if terms < 1:
            raise ValueError("terms must be >= 1")
        self.accumulation = accumulation
        self.terms = terms
        self.quantize_non_matmul = quantize_non_matmul
        self.matmul_calls = 0
        self.hook_calls = 0
        self._hooked_refs: dict[int, weakref.ref] = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        is_matmul = func.__name__ in ("matmul", "mm")
        if (
            is_matmul
            and len(args) >= 2
            and isinstance(args[0], torch.Tensor)
            and isinstance(args[1], torch.Tensor)
            and args[0].dtype == DTYPE
            and args[1].dtype == DTYPE
            and args[0].ndim == 2
            and args[1].ndim == 2
            and not kwargs
        ):
            self.matmul_calls += 1
            with torch._C.DisableTorchFunction():
                return _quantized_mm(
                    args[0], args[1], accumulation=self.accumulation, terms=self.terms
                )

        out = func(*args, **kwargs)
        if not self.quantize_non_matmul or not torch.is_grad_enabled():
            return out

        def hook(g: torch.Tensor) -> torch.Tensor:
            self.hook_calls += 1
            return _store_gradient(g, self.terms, self.accumulation)

        def register(value) -> None:
            if isinstance(value, torch.Tensor):
                if value.requires_grad and not value.is_leaf:
                    key = id(value)
                    previous = self._hooked_refs.get(key)
                    if previous is None or previous() is not value:
                        value.register_hook(hook)
                        self._hooked_refs[key] = weakref.ref(value)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    register(item)
            elif isinstance(value, dict):
                for item in value.values():
                    register(item)

        register(out)
        return out


def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = float(torch.linalg.vector_norm(reference))
    numerator = float(torch.linalg.vector_norm(actual - reference))
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _normalized_error(actual: torch.Tensor, reference: torch.Tensor, scale: float) -> float:
    numerator = float(torch.linalg.vector_norm(actual - reference))
    if scale == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / scale


def _make_leaves(scenario: Scenario) -> dict[str, torch.Tensor]:
    data = _problem_data(scenario.grid, SEED)
    leaves: dict[str, torch.Tensor] = {}
    for kind in scenario.kinds:
        if kind == "state":
            value = data.state.detach().clone()
        elif kind == "tau":
            value = torch.tensor(0.8, dtype=DTYPE)
        elif kind == "rate1":
            value = torch.tensor(1.19 if scenario.collision == "mrt" else 1.0, dtype=DTYPE)
        elif kind == "rate2":
            value = torch.tensor(1.4 if scenario.collision == "mrt" else 1.2, dtype=DTYPE)
        elif kind == "weight":
            value = data.weight.detach().clone()
        elif kind == "inlet":
            value = torch.tensor(0.03, dtype=DTYPE)
        else:  # pragma: no cover - Scenario.kinds is the contract
            raise ValueError(f"unknown parameter kind: {kind}")
        leaves[kind] = value.requires_grad_(True)
    return leaves


def _run_variant(scenario: Scenario, variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    leaves = _make_leaves(scenario)
    mode = None
    if variant != "reference":
        accumulation = "fp32" if variant.endswith("fp32") else "fp64"
        terms = 3 if variant.startswith("triple") else (2 if variant.startswith("split") else 1)
        mode = _BF16BackwardMode(
            accumulation=accumulation,
            terms=terms,
            quantize_non_matmul="gemm_only" not in variant,
        )

    initial = leaves["state"].detach()
    mass0 = initial.sum()
    momentum0 = torch.einsum("qc,qijk->c", C.to(DTYPE), initial)
    max_mass_drift = 0.0
    max_momentum_drift = 0.0
    state = leaves["state"]
    outlet_prev = None
    kwargs = {"collision": scenario.collision, "form": "split"}
    if scenario.collision == "mrt":
        kwargs["collision_rates"] = {"s_e": leaves["rate1"], "s_eps": leaves["rate2"]}
    elif scenario.collision == "cumulant":
        kwargs["collision_rates"] = {"omega_b": leaves["rate1"], "omega_even": leaves["rate2"]}
    if scenario.solid == "weight":
        kwargs["weight"] = leaves["weight"]
    if scenario.closures:
        kwargs["inlet"] = InletSpec(ux=leaves["inlet"], method="equilibrium")
        kwargs["outlet"] = OutletSpec(method="convective")
        kwargs["walls"] = WallSpec(method="free-slip")

    with contextlib.nullcontext() if mode is None else mode:
        for _ in range(scenario.steps):
            state, probe = differentiable_step_gemm(
                state,
                leaves["tau"],
                return_probe=True,
                outlet_prev=outlet_prev,
                **kwargs,
            )
            if scenario.closures:
                outlet_prev = probe[..., -1:]
            with torch.no_grad():
                mass = state.sum()
                momentum = torch.einsum("qc,qijk->c", C.to(DTYPE), state)
                max_mass_drift = max(max_mass_drift, abs(float(mass - mass0)))
                max_momentum_drift = max(
                    max_momentum_drift,
                    float(torch.linalg.vector_norm(momentum - momentum0)),
                )

    probe = _problem_data(scenario.grid, SEED).probe
    loss = (state * probe).sum() + 1.0e-3 * state.square().mean()
    ordered = [leaves[kind] for kind in scenario.kinds]
    grads = torch.autograd.grad(loss, ordered)
    diagnostics = {
        "loss": float(loss.detach()),
        "loss_finite": bool(torch.isfinite(loss.detach())),
        "final_finite": bool(torch.isfinite(state.detach()).all()),
        "grads_finite": bool(all(torch.isfinite(g).all() for g in grads)),
        "mass_abs_drift": max_mass_drift,
        "momentum_abs_drift": max_momentum_drift,
        "matmul_calls": 0 if mode is None else mode.matmul_calls,
        "gradient_hook_calls": 0 if mode is None else mode.hook_calls,
    }
    return {
        "loss": loss.detach(),
        "state": state.detach(),
        "grads": {kind: grad.detach() for kind, grad in zip(scenario.kinds, grads, strict=True)},
        "diagnostics": diagnostics,
    }


def _variant_metrics(value: torch.Tensor, reference: torch.Tensor) -> dict:
    return {
        "relative_l2": _relative_l2(value, reference),
        "finite": bool(torch.isfinite(value).all()),
    }


def evaluate_scenario(scenario: Scenario) -> dict:
    runs = {variant: _run_variant(scenario, variant) for variant in VARIANTS}
    reference = runs["reference"]
    losses_equal = all(torch.equal(reference["loss"], run["loss"]) for run in runs.values())
    states_equal = all(torch.equal(reference["state"], run["state"]) for run in runs.values())
    directions = {}
    for kind in scenario.kinds:
        ref_grad = reference["grads"][kind]
        single_fp64 = runs["single_bf16_fp64"]["grads"][kind]
        single_fp32 = runs["single_bf16_fp32"]["grads"][kind]
        split_fp64 = runs["split_bf16_fp64"]["grads"][kind]
        split_fp32 = runs["split_bf16_fp32"]["grads"][kind]
        triple_fp64 = runs["triple_bf16_fp64"]["grads"][kind]
        triple_fp32 = runs["triple_bf16_fp32"]["grads"][kind]
        split_gemm_only = runs["split_gemm_only_fp64"]["grads"][kind]
        triple_gemm_only = runs["triple_gemm_only_fp64"]["grads"][kind]
        single_rel = _relative_l2(single_fp64, ref_grad)
        split_rel = _relative_l2(split_fp64, ref_grad)
        split_fp32_rel = _relative_l2(split_fp32, ref_grad)
        split_accum_rel = _relative_l2(split_fp32, split_fp64)
        single_accum_rel = _relative_l2(single_fp32, single_fp64)
        triple_rel = _relative_l2(triple_fp64, ref_grad)
        triple_fp32_rel = _relative_l2(triple_fp32, ref_grad)
        triple_accum_rel = _relative_l2(triple_fp32, triple_fp64)
        split_gemm_only_rel = _relative_l2(split_gemm_only, ref_grad)
        triple_gemm_only_rel = _relative_l2(triple_gemm_only, ref_grad)
        finite = all(
            bool(torch.isfinite(run["grads"][kind]).all())
            for run in runs.values()
        )
        direction_pass = bool(
            finite
            and split_rel <= ROLLOUT_GRADIENT_LIMIT
            and split_fp32_rel <= ROLLOUT_GRADIENT_LIMIT
            and split_accum_rel <= ACCUMULATION_DELTA_LIMIT
        )
        directions[kind] = {
            "single_bf16_fp64_relative_l2": single_rel,
            "single_bf16_fp32_relative_l2": _relative_l2(single_fp32, ref_grad),
            "split_bf16_fp64_relative_l2": split_rel,
            "split_bf16_fp32_relative_l2": split_fp32_rel,
            "single_fp32_vs_fp64_accum_relative_l2": single_accum_rel,
            "split_fp32_vs_fp64_accum_relative_l2": split_accum_rel,
            "triple_bf16_fp64_relative_l2": triple_rel,
            "triple_bf16_fp32_relative_l2": triple_fp32_rel,
            "triple_fp32_vs_fp64_accum_relative_l2": triple_accum_rel,
            "triple_bf16_within_limit": bool(
                triple_rel <= ROLLOUT_GRADIENT_LIMIT
                and triple_fp32_rel <= ROLLOUT_GRADIENT_LIMIT
                and triple_accum_rel <= ACCUMULATION_DELTA_LIMIT
            ),
            "split_gemm_only_relative_l2": split_gemm_only_rel,
            "triple_gemm_only_relative_l2": triple_gemm_only_rel,
            "split_gemm_only_within_limit": bool(split_gemm_only_rel <= ROLLOUT_GRADIENT_LIMIT),
            "triple_gemm_only_within_limit": bool(triple_gemm_only_rel <= ROLLOUT_GRADIENT_LIMIT),
            "single_bf16_within_control_limit": bool(single_rel <= SINGLE_CONTROL_LIMIT),
            "finite": finite,
            "pass": direction_pass,
        }
    diagnostics = {variant: run["diagnostics"] for variant, run in runs.items()}
    row_pass = bool(
        losses_equal
        and states_equal
        and all(item["pass"] for item in directions.values())
        and all(
            item["loss_finite"] and item["final_finite"] and item["grads_finite"]
            for item in diagnostics.values()
        )
    )
    return {
        "scenario": scenario.name,
        "collision": scenario.collision,
        "solid": scenario.solid,
        "closures": scenario.closures,
        "steps": scenario.steps,
        "grid": list(scenario.grid),
        "loss_bitwise_equal": bool(losses_equal),
        "final_state_bitwise_equal": bool(states_equal),
        "directions": directions,
        "diagnostics": diagnostics,
        "pass": row_pass,
    }


def run_matrix_probe(n: int = 216) -> dict:
    cases = (
        ("bgk_moment_P", (4, 19)),
        ("bgk_packed_M", (19, 29)),
        ("mrt_relaxation", (19, 19)),
    )
    rows = []
    for index, (name, shape) in enumerate(cases):
        generator = torch.Generator().manual_seed(SEED + 101 + index)
        a0 = torch.randn(shape, generator=generator, dtype=DTYPE)
        x0 = torch.randn((shape[1], n), generator=generator, dtype=DTYPE)
        g = torch.randn((shape[0], n), generator=generator, dtype=DTYPE)
        a = a0.clone().requires_grad_()
        x = x0.clone().requires_grad_()
        y_ref = torch.mm(a, x)
        da_ref, dx_ref = torch.autograd.grad(y_ref, (a, x), g)
        variants = {}
        variant_grads = {}
        for key, accumulation, terms, bound in (
            ("single_bf16_fp64", "fp64", 1, SINGLE_BOUND),
            ("single_bf16_fp32", "fp32", 1, SINGLE_BOUND),
            ("split_bf16_fp64", "fp64", 2, SPLIT_BOUND),
            ("split_bf16_fp32", "fp32", 2, SPLIT_BOUND),
            ("triple_bf16_fp64", "fp64", 3, TRIPLE_BOUND),
            ("triple_bf16_fp32", "fp32", 3, TRIPLE_BOUND),
        ):
            a = a0.clone().requires_grad_()
            x = x0.clone().requires_grad_()
            y = _quantized_mm(a, x, accumulation=accumulation, terms=terms)
            da, dx = torch.autograd.grad(y, (a, x), g)
            variant_grads[key] = (da, dx)
            da_error = _normalized_error(da, da_ref, float(torch.linalg.vector_norm(g) * torch.linalg.vector_norm(x0)))
            dx_error = _normalized_error(dx, dx_ref, float(torch.linalg.vector_norm(a0) * torch.linalg.vector_norm(g)))
            variants[key] = {
                "forward_bitwise_equal": bool(torch.equal(y, y_ref)),
                "da_normalized_error": da_error,
                "dx_normalized_error": dx_error,
                "normalized_bound": bound,
                "within_bound": bool(da_error <= bound and dx_error <= bound),
                "finite": bool(torch.isfinite(da).all() and torch.isfinite(dx).all()),
            }
        single_da32, single_dx32 = variant_grads["single_bf16_fp32"]
        single_da64, single_dx64 = variant_grads["single_bf16_fp64"]
        split_da32, split_dx32 = variant_grads["split_bf16_fp32"]
        split_da64, split_dx64 = variant_grads["split_bf16_fp64"]
        triple_da32, triple_dx32 = variant_grads["triple_bf16_fp32"]
        triple_da64, triple_dx64 = variant_grads["triple_bf16_fp64"]
        single_accum = max(
            _normalized_error(single_da32, single_da64, float(torch.linalg.vector_norm(g) * torch.linalg.vector_norm(x0))),
            _normalized_error(single_dx32, single_dx64, float(torch.linalg.vector_norm(a0) * torch.linalg.vector_norm(g))),
        )
        split_accum = max(
            _normalized_error(split_da32, split_da64, float(torch.linalg.vector_norm(g) * torch.linalg.vector_norm(x0))),
            _normalized_error(split_dx32, split_dx64, float(torch.linalg.vector_norm(a0) * torch.linalg.vector_norm(g))),
        )
        triple_accum = max(
            _normalized_error(triple_da32, triple_da64, float(torch.linalg.vector_norm(g) * torch.linalg.vector_norm(x0))),
            _normalized_error(triple_dx32, triple_dx64, float(torch.linalg.vector_norm(a0) * torch.linalg.vector_norm(g))),
        )
        rows.append(
            {
                "name": name,
                "a_shape": list(shape),
                "x_shape": [shape[1], n],
                "variants": variants,
                "single_accumulation_delta_normalized_upper": single_accum,
                "split_accumulation_delta_normalized_upper": split_accum,
                "triple_accumulation_delta_normalized_upper": triple_accum,
                "pass": bool(
                    all(item["forward_bitwise_equal"] and item["within_bound"] and item["finite"] for item in variants.values())
                    and single_accum <= MATRIX_ACCUMULATION_DELTA_LIMIT
                    and split_accum <= MATRIX_ACCUMULATION_DELTA_LIMIT
                    and triple_accum <= MATRIX_ACCUMULATION_DELTA_LIMIT
                ),
            }
        )
    return {"n": n, "cases": rows, "pass": all(row["pass"] for row in rows)}


def run_operator_probe() -> dict:
    generator = torch.Generator().manual_seed(SEED + 909)
    exponents = torch.empty(4096, dtype=DTYPE).uniform_(-12.0, 12.0, generator=generator)
    values = torch.pow(2.0, exponents) * torch.randn(4096, generator=generator, dtype=DTYPE)
    scale = float(torch.linalg.vector_norm(values))
    rows = {}
    for terms, bound in ((1, BF16_EPS), (2, BF16_EPS**2), (3, BF16_EPS**3)):
        quantized = _store_gradient(values, terms, "fp64")
        error = float(torch.linalg.vector_norm(quantized - values)) / scale
        fp32_roundtrip = _store_gradient(values, terms, "fp32")
        roundtrip_delta = float(torch.linalg.vector_norm(fp32_roundtrip - quantized)) / scale
        rows[f"terms_{terms}"] = {
            "normalized_error": error,
            "normalized_bound": bound,
            "within_bound": bool(error <= bound * (1.0 + 1.0e-12)),
            "fp32_roundtrip_relative_l2": roundtrip_delta,
            "fp32_roundtrip_within_limit": bool(roundtrip_delta <= ACCUMULATION_DELTA_LIMIT),
        }
    return {
        "samples": int(values.numel()),
        "rows": rows,
        "pass": bool(
            all(row["within_bound"] and row["fp32_roundtrip_within_limit"] for row in rows.values())
        ),
    }


def _expected_directions(scenario: Scenario) -> tuple[str, ...]:
    return scenario.kinds


def verify_payload(payload: dict) -> dict:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    if payload.get("task_key") != TASK_KEY:
        raise ValueError("unexpected task key")
    config = payload.get("config", {})
    expected_config = {
        "shape": [6, 6, 6],
        "steps": 40,
        "seed": SEED,
        "dtype": "float64",
        "rollout_gradient_limit": ROLLOUT_GRADIENT_LIMIT,
        "accumulation_delta_limit": ACCUMULATION_DELTA_LIMIT,
        "matrix_accumulation_delta_limit": MATRIX_ACCUMULATION_DELTA_LIMIT,
        "single_control_limit": SINGLE_CONTROL_LIMIT,
    }
    if config != expected_config:
        raise ValueError("thresholds or configuration do not match")

    matrix = payload.get("matrix", {})
    if matrix.get("pass") is not True or [row.get("name") for row in matrix.get("cases", [])] != [
        "bgk_moment_P",
        "bgk_packed_M",
        "mrt_relaxation",
    ]:
        raise ValueError("matrix coverage or verdict mismatch")
    for row in matrix["cases"]:
        if row.get("pass") is not True:
            raise ValueError("matrix row verdict mismatch")
        expected_bounds = {
            "single_bf16_fp64": SINGLE_BOUND,
            "single_bf16_fp32": SINGLE_BOUND,
            "split_bf16_fp64": SPLIT_BOUND,
            "split_bf16_fp32": SPLIT_BOUND,
            "triple_bf16_fp64": TRIPLE_BOUND,
            "triple_bf16_fp32": TRIPLE_BOUND,
        }
        if set(row["variants"]) != set(expected_bounds):
            raise ValueError("matrix variant coverage mismatch")
        for key, item in row["variants"].items():
            if item["normalized_bound"] != expected_bounds[key]:
                raise ValueError("matrix bound does not match")
            if not item["within_bound"] or not item["finite"] or not item["forward_bitwise_equal"]:
                raise ValueError("matrix metric exceeds bound")
        if row["single_accumulation_delta_normalized_upper"] > MATRIX_ACCUMULATION_DELTA_LIMIT:
            raise ValueError("matrix accumulation delta exceeds limit")
        if row["split_accumulation_delta_normalized_upper"] > MATRIX_ACCUMULATION_DELTA_LIMIT:
            raise ValueError("matrix accumulation delta exceeds limit")
        if row["triple_accumulation_delta_normalized_upper"] > MATRIX_ACCUMULATION_DELTA_LIMIT:
            raise ValueError("matrix accumulation delta exceeds limit")

    operator = payload.get("operator", {})
    if operator.get("pass") is not True:
        raise ValueError("operator verdict mismatch")
    expected_operator_bounds = {"terms_1": BF16_EPS, "terms_2": BF16_EPS**2, "terms_3": BF16_EPS**3}
    if set(operator["rows"]) != set(expected_operator_bounds):
        raise ValueError("operator coverage mismatch")
    for key, row in operator["rows"].items():
        if row["normalized_bound"] != expected_operator_bounds[key]:
            raise ValueError("operator bound does not match")
        if not row["within_bound"] or not row["fp32_roundtrip_within_limit"]:
            raise ValueError("operator metric exceeds bound")
        if row["fp32_roundtrip_relative_l2"] > ACCUMULATION_DELTA_LIMIT:
            raise ValueError("operator accumulation delta exceeds limit")

    rollout = payload.get("rollout", {})
    rows = rollout.get("rows", [])
    if [row.get("scenario") for row in rows] != [scenario.name for scenario in SCENARIOS]:
        raise ValueError("row coverage or order")
    direction_count = 0
    for row, scenario in zip(rows, SCENARIOS, strict=True):
        if not row["loss_bitwise_equal"] or not row["final_state_bitwise_equal"]:
            raise ValueError("rollout forward mismatch")
        if set(row.get("directions", {})) != set(_expected_directions(scenario)):
            raise ValueError("direction coverage mismatch")
        diagnostics = row.get("diagnostics", {})
        if set(diagnostics) != set(VARIANTS):
            raise ValueError("diagnostic coverage mismatch")
        diagnostics_finite = all(
            item["loss_finite"] and item["final_finite"] and item["grads_finite"]
            for item in diagnostics.values()
        )
        if not diagnostics_finite:
            raise ValueError("nonfinite rollout diagnostic")
        row_expected = diagnostics_finite
        for item in row["directions"].values():
            direction_count += 1
            expected_direction = bool(
                item["finite"]
                and item["split_bf16_fp64_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
                and item["split_bf16_fp32_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
                and item["split_fp32_vs_fp64_accum_relative_l2"] <= ACCUMULATION_DELTA_LIMIT
            )
            if item["pass"] != expected_direction:
                raise ValueError("rollout direction verdict mismatch")
            row_expected = row_expected and expected_direction
            triple_expected = bool(
                item["triple_bf16_fp64_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
                and item["triple_bf16_fp32_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
                and item["triple_fp32_vs_fp64_accum_relative_l2"] <= ACCUMULATION_DELTA_LIMIT
            )
            if item["triple_bf16_within_limit"] != triple_expected:
                raise ValueError("triple-BF16 verdict mismatch")
            if item["split_gemm_only_within_limit"] != bool(
                item["split_gemm_only_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
            ):
                raise ValueError("GEMM-only split verdict mismatch")
            if item["triple_gemm_only_within_limit"] != bool(
                item["triple_gemm_only_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
            ):
                raise ValueError("GEMM-only triple verdict mismatch")
        if row["pass"] != row_expected:
            raise ValueError("rollout row verdict mismatch")

    passed_scenarios = sum(row["pass"] for row in rows)
    passed_directions = sum(item["pass"] for row in rows for item in row["directions"].values())
    triple_passed = sum(
        item["triple_bf16_within_limit"] for row in rows for item in row["directions"].values()
    )
    split_gemm_passed = sum(
        item["split_gemm_only_within_limit"] for row in rows for item in row["directions"].values()
    )
    triple_gemm_passed = sum(
        item["triple_gemm_only_within_limit"] for row in rows for item in row["directions"].values()
    )
    expected_summary = {
        "scenarios": len(SCENARIOS),
        "directions": direction_count,
        "passed_scenarios": passed_scenarios,
        "failed_scenarios": len(SCENARIOS) - passed_scenarios,
        "passed_directions": passed_directions,
        "failed_directions": direction_count - passed_directions,
        "triple_passed_directions": triple_passed,
        "triple_failed_directions": direction_count - triple_passed,
        "split_gemm_only_passed_directions": split_gemm_passed,
        "triple_gemm_only_passed_directions": triple_gemm_passed,
    }
    if payload.get("summary") != expected_summary:
        raise ValueError("summary does not match")
    verdict = payload.get("verdict", {})
    expected_verdict = bool(
        matrix["pass"] and operator["pass"] and passed_scenarios == len(SCENARIOS)
    )
    if verdict.get("pass") is not expected_verdict or verdict.get("review_status") != REVIEW_STATUS:
        raise ValueError("verdict does not match")
    return expected_summary


def run_probe(steps: int = 40, grid: tuple[int, int, int] = (6, 6, 6)) -> dict:
    scenarios = _scenarios(steps, grid)
    matrix = run_matrix_probe(n=math.prod(grid))
    operator = run_operator_probe()
    rows = [evaluate_scenario(scenario) for scenario in scenarios]
    direction_count = sum(len(row["directions"]) for row in rows)
    passed_scenarios = sum(row["pass"] for row in rows)
    passed_directions = sum(
        item["pass"] for row in rows for item in row["directions"].values()
    )
    triple_passed = sum(
        item["triple_bf16_within_limit"] for row in rows for item in row["directions"].values()
    )
    split_gemm_passed = sum(
        item["split_gemm_only_within_limit"] for row in rows for item in row["directions"].values()
    )
    triple_gemm_passed = sum(
        item["triple_gemm_only_within_limit"] for row in rows for item in row["directions"].values()
    )
    summary = {
        "scenarios": len(rows),
        "directions": direction_count,
        "passed_scenarios": passed_scenarios,
        "failed_scenarios": len(rows) - passed_scenarios,
        "passed_directions": passed_directions,
        "failed_directions": direction_count - passed_directions,
        "triple_passed_directions": triple_passed,
        "triple_failed_directions": direction_count - triple_passed,
        "split_gemm_only_passed_directions": split_gemm_passed,
        "triple_gemm_only_passed_directions": triple_gemm_passed,
    }
    all_pass = bool(matrix["pass"] and operator["pass"] and passed_scenarios == len(rows))
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "shape": list(grid),
            "steps": steps,
            "seed": SEED,
            "dtype": "float64",
            "rollout_gradient_limit": ROLLOUT_GRADIENT_LIMIT,
            "accumulation_delta_limit": ACCUMULATION_DELTA_LIMIT,
            "matrix_accumulation_delta_limit": MATRIX_ACCUMULATION_DELTA_LIMIT,
            "single_control_limit": SINGLE_CONTROL_LIMIT,
        },
        "matrix": matrix,
        "operator": operator,
        "rollout": {"rows": rows},
        "summary": summary,
        "verdict": {"pass": all_pass, "review_status": REVIEW_STATUS},
    }


def render_markdown(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        "# BF16 backward bounds for MRT/cumulant and boundary closures",
        "",
        "## Scope",
        "",
        "The forward chain is exact FP64. Matrix-product VJPs use one or two BF16",
        "operand terms with FP64/FP32 accumulation. Non-matrix operators quantize",
        "intermediate gradient tensors; this is required for the elementwise D3Q19",
        "cumulant chain. All cases use deterministic synthetic solver-local states.",
        "",
        "## Predeclared gates",
        "",
        f"- split-BF16 rollout gradient relative L2: `<= {ROLLOUT_GRADIENT_LIMIT}`;",
        f"- FP32/FP64 accumulation relative L2: `<= {ACCUMULATION_DELTA_LIMIT}`;",
        f"- single-BF16 matrix normalized bound: `{SINGLE_BOUND:.12g}`;",
        f"- split-BF16 matrix normalized bound: `{SPLIT_BOUND:.12g}`;",
        f"- triple-BF16 matrix normalized bound: `{TRIPLE_BOUND:.12g}`.",
        "",
        "## Matrix and operator bounds",
        "",
        "| case | single max normalized | split max normalized | accumulation upper | pass |",
        "|---|---:|---:|---:|:---:|",
    ]
    for row in payload["matrix"]["cases"]:
        single = max(
            row["variants"]["single_bf16_fp64"]["da_normalized_error"],
            row["variants"]["single_bf16_fp64"]["dx_normalized_error"],
        )
        split = max(
            row["variants"]["split_bf16_fp64"]["da_normalized_error"],
            row["variants"]["split_bf16_fp64"]["dx_normalized_error"],
        )
        accum = row["split_accumulation_delta_normalized_upper"]
        lines.append(f"| {row['name']} | {single:.6e} | {split:.6e} | {accum:.6e} | {row['pass']} |")
    lines.extend(
        [
            "",
            "The cumulant operator probe checks the per-tensor BF16 quantization bound",
            "and the FP32 round-trip error of one/two BF16 terms.",
            "",
            "## Rollout results",
            "",
            f"Scenarios: {summary['scenarios']}; passed: {summary['passed_scenarios']}; "
            f"failed: {summary['failed_scenarios']}. Directions: {summary['directions']}; "
            f"passed: {summary['passed_directions']}; failed: {summary['failed_directions']}. "
            f"Triple-BF16 directions within limit: {summary['triple_passed_directions']}/{summary['directions']}. "
            f"GEMM-only split within limit: {summary['split_gemm_only_passed_directions']}/"
            f"{summary['directions']}; triple: {summary['triple_gemm_only_passed_directions']}/"
            f"{summary['directions']}.",
            "",
            "| scenario | direction | split all-op | triple all-op | split GEMM-only | triple GEMM-only | pass |",
            "|---|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in payload["rollout"]["rows"]:
        for kind, item in row["directions"].items():
            lines.append(
                f"| {row['scenario']} | {kind} | {item['split_bf16_fp64_relative_l2']:.6e} | "
                f"{item['triple_bf16_fp64_relative_l2']:.6e} | {item['split_gemm_only_relative_l2']:.6e} | "
                f"{item['triple_gemm_only_relative_l2']:.6e} | {item['pass']} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "A pass establishes numerical consistency for the declared small cases only.",
            "It does not validate a physical flow, grid convergence, or production-scale",
            "stability. The BF16 operations are emulated references, not hardware kernels.",
            "The cumulant chain has no matrix-product accumulation; its FP32/FP64 control",
            "therefore measures gradient-tensor storage, not dot-product accumulation.",
            "",
            "Review status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--shape", type=int, nargs=3, default=(6, 6, 6), metavar=("NZ", "NY", "NX"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        payload = json.loads(args.verify.read_text(encoding="utf-8"))
        print(json.dumps(verify_payload(payload), sort_keys=True))
        return 0
    torch.set_num_threads(1)
    payload = run_probe(steps=args.steps, grid=tuple(args.shape))
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"], "verdict": payload["verdict"]}, sort_keys=True))
    return 0 if payload["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
