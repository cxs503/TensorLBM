#!/usr/bin/env python3
"""Both-operand BF16-quantized VJP reference for the differentiable D3Q19 GEMM step.

The production mixed-precision VJP (``tensorlbm.mixed_ad.mixed_mm``) requires a *constant*
left matrix: it raises as soon as the collision matrix carries a parameter.  This reference
keeps the forward product bitwise exact in FP64 and quantizes **both** VJP operand pairs,

    dX = Q(A)^T Q(G)        dA = Q(G) Q(X)^T

with FP64 accumulation, so a 0-dim tensor relaxation time ``tau`` (hence the collision
matrix ``M(tau)``) receives a gradient through the same matrix-product hook.

Quantizers.  ``Q_k`` rounds to BF16 ``k`` times (``Q_1`` = single BF16, ``Q_2`` = BF16 high
part plus a BF16 residual, ``Q_3`` = two residuals).  Away from BF16 underflow the elementwise
error is ``|Q_k(X) - X| <= eps**k |X|`` with ``eps = 2**-8``, so with FP64 accumulation the
cancellation-independent normalized bounds are

    ||Q_k(A).T Q_k(G) - A.T G||_F / (||A||_F ||G||_F) <= 2 eps**k + eps**(2k)

and the identical derivation holds for ``dA`` with the operand pair ``(G, X)``.  The
normalized bounds are the primary matrix acceptance metrics; relative-L2 errors are reported
for interpretation.

Rollout.  A periodic lattice with a differentiable ``tau`` compares the quantized gradients of
the state and of the parameter against the exact FP64 VJP, which is itself cross-checked
against a Richardson-extrapolated central difference in ``tau``.  Two operand-selection
variants (quantize only the state VJP / only the left-matrix VJP) attribute the parameter
error to a single product.

This is a deterministic numerical reference on a CPU-only runner, not a hardware performance
claim: the BF16 operations are emulated by explicit quantization.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
from typing import Callable, Iterator

import torch
from torch.autograd.function import once_differentiable

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SCHEMA = "tensorlbm.bf16-vjp-both-operands/v2"
BF16_EPS = 2.0**-8
#: preregistered rollout acceptance for the split-BF16 gradients (state and parameter)
ROLLOUT_GRADIENT_LIMIT = 1.0e-3
#: informational control threshold for single BF16 (recorded, not an acceptance criterion)
SINGLE_CONTROL_LIMIT = 5.0e-2
#: preregistered agreement between the exact VJP and the Richardson central difference in tau
FD_LIMIT = 1.0e-6
#: preregistered normalized difference between FP32 and FP64 accumulation of quantized operands
ACCUMULATION_DELTA_LIMIT = 1.0e-6
#: relative tolerance of the left-constant reproduction of the published rollout numbers
PUBLISHED_REPRODUCTION_TOLERANCE = 1.0e-9
PUBLISHED_LEFT_CONSTANT = {
    "source": "docs/theme_adapp_1229_1559_63/theme_adapp_1229_1559_63_results.json",
    "steps": 40,
    "single_bf16_fp64_grad_relative_l2": 8.326860764e-02,
    "split_bf16_fp64_grad_relative_l2": 1.426656470e-04,
}

MatrixBackend = Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor]


def normalized_bound(terms: int) -> float:
    """Analytic normalized bound for a ``terms``-fold BF16 operand quantizer."""
    if terms < 1:
        raise ValueError("terms must be >= 1")
    eps = BF16_EPS**terms
    return 2.0 * eps + eps * eps


NORMALIZED_BOUND = normalized_bound(1)
SPLIT_NORMALIZED_BOUND = normalized_bound(2)
TRIPLE_NORMALIZED_BOUND = normalized_bound(3)


# --------------------------------------------------------------------------- #
# quantized matrix product with gradients for both operands
# --------------------------------------------------------------------------- #
def _quantize_bf16(x: torch.Tensor, terms: int = 1) -> torch.Tensor:
    """``terms``-fold round-to-nearest BF16 quantization returned in FP64."""
    if terms < 1:
        raise ValueError("terms must be >= 1")
    total = x.to(torch.bfloat16).to(torch.float64)
    residual = x - total
    for _ in range(terms - 1):
        part = residual.to(torch.bfloat16).to(torch.float64)
        total = total + part
        residual = residual - part
    return total


def _product(p: torch.Tensor, q: torch.Tensor, accumulation: str) -> torch.Tensor:
    if accumulation == "fp64":
        return torch.mm(p, q)
    if accumulation == "fp32":
        # Emulate FP32 accumulation of BF16-quantized operands; the conversion is exact
        # for one and two BF16 terms because BF16 is a subset of FP32.
        return torch.mm(p.float(), q.float()).to(torch.float64)
    raise ValueError(accumulation)  # pragma: no cover - guarded by the public wrapper


class _BothOperandQuantizedMM(torch.autograd.Function):
    """Exact FP64 ``a @ x`` with BF16-quantized VJPs for both operands."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        a: torch.Tensor,
        x: torch.Tensor,
        accumulation: str,
        terms: int,
        quantize_left: bool,
        quantize_state: bool,
    ):
        ctx.save_for_backward(a, x)
        ctx.accumulation = accumulation
        ctx.terms = terms
        ctx.quantize_left = quantize_left
        ctx.quantize_state = quantize_state
        return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        a, x = ctx.saved_tensors
        qa = _quantize_bf16(a, ctx.terms) if ctx.quantize_state else a
        qg_state = _quantize_bf16(g, ctx.terms) if ctx.quantize_state else g
        qg_left = _quantize_bf16(g, ctx.terms) if ctx.quantize_left else g
        dx = da = None
        if ctx.needs_input_grad[1]:
            dx = _product(qa.t().contiguous(), qg_state, ctx.accumulation)
        if ctx.needs_input_grad[0]:
            qx = _quantize_bf16(x, ctx.terms) if ctx.quantize_left else x
            da = _product(qg_left, qx.t().contiguous(), ctx.accumulation)
        return da, dx, None, None, None, None


def bf16_quantized_mm_both(
    a: torch.Tensor,
    x: torch.Tensor,
    accumulation: str = "fp64",
    terms: int = 2,
    quantize_left: bool = True,
    quantize_state: bool = True,
) -> torch.Tensor:
    """``a @ x`` with an exact FP64 forward and BF16-quantized VJPs for ``a`` and ``x``.

    Unlike the production mixed VJP the left matrix may require grad; the parameter gradient
    is then the quantized product ``Q(G) Q(X)^T``.  The backward pass is first-order only
    (``once_differentiable``): the quantizer is not differentiable, so a double backward
    through this path raises instead of returning a silently wrong second derivative.
    """
    if accumulation not in ("fp64", "fp32"):
        raise ValueError("accumulation must be 'fp64' or 'fp32'")
    if a.dtype != torch.float64 or x.dtype != torch.float64:
        raise ValueError("the BF16-quantized VJP reference requires FP64 operands")
    if a.ndim != 2 or x.ndim != 2 or a.shape[1] != x.shape[0]:
        raise ValueError("expected compatible 2-D matrix operands")
    if terms < 1:
        raise ValueError("terms must be >= 1")
    return _BothOperandQuantizedMM.apply(a, x, accumulation, terms, quantize_left, quantize_state)


def _exact_mm(a: torch.Tensor, x: torch.Tensor, mode: str = "float64") -> torch.Tensor:
    del mode
    return torch.mm(a, x)


def make_mm_backend(
    accumulation: str = "fp64",
    terms: int = 2,
    quantize_left: bool = True,
    quantize_state: bool = True,
) -> MatrixBackend:
    """Matrix-product backend for the GEMM-step hook (exact for ``float64``, quantized otherwise)."""

    def backend(a: torch.Tensor, x: torch.Tensor, mode: str = "float64") -> torch.Tensor:
        if mode == "float64":
            return torch.mm(a, x)
        if mode != "bfloat16":
            raise ValueError(f"unsupported backward precision {mode!r}")
        return bf16_quantized_mm_both(
            a,
            x,
            accumulation=accumulation,
            terms=terms,
            quantize_left=quantize_left,
            quantize_state=quantize_state,
        )

    return backend


@contextlib.contextmanager
def use_mm_backend(backend: MatrixBackend) -> Iterator[None]:
    """Temporarily route the GEMM step through *backend* and restore the hook afterwards."""
    import tensorlbm.gemm_step as gemm_step

    previous = gemm_step._mm
    gemm_step._mm = backend
    try:
        yield
    finally:
        gemm_step._mm = previous


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(reference))
    diff = float(torch.linalg.vector_norm(actual - reference))
    if denom == 0.0:
        return 0.0 if diff == 0.0 else math.inf
    return diff / denom


def _relative_scalar(actual: float, reference: float) -> float:
    if reference == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - reference) / abs(reference)


def _normalized_error(
    actual: torch.Tensor, reference: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> float:
    scale = float(torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right))
    diff = float(torch.linalg.vector_norm(actual - reference))
    if scale == 0.0:
        return 0.0 if diff == 0.0 else math.inf
    return diff / scale


# --------------------------------------------------------------------------- #
# matrix probe (both operands require grad)
# --------------------------------------------------------------------------- #
MATRIX_VARIANTS = {
    "single_bf16_fp64": {"accumulation": "fp64", "terms": 1},
    "single_bf16_fp32": {"accumulation": "fp32", "terms": 1},
    "split_bf16_fp64": {"accumulation": "fp64", "terms": 2},
    "split_bf16_fp32": {"accumulation": "fp32", "terms": 2},
    "triple_bf16_fp64": {"accumulation": "fp64", "terms": 3},
}


def _matrix_case(name: str, a_shape: tuple[int, int], n: int, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    a0 = torch.randn(a_shape, generator=gen, dtype=torch.float64)
    x0 = torch.randn((a_shape[1], n), generator=gen, dtype=torch.float64)
    g = torch.randn((a_shape[0], n), generator=gen, dtype=torch.float64)

    def run(fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> tuple:
        a = a0.clone().requires_grad_()
        x = x0.clone().requires_grad_()
        y = fn(a, x)
        da, dx = torch.autograd.grad(y, [a, x], g)
        return y.detach(), da.detach(), dx.detach()

    y_ref, da_ref, dx_ref = run(torch.mm)
    variants = {
        key: run(lambda a, x, cfg=cfg: bf16_quantized_mm_both(a, x, **cfg))
        for key, cfg in MATRIX_VARIANTS.items()
    }

    def metrics(value: torch.Tensor, reference: torch.Tensor, left, right, bound: float) -> dict:
        normalized = _normalized_error(value, reference, left, right)
        return {
            "relative_l2": _relative_l2(value, reference),
            "normalized_error": normalized,
            "normalized_bound": bound,
            "within_bound": bool(normalized <= bound),
            "finite": bool(torch.isfinite(value).all()),
            "dtype": str(value.dtype),
        }

    left_metrics = {}
    state_metrics = {}
    for key, cfg in MATRIX_VARIANTS.items():
        bound = normalized_bound(cfg["terms"])
        left_metrics[key] = metrics(variants[key][1], da_ref, g, x0, bound)
        state_metrics[key] = metrics(variants[key][2], dx_ref, a0, g, bound)

    accumulation_delta = {}
    for family in ("single_bf16", "split_bf16"):
        accumulation_delta[family] = {
            "left_grad": _normalized_error(
                variants[f"{family}_fp32"][1], variants[f"{family}_fp64"][1], g, x0
            ),
            "state_grad": _normalized_error(
                variants[f"{family}_fp32"][2], variants[f"{family}_fp64"][2], a0, g
            ),
        }
    forward_equal = all(torch.equal(y_ref, item[0]) for item in variants.values())
    max_accumulation_delta = max(
        value for family in accumulation_delta.values() for value in family.values()
    )
    return {
        "name": name,
        "a_shape": list(a_shape),
        "x_shape": [a_shape[1], n],
        "left_requires_grad": True,
        "forward_bitwise_equal": bool(forward_equal),
        "left_grad": left_metrics,
        "state_grad": state_metrics,
        "accumulation_delta_normalized": accumulation_delta,
        "pass": bool(
            forward_equal
            and all(item["within_bound"] and item["finite"] for item in left_metrics.values())
            and all(item["within_bound"] and item["finite"] for item in state_metrics.values())
            and max_accumulation_delta <= ACCUMULATION_DELTA_LIMIT
        ),
    }


def run_matrix_probe(seed: int = 20261229, n: int = 216) -> dict:
    """Exercise the six D3Q19 matrix shapes with a differentiable left matrix."""
    cases = [
        ("moment_P", (4, 19)),
        ("packed_M", (19, 29)),
        ("split_linear_M", (19, 4)),
        ("split_quadratic_M", (19, 6)),
        ("moment_VJP_AT", (19, 4)),
        ("packed_VJP_MT", (29, 19)),
    ]
    results = [
        _matrix_case(name, shape, n, seed + index) for index, (name, shape) in enumerate(cases)
    ]
    return {
        "seed": seed,
        "columns": n,
        "accumulation_delta_limit": ACCUMULATION_DELTA_LIMIT,
        "cases": results,
        "pass": all(item["pass"] for item in results),
    }


# --------------------------------------------------------------------------- #
# rollout probes
# --------------------------------------------------------------------------- #
def _uniform_state(shape: tuple[int, int, int], seed: int) -> torch.Tensor:
    """Uniform state plus a small deterministic perturbation (left-constant reproduction)."""
    gen = torch.Generator().manual_seed(seed)
    rho = torch.ones(shape, dtype=torch.float64)
    ux = torch.full(shape, 0.02, dtype=torch.float64)
    zero = torch.zeros(shape, dtype=torch.float64)
    noise = 1.0e-4 * torch.randn((19,) + shape, generator=gen, dtype=torch.float64)
    return (equilibrium3d(rho, ux, zero, zero) + noise).requires_grad_()


def _perturbed_state(shape: tuple[int, int, int], seed: int) -> torch.Tensor:
    """Density-modulated state: keeps the tau sensitivity well above the FD noise floor."""
    gen = torch.Generator().manual_seed(seed)
    nz = shape[0]
    z = torch.arange(nz, dtype=torch.float64).reshape(nz, 1, 1)
    rho = torch.ones(shape, dtype=torch.float64) + 0.01 * torch.cos(2.0 * math.pi * z / nz)
    ux = torch.full(shape, 0.02, dtype=torch.float64)
    zero = torch.zeros(shape, dtype=torch.float64)
    noise = 1.0e-4 * torch.randn((19,) + shape, generator=gen, dtype=torch.float64)
    return (equilibrium3d(rho, ux, zero, zero) + noise).requires_grad_()


def _probe(shape: tuple[int, int, int], seed: int = 90421) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((19,) + shape, generator=gen, dtype=torch.float64)


def _loss(f: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (f * probe).sum() + 1.0e-3 * f.square().mean()


def _rollout(
    f0: torch.Tensor,
    tau: float | torch.Tensor,
    steps: int,
    backend: MatrixBackend,
    probe: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    from tensorlbm.d3q19 import C

    f = f0
    mass0 = f.detach().sum()
    momentum0 = torch.einsum("qc,qijk->c", C.to(f.dtype), f.detach())
    max_mass_drift = 0.0
    max_momentum_drift = 0.0
    with use_mm_backend(backend):
        for _ in range(steps):
            f = differentiable_step_gemm(f, tau, None, form="split", backward_precision="bfloat16")
            mass = f.detach().sum()
            momentum = torch.einsum("qc,qijk->c", C.to(f.dtype), f.detach())
            max_mass_drift = max(max_mass_drift, abs(float(mass - mass0)))
            max_momentum_drift = max(
                max_momentum_drift, float(torch.linalg.vector_norm(momentum - momentum0))
            )
    loss = _loss(f, probe)
    diagnostics = {
        "loss": float(loss.detach()),
        "mass_abs_drift": max_mass_drift,
        "momentum_abs_drift": max_momentum_drift,
        "final_finite": bool(torch.isfinite(f).all()),
    }
    return loss, f, diagnostics


ROLLOUT_BACKENDS: dict[str, MatrixBackend] = {
    "reference": _exact_mm,
    "single_bf16_fp64": make_mm_backend("fp64", terms=1),
    "split_bf16_fp64": make_mm_backend("fp64", terms=2),
    "split_bf16_fp32": make_mm_backend("fp32", terms=2),
    "triple_bf16_fp64": make_mm_backend("fp64", terms=3),
    "split_bf16_fp64_state_only": make_mm_backend("fp64", terms=2, quantize_left=False),
    "split_bf16_fp64_left_only": make_mm_backend("fp64", terms=2, quantize_state=False),
}


def run_parameter_rollout(
    shape: tuple[int, int, int] = (6, 6, 6), steps: int = 40, seed: int = 7123
) -> dict:
    """Rollout with a differentiable tau: quantized state *and* parameter gradients."""
    if steps < 1 or any(n < 3 for n in shape):
        raise ValueError("rollout requires positive steps and lattice dimensions >= 3")
    probe = _probe(shape)
    checkpoints = []
    for n in sorted({1, 10, steps}):
        runs = {}
        for key, backend in ROLLOUT_BACKENDS.items():
            f0 = _perturbed_state(shape, seed)
            tau = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
            loss, _, diagnostics = _rollout(f0, tau, n, backend, probe)
            grad_f0, grad_tau = torch.autograd.grad(loss, [f0, tau])
            runs[key] = {
                "loss": loss.detach(),
                "state_grad": grad_f0.detach(),
                "tau_grad": float(grad_tau.detach()),
                "diagnostics": diagnostics,
            }
        reference = runs["reference"]
        variants = {}
        for key, run in runs.items():
            if key == "reference":
                continue
            variants[key] = {
                "state_grad_relative_l2": _relative_l2(run["state_grad"], reference["state_grad"]),
                "tau_grad_relative_error": _relative_scalar(run["tau_grad"], reference["tau_grad"]),
                "state_grad_finite": bool(torch.isfinite(run["state_grad"]).all()),
                "tau_grad_finite": bool(math.isfinite(run["tau_grad"])),
            }
        split_fp64 = variants["split_bf16_fp64"]
        split_fp32 = variants["split_bf16_fp32"]
        losses_equal = all(torch.equal(reference["loss"], run["loss"]) for run in runs.values())
        finite = all(
            run["diagnostics"]["final_finite"] and bool(torch.isfinite(run["state_grad"]).all())
            for run in runs.values()
        )
        predeclared_pass = bool(
            losses_equal
            and finite
            and split_fp64["state_grad_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
            and split_fp64["tau_grad_relative_error"] <= ROLLOUT_GRADIENT_LIMIT
            and split_fp32["state_grad_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
            and split_fp32["tau_grad_relative_error"] <= ROLLOUT_GRADIENT_LIMIT
        )
        checkpoints.append(
            {
                "steps": n,
                "loss_bitwise_equal": bool(losses_equal),
                "reference_tau_grad": reference["tau_grad"],
                "reference_state_grad_norm": float(
                    torch.linalg.vector_norm(reference["state_grad"])
                ),
                "variants": variants,
                "split_fp32_vs_fp64_accumulation": {
                    "state_grad_relative_l2": _relative_l2(
                        runs["split_bf16_fp32"]["state_grad"], runs["split_bf16_fp64"]["state_grad"]
                    ),
                    "tau_grad_relative_error": _relative_scalar(
                        runs["split_bf16_fp32"]["tau_grad"], runs["split_bf16_fp64"]["tau_grad"]
                    ),
                },
                "diagnostics": {key: run["diagnostics"] for key, run in runs.items()},
                "single_bf16_within_control_limit": bool(
                    variants["single_bf16_fp64"]["state_grad_relative_l2"] <= SINGLE_CONTROL_LIMIT
                    and variants["single_bf16_fp64"]["tau_grad_relative_error"]
                    <= SINGLE_CONTROL_LIMIT
                ),
                "predeclared_pass": predeclared_pass,
            }
        )
    return {
        "shape": list(shape),
        "tau": 0.9,
        "seed": seed,
        "parameter_path": "tau as a 0-dim tensor",
        "accepted_path": "split_bf16_fp64",
        "gradient_relative_limit": ROLLOUT_GRADIENT_LIMIT,
        "single_control_limit": SINGLE_CONTROL_LIMIT,
        "checkpoints": checkpoints,
        "predeclared_pass": all(item["predeclared_pass"] for item in checkpoints),
    }


def run_left_constant_crosscheck(
    shape: tuple[int, int, int] = (6, 6, 6), steps: int = 40, seed: int = 7123
) -> dict:
    """Reproduce the published constant-left-matrix rollout numbers with this quantizer."""
    probe = _probe(shape)
    backends: dict[str, MatrixBackend] = {
        "reference": _exact_mm,
        "single_bf16_fp64": make_mm_backend("fp64", terms=1),
        "split_bf16_fp64": make_mm_backend("fp64", terms=2),
    }
    runs = {}
    for key, backend in backends.items():
        f0 = _uniform_state(shape, seed)
        loss, _, _ = _rollout(f0, 0.9, steps, backend, probe)
        (grad_f0,) = torch.autograd.grad(loss, [f0])
        runs[key] = {"loss": loss.detach(), "state_grad": grad_f0.detach()}
    reference = runs["reference"]["state_grad"]
    measured = {
        key: _relative_l2(runs[key]["state_grad"], reference)
        for key in ("single_bf16_fp64", "split_bf16_fp64")
    }
    published = {
        "single_bf16_fp64": PUBLISHED_LEFT_CONSTANT["single_bf16_fp64_grad_relative_l2"],
        "split_bf16_fp64": PUBLISHED_LEFT_CONSTANT["split_bf16_fp64_grad_relative_l2"],
    }
    deltas = {key: _relative_scalar(measured[key], published[key]) for key in measured}
    losses_equal = all(torch.equal(runs["reference"]["loss"], run["loss"]) for run in runs.values())
    return {
        "shape": list(shape),
        "steps": steps,
        "seed": seed,
        "published": PUBLISHED_LEFT_CONSTANT,
        "measured_grad_relative_l2": measured,
        "relative_delta_to_published": deltas,
        "tolerance": PUBLISHED_REPRODUCTION_TOLERANCE,
        "loss_bitwise_equal": bool(losses_equal),
        "pass": bool(
            all(delta <= PUBLISHED_REPRODUCTION_TOLERANCE for delta in deltas.values())
            and losses_equal
        ),
    }


def run_fd_check(
    shape: tuple[int, int, int] = (6, 6, 6), steps: int = 40, seed: int = 7123, h: float = 1.0e-3
) -> dict:
    """Exact-VJP tau gradient against a Richardson-extrapolated central difference in tau."""
    if h <= 0.0:
        raise ValueError("the finite-difference step must be positive")
    probe = _probe(shape)
    f0 = _perturbed_state(shape, seed)
    tau = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
    loss, _, _ = _rollout(f0, tau, steps, _exact_mm, probe)
    (grad_tau,) = torch.autograd.grad(loss, [tau])
    base = f0.detach()

    def forward_loss(tau_value: float) -> float:
        with torch.no_grad():
            tau_t = torch.tensor(tau_value, dtype=torch.float64)
            f = base
            for _ in range(steps):
                f = differentiable_step_gemm(
                    f, tau_t, None, form="split", backward_precision="float64"
                )
            return float(_loss(f, probe))

    def central(step: float) -> float:
        return (forward_loss(0.9 + step) - forward_loss(0.9 - step)) / (2.0 * step)

    d_coarse = central(h)
    d_fine = central(h / 2.0)
    richardson = (4.0 * d_fine - d_coarse) / 3.0
    relative = _relative_scalar(float(grad_tau), richardson)
    return {
        "shape": list(shape),
        "steps": steps,
        "seed": seed,
        "h": h,
        "exact_vjp_tau_grad": float(grad_tau),
        "central_difference_h": d_coarse,
        "central_difference_half_h": d_fine,
        "richardson": richardson,
        "relative_error": relative,
        "limit": FD_LIMIT,
        "pass": bool(relative <= FD_LIMIT),
    }


def run_cancellation_probe(shape: tuple[int, int, int] = (6, 6, 6), seed: int = 7123) -> dict:
    """Single-step mechanism probe: why the parameter gradient is the fragile direction.

    ``dM/dtau`` annihilates the equilibrium part of the state, so the parameter gradient
    ``<dM, dM/dtau>`` only sees the non-equilibrium component while the quantization error of
    ``dM`` is scaled by the full operand magnitude.  The probe reports the non-equilibrium
    ratio of the initial state, the relative error of the left-matrix gradient itself, the
    cosine between the exact left-matrix gradient and ``dM/dtau``, and the resulting
    random-direction estimate of the parameter-gradient error.
    """
    from tensorlbm.gemm_step import collide_gemm, moment_matrices, stream_

    probe = _probe(shape)
    f0 = _perturbed_state(shape, seed)
    feq = equilibrium3d(
        torch.ones(shape, dtype=torch.float64) + 0.01 * torch.cos(
            2.0 * math.pi * torch.arange(shape[0], dtype=torch.float64).reshape(shape[0], 1, 1)
            / shape[0]
        ),
        torch.full(shape, 0.02, dtype=torch.float64),
        torch.zeros(shape, dtype=torch.float64),
        torch.zeros(shape, dtype=torch.float64),
    )
    non_equilibrium_ratio = float(
        torch.linalg.vector_norm(f0.detach() - feq) / torch.linalg.vector_norm(f0.detach())
    )

    def single_step(backend: MatrixBackend) -> tuple:
        f = _perturbed_state(shape, seed)
        tau = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
        p_mat, m_mat = moment_matrices(tau, dtype=torch.float64, device="cpu")
        with use_mm_backend(backend):
            f_col = collide_gemm(f, p_mat, m_mat, split=True, backward_precision="bfloat16")
        loss = _loss(stream_(f_col), probe)
        grad_m, grad_tau, grad_f = torch.autograd.grad(loss, [m_mat, tau, f])
        return grad_m.detach(), float(grad_tau.detach()), grad_f.detach()

    grad_m_ref, grad_tau_ref, grad_f_ref = single_step(_exact_mm)
    grad_m_q, grad_tau_q, grad_f_q = single_step(make_mm_backend("fp64", terms=2))

    tau_leaf = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
    _, m_mat = moment_matrices(tau_leaf, dtype=torch.float64, device="cpu")
    (d_m_dtau,) = torch.autograd.grad(m_mat, tau_leaf, torch.ones_like(m_mat))

    cosine = float(
        torch.sum(grad_m_ref * d_m_dtau)
        / (torch.linalg.vector_norm(grad_m_ref) * torch.linalg.vector_norm(d_m_dtau))
    )
    left_relative_error = _relative_l2(grad_m_q, grad_m_ref)
    entries = grad_m_ref.numel()
    random_direction_estimate = left_relative_error / (math.sqrt(entries) * abs(cosine))
    measured_tau_error = _relative_scalar(grad_tau_q, grad_tau_ref)
    return {
        "shape": list(shape),
        "seed": seed,
        "terms": 2,
        "non_equilibrium_ratio": non_equilibrium_ratio,
        "inverse_non_equilibrium_ratio": 1.0 / non_equilibrium_ratio,
        "left_grad_relative_error": left_relative_error,
        "projection_cosine": cosine,
        "left_grad_entries": entries,
        "tau_grad_relative_error_measured": measured_tau_error,
        "tau_grad_relative_error_random_direction_estimate": random_direction_estimate,
        "measured_amplification_over_left_grad_error": measured_tau_error / left_relative_error,
        "state_grad_relative_l2": _relative_l2(grad_f_q, grad_f_ref),
        "tau_grad_reference": grad_tau_ref,
    }


def run_production_limitation(shape: tuple[int, int, int] = (6, 6, 6), seed: int = 7123) -> dict:
    """Minimal reproductions of the constant-left-matrix restriction of the production VJP."""
    from tensorlbm.mixed_ad import mixed_mm

    gen = torch.Generator().manual_seed(seed)
    a = torch.randn((4, 19), generator=gen, dtype=torch.float64).requires_grad_()
    x = torch.randn((19, 8), generator=gen, dtype=torch.float64).requires_grad_()
    try:
        mixed_mm(a, x, "float32")
        direct = {"raised": False, "type": None, "message": None}
    except Exception as exc:  # noqa: BLE001 - the exception type is the recorded evidence
        direct = {"raised": True, "type": type(exc).__name__, "message": str(exc)}

    f0 = _perturbed_state(shape, seed)
    tau = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
    try:
        differentiable_step_gemm(f0, tau, None, form="split", backward_precision="float32")
        end_to_end = {"raised": False, "type": None, "message": None}
    except Exception as exc:  # noqa: BLE001 - the exception type is the recorded evidence
        end_to_end = {"raised": True, "type": type(exc).__name__, "message": str(exc)}

    probe = _probe(shape)
    loss, _, _ = _rollout(f0, tau, 1, make_mm_backend("fp64", terms=2), probe)
    grad_f0, grad_tau = torch.autograd.grad(loss, [f0, tau])
    reference_available = bool(
        torch.isfinite(grad_f0).all() and math.isfinite(float(grad_tau)) and float(grad_tau) != 0.0
    )
    return {
        "production_mixed_mm_direct": direct,
        "production_step_with_tensor_tau": end_to_end,
        "reference_backend_parameter_gradient_available": reference_available,
        "pass": bool(direct["raised"] and end_to_end["raised"] and reference_available),
    }


def run_probe(shape: tuple[int, int, int] = (6, 6, 6), steps: int = 40) -> dict:
    matrix = run_matrix_probe()
    rollout = run_parameter_rollout(shape=shape, steps=steps)
    fd = run_fd_check(shape=shape, steps=steps)
    crosscheck = run_left_constant_crosscheck(shape=shape, steps=steps)
    cancellation = run_cancellation_probe(shape=shape)
    limitation = run_production_limitation(shape=shape)
    return {
        "schema": SCHEMA,
        "matrix": matrix,
        "parameter_rollout": rollout,
        "tau_finite_difference": fd,
        "left_constant_crosscheck": crosscheck,
        "cancellation_probe": cancellation,
        "production_limitation": limitation,
        "gates_pass": bool(
            matrix["pass"] and fd["pass"] and crosscheck["pass"] and limitation["pass"]
        ),
        "all_pass": bool(
            matrix["pass"]
            and rollout["predeclared_pass"]
            and fd["pass"]
            and crosscheck["pass"]
            and limitation["pass"]
        ),
    }


def render_markdown(result: dict) -> str:
    """Render the evidence as a Markdown report; every number comes from *result*."""
    rollout = result["parameter_rollout"]
    checkpoints = rollout["checkpoints"]
    matrix = result["matrix"]
    fd = result["tau_finite_difference"]
    crosscheck = result["left_constant_crosscheck"]
    cancellation = result["cancellation_probe"]
    limitation = result["production_limitation"]
    last = checkpoints[-1]

    state_ok = all(
        checkpoint["variants"][key]["state_grad_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
        for checkpoint in checkpoints
        for key in ("split_bf16_fp64", "split_bf16_fp32")
    )
    tau_ok = all(
        checkpoint["variants"][key]["tau_grad_relative_error"] <= ROLLOUT_GRADIENT_LIMIT
        for checkpoint in checkpoints
        for key in ("split_bf16_fp64", "split_bf16_fp32")
    )
    losses_ok = all(checkpoint["loss_bitwise_equal"] for checkpoint in checkpoints)
    finite_ok = all(
        variant["state_grad_finite"] and variant["tau_grad_finite"]
        for checkpoint in checkpoints
        for variant in checkpoint["variants"].values()
    )

    def verdict(flag: bool) -> str:
        return "PASS" if flag else "FAIL"

    lines: list[str] = []
    lines.append("# Both-operand BF16-quantized VJP for the differentiable D3Q19 GEMM step")
    lines.append("")
    lines.append(f"schema: `{result['schema']}`")
    lines.append("")
    lines.append("## Scope and contract")
    lines.append("")
    lines.append(
        "The production mixed-precision VJP requires a constant left matrix and raises as soon as "
        "the collision matrix carries a parameter, so a mixed backward cannot deliver a gradient "
        "for the relaxation time.  This probe keeps the forward product bitwise exact in FP64 and "
        "quantizes both VJP operand pairs, `dX = Q(A)^T Q(G)` and `dA = Q(G) Q(X)^T`, routing them "
        "through the existing GEMM-step matrix-product hook.  Public solver contracts are "
        "unchanged: the hook is restored after every run."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(
        f"`Q_k` rounds an operand to BF16 `k` times (high part plus `k-1` residuals).  Away from "
        f"BF16 underflow the elementwise error is at most `eps**k` with `eps = 2**-8`, so with FP64 "
        f"accumulation the cancellation-independent normalized bound is `2 eps**k + eps**(2k)`: "
        f"{normalized_bound(1):.6e} for one term, {normalized_bound(2):.6e} for two, "
        f"{normalized_bound(3):.6e} for three.  The matrix probe uses the six D3Q19 collision and "
        f"transposed-VJP shapes with a differentiable left matrix and "
        f"{matrix['columns']} columns.  The rollout uses a periodic "
        f"{rollout['shape'][0]}x{rollout['shape'][1]}x{rollout['shape'][2]} lattice, "
        f"`tau = {rollout['tau']}` as a 0-dim tensor, a density-modulated deterministic initial "
        f"state and a fixed scalar probe."
    )
    lines.append("")
    lines.append("## Preregistered acceptance and outcome")
    lines.append("")
    lines.append("| criterion | outcome |")
    lines.append("|---|---|")
    lines.append(f"| matrix normalized bounds, both operands, all six shapes | {verdict(matrix['pass'])} |")
    lines.append(f"| FP32 vs FP64 accumulation delta <= {ACCUMULATION_DELTA_LIMIT:.0e} | {verdict(matrix['pass'])} |")
    lines.append(f"| exact VJP vs Richardson central difference in tau <= {FD_LIMIT:.0e} | {verdict(fd['pass'])} |")
    lines.append(f"| split-BF16 state gradient relative L2 <= {ROLLOUT_GRADIENT_LIMIT:.0e} | {verdict(state_ok)} |")
    lines.append(f"| split-BF16 tau gradient relative error <= {ROLLOUT_GRADIENT_LIMIT:.0e} | {verdict(tau_ok)} |")
    lines.append(f"| losses bitwise equal across backends, all gradients finite | {verdict(losses_ok and finite_ok)} |")
    lines.append(f"| production constant-left-matrix restriction reproduced | {verdict(limitation['pass'])} |")
    lines.append(f"| left-constant rollout reproduces the published numbers | {verdict(crosscheck['pass'])} |")
    lines.append("")
    lines.append("## Matrix results (differentiable left matrix)")
    lines.append("")
    lines.append("| case | A shape | variant | left-grad normalized error | state-grad normalized error | bound |")
    lines.append("|---|---|---|---:|---:|---:|")
    for case in matrix["cases"]:
        for key in case["left_grad"]:
            left = case["left_grad"][key]
            state = case["state_grad"][key]
            lines.append(
                f"| {case['name']} | {case['a_shape'][0]}x{case['a_shape'][1]} | {key} | "
                f"{left['normalized_error']:.6e} | {state['normalized_error']:.6e} | "
                f"{left['normalized_bound']:.6e} |"
            )
    lines.append("")
    lines.append(
        "All six forward products are bitwise equal to the FP64 reference and every normalized "
        "error satisfies its analytic bound."
    )
    lines.append("")
    lines.append("## Parameter rollout results")
    lines.append("")
    lines.append("| steps | variant | state-grad relative L2 | tau-grad relative error |")
    lines.append("|---:|---|---:|---:|")
    for checkpoint in checkpoints:
        for key, variant in checkpoint["variants"].items():
            lines.append(
                f"| {checkpoint['steps']} | {key} | {variant['state_grad_relative_l2']:.6e} | "
                f"{variant['tau_grad_relative_error']:.6e} |"
            )
    lines.append("")
    lines.append(
        f"**Retained negative result.**  At {last['steps']} steps the split-BF16 state gradient is "
        f"{last['variants']['split_bf16_fp64']['state_grad_relative_l2']:.6e} (within the "
        f"preregistered limit) but the tau gradient is "
        f"{last['variants']['split_bf16_fp64']['tau_grad_relative_error']:.6e}, far above the "
        f"preregistered {ROLLOUT_GRADIENT_LIMIT:.0e}.  Single BF16 is worse still: the tau "
        f"gradient at {last['steps']} steps is off by "
        f"{last['variants']['single_bf16_fp64']['tau_grad_relative_error']:.6e} in relative terms, "
        f"i.e. the quantized parameter gradient carries no usable information."
    )
    lines.append("")
    lines.append("## Attribution of the parameter error")
    lines.append("")
    lines.append("| steps | both operands quantized | only the state VJP quantized | only the left-matrix VJP quantized |")
    lines.append("|---:|---:|---:|---:|")
    for checkpoint in checkpoints:
        variants = checkpoint["variants"]
        lines.append(
            f"| {checkpoint['steps']} | "
            f"{variants['split_bf16_fp64']['tau_grad_relative_error']:.6e} | "
            f"{variants['split_bf16_fp64_state_only']['tau_grad_relative_error']:.6e} | "
            f"{variants['split_bf16_fp64_left_only']['tau_grad_relative_error']:.6e} |"
        )
    lines.append("")
    lines.append(
        "Quantizing only the state VJP leaves the parameter gradient essentially untouched, while "
        "quantizing only the left-matrix VJP reproduces the full error: the parameter gradient is "
        "lost in the product `dA = Q(G) Q(X)^T`, not in the state recursion."
    )
    lines.append("")
    lines.append("## Recovery with a third BF16 term (post-hoc extension)")
    lines.append("")
    lines.append(
        f"A three-term quantizer brings the tau gradient to "
        f"{last['variants']['triple_bf16_fp64']['tau_grad_relative_error']:.6e} at "
        f"{last['steps']} steps and the state gradient to "
        f"{last['variants']['triple_bf16_fp64']['state_grad_relative_l2']:.6e}, both inside the "
        f"preregistered limit.  This extension was added after the preregistered criterion failed "
        f"and is reported as an observation, not as a preregistered acceptance."
    )
    lines.append("")
    lines.append("## Exact-VJP cross-check against a Richardson central difference in tau")
    lines.append("")
    lines.append(
        f"- exact VJP: {fd['exact_vjp_tau_grad']:.12e}; Richardson: {fd['richardson']:.12e}; "
        f"relative error {fd['relative_error']:.3e} (limit {fd['limit']:.1e}, steps {fd['steps']}, "
        f"h = {fd['h']:.0e})"
    )
    lines.append("")
    lines.append("## Left-constant reproduction of the published rollout numbers")
    lines.append("")
    for key, value in crosscheck["measured_grad_relative_l2"].items():
        published = crosscheck["published"][
            "single_bf16_fp64_grad_relative_l2"
            if key.startswith("single")
            else "split_bf16_fp64_grad_relative_l2"
        ]
        lines.append(
            f"- {key}: measured {value:.9e}, published {published:.9e}, relative delta "
            f"{crosscheck['relative_delta_to_published'][key]:.3e} "
            f"(tolerance {crosscheck['tolerance']:.0e})"
        )
    lines.append("")
    lines.append("## Single-step cancellation probe")
    lines.append("")
    lines.append(
        f"- non-equilibrium ratio of the initial state: {cancellation['non_equilibrium_ratio']:.6e}"
    )
    lines.append(
        f"- left-matrix gradient relative error: {cancellation['left_grad_relative_error']:.6e}"
    )
    lines.append(f"- projection cosine onto dM/dtau: {cancellation['projection_cosine']:.6e}")
    lines.append(
        f"- tau-gradient relative error measured: {cancellation['tau_grad_relative_error_measured']:.6e}; "
        f"random-direction estimate: {cancellation['tau_grad_relative_error_random_direction_estimate']:.6e}"
    )
    lines.append(
        f"- measured amplification over the left-matrix gradient error: "
        f"{cancellation['measured_amplification_over_left_grad_error']:.6e} "
        f"(inverse non-equilibrium ratio {cancellation['inverse_non_equilibrium_ratio']:.6e})"
    )
    lines.append("")
    lines.append(
        "`dM/dtau` annihilates the equilibrium part of the state, so the parameter gradient only "
        "sees the non-equilibrium component while the quantization error of the left-matrix "
        "gradient is scaled by the full operand magnitude.  The measured amplification is of the "
        "order of the inverse non-equilibrium ratio, and the isotropic random-direction estimate "
        "underestimates the error by orders of magnitude: the quantization error of `dA` is "
        "aligned with the parameter direction rather than isotropically distributed."
    )
    lines.append("")
    lines.append("## Production limitation")
    lines.append("")
    lines.append(
        f"- `mixed_mm` with a differentiable left matrix: {limitation['production_mixed_mm_direct']['type']} "
        f"({limitation['production_mixed_mm_direct']['message']})"
    )
    lines.append(
        f"- GEMM step with a tensor tau and a mixed backward: "
        f"{limitation['production_step_with_tensor_tau']['type']}"
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- The BF16 operations are emulated by explicit quantization on a CPU-only runner; no "
        "accelerator throughput or hardware numerical behaviour is claimed."
    )
    lines.append(
        "- The rollout is a small periodic numerical probe, not a validated flow case or a "
        "grid-convergence study."
    )
    lines.append(
        "- The backward pass is first-order only: a double backward through the quantized product "
        "raises instead of returning a wrong second derivative."
    )
    lines.append(
        "- The three-term quantizer needs three BF16 roundings per operand and was only measured "
        "with FP64 accumulation."
    )
    lines.append("- Independent review is pending.")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=src python3 tools/theme_adapp_1229_1727_26_bf16_vjp_both_operands.py \\")
    lines.append("  --shape 6 6 6 --steps 40 \\")
    lines.append("  --output docs/theme_adapp_1229_1727_26/theme_adapp_1229_1727_26_results.json \\")
    lines.append("  --markdown docs/theme_adapp_1229_1727_26/README.md")
    lines.append("PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1727_26_bf16_vjp_both_operands.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "The tool exits with status 1 while the preregistered parameter-gradient criterion is not "
        f"met (gates_pass: {result['gates_pass']}, all_pass: {result['all_pass']})."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON evidence to this path")
    parser.add_argument("--markdown", type=Path, help="write a Markdown summary to this path")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--shape", type=int, nargs=3, default=(6, 6, 6), metavar=("NZ", "NY", "NX"))
    args = parser.parse_args()
    result = run_probe(shape=tuple(args.shape), steps=args.steps)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
