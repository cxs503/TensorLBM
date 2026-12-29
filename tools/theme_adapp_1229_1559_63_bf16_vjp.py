#!/usr/bin/env python3
"""CPU reference for BF16-quantized first-order VJPs with FP64 accumulation.

The forward pass is the exact FP64 matrix product.  Only the vector-Jacobi
product with respect to the right operand is approximated.  Two operand
quantizers are measured: single BF16 and split-BF16 (a BF16 high part plus a
BF16 residual).  Both accumulate products in FP64, separating operand-
quantization error from accumulation error on a CPU-only runner.

For ``D = A.T @ G``, let ``Q`` denote round-to-nearest BF16 quantization and
``eps = 2**-8``.  Away from BF16 underflow, ``||Q(X) - X||_F <= eps ||X||_F``.
Consequently, with FP64 accumulation,

    ||Q(A).T @ Q(G) - A.T @ G||_F / (||A||_F ||G||_F)
        <= 2 eps + eps**2.

For ``Q2(X) = Q(X) + Q(X - Q(X))``, the corresponding bound is

    ||Q2(A).T @ Q2(G) - A.T @ G||_F / (||A||_F ||G||_F)
        <= 2 eps**2 + eps**4.

The normalized bounds are cancellation-independent and are the primary matrix
acceptance metrics.  Relative-L2 errors are also reported for interpretation.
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

SCHEMA = "tensorlbm.bf16-vjp-fp64-reference/v1"
BF16_EPS = 2.0**-8
NORMALIZED_BOUND = 2.0 * BF16_EPS + BF16_EPS**2
SPLIT_NORMALIZED_BOUND = 2.0 * BF16_EPS**2 + BF16_EPS**4


def _quantize_bf16(x: torch.Tensor, split: bool = False) -> torch.Tensor:
    high = x.to(torch.bfloat16).to(torch.float64)
    if not split:
        return high
    residual = (x - high).to(torch.bfloat16).to(torch.float64)
    return high + residual


class _BF16QuantizedVJP(torch.autograd.Function):
    """Exact FP64 forward with a BF16-quantized right-operand VJP."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, x: torch.Tensor, accumulation: str, split: bool):  # type: ignore[override]
        ctx.save_for_backward(a)
        ctx.accumulation = accumulation
        ctx.split = split
        return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        (a,) = ctx.saved_tensors
        qa = _quantize_bf16(a, ctx.split).t().contiguous()
        qg = _quantize_bf16(g, ctx.split).contiguous()
        if ctx.accumulation == "fp64":
            dx = torch.mm(qa, qg)
        elif ctx.accumulation == "fp32":
            # Emulate FP32 accumulation of BF16-quantized operands.  The
            # conversion is exact because BF16 is a subset of FP32.
            dx = torch.mm(qa.float(), qg.float()).to(torch.float64)
        else:  # pragma: no cover - guarded by the public wrapper
            raise ValueError(ctx.accumulation)
        return None, dx, None, None


def bf16_quantized_mm(
    a: torch.Tensor, x: torch.Tensor, *, accumulation: str = "fp64", split: bool = False
) -> torch.Tensor:
    """``a @ x`` with an exact FP64 forward and BF16-quantized VJP for ``x``.

    ``a`` must be a constant FP64 matrix, matching the existing mixed-VJP
    contract.  ``accumulation`` is ``"fp64"`` for the reference path or
    ``"fp32"`` for the accumulation-control path.  ``split=True`` uses a BF16
    high part plus a BF16 residual for each operand.
    """
    if accumulation not in ("fp64", "fp32"):
        raise ValueError("accumulation must be 'fp64' or 'fp32'")
    if a.dtype != torch.float64 or x.dtype != torch.float64:
        raise ValueError("BF16-quantized VJP reference requires FP64 operands")
    if a.requires_grad:
        raise ValueError("the left matrix must be constant")
    if a.ndim != 2 or x.ndim != 2 or a.shape[1] != x.shape[0]:
        raise ValueError("expected compatible 2-D matrix operands")
    return _BF16QuantizedVJP.apply(a, x, accumulation, split)


@contextlib.contextmanager
def use_mm_backend(backend: Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor]) -> Iterator[None]:
    """Temporarily route the GEMM step through a mixed-VJP-compatible backend."""
    import tensorlbm.gemm_step as gemm_step

    previous = gemm_step._mm
    gemm_step._mm = backend
    try:
        yield
    finally:
        gemm_step._mm = previous


def _exact_mm(a: torch.Tensor, x: torch.Tensor, mode: str) -> torch.Tensor:
    del mode
    return torch.mm(a, x)


def _bf16_fp64_mm(a: torch.Tensor, x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode != "bfloat16":
        raise ValueError("the BF16 reference backend requires backward_precision='bfloat16'")
    return bf16_quantized_mm(a, x, accumulation="fp64")


def _bf16_fp32_mm(a: torch.Tensor, x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode != "bfloat16":
        raise ValueError("the BF16 reference backend requires backward_precision='bfloat16'")
    return bf16_quantized_mm(a, x, accumulation="fp32")


def _bf16_split_fp64_mm(a: torch.Tensor, x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode != "bfloat16":
        raise ValueError("the BF16 reference backend requires backward_precision='bfloat16'")
    return bf16_quantized_mm(a, x, accumulation="fp64", split=True)


def _bf16_split_fp32_mm(a: torch.Tensor, x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode != "bfloat16":
        raise ValueError("the BF16 reference backend requires backward_precision='bfloat16'")
    return bf16_quantized_mm(a, x, accumulation="fp32", split=True)


def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(reference)
    if float(denom) == 0.0:
        return 0.0 if float(torch.linalg.vector_norm(actual - reference)) == 0.0 else math.inf
    return float(torch.linalg.vector_norm(actual - reference) / denom)


def _normalized_error(actual: torch.Tensor, reference: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> float:
    scale = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(g)
    if float(scale) == 0.0:
        return 0.0 if float(torch.linalg.vector_norm(actual - reference)) == 0.0 else math.inf
    return float(torch.linalg.vector_norm(actual - reference) / scale)


def _matrix_case(name: str, a_shape: tuple[int, int], n: int, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(a_shape, generator=gen, dtype=torch.float64)
    x = torch.randn((a_shape[1], n), generator=gen, dtype=torch.float64).requires_grad_()
    g = torch.randn((a_shape[0], n), generator=gen, dtype=torch.float64)

    y_ref = torch.mm(a, x)
    variants = {
        "single_bf16_fp64": bf16_quantized_mm(a, x, accumulation="fp64"),
        "single_bf16_fp32": bf16_quantized_mm(a, x, accumulation="fp32"),
        "split_bf16_fp64": bf16_quantized_mm(a, x, accumulation="fp64", split=True),
        "split_bf16_fp32": bf16_quantized_mm(a, x, accumulation="fp32", split=True),
    }
    (dx_ref,) = torch.autograd.grad(y_ref, x, g)
    dx = {key: torch.autograd.grad(y, x, g)[0] for key, y in variants.items()}

    def metrics(value: torch.Tensor, bound: float) -> dict:
        normalized = _normalized_error(value, dx_ref, a, g)
        return {
            "relative_l2": _relative_l2(value, dx_ref),
            "normalized_error": normalized,
            "normalized_bound": bound,
            "within_bound": bool(normalized <= bound),
            "finite": bool(torch.isfinite(value).all()),
            "dtype": str(value.dtype),
        }

    results = {
        "single_bf16_fp64": metrics(dx["single_bf16_fp64"], NORMALIZED_BOUND),
        "single_bf16_fp32": metrics(dx["single_bf16_fp32"], NORMALIZED_BOUND),
        "split_bf16_fp64": metrics(dx["split_bf16_fp64"], SPLIT_NORMALIZED_BOUND),
        "split_bf16_fp32": metrics(dx["split_bf16_fp32"], SPLIT_NORMALIZED_BOUND),
    }
    single_accum_delta = _normalized_error(dx["single_bf16_fp32"], dx["single_bf16_fp64"], a, g)
    split_accum_delta = _normalized_error(dx["split_bf16_fp32"], dx["split_bf16_fp64"], a, g)
    forward_equal = all(torch.equal(y_ref, y) for y in variants.values())
    return {
        "name": name,
        "a_shape": list(a_shape),
        "x_shape": list(x.shape),
        "forward_bitwise_equal": bool(forward_equal),
        "variants": results,
        "single_accumulation_delta_normalized": single_accum_delta,
        "split_accumulation_delta_normalized": split_accum_delta,
        "pass": bool(
            forward_equal
            and all(item["within_bound"] and item["finite"] for item in results.values())
            and single_accum_delta <= 1.0e-6
            and split_accum_delta <= 1.0e-6
        ),
    }


def run_matrix_probe(seed: int = 20261229) -> dict:
    """Exercise the six matrix shapes used by the D3Q19 collision and its VJP."""
    cases = [
        ("moment_P", (4, 19)),
        ("packed_M", (19, 29)),
        ("split_linear_M", (19, 4)),
        ("split_quadratic_M", (19, 6)),
        ("moment_VJP_AT", (19, 4)),
        ("packed_VJP_MT", (29, 19)),
    ]
    return {
        "seed": seed,
        "bf16_epsilon": BF16_EPS,
        "normalized_bound": NORMALIZED_BOUND,
        "split_normalized_bound": SPLIT_NORMALIZED_BOUND,
        "cases": [_matrix_case(name, shape, 256, seed + i) for i, (name, shape) in enumerate(cases)],
    }


def _initial_state(shape: tuple[int, int, int], seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    rho = torch.ones(shape, dtype=torch.float64)
    ux = torch.full(shape, 0.02, dtype=torch.float64)
    zero = torch.zeros(shape, dtype=torch.float64)
    noise = 1.0e-4 * torch.randn((19,) + shape, generator=gen, dtype=torch.float64)
    return (equilibrium3d(rho, ux, zero, zero) + noise).requires_grad_()


def _rollout_loss_and_diagnostics(
    f0: torch.Tensor, steps: int, tau: float, backend: Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    from tensorlbm.d3q19 import C

    gen = torch.Generator().manual_seed(90421)
    probe = torch.randn(f0.shape, generator=gen, dtype=torch.float64)
    f = f0
    mass0 = f.detach().sum()
    momentum0 = torch.einsum("qc,qijk->c", C.to(f.dtype), f.detach())
    max_mass_drift = 0.0
    max_momentum_drift = 0.0
    with use_mm_backend(backend):
        for _ in range(steps):
            f = differentiable_step_gemm(
                f,
                tau,
                None,
                form="split",
                backward_precision="bfloat16" if backend is not _exact_mm else "float64",
            )
            mass = f.detach().sum()
            momentum = torch.einsum("qc,qijk->c", C.to(f.dtype), f.detach())
            max_mass_drift = max(max_mass_drift, abs(float(mass - mass0)))
            max_momentum_drift = max(max_momentum_drift, float(torch.linalg.vector_norm(momentum - momentum0)))
    loss = (f * probe).sum() + 1.0e-3 * f.square().mean()
    (grad,) = torch.autograd.grad(loss, f0)
    diagnostics = {
        "loss": float(loss.detach()),
        "grad_finite": bool(torch.isfinite(grad).all()),
        "mass_abs_drift": max_mass_drift,
        "momentum_abs_drift": max_momentum_drift,
        "final_finite": bool(torch.isfinite(f).all()),
    }
    return loss.detach(), grad.detach(), diagnostics


def run_rollout_probe(shape: tuple[int, int, int] = (6, 6, 6), steps: int = 40, seed: int = 7123) -> dict:
    """Compare exact, single-BF16 and split-BF16 VJPs on a periodic D3Q19 rollout."""
    if steps < 1 or any(n < 3 for n in shape):
        raise ValueError("rollout requires positive steps and lattice dimensions >= 3")
    backends = {
        "reference": _exact_mm,
        "single_bf16_fp64": _bf16_fp64_mm,
        "single_bf16_fp32": _bf16_fp32_mm,
        "split_bf16_fp64": _bf16_split_fp64_mm,
        "split_bf16_fp32": _bf16_split_fp32_mm,
    }
    checkpoints = []
    for n in sorted({1, 5, 10, 20, steps}):
        if n > steps:
            continue
        runs = {}
        for key, backend in backends.items():
            f0 = _initial_state(shape, seed)
            runs[key] = _rollout_loss_and_diagnostics(f0, n, 0.9, backend)
        loss_ref, grad_ref, diag_ref = runs["reference"]
        single_fp64 = _relative_l2(runs["single_bf16_fp64"][1], grad_ref)
        single_fp32 = _relative_l2(runs["single_bf16_fp32"][1], grad_ref)
        split_fp64 = _relative_l2(runs["split_bf16_fp64"][1], grad_ref)
        split_fp32 = _relative_l2(runs["split_bf16_fp32"][1], grad_ref)
        single_accum_delta = _relative_l2(runs["single_bf16_fp32"][1], runs["single_bf16_fp64"][1])
        split_accum_delta = _relative_l2(runs["split_bf16_fp32"][1], runs["split_bf16_fp64"][1])
        losses_equal = all(torch.equal(loss_ref, run[0]) for run in runs.values())
        diagnostics = {key: run[2] for key, run in runs.items()}
        finite = all(item["grad_finite"] and item["final_finite"] for item in diagnostics.values())
        checkpoints.append(
            {
                "steps": n,
                "loss_bitwise_equal": bool(losses_equal),
                "single_bf16_fp64_grad_relative_l2": single_fp64,
                "single_bf16_fp32_grad_relative_l2": single_fp32,
                "split_bf16_fp64_grad_relative_l2": split_fp64,
                "split_bf16_fp32_grad_relative_l2": split_fp32,
                "single_fp32_vs_fp64_accum_grad_relative_l2": single_accum_delta,
                "split_fp32_vs_fp64_accum_grad_relative_l2": split_accum_delta,
                "single_accumulation_delta_within_1e_6": bool(single_accum_delta <= 1.0e-6),
                "split_accumulation_delta_within_1e_6": bool(split_accum_delta <= 1.0e-6),
                "diagnostics": diagnostics,
                "single_bf16_within_limit": bool(single_fp64 <= 0.05 and single_fp32 <= 0.05),
                "pass": bool(
                    losses_equal
                    and finite
                    and split_fp64 <= 0.05
                    and split_fp32 <= 0.05
                ),
            }
        )
    return {
        "shape": list(shape),
        "tau": 0.9,
        "seed": seed,
        "accepted_path": "split_bf16_fp64",
        "gradient_relative_l2_limit": 0.05,
        "matrix_accumulation_delta_limit": 1.0e-6,
        "checkpoints": checkpoints,
        "pass": all(item["pass"] for item in checkpoints),
    }


def run_probe(shape: tuple[int, int, int] = (6, 6, 6), steps: int = 40) -> dict:
    matrix = run_matrix_probe()
    rollout = run_rollout_probe(shape=shape, steps=steps)
    return {
        "schema": SCHEMA,
        "matrix": matrix,
        "rollout": rollout,
        "all_pass": bool(all(case["pass"] for case in matrix["cases"]) and rollout["pass"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON evidence to this path")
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
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
