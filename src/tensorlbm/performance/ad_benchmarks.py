"""Differentiable LBM micro benchmarks for CI regression guards.

Measures forward + backward timing on small D3Q19 grids (container-scale:
4x4x4 or 5x5x5).  Each benchmark path is a callable ``f, tau -> f`` built
from out-of-place torch ops that keep the autograd graph.

Supported collision operators:
  - BGK  (single-component relaxation)
  - MRT  (multiple-relaxation-time, diagonal relaxation matrix)
  - Cumulant (central-moment based, third-order accurate)

Each benchmark returns an ``AdPerformanceArtifact`` with forward, backward,
and total timing, plus MLUPS and optional gradient norm.

Usage (CI):
    from tensorlbm.performance.ad_benchmarks import run_ad_benchmark
    from tensorlbm.performance.ad_contracts import AdBenchmarkSpec

    spec = AdBenchmarkSpec(shape=(4, 4, 4), measured_steps=3, collision="bgk")
    artifact = run_ad_benchmark(spec, git_sha="a" * 40)
    print(artifact.forward_median_seconds, artifact.backward_median_seconds)
"""

from __future__ import annotations

from statistics import median
from time import perf_counter
from typing import Any, Callable

import torch

from ..d3q19 import equilibrium3d
from ..solver3d import collide_bgk3d, stream3d
from .ad_contracts import AdBenchmarkSpec, AdPerformanceArtifact, artifact_to_dict

_SCHEMA_VERSION = "tensorlbm.performance.ad.r1"


def _build_initial_state(spec: AdBenchmarkSpec) -> torch.Tensor:
    """Create a deterministic equilibrium-like D3Q19 state for AD benchmarking."""
    rho = torch.ones(spec.shape, dtype=getattr(torch, spec.dtype_name), device=spec.device)
    zero = torch.zeros_like(rho)
    return equilibrium3d(rho, zero, zero, zero)


def _collide_fn(spec: AdBenchmarkSpec) -> Callable:
    """Return the collision function for the specified collision type."""
    if spec.collision == "bgk":
        return collide_bgk3d
    elif spec.collision == "mrt":
        from ..solver3d import collide_mrt3d
        return collide_mrt3d
    elif spec.collision == "cumulant":
        from ..cumulant import collide_cumulant_d3q19
        return collide_cumulant_d3q19
    else:
        raise ValueError(f"unknown collision type: {spec.collision}")


def run_ad_benchmark(
    spec: AdBenchmarkSpec,
    git_sha: str,
    clock: Callable[[], float] = perf_counter,
) -> AdPerformanceArtifact:
    """Run a differentiable LBM micro benchmark and return timing artifacts.

    Measures:
    - Forward step time (collision + streaming, autograd-enabled)
    - Backward step time (gradient of loss w.r.t. f0)
    - Total time (forward + backward)
    - MLUPS (million lattice updates per second)
    - Gradient norm (L2 norm of df0 gradient)
    """
    if not git_sha:
        raise ValueError("git_sha must be non-empty")

    collide = _collide_fn(spec)
    dtype = getattr(torch, spec.dtype_name)
    f0 = _build_initial_state(spec).detach().clone().requires_grad_(True)
    tau_tensor = torch.tensor(spec.tau, dtype=dtype, device=spec.device, requires_grad=False)

    # Warmup
    f = f0.clone()
    for _ in range(spec.warmup_steps):
        f = collide(f, spec.tau)
        f = stream3d(f)

    # Forward measurement
    forward_times: list[float] = []
    backward_times: list[float] = []
    grad_norms: list[float] = []

    for _ in range(spec.measured_steps):
        f = f0.clone()
        f.requires_grad_(True)

        # Forward
        start = clock()
        for _ in range(spec.warmup_steps):
            f = collide(f, spec.tau)
            f = stream3d(f)
        # Measured forward steps
        for _ in range(spec.measured_steps):
            f = collide(f, spec.tau)
            f = stream3d(f)
        forward_time = clock() - start
        forward_times.append(forward_time)

        # Backward (gradient of loss w.r.t. f0)
        start = clock()
        loss = f.mean()
        loss.backward()
        backward_time = clock() - start
        backward_times.append(backward_time)

        # Gradient norm: compute w.r.t. f0 (the leaf tensor)
        if f0.grad is not None:
            grad_norms.append(float(f0.grad.norm().item()))

    fwd_median = float(median(forward_times))
    bwd_median = float(median(backward_times))
    total_median = fwd_median + bwd_median

    cells = spec.shape[0] * spec.shape[1] * spec.shape[2]
    mlups = cells / fwd_median / 1_000_000.0

    grad_norm = float(median(grad_norms)) if grad_norms else None
    fwd_bwd_ratio = fwd_median / bwd_median if bwd_median > 0 else None

    return AdPerformanceArtifact(
        schema_version=_SCHEMA_VERSION,
        git_sha=git_sha,
        backend="torch",
        lattice="D3Q19",
        collision=spec.collision,
        device=spec.device,
        dtype_name=spec.dtype_name,
        grid=spec.shape,
        warmup_steps=spec.warmup_steps,
        measured_steps=spec.measured_steps,
        forward_median_seconds=fwd_median,
        backward_median_seconds=bwd_median,
        total_median_seconds=total_median,
        mlups=mlups,
        peak_memory_bytes=None,
        gradient_norm=grad_norm,
        forward_backward_ratio=fwd_bwd_ratio,
    )


def run_all_ad_benchmarks(
    shape: tuple[int, int, int] = (4, 4, 4),
    git_sha: str = "unknown",
    measured_steps: int = 3,
) -> list[AdPerformanceArtifact]:
    """Run all supported collision types and return artifacts list."""
    artifacts = []
    for collision in ("bgk", "mrt", "cumulant"):
        spec = AdBenchmarkSpec(
            shape=shape,
            measured_steps=measured_steps,
            collision=collision,
        )
        artifact = run_ad_benchmark(spec, git_sha)
        artifacts.append(artifact)
    return artifacts


def artifacts_to_dicts(artifacts: list[AdPerformanceArtifact]) -> list[dict[str, Any]]:
    """Convert a list of artifacts to dicts for JSON serialisation."""
    return [artifact_to_dict(a) for a in artifacts]
