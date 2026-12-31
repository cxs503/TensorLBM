"""Immutable, validated records for AD (differentiable) LBM performance micro benchmarks.

Schema: ``tensorlbm.performance.ad.r1``

Each benchmark measures forward + backward timing on a small D3Q19 grid
(container-scale: 4x4x4 or 5x5x5).  Results are serialisable to JSON for
CI regression guards.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any

_SCHEMA_VERSION = "tensorlbm.performance.ad.r1"
_GIT_SHA_PATTERN = re.compile(r"[0-9a-f]{40}\Z")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_float(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class AdBenchmarkSpec:
    """Inputs for a differentiable LBM micro benchmark."""

    shape: tuple[int, int, int] = (4, 4, 4)
    warmup_steps: int = 1
    measured_steps: int = 3
    tau: float = 0.6
    dtype_name: str = "float32"
    device: str = "cpu"
    collision: str = "bgk"  # bgk | mrt | cumulant

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or any(not _is_int(s) or s < 3 for s in self.shape):
            raise ValueError("shape must contain exactly three integers, each >= 3")
        if not _is_int(self.warmup_steps) or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        if not _is_int(self.measured_steps) or self.measured_steps < 1:
            raise ValueError("measured_steps must be a positive integer")
        if not _is_finite_float(self.tau) or self.tau <= 0.5:
            raise ValueError("tau must be finite and > 0.5")
        if self.dtype_name not in ("float32", "float64"):
            raise ValueError("dtype_name must be 'float32' or 'float64'")
        if self.device != "cpu":
            raise ValueError("ad benchmarks are CPU-only in CI")
        if self.collision not in ("bgk", "mrt", "cumulant"):
            raise ValueError("collision must be 'bgk', 'mrt', or 'cumulant'")


@dataclass(frozen=True)
class AdPerformanceArtifact:
    """Result of one differentiable LBM micro benchmark run."""

    schema_version: str
    git_sha: str
    backend: str = "torch"
    lattice: str = "D3Q19"
    collision: str = "bgk"
    device: str = "cpu"
    dtype_name: str = "float32"
    grid: tuple[int, int, int] = (4, 4, 4)
    warmup_steps: int = 1
    measured_steps: int = 3
    forward_median_seconds: float = 0.0
    backward_median_seconds: float = 0.0
    total_median_seconds: float = 0.0
    mlups: float = 0.0
    peak_memory_bytes: int | None = None
    gradient_norm: float | None = None
    forward_backward_ratio: float | None = None

    def __post_init__(self) -> None:
        if self.schema_version != _SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {_SCHEMA_VERSION!r}")
        if not isinstance(self.git_sha, str) or not _GIT_SHA_PATTERN.fullmatch(self.git_sha):
            raise ValueError("git_sha must be a 40-char lowercase hex SHA")
        if self.backend != "torch" or self.lattice != "D3Q19":
            raise ValueError("artifact must describe torch D3Q19")
        if self.collision not in ("bgk", "mrt", "cumulant"):
            raise ValueError("collision must be bgk/mrt/cumulant")
        AdBenchmarkSpec(
            shape=self.grid,
            warmup_steps=self.warmup_steps,
            measured_steps=self.measured_steps,
            tau=0.6,
            dtype_name=self.dtype_name,
            device=self.device,
            collision=self.collision,
        )
        for name, value in (
            ("forward_median_seconds", self.forward_median_seconds),
            ("backward_median_seconds", self.backward_median_seconds),
            ("total_median_seconds", self.total_median_seconds),
            ("mlups", self.mlups),
        ):
            if not _is_finite_float(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
        if self.total_median_seconds < self.forward_median_seconds:
            raise ValueError("total must >= forward")
        if self.backward_median_seconds < 0:
            raise ValueError("backward must be >= 0")
        if self.peak_memory_bytes is not None and (
            not _is_int(self.peak_memory_bytes) or self.peak_memory_bytes < 0
        ):
            raise ValueError("peak_memory_bytes must be None or non-negative int")
        if self.gradient_norm is not None and (
            not _is_finite_float(self.gradient_norm) or self.gradient_norm < 0
        ):
            raise ValueError("gradient_norm must be None or non-negative finite float")
        if self.forward_backward_ratio is not None and (
            not _is_finite_float(self.forward_backward_ratio)
            or self.forward_backward_ratio <= 0
        ):
            raise ValueError("forward_backward_ratio must be finite and > 0")


def artifact_to_dict(artifact: AdPerformanceArtifact) -> dict[str, Any]:
    """Convert a completed AD benchmark artifact for JSON serialisation."""
    return asdict(artifact)
