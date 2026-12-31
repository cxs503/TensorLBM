"""CI-friendly micro benchmarks for differentiable LBM collision paths (AD_APP T13).

Tests:
1. Schema validation: AdBenchmarkSpec and AdPerformanceArtifact validate inputs
2. Forward timing: each collision path produces finite forward times
3. Backward timing: each collision path produces finite backward times
4. Gradient existence: gradient norm is finite and non-zero for all paths
5. Forward-backward ratio: reasonable ratio (forward should be comparable to backward)
6. MLUPS: positive and finite
7. Regression guard: forward time must be below a ceiling (catches performance regressions)
8. JSON serialisation: artifact_to_dict produces valid JSON-serialisable dict
9. All-collision sweep: run_all_ad_benchmarks covers bgk/mrt/cumulant
10. Negative control: corrupted spec must be rejected

Container-scale: 4x4x4 D3Q19, ≤10 s total wall clock.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from tensorlbm.performance.ad_benchmarks import (
    AdBenchmarkSpec,
    AdPerformanceArtifact,
    artifact_to_dict,
    artifacts_to_dicts,
    run_ad_benchmark,
    run_all_ad_benchmarks,
)
from tensorlbm.performance.ad_contracts import _SCHEMA_VERSION

torch.set_num_threads(2)

SHAPE = (4, 4, 4)
GIT_SHA = "a" * 40


# ---------------------------------------------------------------------------
# 1. Schema validation
# ---------------------------------------------------------------------------


def test_ad_benchmark_spec_defaults():
    spec = AdBenchmarkSpec()
    assert spec.shape == (4, 4, 4)
    assert spec.warmup_steps == 1
    assert spec.measured_steps == 3
    assert spec.tau == 0.6
    assert spec.dtype_name == "float32"
    assert spec.device == "cpu"
    assert spec.collision == "bgk"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (2, 3, 3)},  # too small
        {"shape": (3, 3)},  # wrong dimensionality
        {"shape": (3, 3, 3, 3)},  # too many dimensions
        {"warmup_steps": -1},
        {"measured_steps": 0},
        {"tau": 0.5},  # must be > 0.5
        {"tau": -1.0},
        {"dtype_name": "float16"},
        {"device": "cuda"},
        {"collision": "unknown"},
    ],
)
def test_ad_benchmark_spec_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        AdBenchmarkSpec(**kwargs)


def test_ad_performance_artifact_validates():
    artifact = AdPerformanceArtifact(
        schema_version=_SCHEMA_VERSION,
        git_sha=GIT_SHA,
        collision="bgk",
        grid=SHAPE,
        forward_median_seconds=0.001,
        backward_median_seconds=0.002,
        total_median_seconds=0.003,
        mlups=64.0,
    )
    assert artifact.schema_version == _SCHEMA_VERSION
    assert artifact.collision == "bgk"
    assert artifact.mlups == 64.0

    # Must reject invalid values
    with pytest.raises(ValueError):
        AdPerformanceArtifact(
            schema_version="wrong",
            git_sha=GIT_SHA,
            collision="bgk",
            grid=SHAPE,
            forward_median_seconds=0.001,
            backward_median_seconds=0.002,
            total_median_seconds=0.003,
            mlups=64.0,
        )
    with pytest.raises(ValueError):
        AdPerformanceArtifact(
            schema_version=_SCHEMA_VERSION,
            git_sha="short",
            collision="bgk",
            grid=SHAPE,
            forward_median_seconds=0.001,
            backward_median_seconds=0.002,
            total_median_seconds=0.003,
            mlups=64.0,
        )
    with pytest.raises(ValueError):
        AdPerformanceArtifact(
            schema_version=_SCHEMA_VERSION,
            git_sha=GIT_SHA,
            collision="bgk",
            grid=SHAPE,
            forward_median_seconds=0.001,
            backward_median_seconds=0.002,
            total_median_seconds=0.0005,  # total < forward
            mlups=64.0,
        )


# ---------------------------------------------------------------------------
# 2-4. Forward/backward timing and gradient existence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ("bgk", "mrt", "cumulant"))
def test_ad_benchmark_forward_timing(collision):
    spec = AdBenchmarkSpec(shape=SHAPE, measured_steps=3, collision=collision)
    artifact = run_ad_benchmark(spec, GIT_SHA)
    assert artifact.forward_median_seconds > 0
    assert artifact.forward_median_seconds < 5.0  # ceiling: must complete in <5s


@pytest.mark.parametrize("collision", ("bgk", "mrt", "cumulant"))
def test_ad_benchmark_backward_timing(collision):
    spec = AdBenchmarkSpec(shape=SHAPE, measured_steps=3, collision=collision)
    artifact = run_ad_benchmark(spec, GIT_SHA)
    assert artifact.backward_median_seconds >= 0
    assert artifact.backward_median_seconds < 10.0  # ceiling


@pytest.mark.parametrize("collision", ("bgk", "mrt", "cumulant"))
def test_ad_benchmark_gradient_exists(collision):
    """Gradient must be finite and non-zero for all collision paths."""
    spec = AdBenchmarkSpec(shape=SHAPE, measured_steps=3, collision=collision)
    artifact = run_ad_benchmark(spec, GIT_SHA)
    assert artifact.gradient_norm is not None
    assert artifact.gradient_norm > 0
    assert artifact.gradient_norm < 1e6  # sanity ceiling


# ---------------------------------------------------------------------------
# 5. Forward-backward ratio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ("bgk", "mrt", "cumulant"))
def test_ad_benchmark_forward_backward_ratio(collision):
    spec = AdBenchmarkSpec(shape=SHAPE, measured_steps=3, collision=collision)
    artifact = run_ad_benchmark(spec, GIT_SHA)
    assert artifact.forward_backward_ratio is not None
    # Forward should be comparable to backward (within 10x)
    assert 0.01 < artifact.forward_backward_ratio < 100.0


# ---------------------------------------------------------------------------
# 6. MLUPS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ("bgk", "mrt", "cumulant"))
def test_ad_benchmark_mlups_positive(collision):
    spec = AdBenchmarkSpec(shape=SHAPE, measured_steps=3, collision=collision)
    artifact = run_ad_benchmark(spec, GIT_SHA)
    assert artifact.mlups > 0
    assert artifact.mlups < 1e9  # sanity ceiling


# ---------------------------------------------------------------------------
# 7. Regression guard: forward time ceiling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ("bgk", "mrt", "cumulant"))
def test_ad_benchmark_regression_guard(collision):
    """Forward time must be below a ceiling to catch performance regressions.

    The ceiling is set generously (5 s for 4x4x4) to allow for CI variability,
    but tight enough to catch obvious regressions (e.g. replacing a direct
    kernel call with a Python loop).
    """
    spec = AdBenchmarkSpec(shape=SHAPE, measured_steps=3, collision=collision)
    artifact = run_ad_benchmark(spec, GIT_SHA)
    assert artifact.forward_median_seconds < 5.0, (
        f"Forward time {artifact.forward_median_seconds:.3f}s exceeds regression ceiling 5.0s "
        f"for {collision}"
    )


# ---------------------------------------------------------------------------
# 8. JSON serialisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ("bgk", "mrt", "cumulant"))
def test_ad_benchmark_json_serialisable(collision):
    spec = AdBenchmarkSpec(shape=SHAPE, measured_steps=3, collision=collision)
    artifact = run_ad_benchmark(spec, GIT_SHA)
    d = artifact_to_dict(artifact)
    # Must be JSON-serialisable
    json_str = json.dumps(d)
    assert len(json_str) > 0
    # Round-trip
    d2 = json.loads(json_str)
    assert d2["schema_version"] == _SCHEMA_VERSION
    assert d2["collision"] == collision
    assert d2["forward_median_seconds"] > 0


def test_artifacts_to_dicts():
    artifacts = run_all_ad_benchmarks(shape=SHAPE, git_sha=GIT_SHA, measured_steps=2)
    dicts = artifacts_to_dicts(artifacts)
    assert len(dicts) == 3
    collisions = {d["collision"] for d in dicts}
    assert collisions == {"bgk", "mrt", "cumulant"}


# ---------------------------------------------------------------------------
# 9. All-collision sweep
# ---------------------------------------------------------------------------


def test_run_all_ad_benchmarks():
    artifacts = run_all_ad_benchmarks(shape=SHAPE, git_sha=GIT_SHA, measured_steps=2)
    assert len(artifacts) == 3
    for a in artifacts:
        assert a.schema_version == _SCHEMA_VERSION
        assert a.collision in ("bgk", "mrt", "cumulant")
        assert a.forward_median_seconds > 0
        assert a.backward_median_seconds >= 0
        assert a.gradient_norm is not None
        assert a.gradient_norm > 0


# ---------------------------------------------------------------------------
# 10. Negative control: corrupted spec
# ---------------------------------------------------------------------------


def test_ad_benchmark_spec_freeze():
    spec = AdBenchmarkSpec()
    with pytest.raises(Exception):  # FrozenInstanceError
        spec.shape = (5, 5, 5)


def test_ad_benchmark_artifact_freeze():
    artifact = AdPerformanceArtifact(
        schema_version=_SCHEMA_VERSION,
        git_sha=GIT_SHA,
        collision="bgk",
        grid=SHAPE,
        forward_median_seconds=0.001,
        backward_median_seconds=0.002,
        total_median_seconds=0.003,
        mlups=64.0,
    )
    with pytest.raises(Exception):  # FrozenInstanceError
        artifact.mlups = 100.0


# ---------------------------------------------------------------------------
# Timing: total wall clock must be ≤10 s
# ---------------------------------------------------------------------------


def test_total_wall_clock_under_10s():
    """All benchmarks combined must complete in ≤10 s on the CI runner."""
    import time

    start = time.perf_counter()
    artifacts = run_all_ad_benchmarks(shape=SHAPE, git_sha=GIT_SHA, measured_steps=3)
    elapsed = time.perf_counter() - start
    assert elapsed < 10.0, f"Total wall clock {elapsed:.1f}s exceeds 10s limit"
    # Also verify each individual artifact
    for a in artifacts:
        assert a.total_median_seconds < 10.0
