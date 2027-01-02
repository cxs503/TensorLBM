"""T13 AD performance micro benchmark — CI regression guard.

Runs the differentiable step on a tiny SUBOFF bare-hull case and verifies
three invariants that must hold for every production AD pipeline:

1. **Performance gate**: wall clock ≤ 10 s (CI budget).
2. **Gradient finiteness**: all parameter gradients are finite and non-zero.
3. **Precision consistency**: fp64 backward vs fp32 backward gradient
   relative error ≤ 1e-6 (the backward_precision switch must not corrupt
   the gradient).

Results are written to a JSON file with a fixed schema so downstream tools
can parse and compare across runs.

Run from repository root:
    PYTHONPATH=src pytest tests/test-theme-adapp-0101-1244-61_t13_micro_benchmark.py -v

Or as a standalone script:
    PYTHONPATH=src python tests/test-theme-adapp-0101-1244-61_t13_micro_benchmark.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

# ---------------------------------------------------------------------------
# Imports from the package
# ---------------------------------------------------------------------------
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    SuboffAdResult,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TASK_KEY = "theme-adapp-0101-1244-61"
L = 6  # lattice length — small enough for CI, large enough for non-trivial gradients
N_STEPS = 20
MAX_WALL_S = 10.0
GRAD_REL_TOL = 1e-6
RESULTS_DIR = Path(__file__).resolve().parent.parent / "docs" / "evidence" / "t13_micro_benchmark"

# Hull parameters with non-default values so all params affect the shape
DEFAULT_MULTS = {
    "l_over_d_mult": 1.05,
    "nose_len_mult": 1.1,
    "stern_len_mult": 0.9,
    "r_over_l": 1.0,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(
    backward_precision: str = "float64",
    n_steps: int = N_STEPS,
) -> SuboffAdConfig:
    """Create a minimal config for the tiny grid."""
    return SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        device="cpu",
        dtype="float64",
        backward_precision=backward_precision,
        solver="gemm",
        form="split",
        checkpoint=False,
        weight_mode="sdf",
    )


def _make_geometry(cfg: SuboffAdConfig) -> SuboffAdGeometry:
    """Create geometry with differentiable parameters."""
    return SuboffAdGeometry(
        cfg.grid,
        mults=DEFAULT_MULTS,
        epsilon=0.5,
        device=cfg.device,
        dtype=cfg.dt,
        weight_dtype="float64",
    )


def _run_backward(
    geom: SuboffAdGeometry,
    run: SuboffAdResult,
    config: SuboffAdConfig,
) -> dict[str, float]:
    """Run backward pass and collect parameter gradients."""
    loss = suboff_drag_loss(run, config)
    loss.backward()
    grads = {}
    for name in ("l_over_d_mult", "nose_len_mult", "stern_len_mult", "r_over_l"):
        p = getattr(geom.params, name)
        g = p.grad
        if g is None:
            grads[name] = float("nan")
        else:
            grads[name] = float(g.detach())
    return grads


def _rel_error(ad: float, ref: float) -> float:
    """|ad - ref| / max(|ad|, |ref|); 0 if both zero."""
    denom = max(abs(ad), abs(ref))
    if denom < 1e-30:
        return 0.0
    return abs(ad - ref) / denom


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fp64_result():
    """Run the differentiable step with fp64 backward precision."""
    cfg = _make_config(backward_precision="float64")
    geom = _make_geometry(cfg)
    t0 = time.perf_counter()
    run = suboff_bare_hull_rollout(geom, cfg)
    fwd_s = time.perf_counter() - t0
    grads = _run_backward(geom, run, cfg)
    return {
        "config": {"backward_precision": "float64", "n_steps": N_STEPS, "L": L},
        "fwd_s": fwd_s,
        "grads": grads,
    }


@pytest.fixture(scope="module")
def fp32_result():
    """Run the differentiable step with fp32 backward precision."""
    cfg = _make_config(backward_precision="float32")
    geom = _make_geometry(cfg)
    t0 = time.perf_counter()
    run = suboff_bare_hull_rollout(geom, cfg)
    fwd_s = time.perf_counter() - t0
    grads = _run_backward(geom, run, cfg)
    return {
        "config": {"backward_precision": "float32", "n_steps": N_STEPS, "L": L},
        "fwd_s": fwd_s,
        "grads": grads,
    }


def test_performance_gate_fp64(fp64_result):
    """Gate 1: wall clock ≤ 10 s for the tiny case."""
    wall_s = fp64_result["fwd_s"]
    assert wall_s <= MAX_WALL_S, (
        f"fp64 backward wall_s {wall_s:.3f} > {MAX_WALL_S:.1f} s"
    )


def test_performance_gate_fp32(fp32_result):
    """Gate 1: wall clock ≤ 10 s for the tiny case (fp32 arm)."""
    wall_s = fp32_result["fwd_s"]
    assert wall_s <= MAX_WALL_S, (
        f"fp32 backward wall_s {wall_s:.3f} > {MAX_WALL_S:.1f} s"
    )


def test_gradient_finite_fp64(fp64_result):
    """Gate 2: all parameter gradients are finite and non-zero."""
    for name, g in fp64_result["grads"].items():
        assert torch.isfinite(torch.tensor(g)), f"fp64 {name} gradient is not finite: {g}"
        assert abs(g) > 1e-15, f"fp64 {name} gradient is zero/near-zero: {g}"


def test_gradient_finite_fp32(fp32_result):
    """Gate 2: all parameter gradients are finite and non-zero (fp32 arm)."""
    for name, g in fp32_result["grads"].items():
        assert torch.isfinite(torch.tensor(g)), f"fp32 {name} gradient is not finite: {g}"
        assert abs(g) > 1e-15, f"fp32 {name} gradient is zero/near-zero: {g}"


def test_precision_consistency(fp64_result, fp32_result):
    """Gate 3: fp64 vs fp32 backward gradient relative error ≤ 1e-6."""
    for name in ("l_over_d_mult", "nose_len_mult", "stern_len_mult", "r_over_l"):
        g64 = fp64_result["grads"][name]
        g32 = fp32_result["grads"][name]
        rel = _rel_error(g64, g32)
        assert rel <= GRAD_REL_TOL, (
            f"{name}: fp64={g64:.6e}, fp32={g32:.6e}, rel_err={rel:.3e} > {GRAD_REL_TOL:.1e}"
        )


def test_results_schema(fp64_result, fp32_result):
    """Verify the result structure has all required fields."""
    required_keys = {"config", "fwd_s", "grads"}
    for label, result in [("fp64", fp64_result), ("fp32", fp32_result)]:
        assert required_keys.issubset(result.keys()), (
            f"{label} result missing keys: {required_keys - result.keys()}"
        )
        assert isinstance(result["fwd_s"], float)
        assert isinstance(result["grads"], dict)
        for name in DEFAULT_MULTS:
            assert name in result["grads"], f"{label} result missing grad for {name}"


def test_write_results_json():
    """Write the results JSON for downstream tools."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / "results.json"

    # Run both arms fresh
    cfg64 = _make_config(backward_precision="float64")
    geom64 = _make_geometry(cfg64)
    t0 = time.perf_counter()
    run64 = suboff_bare_hull_rollout(geom64, cfg64)
    fwd64_s = time.perf_counter() - t0
    grads64 = _run_backward(geom64, run64, cfg64)

    cfg32 = _make_config(backward_precision="float32")
    geom32 = _make_geometry(cfg32)
    t0 = time.perf_counter()
    run32 = suboff_bare_hull_rollout(geom32, cfg32)
    fwd32_s = time.perf_counter() - t0
    grads32 = _run_backward(geom32, run32, cfg32)

    # Compute consistency metrics
    consistency = {}
    for name in DEFAULT_MULTS:
        g64 = grads64[name]
        g32 = grads32[name]
        consistency[name] = {
            "fp64": g64,
            "fp32": g32,
            "rel_error": _rel_error(g64, g32),
            "pass": _rel_error(g64, g32) <= GRAD_REL_TOL,
        }

    output = {
        "task_key": TASK_KEY,
        "schema": "tensorlbm.t13-micro-benchmark/v1",
        "L": L,
        "n_steps": N_STEPS,
        "max_wall_s": MAX_WALL_S,
        "grad_rel_tol": GRAD_REL_TOL,
        "arms": {
            "fp64": {
                "backward_precision": "float64",
                "fwd_s": fwd64_s,
                "grads": grads64,
                "performance_pass": fwd64_s <= MAX_WALL_S,
            },
            "fp32": {
                "backward_precision": "float32",
                "fwd_s": fwd32_s,
                "grads": grads32,
                "performance_pass": fwd32_s <= MAX_WALL_S,
            },
        },
        "consistency": consistency,
        "all_pass": all(
            c["pass"] for c in consistency.values()
        ) and all(
            arm["performance_pass"] for arm in {
                "fp64": {"performance_pass": fwd64_s <= MAX_WALL_S},
                "fp32": {"performance_pass": fwd32_s <= MAX_WALL_S},
            }.values()
        ),
    }

    with open(result_path, "w") as fh:
        json.dump(output, fh, indent=2)

    # Verify the written file is valid JSON
    with open(result_path) as fh:
        loaded = json.load(fh)
    assert loaded["all_pass"] is True, "Not all gates passed"
    assert loaded["task_key"] == TASK_KEY


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "--tb=short"]))
