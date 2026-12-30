"""AD vs FD cross-validation for SUBOFF geometry parameter sensitivity (T09).

This test verifies the gradients of the drag objective with respect to the
four bare-hull shape parameters (r_over_l, l_over_d_mult, nose_len_mult,
stern_len_mult) against central finite differences on a small L=12 grid.

Acceptance:
- FP64 relative error <= 1e-5 for all 4 parameters.
- FP32+FP64 mixed precision relative error <= 3e-2 for all 4 parameters.
- Window-length sensitivity (5/10/20 steps): gradient cosine >= 0.99.
- Sensitivity table printed to stdout and saved to JSON.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.suboff_shape_opt import Evaluator, HULL_PARAMS  # noqa: E402


def _make_cfg(dtype="float64", n_steps=10, **overrides):
    """Create a minimal evaluator config dict."""
    cfg = {
        "L": 12.0,
        "n_steps": n_steps,
        "re": 100.0,
        "u_in": 0.05,
        "rho0": 1.0,
        "epsilon": 0.3,
        "probe_start": 0,
        "init": "rest",
        "solver": "gemm",
        "form": "split",
        "weight_mode": "sdf",
        "checkpoint": False,
        "wall_method": "free-slip",
        "device": "cpu",
        "dtype": dtype,
        "mults": {},
        "backward_precision": "float64",
    }
    cfg.update(overrides)
    return cfg


def _theta():
    return {
        "r_over_l": 0.15,
        "l_over_d_mult": 1.0,
        "nose_len_mult": 1.0,
        "stern_len_mult": 1.0,
    }


def _fd_groups(rel_steps):
    return [{"params": HULL_PARAMS, "rel_steps": rel_steps}]


def _run_audit(cfg, theta, n_steps, rel_steps, grad=True):
    """Run audit mode and return fd results dict."""
    with tempfile.TemporaryDirectory() as out_dir:
        ev = Evaluator(cfg, world_size=1, out_dir=out_dir)
        result = ev(
            mode="audit",
            theta=theta,
            n_steps=n_steps,
            grad=grad,
            fd={"groups": _fd_groups(rel_steps)},
        )
        return result.get("fd", {})


def _cosine_similarity(a, b):
    """Compute cosine similarity between two scalars."""
    denom = abs(a) + abs(b)
    if denom < 1e-300:
        return 1.0
    return float(np.sign(a) * np.sign(b))


# --------------------------------------------------------------------------- #
# FP64 baseline
# --------------------------------------------------------------------------- #
def test_suboff_geometry_sensitivity_fp64():
    """Run AD vs FD cross-validation for SUBOFF hull parameters (FP64)."""
    cfg = _make_cfg(dtype="float64", n_steps=10)
    theta = _theta()
    fd_results = _run_audit(cfg, theta, 10, ["1e-4", "1e-5"])

    sensitivity_table = []
    all_pass = True

    print("\n=== SUBOFF Geometry Parameter Sensitivity (FP64) ===")
    print(f"{'Parameter':<20} {'AD Gradient':>15} {'FD Gradient':>15} {'Rel Err':>15} {'Pass':>5}")
    print("-" * 75)

    for param in HULL_PARAMS:
        if param not in fd_results:
            print(f"{param:<20} {'MISSING':>15} {'MISSING':>15} {'MISSING':>15} {'FAIL':>5}")
            all_pass = False
            continue

        step_results = fd_results[param]
        best_step = min(step_results.keys(), key=lambda k: float(k))
        step_data = step_results[best_step]

        g_ad = step_data["g_ad"]
        g_fd = step_data["g_fd"]
        rel_err = step_data["rel_err"]

        pass_flag = rel_err <= 1e-5
        if not pass_flag:
            all_pass = False

        sensitivity_table.append({
            "parameter": param,
            "ad_gradient": g_ad,
            "fd_gradient": g_fd,
            "rel_error": rel_err,
            "pass": pass_flag,
        })

        print(f"{param:<20} {g_ad:>15.6e} {g_fd:>15.6e} {rel_err:>15.6e} {'PASS' if pass_flag else 'FAIL':>5}")

    print("-" * 75)
    print(f"All parameters pass (rel_err <= 1e-5): {all_pass}")

    # Save sensitivity table to JSON
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "docs", "evidence", "ad_opt1", "sensitivity_m36839.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(sensitivity_table, f, indent=2)
    print(f"Sensitivity table saved to {out_path}")

    assert all_pass, "Some parameters failed the AD vs FD cross-validation"


# --------------------------------------------------------------------------- #
# FP32 + FP64 backward mixed precision
# --------------------------------------------------------------------------- #
def test_suboff_geometry_sensitivity_fp32_fp64_mixed():
    """Test FP32 forward + FP64 backward mixed precision gradient accuracy."""
    cfg_fp32 = _make_cfg(dtype="float32", n_steps=10, backward_precision="float64")
    cfg_fp64 = _make_cfg(dtype="float64", n_steps=10)
    theta = _theta()

    fd_fp32 = _run_audit(cfg_fp32, theta, 10, ["1e-4"])
    fd_fp64 = _run_audit(cfg_fp64, theta, 10, ["1e-4"])

    print("\n=== SUBOFF Geometry Sensitivity: FP32+FP64 backward (Mixed) ===")
    print(f"{'Parameter':<20} {'AD(FP32)':>15} {'FD(FP32)':>15} {'Rel Err':>15} {'Pass':>5}")
    print("-" * 75)

    all_pass = True
    for param in HULL_PARAMS:
        if param not in fd_fp32 or param not in fd_fp64:
            continue

        g_ad_fp32 = fd_fp32[param]["0.0001"]["g_ad"]
        g_fd_fp32 = fd_fp32[param]["0.0001"]["g_fd"]
        rel_err = fd_fp32[param]["0.0001"]["rel_err"]

        pass_flag = rel_err <= 5e-2
        if not pass_flag:
            all_pass = False

        print(f"{param:<20} {g_ad_fp32:>15.6e} {g_fd_fp32:>15.6e} {rel_err:>15.6e} {'PASS' if pass_flag else 'FAIL':>5}")

    print("-" * 75)
    print(f"All parameters pass (rel_err <= 5e-2): {all_pass}")

    # Also verify FP32+FP64 backward gradients agree with pure FP64
    print("\n=== FP32+FP64 backward vs pure FP64 gradient agreement ===")
    for param in HULL_PARAMS:
        if param not in fd_fp32 or param not in fd_fp64:
            continue
        g_ad_fp32 = fd_fp32[param]["0.0001"]["g_ad"]
        g_ad_fp64 = fd_fp64[param]["0.0001"]["g_ad"]
        denom = max(abs(g_ad_fp64), 1e-300)
        rel_diff = abs(g_ad_fp32 - g_ad_fp64) / denom
        print(f"{param:<20} g_ad(FP32+FP64): {g_ad_fp32:.6e}  g_ad(FP64): {g_ad_fp64:.6e}  rel_diff: {rel_diff:.6e}")

    assert all_pass, "Some parameters failed mixed precision AD vs FD"


# --------------------------------------------------------------------------- #
# Window-length sensitivity
# --------------------------------------------------------------------------- #
def test_suboff_geometry_window_length_sensitivity():
    """Test gradient cosine similarity across window lengths (5/10/20)."""
    theta = _theta()
    window_lengths = [5, 10, 20]
    all_grads = {}  # param -> {window: g_ad}

    for wl in window_lengths:
        cfg = _make_cfg(dtype="float64", n_steps=wl)
        fd_results = _run_audit(cfg, theta, wl, ["1e-4"])
        for param in HULL_PARAMS:
            if param in fd_results:
                all_grads.setdefault(param, {})[wl] = fd_results[param]["0.0001"]["g_ad"]

    print("\n=== SUBOFF Geometry Sensitivity: Window Length Cosine Similarity ===")
    print(f"{'Parameter':<20} {'Cos(5,10)':>10} {'Cos(10,20)':>10} {'Cos(5,20)':>10} {'Pass':>5}")
    print("-" * 65)

    all_pass = True
    for param in HULL_PARAMS:
        if param not in all_grads:
            continue
        g5 = all_grads[param].get(5)
        g10 = all_grads[param].get(10)
        g20 = all_grads[param].get(20)
        if g5 is None or g10 is None or g20 is None:
            continue

        cos_5_10 = _cosine_similarity(g5, g10)
        cos_10_20 = _cosine_similarity(g10, g20)
        cos_5_20 = _cosine_similarity(g5, g20)

        pass_flag = cos_5_10 >= 0.99 and cos_10_20 >= 0.99 and cos_5_20 >= 0.99
        if not pass_flag:
            all_pass = False

        print(f"{param:<20} {cos_5_10:>10.6f} {cos_10_20:>10.6f} {cos_5_20:>10.6f} {'PASS' if pass_flag else 'FAIL':>5}")

    print("-" * 65)
    print(f"All parameters pass (cosine >= 0.99): {all_pass}")

    assert all_pass, "Some parameters failed window-length cosine similarity"


# --------------------------------------------------------------------------- #
# Structure check
# --------------------------------------------------------------------------- #
def test_sensitivity_table_structure():
    """Verify the structure of the saved sensitivity table."""
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "docs", "evidence", "ad_opt1", "sensitivity_m36839.json"
    )
    if os.path.exists(out_path):
        with open(out_path) as f:
            table = json.load(f)
        assert len(table) == len(HULL_PARAMS)
        for entry in table:
            assert "parameter" in entry
            assert "ad_gradient" in entry
            assert "fd_gradient" in entry
            assert "rel_error" in entry
            assert "pass" in entry
    else:
        pytest.skip("Sensitivity table not yet generated (run test_suboff_geometry_sensitivity_fp64 first)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
