"""T09 Geometry parameter sensitivity ranking for SUBOFF shape optimization.

This test produces a **ranked table** of the four bare-hull shape parameters
(r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult) by absolute scaled
AD gradient magnitude on a container-micro grid (L=12, D3Q19, 10 steps, FP64).

The ranking tells the optimizer "which parameter to move first" — a decision
input for the geometry-optimization confirmation run.

Acceptance:
- Container L=12, D3Q19, 10 steps, FP64 runs geometry + audit.
- Outputs `docs/evidence/ad_opt1/sensitivity_ranking_m37518.json` with
  4 hull params sorted by |g_scaled| descending + threshold flag.
- pytest >= 3 pass; site_gate = [].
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

# --------------------------------------------------------------------------- #
# helpers (mirrors test_suboff_shape_opt_sensitivity_m36839.py)
# --------------------------------------------------------------------------- #

def _make_cfg(dtype="float64", n_steps=10, **overrides):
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


# --------------------------------------------------------------------------- #
# T09: sensitivity ranking
# --------------------------------------------------------------------------- #

def test_sensitivity_ranking_fp64():
    """Run L=12 FP64 audit and produce a ranked sensitivity table.

    The table is sorted by |g_scaled| descending. A parameter is flagged
    `worth_optimizing` if |g_scaled| > 1e-4 (a heuristic threshold: the
    gradient is large enough that a small relative change will move the
    objective measurably).
    """
    cfg = _make_cfg(dtype="float64", n_steps=10)
    theta = _theta()

    fd_results = _run_audit(cfg, theta, 10, ["1e-4"])

    # Extract scaled gradients: g_scaled = g_ad * theta0
    scaled_grads = {}
    g_ad_by_param = {}
    for param in HULL_PARAMS:
        # Use the first (best) step result
        step_key = min(fd_results[param].keys(), key=lambda k: float(k))
        g_ad = fd_results[param][step_key]["g_ad"]
        g_ad_by_param[param] = g_ad
        scaled_grads[param] = g_ad * theta[param]

    # Rank by absolute scaled gradient (descending)
    ranked = sorted(scaled_grads.items(), key=lambda kv: abs(kv[1]), reverse=True)

    threshold = 1e-4
    ranking_table = []
    for rank, (param, g_scaled) in enumerate(ranked, start=1):
        ranking_table.append({
            "rank": rank,
            "parameter": param,
            "g_ad": float(g_ad_by_param[param]),
            "g_scaled": float(g_scaled),
            "abs_g_scaled": float(abs(g_scaled)),
            "worth_optimizing": abs(g_scaled) > threshold,
        })

    # Print the ranking
    print("\n=== T09 Geometry Parameter Sensitivity Ranking (FP64, L=12, 10 steps) ===")
    print(f"{'Rank':>4} {'Parameter':<20} {'g_ad':>18} {'g_scaled':>18} {'|g_scaled|':>12} {'Optimize?':>10}")
    print("-" * 85)
    for entry in ranking_table:
        print(
            f"{entry['rank']:>4} {entry['parameter']:<20} "
            f"{entry['g_ad']:>18.6e} {entry['g_scaled']:>18.6e} "
            f"{entry['abs_g_scaled']:>12.6e} "
            f"{'YES' if entry['worth_optimizing'] else 'no':>10}"
        )
    print("-" * 85)
    n_worth = sum(1 for e in ranking_table if e["worth_optimizing"])
    print(f"Worth optimizing (|g_scaled| > {threshold}): {n_worth}/{len(ranking_table)}")

    # Save to evidence
    evidence_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "docs", "evidence", "ad_opt1"
    )
    os.makedirs(evidence_dir, exist_ok=True)
    out_path = os.path.join(evidence_dir, "sensitivity_ranking_m37518.json")
    with open(out_path, "w") as f:
        json.dump({
            "task_key": "theme-adapp-1231-1527-21",
            "config": {"L": 12.0, "n_steps": 10, "dtype": "float64", "world_size": 1},
            "theta0": theta,
            "threshold": threshold,
            "ranking": ranking_table,
        }, f, indent=2)
    print(f"Sensitivity ranking saved to {out_path}")

    # Assertions
    assert len(ranking_table) == len(HULL_PARAMS), "All 4 hull params must be ranked"
    assert ranking_table[0]["rank"] == 1
    # Verify descending order
    for i in range(len(ranking_table) - 1):
        assert ranking_table[i]["abs_g_scaled"] >= ranking_table[i + 1]["abs_g_scaled"], \
            f"Ranking not descending: {ranking_table[i]['parameter']} ({ranking_table[i]['abs_g_scaled']}) < {ranking_table[i+1]['parameter']} ({ranking_table[i+1]['abs_g_scaled']})"
    # At least one parameter should be worth optimizing (the gradient should be non-trivial)
    assert n_worth >= 1, "At least one parameter should have |g_scaled| > 1e-4"


def test_sensitivity_ranking_structure():
    """Verify the saved ranking JSON has the expected structure."""
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "docs", "evidence", "ad_opt1",
        "sensitivity_ranking_m37518.json"
    )
    if not os.path.exists(out_path):
        pytest.skip("Ranking not yet generated (run test_sensitivity_ranking_fp64 first)")

    with open(out_path) as f:
        data = json.load(f)

    assert "ranking" in data
    assert len(data["ranking"]) == len(HULL_PARAMS)
    for entry in data["ranking"]:
        assert "rank" in entry
        assert "parameter" in entry
        assert "g_ad" in entry
        assert "g_scaled" in entry
        assert "abs_g_scaled" in entry
        assert "worth_optimizing" in entry
        assert entry["parameter"] in HULL_PARAMS
        assert isinstance(entry["worth_optimizing"], bool)


def test_ranking_consistency_across_runs():
    """Two runs with the same config should produce the same ranking order."""
    cfg = _make_cfg(dtype="float64", n_steps=10)
    theta = _theta()

    rankings = []
    for _ in range(2):
        fd_results = _run_audit(cfg, theta, 10, ["1e-4"])

        scaled_grads = {}
        for param in HULL_PARAMS:
            step_key = min(fd_results[param].keys(), key=lambda k: float(k))
            g_ad = fd_results[param][step_key]["g_ad"]
            scaled_grads[param] = g_ad * theta[param]

        ranked = sorted(scaled_grads.items(), key=lambda kv: abs(kv[1]), reverse=True)
        rankings.append([p for p, _ in ranked])

    assert rankings[0] == rankings[1], \
        f"Ranking order differs between runs: {rankings[0]} vs {rankings[1]}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
