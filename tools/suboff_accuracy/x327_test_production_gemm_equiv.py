#!/usr/bin/env python3
"""Tests for :mod:`tools.suboff_accuracy.x327_production_gemm_equiv` (X327).

Verifies the production-configuration GEMM-vs-eager equivalence measurement:
the full SUBOFF soft-geometry chain (soft hull + equilibrium inlet + copy outlet +
free-slip walls + probe + soft bounce-back) must agree between ``differentiable_step``
(eager) and ``differentiable_step_gemm`` (GEMM) to <= 1e-6 at fp64.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tools.suboff_accuracy.x327_production_gemm_equiv import (
    rel,
    run_production_comparison,
)

# Small enough for CI, large enough to hold the soft hull.
L = 12.0
STEPS = 20


def test_production_config_runs_both_solvers() -> None:
    """Both solvers must complete on the production config without error."""
    res = run_production_comparison(L, STEPS, torch.float64)
    assert res["grid"] == [int(6 * L), int(2.1 * L), int(2.1 * L)]
    assert res["steps"] == STEPS
    assert res["dtype"] == "float64"
    assert torch.isfinite(torch.tensor(res["cd_gemm"]))
    assert torch.isfinite(torch.tensor(res["cd_eager"]))


def test_field_equivalence_fp64() -> None:
    """Final-state field must agree to <= 1e-6 at fp64 (production config)."""
    res = run_production_comparison(L, STEPS, torch.float64)
    assert res["field_max_rel_diff"] <= 1e-6, (
        f"field max rel diff {res['field_max_rel_diff']:.2e} > 1e-6"
    )


def test_probe_force_equivalence_fp64() -> None:
    """Probe force (post-stream / pre-bounce-back) must agree to <= 1e-6 at fp64."""
    res = run_production_comparison(L, STEPS, torch.float64)
    assert res["probe_force_rel_diff"] <= 1e-6, (
        f"probe force rel diff {res['probe_force_rel_diff']:.2e} > 1e-6"
    )


def test_drag_coef_equivalence_fp64() -> None:
    """Window-mean drag coefficient must agree to <= 1e-6 at fp64."""
    res = run_production_comparison(L, STEPS, torch.float64)
    assert res["drag_coef_rel_diff"] <= 1e-6, (
        f"drag coef rel diff {res['drag_coef_rel_diff']:.2e} > 1e-6"
    )


def test_pass_flag() -> None:
    """The pass_1e6 flag must be True when all three gates hold."""
    res = run_production_comparison(L, STEPS, torch.float64)
    assert res["pass_1e6"] is True


def test_cli_check() -> None:
    """The CLI must run end-to-end and write the evidence JSON."""
    out = Path("docs/suboff_accuracy/X327_test_cli_evidence.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "tools/suboff_accuracy/x327_production_gemm_equiv.py",
                "--L", "12", "--steps", "10", "--dtype", "fp64",
                "--output", str(out),
            ],
            capture_output=True, text=True, timeout=300,
        )
        assert proc.returncode == 0, f"CLI rc={proc.returncode}: {proc.stderr[-500:]}"
        doc = json.loads(out.read_text(encoding="utf-8"))
        assert doc["pass_1e6"] is True
        assert doc["field_max_rel_diff"] <= 1e-6
    finally:
        if out.exists():
            out.unlink()


def test_mutation_field_perturbation_detected() -> None:
    """A perturbed field must be detected by the rel() gate (mutation discriminant)."""
    cfg = SuboffAdConfig(L=L, n_steps=STEPS, device="cpu", dtype="float64", solver="gemm")
    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=torch.float64)
    run = suboff_bare_hull_rollout(geom, cfg)
    f_pert = run.f.clone()
    f_pert[0, 0, 0, 0] += 1e-3  # single-cell perturbation
    assert rel(f_pert, run.f) > 1e-6
    assert rel(run.f, run.f) == 0.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
