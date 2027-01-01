"""Gates for the checkpoint peak-RSS root-cause study (theme-adapp-0101-0247-28).

The committed ledger ``docs/theme-adapp-0101-0247-28/results.json`` records the SUBOFF
differentiable rollout (L=16, 48 steps, float64, fresh child ``VmHWM``) under the inherited
allocator (``default``) and with the allocator's dynamic mmap threshold pinned (``pinned``).

Contracts pinned here:

1. the committed ledger reproduces the earlier *direction* (checkpoint peak RSS above plain
   under the inherited allocator), and the direction collapses once the allocator threshold is
   pinned (ratio ~1) -- i.e. the inflation is allocator retention, not live tensor memory;
2. the fused force-accumulation strategy lowers the pinned peak to at most half of plain;
3. every arm reproduces the plain loss and geometry gradient within ``GRADIENT_RTOL``
   (fp64), and the two arms differ in nothing but the reduction order;
4. a fresh small-grid run of the reference strategy matches the library drag loss and geometry
   gradient (rel. err <= 1e-12) and its checkpoint/plain pair is bit-identical;
5. the child worker emits the documented schema and accepts the pinned allocator environment.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[1]
_BENCH = _REPO / "benchmarks" / "theme-adapp-0101-0247-28_checkpoint_peak_rss_rootcause.py"
_LEDGER = _REPO / "docs" / "theme-adapp-0101-0247-28" / "results.json"

_spec = importlib.util.spec_from_file_location("rootcause_bench", _BENCH)
assert _spec.loader is not None
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def _ledger() -> dict:
    return json.loads(_LEDGER.read_text(encoding="utf-8"))


def test_committed_ledger_schema_and_arms() -> None:
    ledger = _ledger()
    assert ledger["schema"] == "tensorlbm-suboff-ad-checkpoint-peak-rss-rootcause-v1"
    assert ledger["config"]["L"] == 16.0
    assert ledger["config"]["steps"] == 48
    assert ledger["config"]["dtype"] == "float64"
    for mode in ("default", "pinned"):
        runs = ledger["runs"][mode]
        for arm in ("baseline", "plain", "checkpoint", "fused_plain", "fused_ckpt"):
            assert arm in runs, f"{mode}/{arm} missing"
            stats = runs[arm]["vmhwm_kb"]
            assert stats["n"] >= (1 if arm == "baseline" else 2)
            assert stats["min"] > 0 and stats["median"] > 0
        # the pinned mode must really have carried the allocator environment, and the
        # default mode must not have inherited it
        expected = "131072" if mode == "pinned" else ""
        for arm in ("plain", "checkpoint", "fused_plain", "fused_ckpt"):
            assert runs[arm]["mmap_threshold_env"] == expected


def test_committed_ledger_direction_and_allocator_attribution() -> None:
    ledger = _ledger()
    checks = ledger["checks"]
    d_ratio = checks["default"]["peak_ratio"]["checkpoint_over_plain"]
    p_ratio = checks["pinned"]["peak_ratio"]["checkpoint_over_plain"]
    # 1. inherited allocator: checkpoint peak RSS above plain (the recorded direction)
    assert d_ratio["median"] > 1.0
    assert d_ratio["min"] > 1.0
    # 2. pinned allocator: direction collapses towards 1
    assert 0.95 <= p_ratio["median"] <= 1.05
    assert p_ratio["median"] < d_ratio["median"]
    # 3. pinning lowers the plain peak substantially (allocator retention fraction > 0.2)
    assert ledger["verdicts"]["default_allocator_retention_fraction_plain"] > 0.2
    assert ledger["verdicts"]["default_checkpoint_inflates_peak_rss"] is True
    assert ledger["verdicts"]["pinned_checkpoint_ratio_near_one"] is True
    assert ledger["verdicts"]["pinned_checkpoint_ratio_below_default"] is True


def test_committed_ledger_fused_strategy_reduction() -> None:
    ledger = _ledger()
    checks = ledger["checks"]["pinned"]
    fused_ratio = checks["peak_ratio"]["fused_ckpt_over_plain"]
    fused_plain_ratio = checks["peak_ratio"]["fused_plain_over_plain"]
    assert fused_ratio["median"] <= 0.5
    assert fused_ratio["max"] <= 0.5
    assert fused_plain_ratio["median"] < 1.0
    assert ledger["verdicts"]["fused_ckpt_reduces_pinned_peak"] is True


def test_committed_ledger_gradient_and_loss_consistency() -> None:
    ledger = _ledger()
    for mode in ("default", "pinned"):
        checks = ledger["checks"][mode]
        assert checks["loss_consistent"] is True
        assert checks["gradient_consistent"] is True
        assert checks["max_gradient_relative_error"] <= B.GRADIENT_RTOL
        assert checks["loss_relative_error_vs_plain"]["checkpoint"] == 0.0
        assert checks["gradient_relative_error_vs_plain"]["checkpoint"] == 0.0
        for arm in ("fused_plain", "fused_ckpt"):
            assert checks["loss_relative_error_vs_plain"][arm] <= B.GRADIENT_RTOL
            assert checks["gradient_relative_error_vs_plain"][arm] <= B.GRADIENT_RTOL


def _small_problem(length: float, steps: int):
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry

    cfg = SuboffAdConfig(L=length, n_steps=steps, device="cpu", dtype="float64")
    geom = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
    return cfg, geom


def _library_loss_grad(length: float, steps: int, checkpoint: bool):
    from tensorlbm.suboff_ad import suboff_bare_hull_rollout, suboff_drag_loss

    cfg, geom = _small_problem(length, steps)
    cfg.checkpoint = checkpoint
    param = geom.params.l_over_d_mult
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    return float(loss.item()), float(param.grad.item())


def _fused_loss_grad(length: float, steps: int, checkpoint: bool):
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry

    cfg, geom = _small_problem(length, steps)
    param = geom.params.l_over_d_mult
    loss = B.fused_force_drag_loss(geom, cfg, checkpoint=checkpoint)
    loss.backward()
    return float(loss.item()), float(param.grad.item())


def test_fused_strategy_matches_library_on_small_grid() -> None:
    ref_loss, ref_grad = _library_loss_grad(8.0, 6, checkpoint=False)
    fp_loss, fp_grad = _fused_loss_grad(8.0, 6, checkpoint=False)
    fc_loss, fc_grad = _fused_loss_grad(8.0, 6, checkpoint=True)
    for loss, grad in ((fp_loss, fp_grad), (fc_loss, fc_grad)):
        assert B._rel(loss, ref_loss) <= 1e-12
        assert B._rel(grad, ref_grad) <= 1e-12
    # the checkpointed and plain fused arms differ only by checkpointing -> bit-identical
    assert fp_loss == fc_loss
    assert fp_grad == fc_grad


def test_child_worker_schema_and_pinned_env() -> None:
    env = dict(os.environ)
    env.update(
        {
            "ROOTCAUSE_ARM": "fused_ckpt",
            "ROOTCAUSE_L": "8.0",
            "ROOTCAUSE_STEPS": "4",
            "PYTHONPATH": str(_REPO / "src"),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            **B.PINNED_ENV,
        }
    )
    proc = subprocess.run(
        [sys.executable, str(_BENCH), "--child"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    record = json.loads(proc.stdout.strip().splitlines()[-1])
    assert record["arm"] == "fused_ckpt"
    assert record["mmap_threshold_env"] == "131072"
    assert record["vmhwm_kb"] > 0
    ref_loss, ref_grad = _library_loss_grad(8.0, 4, checkpoint=False)
    assert B._rel(record["loss"], ref_loss) <= 1e-12
    assert B._rel(record["grad"], ref_grad) <= 1e-12
