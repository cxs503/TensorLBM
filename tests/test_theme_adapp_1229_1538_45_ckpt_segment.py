"""Gradient-consistency tests for the segment-based gradient checkpointing prototype (AD_APP / T07).

The prototype (:func:`examples.theme-adapp-1229-1538-45_ckpt_segment.segment_checkpoint_rollout`)
wraps a *segment* of ``K`` differentiable LBM steps in one ``torch.utils.checkpoint`` call
(``use_reentrant=False``).  These tests pin the contract:

1. every ``K`` in ``{1, 2, 4, 8}`` (and a non-dividing ``K = 16`` with its plain-autograd tail)
   reproduces the plain-autograd (``K = 0``) loss and the ``f0`` / ``tau`` gradients of the same
   discrete objective to fp64 tolerance (1e-6 relative);
2. the ``K = 1`` per-step mode is bit-identical to the existing per-step checkpointing;
3. invalid ``checkpoint_interval`` values are rejected;
4. the accounting driver (``--mode single``) emits a parseable JSON row with the peak-RSS /
   wall-time fields.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm

_EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "theme-adapp-1229-1538-45_ckpt_segment.py"
)
_spec = importlib.util.spec_from_file_location("theme_adapp_ckpt_segment", _EXAMPLE)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
segment_checkpoint_rollout = _mod.segment_checkpoint_rollout

DEVICE = "cpu"
DT = torch.float64


def _loss_and_grads(f0, tau, steps, K):
    """Loss = mean(f_final^2); return (loss, dloss/df0, dloss/dtau)."""
    f = segment_checkpoint_rollout(
        f0,
        steps,
        tau,
        None,
        checkpoint_interval=K,
        step_fn=differentiable_step_gemm,
    )
    loss = (f**2).mean()
    g_f0, g_tau = torch.autograd.grad(loss, [f0, tau])
    return loss.detach(), g_f0, g_tau


@pytest.fixture()
def case():
    torch.manual_seed(7)
    nz, ny, nx = 4, 4, 8
    f0 = torch.randn(19, nz, ny, nx, dtype=DT, device=DEVICE, requires_grad=True)
    tau = torch.tensor(0.8, dtype=DT, device=DEVICE, requires_grad=True)
    return f0, tau


def test_segment_checkpoint_gradients_match_plain(case) -> None:
    """Every K in {1,2,4,8} reproduces the plain-autograd (K=0) gradients to 1e-6."""
    f0, tau = case
    steps = 8
    loss_plain, g_f0_plain, g_tau_plain = _loss_and_grads(f0, tau, steps, 0)
    for K in (1, 2, 4, 8):
        loss_k, g_f0_k, g_tau_k = _loss_and_grads(f0, tau, steps, K)
        assert torch.allclose(loss_k, loss_plain, rtol=1e-12), f"K={K} loss"
        rel_f0 = (g_f0_k - g_f0_plain).norm() / g_f0_plain.norm()
        rel_tau = abs(g_tau_k - g_tau_plain) / max(abs(g_tau_plain), 1e-30)
        assert rel_f0 <= 1e-6, f"K={K} f0 gradient rel diff {rel_f0:.3e}"
        assert rel_tau <= 1e-6, f"K={K} tau gradient rel diff {rel_tau:.3e}"


def test_non_dividing_K_tail_matches_plain(case) -> None:
    """K=16 with 40 steps (tail 8 steps as plain autograd) still matches plain to 1e-6."""
    f0, tau = case
    steps = 40
    loss_plain, g_f0_plain, g_tau_plain = _loss_and_grads(f0, tau, steps, 0)
    for K in (16, 13):
        loss_k, g_f0_k, g_tau_k = _loss_and_grads(f0, tau, steps, K)
        assert torch.allclose(loss_k, loss_plain, rtol=1e-12), f"K={K} loss"
        rel_f0 = (g_f0_k - g_f0_plain).norm() / g_f0_plain.norm()
        rel_tau = abs(g_tau_k - g_tau_plain) / max(abs(g_tau_plain), 1e-30)
        assert rel_f0 <= 1e-6, f"K={K} f0 gradient rel diff {rel_f0:.3e}"
        assert rel_tau <= 1e-6, f"K={K} tau gradient rel diff {rel_tau:.3e}"


def test_perstep_mode_matches_existing_checkpoint(case) -> None:
    """K=1 (per-step) is bit-identical to the existing per-step torch.utils.checkpoint."""
    f0, tau = case
    steps = 8

    def existing(f_in):
        f = f_in
        for _ in range(steps):
            f = torch.utils.checkpoint.checkpoint(
                lambda x: differentiable_step_gemm(x, tau), f, use_reentrant=False
            )
        return f

    loss_new, g_f0_new, g_tau_new = _loss_and_grads(f0, tau, steps, 1)
    f = existing(f0)
    loss_old = (f**2).mean()
    g_f0_old, g_tau_old = torch.autograd.grad(loss_old, [f0, tau])
    assert torch.equal(loss_new, loss_old.detach())
    assert torch.allclose(g_f0_new, g_f0_old, rtol=1e-12, atol=1e-14)
    assert torch.allclose(g_tau_new, g_tau_old, rtol=1e-12)


def test_invalid_checkpoint_interval_rejected(case) -> None:
    f0, tau = case
    with pytest.raises(ValueError):
        segment_checkpoint_rollout(f0, 8, tau, None, checkpoint_interval=-1)
    with pytest.raises(ValueError):
        segment_checkpoint_rollout(f0, 8, tau, None, checkpoint_interval=9)


def test_accounting_driver_emits_json_row() -> None:
    """``--mode single`` emits one parseable JSON row with the accounting fields."""
    proc = subprocess.run(
        [
            sys.executable,
            str(_EXAMPLE),
            "--nx",
            "16",
            "--ny",
            "8",
            "--nz",
            "8",
            "--steps",
            "8",
            "--mode",
            "single",
            "--K",
            "2",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    row = json.loads(proc.stdout.strip().splitlines()[-1])
    for key in (
        "K",
        "loss",
        "g_f0_norm",
        "g_tau",
        "forward_s",
        "backward_s",
        "wall_s",
        "peak_rss_mb",
        "setup_rss_mb",
        "rollout_rss_mb",
    ):
        assert key in row, f"missing {key}"
    assert row["K"] == 2
    assert row["peak_rss_mb"] > 0
