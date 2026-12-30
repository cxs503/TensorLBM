"""Segment-based gradient checkpointing for the differentiable LBM rollout (AD_APP / T07).

The production differentiable rollout (:func:`tensorlbm.autograd_path.rollout`) wraps *every*
step in ``torch.utils.checkpoint`` (``use_reentrant=False``) when ``checkpoint=True``, so the
activation memory stays near-flat but the backward replays the forward of every single step.
This module adds the missing middle of the Griewank/Walther tradeoff curve: a *segment* of
``K`` steps is wrapped in one checkpoint call, so

* peak memory  ~ O(K * state)  (independent of the total step count),
* backward replay cost ~ (n_steps / K - 1) * K  extra forward steps,

and ``K`` is a free knob from ``1`` (per-step, the existing behaviour) to ``n_steps``
(whole-rollout checkpoint, minimum memory / maximum replay).  ``K = 0`` selects plain autograd
(no checkpointing, the full-graph baseline).

Segment-length rule (pinned by the gradient-consistency test): ``torch.utils.checkpoint``
(``use_reentrant=False``) in this torch release rejects a graph whose checkpointed segments have
*unequal* lengths (a tail segment shorter than ``K`` raises ``CheckpointError`` — the
``weak_holders``/``recomp_counter`` bookkeeping assumes every segment saves the same number of
tensors).  The prototype therefore checkpoints only the *full* ``K``-step segments and runs the
tail ``n_steps % K`` steps as plain autograd (their activations stay in the graph, so the peak
memory is ``O(K + (n_steps % K))`` — still independent of the total step count).  For ``K`` that
divides ``n_steps`` (the accounting grid below uses ``K`` in ``{1, 2, 4, 8, 10, 20, 40}``) there
is no tail and the peak is exactly ``O(K)``.

The prototype is a drop-in for the same step functions as ``rollout``
(:func:`tensorlbm.autograd_path.differentiable_step` or
:func:`tensorlbm.gemm_step.differentiable_step_gemm`), with the same boundary / soft-solid /
probe semantics.  The convective-outlet time recursion is supported: the chained outlet face is
an explicit segment input/output, so it stays in the autograd graph across segments.

The accounting driver uses a plain periodic D3Q19 grid (no solid, no boundaries — the same
``differentiable_step_gemm`` operator, no extra geometry dependency), so it runs on any torch
installation.

Usage (from the repository root, ``PYTHONPATH=src``)::

    # gradient-consistency + peak-memory/time accounting for every K, one subprocess per K
    python3 examples/theme-adapp-1229-1538-45_ckpt_segment.py --nx 48 --ny 17 --nz 17 --steps 40 --mode all

    # a single K (used by the ``all`` driver; prints one JSON line)
    python3 examples/theme-adapp-1229-1538-45_ckpt_segment.py --nx 48 --ny 17 --nz 17 --steps 40 --mode single --K 4

The ``all`` driver writes ``runs/theme-adapp-1229-1538-45_ckpt_segment.json`` with one row per
``K``: ``peak_rss_mb`` / ``setup_rss_mb`` / ``rollout_rss_mb`` (``resource.getrusage`` max RSS,
per-process; the rollout's own contribution is the peak minus the setup baseline), ``wall_s``
(forward + backward), the loss and the ``f0``/``tau`` gradient norms, and the relative gradient
difference against the ``K = 0`` (plain autograd) row.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.utils.checkpoint

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.gemm_step import differentiable_step_gemm, equilibrium_plane

__all__ = ["segment_checkpoint_rollout", "run_one", "main"]

_REPO_ROOT = Path(__file__).resolve().parents[1]


def segment_checkpoint_rollout(
    f: torch.Tensor,
    n_steps: int,
    tau: float | torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    checkpoint_interval: int = 1,
    return_probes: bool = False,
    probe_start: int = 0,
    inlet=None,
    outlet=None,
    walls=None,
    soft=None,
    step_fn=None,
    step_kwargs: dict | None = None,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Rollout with segment-based gradient checkpointing.

    ``checkpoint_interval`` is the number of steps per checkpoint segment:

    * ``0`` — plain autograd, no checkpointing (the full-graph baseline);
    * ``1`` — per-step checkpointing (the existing ``rollout(checkpoint=True)`` behaviour);
    * ``K`` — one checkpoint per ``K``-step segment (peak memory ~ O(K * state)).

    Full ``K``-step segments are checkpointed; the tail ``n_steps % K`` steps (when ``K`` does
    not divide ``n_steps``) run as plain autograd so every checkpointed segment has the same
    length (see the module docstring for why).  All other arguments match
    :func:`tensorlbm.autograd_path.rollout`: ``return_probes`` collects the per-step
    post-stream / pre-bounce-back probes from ``probe_start`` onward (usable together with
    checkpointing; the probes stay in the autograd graph), and the ``inlet`` / ``outlet`` /
    ``walls`` / ``soft`` / ``mask`` / ``step_fn`` / ``step_kwargs`` arguments are passed through
    to the step unchanged.  A convective outlet chains its own previous face across segments
    (the face is an explicit segment input/output).
    """
    if return_probes and not 0 <= probe_start < n_steps:
        raise ValueError(
            f"probe_start must be in [0, {n_steps}) when return_probes=True, got {probe_start}"
        )
    if not 0 <= checkpoint_interval <= n_steps:
        raise ValueError(
            f"checkpoint_interval must be in [0, {n_steps}], got {checkpoint_interval}"
        )
    step = step_fn if step_fn is not None else differentiable_step
    extra = dict(step_kwargs) if step_kwargs else {}
    convective = outlet is not None and outlet.method == "convective"
    need_probe = return_probes or convective
    probes: list[torch.Tensor] | None = [] if return_probes else None
    outlet_face: torch.Tensor | None = None

    def _run_steps(f_in: torch.Tensor, outlet_prev: torch.Tensor | None, n: int, start: int):
        """Run ``n`` plain steps from ``start``; return (f, seg_probes, outlet_prev)."""
        f_seg = f_in
        seg_probes: list[torch.Tensor] = []
        for i in range(n):
            step_idx = start + i
            out = step(
                f_seg,
                tau,
                mask,
                return_probe=need_probe,
                inlet=inlet,
                outlet=outlet,
                walls=walls,
                outlet_prev=outlet_prev,
                soft=soft,
                **extra,
            )
            if need_probe:
                f_seg, prob = out
                if return_probes and step_idx >= probe_start:
                    seg_probes.append(prob)
                if convective:
                    outlet_prev = prob[..., -1:]
            else:
                f_seg = out
        return f_seg, seg_probes, outlet_prev

    if checkpoint_interval == 0:
        # plain autograd: the whole trajectory stays in the graph
        f, probes_out, outlet_face = _run_steps(f, outlet_face, n_steps, 0)
        return (f, probes_out) if return_probes else f

    # checkpoint the full K-step segments; the tail (n_steps % K) runs as plain autograd
    n_full = n_steps // checkpoint_interval
    for seg_idx in range(n_full):
        seg_start = seg_idx * checkpoint_interval

        def _segment(
            f_in: torch.Tensor,
            outlet_prev: torch.Tensor | None,
            seg_start: int = seg_start,
        ):
            return _run_steps(f_in, outlet_prev, checkpoint_interval, seg_start)

        f, seg_probes, outlet_face = torch.utils.checkpoint.checkpoint(
            _segment, f, outlet_face, use_reentrant=False
        )
        if return_probes:
            probes.extend(seg_probes)

    tail = n_steps - n_full * checkpoint_interval
    if tail:
        f, tail_probes, outlet_face = _run_steps(f, outlet_face, tail, n_full * checkpoint_interval)
        if return_probes:
            probes.extend(tail_probes)

    return (f, probes) if return_probes else f


def run_one(
    nx: int,
    ny: int,
    nz: int,
    steps: int,
    K: int,
    *,
    device: str = "cpu",
    seed: int = 0,
) -> dict:
    """Run one ``K`` on a plain periodic D3Q19 grid: forward + backward, return the accounting row."""
    torch.manual_seed(seed)
    # stable D3Q19 equilibrium initial field (uniform rho, small ux) + 1e-3 perturbation:
    # the GEMM step keeps it near-equilibrium, so the loss stays bounded over the rollout
    feq = equilibrium_plane(1.0, 0.05, 0.0, 0.0, torch.float64, device)
    f0 = feq.expand(19, nz, ny, nx).contiguous() + 1e-3 * torch.randn(
        19, nz, ny, nx, dtype=torch.float64, device=device
    )
    f0 = f0.requires_grad_(True)
    tau = torch.tensor(0.8, dtype=torch.float64, device=device, requires_grad=True)
    rss_setup_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    t0 = time.perf_counter()
    f = segment_checkpoint_rollout(
        f0,
        steps,
        tau,
        None,
        checkpoint_interval=K,
        step_fn=differentiable_step_gemm,
    )
    loss = (f**2).mean()
    t_fwd = time.perf_counter() - t0

    t0 = time.perf_counter()
    g_f0, g_tau = torch.autograd.grad(loss, [f0, tau])
    t_bwd = time.perf_counter() - t0

    rss_now = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "steps": steps,
        "K": K,
        "device": device,
        "loss": float(loss.detach()),
        "g_f0_norm": float(g_f0.norm().item()),
        "g_tau": float(g_tau.item()),
        "forward_s": t_fwd,
        "backward_s": t_bwd,
        "wall_s": t_fwd + t_bwd,
        "peak_rss_mb": rss_now,
        "setup_rss_mb": rss_setup_mb,
        "rollout_rss_mb": rss_now - rss_setup_mb,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nx", type=int, default=48)
    p.add_argument("--ny", type=int, default=17)
    p.add_argument("--nz", type=int, default=17)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--mode", choices=("single", "all"), default="all")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if a.mode == "single":
        row = run_one(a.nx, a.ny, a.nz, a.steps, a.K, device=a.device, seed=a.seed)
        print(json.dumps(row, sort_keys=True), flush=True)
        return 0

    # ``all``: one subprocess per K so each peak-RSS reading is process-local
    ks = [0, 1, 2, 4, 8, 10, 20, 40]
    ks = [k for k in ks if k <= a.steps]
    rows = []
    for k in ks:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--nx",
            str(a.nx),
            "--ny",
            str(a.ny),
            "--nz",
            str(a.nz),
            "--steps",
            str(a.steps),
            "--mode",
            "single",
            "--K",
            str(k),
            "--device",
            a.device,
            "--seed",
            str(a.seed),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError(f"K={k} failed rc={proc.returncode}: {proc.stderr[-500:]}")
        rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    # relative gradient difference against the plain-autograd (K=0) row
    base = next(r for r in rows if r["K"] == 0)
    for r in rows:
        if r["K"] != 0:
            r["g_f0_rel_diff"] = abs(r["g_f0_norm"] - base["g_f0_norm"]) / max(
                abs(base["g_f0_norm"]), 1e-30
            )
            r["g_tau_rel_diff"] = abs(r["g_tau"] - base["g_tau"]) / max(abs(base["g_tau"]), 1e-30)
        else:
            r["g_f0_rel_diff"] = None
            r["g_tau_rel_diff"] = None

    out_path = (
        Path(a.out) if a.out else _REPO_ROOT / "runs" / "theme-adapp-1229-1538-45_ckpt_segment.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": rows}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
