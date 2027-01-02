"""T07 verification-debt: zero-shared re-verification of the merged segment-checkpoint
prototype's gradient-consistency claim on the *production* SUBOFF configuration.

The merged prototype (``examples/theme-adapp-1229-1538-45_ckpt_segment.py``) was only
gradient-checked on a plain periodic D3Q19 grid (no solid, no boundaries).  This test
re-verifies the same claim on the production SUBOFF chain (GEMM solver + soft-geometry
SDF weight + equilibrium inlet + copy outlet + free-slip walls, **float64**) using a
*zero-shared* segment-checkpoint rollout written from scratch here (no import of the
prototype's ``segment_checkpoint_rollout``).

Pre-declared acceptance (see CLAIMS theme-adapp-0102-0737-20):
  * for every K in {0,1,2,4,8,13} the full gradient vector (f0, tau, and all seven
    geometry parameters) matches the K=0 plain-autograd reference to rel <= 1e-6;
  * K=1 (per-step checkpoint) is bit-identical to the existing
    ``autograd_path.rollout(checkpoint=True)`` per-step checkpointing (rel == 0);
  * the tail-segment case K=13 with n_steps=40 (tail = 40 % 13 = 11 plain steps)
    still matches to rel <= 1e-6.

The test is self-contained: it rebuilds a fresh computation graph for every arm so no
gradient accumulates across arms. Pytest writes the evidence to its temporary
directory. The standalone CLI accepts ``--output`` for a fresh receipt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.utils.checkpoint

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorlbm.autograd_path import obstacle_force, rollout  # noqa: E402
from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
)

# Pre-declared acceptance tolerances (do not relax after seeing results).
REL_TOL = 1e-6
K_ARMS = (0, 1, 2, 4, 8, 13)
N_STEPS = 40
L = 12.0

_RECEIPT_NAME = "theme-adapp-0102-0737-20_t07_segment_ckpt_verify.json"


def _make_config() -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=N_STEPS,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        solver="gemm",
        form="split",
        weight_mode="sdf",
        checkpoint=False,  # checkpointing is applied by the rollout wrapper below
        wall_method="free-slip",
        device="cpu",
        dtype="float64",
    )


def _zero_shared_segment_rollout(
    f0: torch.Tensor,
    n_steps: int,
    tau: torch.Tensor,
    weight: torch.Tensor,
    cfg: SuboffAdConfig,
    *,
    K: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Zero-shared segment-checkpoint rollout of the production SUBOFF GEMM chain.

    Written from scratch for this verification (no import of the merged prototype).
    ``K=0`` runs plain autograd; ``K=1`` wraps each step in one
    ``torch.utils.checkpoint`` call; ``K>1`` wraps each full ``K``-step segment in one
    checkpoint call and runs the tail ``n_steps % K`` steps as plain autograd (so every
    checkpointed segment has the same length, which this torch release requires).
    """
    if not 0 <= K <= n_steps:
        raise ValueError(f"K must be in [0, {n_steps}], got {K}")
    inlet, outlet, walls = cfg.specs
    step_kwargs = {
        "weight": weight,
        "form": cfg.form,
        "backward_precision": cfg.backward_precision,
        "inlet": inlet,
        "outlet": outlet,
        "walls": walls,
        "return_probe": True,
    }

    def _one_step(f_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return differentiable_step_gemm(f_in, tau, None, **step_kwargs)

    def _run_plain(f_in: torch.Tensor, n: int, start: int):
        f_seg = f_in
        seg_probes: list[torch.Tensor] = []
        for i in range(n):
            f_seg, prob = _one_step(f_seg)
            if start + i >= 0:  # probe_start = 0 in the production config
                seg_probes.append(prob)
        return f_seg, seg_probes

    f = f0
    probes: list[torch.Tensor] = []
    if K == 0:
        f, probes = _run_plain(f, n_steps, 0)
        return f, probes

    n_full = n_steps // K
    for seg_idx in range(n_full):
        seg_start = seg_idx * K

        def _segment(f_in: torch.Tensor, seg_start: int = seg_start):
            return _run_plain(f_in, K, seg_start)

        f, seg_probes = torch.utils.checkpoint.checkpoint(_segment, f, use_reentrant=False)
        probes.extend(seg_probes)

    tail = n_steps - n_full * K
    if tail:
        f, tail_probes = _run_plain(f, tail, n_full * K)
        probes.extend(tail_probes)
    return f, probes


def _run_arm(K: int, seed: int = 0) -> dict:
    """Build a fresh production chain, run the zero-shared rollout at segment length K,
    backward the window-mean drag, and return the loss + full gradient vector."""
    torch.manual_seed(seed)
    cfg = _make_config()
    geom = SuboffAdGeometry(
        cfg.grid, cfg.mults, epsilon=cfg.epsilon, device=cfg.device, dtype=cfg.dt
    )
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=cfg.dt, device=cfg.device)
    f0 = initial_field(w, cfg)
    f0.retain_grad()
    tau = torch.tensor(cfg.tau, dtype=cfg.dt, device=cfg.device, requires_grad=True)
    f, probes = _zero_shared_segment_rollout(f0, cfg.n_steps, tau, w, cfg, K=K)
    solid = 1.0 - w
    fx = torch.stack([obstacle_force(p, solid)[0] for p in probes]).mean()
    loss = cfg.drag_coefficient(fx, r_over_l=geom.params.r_over_l)
    loss.backward()
    grads = {
        "f0": f0.grad.detach().clone(),
        "tau": tau.grad.detach().clone(),
    }
    for name in (
        "r_over_l",
        "sail_scale",
        "fin_scale",
        "l_over_d_mult",
        "nose_len_mult",
        "stern_len_mult",
        "sail_x_mult",
    ):
        g = getattr(geom.params, name).grad
        grads[name] = g.detach().clone() if g is not None else torch.zeros(())
    return {"loss": float(loss.detach()), "grads": grads}


def _run_perstep_reference(seed: int = 0) -> dict:
    """The existing production per-step checkpointing: ``rollout(checkpoint=True)``."""
    torch.manual_seed(seed)
    cfg = _make_config()
    geom = SuboffAdGeometry(
        cfg.grid, cfg.mults, epsilon=cfg.epsilon, device=cfg.device, dtype=cfg.dt
    )
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=cfg.dt, device=cfg.device)
    f0 = initial_field(w, cfg)
    f0.retain_grad()
    tau = torch.tensor(cfg.tau, dtype=cfg.dt, device=cfg.device, requires_grad=True)
    inlet, outlet, walls = cfg.specs
    f, probes = rollout(
        f0,
        cfg.n_steps,
        tau,
        None,
        step_fn=differentiable_step_gemm,
        step_kwargs={"weight": w, "form": cfg.form, "backward_precision": cfg.backward_precision},
        checkpoint=True,
        return_probes=True,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        probe_start=0,
    )
    solid = 1.0 - w
    fx = torch.stack([obstacle_force(p, solid)[0] for p in probes]).mean()
    loss = cfg.drag_coefficient(fx, r_over_l=geom.params.r_over_l)
    loss.backward()
    grads = {
        "f0": f0.grad.detach().clone(),
        "tau": tau.grad.detach().clone(),
    }
    for name in (
        "r_over_l",
        "sail_scale",
        "fin_scale",
        "l_over_d_mult",
        "nose_len_mult",
        "stern_len_mult",
        "sail_x_mult",
    ):
        g = getattr(geom.params, name).grad
        grads[name] = g.detach().clone() if g is not None else torch.zeros(())
    return {"loss": float(loss.detach()), "grads": grads}


def _rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative difference of two tensors against the magnitude of the reference ``a``."""
    denom = a.abs().max()
    if denom.item() == 0.0:
        return 0.0 if b.abs().max().item() == 0.0 else float("inf")
    return float(((a - b).abs().max() / denom).item())


def _full_vector_rel(ref_grads: dict, cand_grads: dict) -> dict:
    """Per-component and max relative difference between two gradient dicts."""
    out = {}
    for name in ref_grads:
        out[name] = _rel_diff(ref_grads[name], cand_grads[name])
    out["max"] = max(out.values())
    return out


def _verify_segment_checkpoint_gradient_consistency(evidence_path: Path) -> None:
    """Every K in {0,1,2,4,8,13} matches the K=0 plain-autograd reference to rel <= 1e-6."""
    ref = _run_arm(0)
    rows = []
    for K in K_ARMS:
        arm = _run_arm(K)
        diff = _full_vector_rel(ref["grads"], arm["grads"])
        loss_diff = abs(ref["loss"] - arm["loss"]) / max(abs(ref["loss"]), 1e-300)
        ok = diff["max"] <= REL_TOL and loss_diff <= REL_TOL
        rows.append(
            {
                "K": K,
                "loss": arm["loss"],
                "loss_rel_diff": loss_diff,
                "grad_rel_diff": diff,
                "pass": bool(ok),
            }
        )
        assert ok, (
            f"K={K} failed: max grad rel diff {diff['max']:.3e} > {REL_TOL}, loss rel {loss_diff:.3e}"
        )
    # Persist the evidence (zero hand-copy: every number comes from the tensors above).
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence = {
        "task_key": "theme-adapp-0102-0737-20",
        "description": (
            "Zero-shared re-verification of the merged segment-checkpoint prototype's "
            "gradient-consistency claim on the production SUBOFF configuration "
            "(GEMM + soft-geometry SDF + equilibrium inlet + copy outlet + free-slip walls, "
            "float64, L=12, 40 steps). K=0 is the plain-autograd reference."
        ),
        "config": {
            "L": L,
            "n_steps": N_STEPS,
            "re": 1000.0,
            "u_in": 0.06,
            "rho0": 1.0,
            "epsilon": 0.5,
            "solver": "gemm",
            "form": "split",
            "weight_mode": "sdf",
            "wall_method": "free-slip",
            "dtype": "float64",
            "device": "cpu",
        },
        "rel_tol": REL_TOL,
        "reference": {"K": 0, "loss": ref["loss"]},
        "arms": rows,
        "all_pass": all(r["pass"] for r in rows),
    }
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(
            f"K={r['K']:>2}  loss={r['loss']:.10e}  loss_rel={r['loss_rel_diff']:.3e}  "
            f"max_grad_rel={r['grad_rel_diff']['max']:.3e}  pass={r['pass']}"
        )
    print(f"EVIDENCE -> {evidence_path}")


def test_segment_checkpoint_gradient_consistency_production(tmp_path: Path) -> None:
    _verify_segment_checkpoint_gradient_consistency(tmp_path / _RECEIPT_NAME)


def test_k1_bit_identical_to_perstep_checkpoint() -> None:
    """K=1 (zero-shared per-step checkpoint) is bit-identical to rollout(checkpoint=True)."""
    ref = _run_perstep_reference()
    arm = _run_arm(1)
    diff = _full_vector_rel(ref["grads"], arm["grads"])
    loss_diff = abs(ref["loss"] - arm["loss"]) / max(abs(ref["loss"]), 1e-300)
    # Bit-identity: every component must match exactly (rel == 0).
    assert diff["max"] == 0.0, (
        f"K=1 not bit-identical to per-step checkpoint: max rel {diff['max']:.3e}"
    )
    assert loss_diff == 0.0, f"K=1 loss not bit-identical: rel {loss_diff:.3e}"
    print(
        f"K=1 bit-identical to rollout(checkpoint=True): max_grad_rel={diff['max']:.3e}, loss_rel={loss_diff:.3e}"
    )


def test_tail_segment_k13_matches_plain() -> None:
    """Tail-segment case: K=13 with n_steps=40 (tail = 11 plain steps) matches plain to 1e-6."""
    ref = _run_arm(0)
    arm = _run_arm(13)
    diff = _full_vector_rel(ref["grads"], arm["grads"])
    loss_diff = abs(ref["loss"] - arm["loss"]) / max(abs(ref["loss"]), 1e-300)
    assert diff["max"] <= REL_TOL, f"K=13 tail-segment failed: max grad rel {diff['max']:.3e}"
    assert loss_diff <= REL_TOL, f"K=13 tail-segment loss failed: rel {loss_diff:.3e}"
    print(
        f"K=13 tail-segment (40%13=11 plain steps): max_grad_rel={diff['max']:.3e}, loss_rel={loss_diff:.3e}"
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="all", choices=["all", "consistency", "k1_bit", "tail_k13"])
    ap.add_argument("--output", type=Path, default=_REPO_ROOT / "artifacts" / _RECEIPT_NAME)
    args = ap.parse_args()
    if args.test in ("all", "consistency"):
        _verify_segment_checkpoint_gradient_consistency(args.output)
    if args.test in ("all", "k1_bit"):
        test_k1_bit_identical_to_perstep_checkpoint()
    if args.test in ("all", "tail_k13"):
        test_tail_segment_k13_matches_plain()
    print(f"T07 SEGMENT-CKPT VERIFICATION ({args.test}) PASSED")
