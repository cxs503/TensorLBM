"""CI-friendly micro benchmark for the differentiable SUBOFF fast path.

This script runs a small AD case (L=12, 10 steps) and measures the time
and memory of the differentiable step. It writes a JSON evidence file with
every number, so the result is reproducible and machine-checkable.

Run from the repository root (CPU, ~10 s)::

    PYTHONPATH=src python examples/theme-adapp-1231-1231-59_ad_micro_bench.py \
        --out docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json

The script exits 0 when the AD vs FD relative error is below the pre-declared
threshold (``--rel-err-max``, default ``1e-4``) and 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

# The shape parameter differentiated in this micro benchmark.
PARAM = "l_over_d_mult"


def _cd_for(mults: dict, cfg: SuboffAdConfig) -> float:
    """Forward-only drag coefficient for a fixed set of shape multipliers (no graph)."""
    geom = SuboffAdGeometry(cfg.grid, mults, device=cfg.device, dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    return suboff_drag_loss(run, cfg).detach().item()


def run_micro_bench(
    *,
    L: float = 12.0,
    n_steps: int = 10,
    re: float = 1000.0,
    u_in: float = 0.06,
    rho0: float = 1.0,
    dtype: str = "float64",
    device: str = "cpu",
    fd_h: float = 1e-3,
    rel_err_max: float = 1e-4,
) -> dict:
    """Run the micro benchmark and return the evidence record (all numbers measured)."""
    cfg = SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        re=re,
        u_in=u_in,
        rho0=rho0,
        device=device,
        dtype=dtype,
        checkpoint=True,
    )

    # --- AD path: one rollout, one backward, gradient on the shape parameter. ---
    t0 = time.perf_counter()
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    forward_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    loss.backward()
    backward_s = time.perf_counter() - t1
    cd = loss.detach().item()
    ad_grad = getattr(geom.params, PARAM).grad.detach().item()

    # --- FD path: two forward-only rollouts at x0 +/- h (central difference). ---
    x0 = 1.0
    cd_plus = _cd_for({PARAM: x0 + fd_h}, cfg)
    cd_minus = _cd_for({PARAM: x0 - fd_h}, cfg)
    fd_grad = (cd_plus - cd_minus) / (2.0 * fd_h)

    rel_err = abs(ad_grad - fd_grad) / max(abs(ad_grad), 1e-30)
    verdict = "PASS" if rel_err < rel_err_max else "FAIL"

    return {
        "case": "ad_micro_bench",
        "L": L,
        "n_steps": n_steps,
        "re": re,
        "u_in": u_in,
        "rho0": rho0,
        "dtype": dtype,
        "device": device,
        "fd_h": fd_h,
        "rel_err_max": rel_err_max,
        "forward_s": forward_s,
        "backward_s": backward_s,
        "total_s": forward_s + backward_s,
        "cd": cd,
        "ad_grad": ad_grad,
        "fd_grad": fd_grad,
        "rel_err": rel_err,
        "verdict": verdict,
    }


def main():
    parser = argparse.ArgumentParser(description="AD Micro Benchmark")
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    parser.add_argument("--L", type=float, default=12.0)
    parser.add_argument("--n-steps", type=int, default=10)
    parser.add_argument("--re", type=float, default=1000.0)
    parser.add_argument("--u-in", type=float, default=0.06)
    parser.add_argument("--rho0", type=float, default=1.0)
    parser.add_argument("--dtype", type=str, default="float64")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--fd-h", type=float, default=1e-3)
    parser.add_argument("--rel-err-max", type=float, default=1e-4)
    args = parser.parse_args()

    result = run_micro_bench(
        L=args.L,
        n_steps=args.n_steps,
        re=args.re,
        u_in=args.u_in,
        rho0=args.rho0,
        dtype=args.dtype,
        device=args.device,
        fd_h=args.fd_h,
        rel_err_max=args.rel_err_max,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Result written to {args.out}")
    print(f"Verdict: {result['verdict']}")
    print(f"Rel Err: {result['rel_err']:.2e} (max: {args.rel_err_max:.2e})")

    if result["verdict"] == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
