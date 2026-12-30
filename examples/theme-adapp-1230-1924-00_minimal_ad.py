"""Minimal runnable example of the differentiable SUBOFF fast path.

This is the smallest self-contained entry point for the differentiable bare-hull
drag chain in :mod:`tensorlbm.suboff_ad`.  It runs on a CPU runner (no accelerator
required), rolls a small hull for a few steps, differentiates the drag coefficient
with respect to one shape parameter, and cross-validates the automatic-differentiation
(AD) gradient against a central finite difference (FD).  The whole run writes a JSON
evidence file with every number, so the result is reproducible and machine-checkable.

Run from the repository root (CPU, ~10 s)::

    PYTHONPATH=src python examples/theme-adapp-1230-1924-00_minimal_ad.py \
        --out docs/evidence/ad_fast_path_minimal/theme-adapp-1230-1924-00_minimal_ad.json

The script exits 0 when the AD vs FD relative error is below the pre-declared
threshold (``--rel-err-max``, default ``1e-4``) and 1 otherwise.  The threshold is
fixed before the run; it is not tuned after seeing the result.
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

# The shape parameter differentiated in this minimal example.  ``l_over_d_mult``
# scales the hull length-to-diameter ratio, so its gradient is the drag sensitivity
# to hull slenderness -- the quantity a shape-optimisation loop would follow.
PARAM = "l_over_d_mult"


def _cd_for(mults: dict, cfg: SuboffAdConfig) -> float:
    """Forward-only drag coefficient for a fixed set of shape multipliers (no graph)."""
    geom = SuboffAdGeometry(cfg.grid, mults, device=cfg.device, dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    return suboff_drag_loss(run, cfg).detach().item()


def run_case(
    *,
    L: float = 12.0,
    n_steps: int = 6,
    re: float = 1000.0,
    u_in: float = 0.06,
    rho0: float = 1.0,
    dtype: str = "float64",
    device: str = "cpu",
    fd_h: float = 1e-3,
) -> dict:
    """Run the minimal AD case and return the evidence record (all numbers measured)."""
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
    return {
        "case": "ad_fast_path_minimal",
        "L": L,
        "n_steps": n_steps,
        "re": re,
        "u_in": u_in,
        "rho0": rho0,
        "dtype": dtype,
        "device": device,
        "solver": cfg.solver,
        "form": cfg.form,
        "checkpoint": cfg.checkpoint,
        "grid": [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx],
        "tau": cfg.tau,
        "param": PARAM,
        "cd": cd,
        "ad_grad": ad_grad,
        "fd_h": fd_h,
        "cd_plus": cd_plus,
        "cd_minus": cd_minus,
        "fd_grad": fd_grad,
        "ad_fd_rel_err": rel_err,
        "forward_s": forward_s,
        "backward_s": backward_s,
        "torch_version": torch.__version__,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--L", type=float, default=12.0)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--re", type=float, default=1000.0)
    p.add_argument("--u-in", type=float, default=0.06)
    p.add_argument("--dtype", default="float64")
    p.add_argument("--device", default="cpu")
    p.add_argument("--fd-h", type=float, default=1e-3)
    p.add_argument("--rel-err-max", type=float, default=1e-4)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)

    rec = run_case(
        L=a.L,
        n_steps=a.steps,
        re=a.re,
        u_in=a.u_in,
        dtype=a.dtype,
        device=a.device,
        fd_h=a.fd_h,
    )
    rec["ad_fd_rel_err_threshold"] = a.rel_err_max
    rec["verdict"] = "PASS" if rec["ad_fd_rel_err"] < a.rel_err_max else "FAIL"

    text = json.dumps(rec, indent=1)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
