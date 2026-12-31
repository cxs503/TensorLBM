"""X277: Distinguishing experiment for soft NoDynamics mix hypothesis.

Hypothesis: The production fast-path soft NoDynamics mix
(gemm_step.soft_mix_into: fpost = w*fpost + s*f, band-only, before streaming)
is a previously unregistered C_T error source: turning mix off (identity)
relative to production (mix on) changes the time-averaged probe force,
and the change persists in the second half of the sampling window
(not pure startup transient).

Protocol:
- Two arms on identical grid/Re/seed: Arm A = production (mix on),
  Arm B = mix off (identity, all other operators including soft bounce-back unchanged).
- Compare: (i) step-by-step force history; (ii) first-half vs second-half
  time-averaged fx relative difference; (iii) each arm's stationary check.
- Falsification: if second-half fx relative difference < 1e-3 AND
  second-half diff < first-half diff (monotonic decay to numerical noise),
  then soft mix is NOT a steady-state C_T error source (only affects startup transient).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# Import the production solver
# --------------------------------------------------------------------------- #
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def run_arm(cfg: SuboffFastConfig, mix: bool = True) -> dict[str, Any]:
    """Run one arm of the X277 experiment.

    When mix=True, the production soft_mix_into is used.
    When mix=False, soft_mix_into is patched to identity (no-op).
    """
    import torch
    from tensorlbm import gemm_step as gs

    # Patch soft_mix_into if mix is False
    original_soft_mix_into = gs.soft_mix_into
    if not mix:
        def identity_soft_mix_into(fpost: torch.Tensor, f: torch.Tensor, plan: Any) -> None:
            """Identity: do nothing (no mix)."""
            pass
        gs.soft_mix_into = identity_soft_mix_into

    try:
        rec = run_suboff_fast(cfg)
    finally:
        # Restore original
        gs.soft_mix_into = original_soft_mix_into

    return rec


def analyze_force_history(hist: list[tuple[int, float, float, float]], warm: int, steps: int) -> dict[str, Any]:
    """Analyze force history for stationary check.

    Returns dict with:
    - fx_mean_first_half, fx_mean_second_half: time-averaged fx for each half
    - fx_rel_diff: relative difference between halves
    - stationary: whether the force is stationary (diff < 2% and no trend)
    - ci95_pct: 95% confidence interval percentage
    """
    if not hist:
        return {"fx_mean_first_half": None, "fx_mean_second_half": None,
                "fx_rel_diff": None, "stationary": False, "ci95_pct": None}

    # Filter to sampling window (after warmup)
    sampling = [(s, fx, fy, fz) for s, fx, fy, fz in hist if s > warm]
    if not sampling:
        return {"fx_mean_first_half": None, "fx_mean_second_half": None,
                "fx_rel_diff": None, "stationary": False, "ci95_pct": None}

    n = len(sampling)
    half = n // 2
    first_half = sampling[:half]
    second_half = sampling[half:]

    fx_first = np.mean([fx for _, fx, _, _ in first_half])
    fx_second = np.mean([fx for _, fx, _, _ in second_half])

    # Relative difference
    if abs(fx_first) > 1e-15:
        fx_rel_diff = abs(fx_second - fx_first) / abs(fx_first)
    else:
        fx_rel_diff = abs(fx_second - fx_first)

    # Stationary check: second-half diff < 2% of first-half mean
    stationary = bool(fx_rel_diff < 0.02)

    # CI95: block average with blocks of size >= 8
    if n >= 16:
        block_size = max(8, n // 8)
        blocks = [np.mean([fx for _, fx, _, _ in sampling[i:i+block_size]])
                  for i in range(0, n - block_size + 1, block_size)]
        if len(blocks) >= 2:
            ci95_pct = float(100.0 * 1.96 * np.std(blocks) / abs(np.mean(blocks)))
        else:
            ci95_pct = None
    else:
        ci95_pct = None

    return {
        "fx_mean_first_half": float(fx_first),
        "fx_mean_second_half": float(fx_second),
        "fx_rel_diff": float(fx_rel_diff),
        "stationary": stationary,
        "ci95_pct": ci95_pct,
        "n_sampling": n,
        "n_first_half": len(first_half),
        "n_second_half": len(second_half),
    }


def main():
    ap = argparse.ArgumentParser(description="X277: soft mix distinguishing experiment")
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--arm", type=str, choices=["A", "B"], default="A")
    ap.add_argument("--output", default="")
    a = ap.parse_args()

    mix_bool = (a.arm == "A")  # Arm A = mix on, Arm B = mix off

    fx_file = f"/tmp/x277_arm{a.arm}_L{a.L}_Re{a.re}.txt"

    cfg = SuboffFastConfig(
        L=a.L,
        re=a.re,
        steps=a.steps,
        warm=a.warm,
        log_every=a.log_every,
        init="rest",  # Use rest init to avoid period-2 transient
        fx_file=fx_file,
        P=1,  # Single process to avoid spawn pickling issues with patched functions
        disable_mix=(not mix_bool),  # X277: disable mix for Arm B
    )

    print(f"Arm {a.arm}: mix={'on' if mix_bool else 'off'}, L={a.L}, Re={a.re}, steps={a.steps}, warm={a.warm}", flush=True)

    t0 = time.perf_counter()
    rec = run_arm(cfg, mix=mix_bool)
    wall_s = time.perf_counter() - t0

    # Read force history from fx_file
    hist = []
    if os.path.exists(fx_file):
        with open(fx_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 4:
                    step, fx, fy, fz = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                    hist.append((step, fx, fy, fz))

    # Analyze
    analysis = analyze_force_history(hist, cfg.warm, cfg.steps)

    result = {
        "arm": a.arm,
        "mix": mix_bool,
        "L": a.L,
        "re": a.re,
        "steps": a.steps,
        "warm": a.warm,
        "wall_s": float(wall_s),
        "hist_steps": len(hist),
        "analysis": analysis,
        "rec": {k: v for k, v in rec.items() if k not in ("final", "w")},
    }

    if a.output:
        with open(a.output, "w") as f:
            json.dump(result, f, indent=2, cls=NumpyEncoder)

    print(f"Arm {a.arm} done: wall_s={wall_s:.1f}, hist_steps={len(hist)}, "
          f"fx_rel_diff={analysis.get('fx_rel_diff')}, stationary={analysis.get('stationary')}", flush=True)

    return result


if __name__ == "__main__":
    main()
