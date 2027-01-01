#!/usr/bin/env python3
"""X337 — soft-geometry band width eps sensitivity at L=20/Re=1000.

Three arms: eps ∈ {0.3, 0.5, 0.7}. Each arm: 800 steps (400 warmup + 400 sampling).
Container-only, zero remote jobs.

Protocol:
- Tail window = last 50% of steps (400-800).
- Stationarity: half-window diff ≤ 2%, trend ≤ 1%, CI95 ≤ 1% (8 blocks).
- Hypothesis: spread/mean(C_T_tail) ≥ 1% → eps is non-negligible.
- Falsification: spread/mean < 1% AND each arm stationary → eps negligible.

Reference: prereg/X337.json, HYPOTHESES.jsonl lane X337.
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────
WORKTREE = Path(os.environ.get("WORKTREE", "/root/tp-agent/work/m37884"))
SRC = WORKTREE / "src"
TOOLS = WORKTREE / "tools" / "suboff_accuracy"
DOCS = WORKTREE / "docs" / "suboff_accuracy"
TMP = Path("/tmp")

sys.path.insert(0, str(SRC))

# ── constants ──────────────────────────────────────────────────────────
L = 20.0
RE = 1000.0
U_IN = 0.06
EPSILONS = [0.3, 0.5, 0.7]
STEPS = 800
WARMUP = 400
SAMPLING = STEPS - WARMUP  # 400
S_ANA = 0.31576485088492634 * L ** 2  # SP0 frozen analytic wetted area
RHO = 1.0
TAU = 0.5 + 3 * U_IN * L / RE  # BGK tau for Re=1000

# ── helpers ────────────────────────────────────────────────────────────

def run_arm(eps: float, prefix: str) -> dict:
    """Run one arm and return force history + SRES."""
    fx_file = TMP / f"{prefix}_fx.txt"
    cmd = [
        sys.executable, "-m", "tensorlbm.suboff_fast_cpu",
        "--L", str(L),
        "--steps", str(STEPS),
        "--warm", str(WARMUP),
        "--eps", str(eps),
        "--log-every", "1",
        "--fx-file", str(fx_file),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    t0 = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    wall_s = time.perf_counter() - t0

    # Parse FX file
    steps_fx = []
    with open(fx_file) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            parts = line.split()
            step, fx, fy, fz = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            steps_fx.append({"step": step, "fx": fx, "fy": fy, "fz": fz})

    # Parse SRES from stderr/stdout
    sres = {}
    for line in (result.stdout + result.stderr).split("\n"):
        if line.startswith("SRES {"):
            sres = json.loads(line[5:])
            break

    # Compute C_T from tail window
    tail = [s for s in steps_fx if s["step"] > WARMUP]
    if not tail:
        return {"error": "no tail data", "eps": eps}

    fx_tail = [s["fx"] for s in tail]
    fx_mean = sum(fx_tail) / len(fx_tail)
    C_T_mean = fx_mean / (0.5 * RHO * U_IN ** 2 * S_ANA)

    # Half-window stationarity
    half = len(fx_tail) // 2
    fx_h1 = fx_tail[:half]
    fx_h2 = fx_tail[half:]
    mean_h1 = sum(fx_h1) / len(fx_h1)
    mean_h2 = sum(fx_h2) / len(fx_h2)
    split_pct = abs(mean_h2 - mean_h1) / fx_mean * 100 if fx_mean != 0 else float("inf")

    # Trend (linear fit on second half)
    n = len(fx_h2)
    if n > 1:
        x_mean = (n - 1) / 2
        y_mean = sum(fx_h2) / n
        num = sum((i - x_mean) * (fx_h2[i] - y_mean) for i in range(n))
        den = sum((i - x_mean) ** 2 for i in range(n))
        slope = num / den if den != 0 else 0
        trend_pct = abs(slope) * n / fx_mean * 100 if fx_mean != 0 else float("inf")
    else:
        trend_pct = 0.0

    # CI95 (block averaging, 8 blocks)
    n_blocks = min(8, len(fx_tail))
    block_size = len(fx_tail) // n_blocks
    block_means = []
    for b in range(n_blocks):
        blk = fx_tail[b * block_size:(b + 1) * block_size]
        block_means.append(sum(blk) / len(blk))
    if n_blocks > 1:
        blk_mean = sum(block_means) / n_blocks
        blk_var = sum((m - blk_mean) ** 2 for m in block_means) / (n_blocks - 1)
        blk_std = math.sqrt(blk_var)
        ci95_pct = 1.96 * blk_std / fx_mean * 100 if fx_mean != 0 else float("inf")
    else:
        ci95_pct = float("inf")

    stationary = (split_pct <= 2.0 and trend_pct <= 1.0 and ci95_pct <= 1.0)

    return {
        "eps": eps,
        "prefix": prefix,
        "steps": STEPS,
        "warmup": WARMUP,
        "sampling": SAMPLING,
        "tau": TAU,
        "n_tail": len(fx_tail),
        "fx_mean_tail": fx_mean,
        "C_T_mean": C_T_mean,
        "split_pct": split_pct,
        "trend_pct": trend_pct,
        "ci95_pct": ci95_pct,
        "stationary": stationary,
        "wall_s": wall_s,
        "sres": sres,
    }


def main():
    results = []
    for eps in EPSILONS:
        prefix = f"x337_eps{eps:.3f}"
        print(f"Running arm {prefix} (eps={eps})...")
        r = run_arm(eps, prefix)
        results.append(r)
        print(f"  C_T={r['C_T_mean']:.8f}, stationary={r['stationary']}, "
              f"split={r['split_pct']:.4f}%, trend={r['trend_pct']:.4f}%, CI95={r['ci95_pct']:.4f}%")

    # Compute spread/mean across arms
    ct_values = [r["C_T_mean"] for r in results if "C_T_mean" in r]
    if len(ct_values) == 3:
        ct_min = min(ct_values)
        ct_max = max(ct_values)
        ct_mean = sum(ct_values) / 3
        spread_pct = (ct_max - ct_min) / ct_mean * 100 if ct_mean != 0 else float("inf")
    else:
        spread_pct = float("nan")

    # Hypothesis verdict
    all_stationary = all(r.get("stationary", False) for r in results if "C_T_mean" in r)
    if spread_pct < 1.0 and all_stationary:
        verdict = "REFUTED"
        note = f"spread/mean={spread_pct:.4f}% < 1% AND all arms stationary → eps negligible at L=20/Re=1000"
    elif spread_pct >= 1.0:
        verdict = "SUPPORTED"
        note = f"spread/mean={spread_pct:.4f}% >= 1% → eps is non-negligible error source"
    else:
        verdict = "INCONCLUSIVE"
        note = f"spread/mean={spread_pct:.4f}% but not all arms stationary → inconclusive"

    # Build output
    output = {
        "lane": "X337",
        "kind": "hypothesis",
        "target": None,
        "hypothesis": "soft-geometry band width eps changes late-window C_T at L=20/Re=1000",
        "arms": results,
        "spread_pct": spread_pct,
        "ct_values": ct_values,
        "verdict": verdict,
        "note": note,
        "all_stationary": all_stationary,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # Write results
    TOOLS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    results_path = TOOLS / "x337_eps_sensitivity_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults written to {results_path}")
    print(f"Verdict: {verdict}")
    print(f"Note: {note}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
