"""X174 — container-internal estimation of stair-case geometry error for H5.

Runs SUBOFF fast CPU at L=20/30/40, Re=1000, u_in=0.06, steps=60, warm=10.
Computes C_T for each L, fits C_T(L) ∝ L^(-p), and estimates the L required
for <2% relative error vs the smooth limit.

Modes:
  --assemble  run all arms and write docs/suboff_accuracy/X174_stairstep_estimation.json
  --check     verify the saved JSON against a fresh recomputation (exit 0/1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast  # noqa: E402

ANALYTICAL_AREA_RATIO = 0.315764851302  # S / L^2 (X01 geometry-fidelity audit)
L_VALUES = [20, 30, 40]
RE = 1000.0
U_IN = 0.06
STEPS = 60
WARM = 10
LOG_EVERY = 10
OUT = _HERE.parent.parent / "docs" / "suboff_accuracy" / "X174_stairstep_estimation.json"
SCHEMA = "suboff-acc/x174-stairstep-estimation/v1"


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def compute_ct(fx: float) -> float:
    """C_T from the dimensionless force, analytical wetted-area normalization."""
    return fx / ANALYTICAL_AREA_RATIO


def flow_through_steps(L: int) -> float:
    """Flow-through time in lattice steps: L / u_in."""
    return L / U_IN


def run_arm(L: int, tag: str) -> dict:
    """Run one micro arm; returns the record (error key set if the worker failed)."""
    cfg = SuboffFastConfig(
        L=L, P=1, steps=STEPS, warm=WARM, log_every=LOG_EVERY,
        u_in=U_IN, eps=0.5, re=RE, tag=tag,
    )
    t0 = time.perf_counter()
    r = run_suboff_fast(cfg)
    wall_s = time.perf_counter() - t0
    if r.get("error"):
        return {"tag": tag, "L": L, "error": r["error"], "finite": False, "wall_s": wall_s}
    ftt = flow_through_steps(L)
    fx_mean = r.get("fx_mean_tail", None)
    if fx_mean is None:
        return {"tag": tag, "L": L, "error": "missing fx_mean_tail", "finite": False, "wall_s": wall_s}
    ct = compute_ct(fx_mean)
    return {
        "tag": tag,
        "L": L,
        "re": RE,
        "u_in": U_IN,
        "steps": STEPS,
        "warm": WARM,
        "eps": 0.5,
        "fx_mean_tail": fx_mean,
        "ct": ct,
        "ftt": ftt,
        "warm_ftt": WARM / ftt,
        "sample_ftt": (STEPS - WARM) / ftt,
        "finite": True,
        "stationary": "not_stationary",
        "wall_s": wall_s,
    }


def fit_p(Ls: list, Cts: list) -> float | None:
    """Fit C_T(L) ∝ L^(-p) via log-log linear regression. Returns p or None."""
    if len(Ls) < 2:
        return None
    log_L = np.log(np.array(Ls, dtype=float))
    log_ct = np.log(np.array(Cts, dtype=float))
    # linear fit: log_ct = a - p * log_L
    coeffs = np.polyfit(log_L, log_ct, 1)
    p = -coeffs[0]
    return float(p)


def estimate_L_for_2pct(Ls: list, Cts: list, p: float) -> float | None:
    """Estimate L required for <2% relative error vs smooth limit.
    
    Assumes C_T(L) = C_T_smooth + k/L^p.
    Uses the two finest grids to extrapolate C_T_smooth and k.
    """
    if len(Ls) < 2 or p is None:
        return None
    # Sort by L descending
    pairs = sorted(zip(Ls, Cts), key=lambda x: -x[0])
    L1, ct1 = pairs[0]
    L2, ct2 = pairs[1]
    # k = (ct1 - ct2) / (1/L1^p - 1/L2^p)
    denom = (L1 ** (-p) - L2 ** (-p))
    if abs(denom) < 1e-15:
        return None
    k = (ct1 - ct2) / denom
    ct_smooth = ct1 - k * (L1 ** (-p))
    # Solve for L: k/L^p = 0.02 * ct_smooth
    # L^p = k / (0.02 * ct_smooth)
    target_err = 0.02 * ct_smooth
    if target_err <= 0:
        return None
    L_est = (k / target_err) ** (1.0 / p)
    return float(L_est)


def assemble() -> dict:
    """Run all arms, fit p, estimate L, write JSON."""
    records = []
    for L in L_VALUES:
        rec = run_arm(L, f"x174_L{L}")
        records.append(rec)
    
    # Extract valid records
    valid = [r for r in records if r.get("finite")]
    if len(valid) < 2:
        return {"schema": SCHEMA, "error": "insufficient valid runs", "records": records}
    
    Ls = [r["L"] for r in valid]
    Cts = [r["ct"] for r in valid]
    p = fit_p(Ls, Cts)
    L_est = estimate_L_for_2pct(Ls, Cts, p)
    
    result = {
        "schema": SCHEMA,
        "records": records,
        "p": p,
        "L_for_2pct": L_est,
        "sha256": _canonical_sha256(records),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def check() -> int:
    """Verify saved JSON against fresh recomputation."""
    if not OUT.exists():
        print("FAIL: no saved JSON", file=sys.stderr)
        return 1
    with open(OUT) as f:
        saved = json.load(f)
    if saved.get("error"):
        print(f"FAIL: saved error: {saved['error']}", file=sys.stderr)
        return 1
    # Recompute
    fresh = assemble()
    if fresh.get("error"):
        print(f"FAIL: fresh error: {fresh['error']}", file=sys.stderr)
        return 1
    # Compare sha256
    if saved["sha256"] != fresh["sha256"]:
        print("FAIL: sha256 mismatch", file=sys.stderr)
        return 1
    print("PASS")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.assemble:
        r = assemble()
        print(json.dumps(r, ensure_ascii=False, indent=2))
    elif args.check:
        sys.exit(check())
    else:
        print("Usage: x174_stairstep_estimation.py [--assemble|--check]")


if __name__ == "__main__":
    main()
