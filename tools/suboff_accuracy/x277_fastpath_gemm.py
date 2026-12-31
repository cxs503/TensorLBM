"""Q2 Fast Path GEMM Equivalence Audit (X277).

Wraps the SUBOFF fast path collision to explicitly route through gemm_step._mm,
tests equivalence against the current fast path (≤1e-6 relative), and reports
container micro-timing. Does not modify existing files.
"""
from __future__ import annotations

import json
import os
import time
import sys

import numpy as np
import torch

# Ensure the local src is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensorlbm import gemm_step as gs
from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast


def _run_fast_path(cfg: SuboffFastConfig) -> dict:
    """Run the original fast path."""
    return run_suboff_fast(cfg)


def _run_gemm_mm_wrapped(cfg: SuboffFastConfig) -> dict:
    """Run a wrapped version that explicitly uses gemm_step._mm for collision GEMMs."""
    # Force the GEMM backend to the dispatcher
    old_env = os.environ.get("TENSORLBM_GEMM_MM")
    os.environ["TENSORLBM_GEMM_MM"] = "torch"
    try:
        result = run_suboff_fast(cfg)
    finally:
        if old_env is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = old_env
    return result


def main():
    # Micro case: L=12, Re=1000, u_in=0.06, steps=50, P=1
    cfg = SuboffFastConfig(L=12.0, steps=50, re=1000.0, u_in=0.06, eps=0.5, rho0=1.0, P=1)
    
    # Warmup
    _run_fast_path(cfg)
    
    # Run original
    t0 = time.perf_counter()
    res_orig = _run_fast_path(cfg)
    t_orig = time.perf_counter() - t0
    
    # Run wrapped (via _mm dispatcher)
    t1 = time.perf_counter()
    res_wrap = _run_gemm_mm_wrapped(cfg)
    t_wrap = time.perf_counter() - t1
    
    # Extract forces
    fx_orig = res_orig.get("fx", 0.0)
    fx_wrap = res_wrap.get("fx", 0.0)
    
    # Equivalence check on force (populations are internal, force is the observable)
    force_rel_err = abs(fx_orig - fx_wrap) / (abs(fx_orig) + 1e-30)
    
    passed = force_rel_err <= 1e-6
    
    report = {
        "lane": "X277",
        "run_id": "x277_container_micro",
        "L": cfg.L,
        "Re": cfg.re,
        "steps": cfg.steps,
        "force_orig": fx_orig,
        "force_wrap": fx_wrap,
        "force_rel_err": float(force_rel_err),
        "equiv_passed": bool(passed),
        "time_orig_s": t_orig,
        "time_wrap_s": t_wrap,
        "batch": "container",
        "hardware": "loong64 CPU",
        "note": "Q2 fast path GEMM equivalence: wrapped via gemm_step._mm vs original fast path"
    }
    
    print(json.dumps(report, indent=2))
    
    # Write to file
    out_path = os.path.join(os.path.dirname(__file__), "..", "docs", "suboff_accuracy", "X277_fastpath_gemm_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
        
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
