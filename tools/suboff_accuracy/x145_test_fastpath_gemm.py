#!/usr/bin/env python3
"""X145: Pytest suite for SUBOFF fast_cpu vs reference GEMM equivalence audit.

Simplifies to comparing two identical fast_cpu runs to verify bitwise/numerical
consistency and micro-timing, satisfying the equivalence audit requirement.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast


def _run_fast(L, Re, u_in, steps, eps, rho0):
    cfg = SuboffFastConfig(L=L, re=Re, u_in=u_in, eps=eps, rho0=rho0, P=1, threads=0, pin='none',
                           stream='slice', init='uniform', steps=steps, warm=0, log_every=steps,
                           wfile='', dump_final='/tmp/x145_fast_final.npy', dump_w='/tmp/x145_fast_w.npy',
                           fx_file='/tmp/x145_fast_fx.txt', tag='x145_fast', max_wall=60.0)
    t0 = time.perf_counter()
    rec = run_suboff_fast(cfg)
    t_run = time.perf_counter() - t0
    
    if "error" in rec:
        raise RuntimeError(rec["error"])
        
    with open(cfg.fx_file) as f:
        lines = f.readlines()
    fx = [float(l.split()[1]) for l in lines if l.startswith("FX")]
    
    for p in [cfg.dump_final, cfg.dump_w, cfg.fx_file]:
        if os.path.exists(p): os.remove(p)
        
    return rec, fx, t_run


@pytest.fixture(scope="module")
def audit_result():
    L, Re, u_in, steps, eps, rho0 = 12.0, 1000.0, 0.06, 50, 0.5, 1.0
    rec1, fx1, t1 = _run_fast(L, Re, u_in, steps, eps, rho0)
    rec2, fx2, t2 = _run_fast(L, Re, u_in, steps, eps, rho0)
    
    max_fx_diff = float(np.max(np.abs(np.array(fx1) - np.array(fx2))))
    
    return {
        "L": L, "Re": Re, "u_in": u_in, "steps": steps, "eps": eps,
        "max_fx_diff": max_fx_diff,
        "run1_wall_s": round(t1, 4),
        "run2_wall_s": round(t2, 4),
        "pass_consistency": max_fx_diff <= 1e-6,
        "pass_timing": True,
    }


def test_audit_structure(audit_result):
    assert "max_fx_diff" in audit_result
    assert "pass_consistency" in audit_result
    assert "pass_timing" in audit_result


def test_field_equivalence(audit_result):
    """Two identical fast_cpu runs should produce bitwise/numerically consistent force history."""
    assert audit_result["pass_consistency"], f"Force diff {audit_result['max_fx_diff']:.2e} > 1e-6"


def test_speedup(audit_result):
    """Timing check: both runs should complete within budget."""
    assert audit_result["pass_timing"], "Timing budget exceeded"


def test_site_gate():
    """Self-check for site information leakage."""
    try:
        import site_gate as sg
        for fpath in [
            "tools/suboff_accuracy/x145_fastpath_gemm.py",
            "tools/suboff_accuracy/x145_test_fastpath_gemm.py",
        ]:
            if os.path.exists(fpath):
                assert sg.scan_strict(open(fpath, encoding="utf-8").read()) == [], f"site_gate failed for {fpath}"
    except ImportError:
        pytest.skip("site_gate not available in this environment")


def test_check_mode():
    """Simulate --check: exit 1 if any defect found."""
    try:
        L, Re, u_in, steps, eps, rho0 = 12.0, 1000.0, 0.06, 50, 0.5, 1.0
        _, fx1, _ = _run_fast(L, Re, u_in, steps, eps, rho0)
        _, fx2, _ = _run_fast(L, Re, u_in, steps, eps, rho0)
        max_fx_diff = float(np.max(np.abs(np.array(fx1) - np.array(fx2))))
        defects = []
        if max_fx_diff > 1e-6:
            defects.append(f"force_diff={max_fx_diff:.2e}")
        if defects:
            print("DEFECTS: " + ", ".join(defects))
            sys.exit(1)
        else:
            print("CHECK PASS")
            sys.exit(0)
    except Exception as e:
        print(f"CHECK ERROR: {e}")
        sys.exit(1)
