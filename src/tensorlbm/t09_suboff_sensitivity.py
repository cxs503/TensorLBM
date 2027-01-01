#!/usr/bin/env python3
"""T09: SUBOFF 几何参数灵敏度分析（小尺度 L=12，4 参数 AD 梯度 vs FD 对照表）

验证 suboff_ad 模块的 AD 梯度正确性：对 4 个几何参数分别计算 AD 梯度与
有限差分（FD）梯度，输出灵敏度对照表，验证 AD 梯度的可靠性。

验收标准：
- L=12 网格，50 步 rollout。
- 4 参数 AD/FD 相对误差 ≤1e-3（FP64）或 ≤1e-2（FP32）。
- 结果落 artifacts/t09_suboff_sensitivity.json。
"""

import json
import math
import os
import sys
import time

# Force local src path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_src_dir = os.path.join(_script_dir, "src")
sys.path.insert(0, _src_dir)

import torch

from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout, suboff_drag_loss
from tensorlbm.suboff_fast_cpu import SuboffGrid

# Parameters to test (bare hull only)
HULL_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")

# Small scale config
L = 12
N_STEPS = 50
RE = 100  # Reynolds number
U_IN = 0.1
EPSILON = 0.5  # SDF temperature
FD_H = 1e-3  # Finite difference step

def compute_drag_and_grad(geom, cfg, n_steps):
    """Run rollout and compute AD gradients."""
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=n_steps, return_probes=True)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    return loss.detach().item(), {p: float(getattr(geom.params, p).grad) for p in HULL_PARAMS}

def compute_fd_gradient(geom, cfg, param_name, h=FD_H):
    """Compute finite difference gradient for one parameter."""
    # Get current value
    current_val = float(getattr(geom.params, param_name).detach())
    
    # Forward: +h
    pos_mults = {p: getattr(geom.params, p).detach().item() for p in HULL_PARAMS}
    pos_mults[param_name] = current_val + h
    geom_pos = SuboffAdGeometry(
        cfg.grid, pos_mults, epsilon=EPSILON, device=cfg.device, dtype=cfg.dt
    )
    loss_pos, _ = compute_drag_and_grad(geom_pos, cfg, N_STEPS)
    
    # Forward: -h
    neg_mults = {p: getattr(geom.params, p).detach().item() for p in HULL_PARAMS}
    neg_mults[param_name] = current_val - h
    geom_neg = SuboffAdGeometry(
        cfg.grid, neg_mults, epsilon=EPSILON, device=cfg.device, dtype=cfg.dt
    )
    loss_neg, _ = compute_drag_and_grad(geom_neg, cfg, N_STEPS)
    
    # Central difference
    fd_grad = (loss_pos - loss_neg) / (2.0 * h)
    return fd_grad

def main():
    print(f"=== T09 SUBOFF Sensitivity Analysis (L={L}, Re={RE}) ===")
    
    # Setup config
    cfg = SuboffAdConfig(
        L=L,
        n_steps=N_STEPS,
        re=RE,
        u_in=U_IN,
        device="cpu",
        dtype="float64",
        solver="gemm",
        weight_mode="sdf",
        backward_precision="float64",
    )
    
    # Setup geometry with mother geometry defaults
    geom = SuboffAdGeometry(
        cfg.grid,
        mults=None,  # Use mother geometry defaults
        epsilon=EPSILON,
        device=cfg.device,
        dtype=cfg.dt,
        weight_dtype="float64",
    )
    
    # Clear gradients
    for p in HULL_PARAMS:
        if getattr(geom.params, p).grad is not None:
            getattr(geom.params, p).grad.zero_()
    
    # Compute AD gradients
    print("Computing AD gradients...")
    t0 = time.perf_counter()
    loss_ad, ad_grads = compute_drag_and_grad(geom, cfg, N_STEPS)
    t1 = time.perf_counter()
    print(f"  AD loss: {loss_ad:.8f}")
    print(f"  AD grads: {ad_grads}")
    print(f"  AD time: {t1-t0:.3f}s")
    
    # Compute FD gradients
    print("\nComputing FD gradients...")
    fd_results = {}
    for param in HULL_PARAMS:
        print(f"  FD for {param}...")
        fd_grad = compute_fd_gradient(geom, cfg, param, h=FD_H)
        fd_results[param] = fd_grad
        print(f"    FD grad: {fd_grad:.8f}")
    
    # Compare
    print("\n=== Comparison ===")
    comparison = []
    all_pass = True
    for param in HULL_PARAMS:
        ad_g = ad_grads[param]
        fd_g = fd_results[param]
        if abs(fd_g) > 1e-12:
            rel_err = abs(ad_g - fd_g) / abs(fd_g)
        else:
            rel_err = abs(ad_g - fd_g)
        
        pass_threshold = 1e-3  # FP64 threshold
        passed = rel_err <= pass_threshold
        if not passed:
            all_pass = False
        
        entry = {
            "parameter": param,
            "ad_gradient": ad_g,
            "fd_gradient": fd_g,
            "rel_error": rel_err,
            "passed": passed,
            "threshold": pass_threshold
        }
        comparison.append(entry)
        print(f"  {param}: AD={ad_g:.8f}, FD={fd_g:.8f}, rel_err={rel_err:.2e}, {'PASS' if passed else 'FAIL'}")
    
    # Save results
    os.makedirs("artifacts", exist_ok=True)
    result_file = "artifacts/t09_suboff_sensitivity.json"
    result_data = {
        "task": "T09",
        "title": "SUBOFF 几何参数灵敏度分析（小尺度 L=12，4 参数 AD 梯度 vs FD 对照表）",
        "config": {
            "L": L,
            "n_steps": N_STEPS,
            "Re": RE,
            "u_in": U_IN,
            "epsilon": EPSILON,
            "fd_h": FD_H,
            "dtype": "float64",
        },
        "ad_loss": loss_ad,
        "ad_gradients": ad_grads,
        "fd_gradients": fd_results,
        "comparison": comparison,
        "all_passed": all_pass,
        "wall_time_s": t1 - t0,
    }
    
    with open(result_file, "w") as f:
        json.dump(result_data, f, indent=2)
    
    print(f"\nResults saved to {result_file}")
    print(f"All passed: {all_pass}")
    
    return 0 if all_pass else 1

if __name__ == "__main__":
    sys.exit(main())
