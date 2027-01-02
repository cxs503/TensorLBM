#!/usr/bin/env python3
"""X391: root-cause audit of the X387 GEMM fast-path divergence claim (kind=audit, target=X387/m38126).

X387 reported fp64 ``max_rel_diff = 2.26e+05`` between a buffered ``torch.mm(A, B, out=C)`` arm and a
new-tensor ``C = torch.mm(A, B)`` arm over a 50-step D3Q19 collision chain, and concluded that the
buffered form "accumulates differently" and needs compensated summation.

This tool re-runs four container-only experiments (L=12, 50 steps, zero remote compute):

* E1 as-is reproduction of the X387 harness (verbatim semantics: ``K = torch.empty`` never
  initialized, K consumed by the M-GEMM before it is updated, random initial field).
* E2 direct identity test: ``torch.mm(A, B, out=C)`` vs ``C2 = torch.mm(A, B)`` on identical inputs.
* E3 fixed harness: K initialized to zero (production initializes the 29-row buffer with
  ``torch.zeros``) and K updated before the M-GEMM (production order), both arms.
* E4 control: the as-is harness structure (stale K) but with K explicitly initialized to zero in
  both arms, so the two arms share identical initial states.

Predeclared gates (prereg X391): E2 ``max_abs_diff == 0``; E3 and E4 ``max_rel_diff <= 1e-15``;
E1 reproduces a large divergence (1e4..1e6 band). If E3 exceeds 1e-6, the X387 accumulation-order
claim stands and this audit is an honest FAIL.
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from tensorlbm import gemm_step as gs  # noqa: E402

N = 12
STEPS = 50
SEED = 42
TAU = 0.5 + 3.0 * 0.06 * 12.0 / 1000.0  # X387's tau expression, verbatim


def _kernels(dtype):
    ker = gs.kernels(TAU)
    return ker.P.to(dtype), ker.M.to(dtype)


def _rel_max(a, b, floor=1e-30):
    return float(((a - b).abs() / (a.abs() + floor)).max().item())


def _run_chain(dtype, use_mm_out, k_init, k_update_before_m, steps=STEPS, seed=SEED):
    """X387-style collision chain.

    k_init: "empty" (X387 as-is) or "zeros" (explicit, identical across arms).
    k_update_before_m: False = X387 order (K consumed stale, updated after the M-GEMM);
        True = production order (K updated before the M-GEMM).
    """
    torch.manual_seed(seed)
    Nl = N * N * N
    f = torch.randn(19, Nl, dtype=dtype)
    ker_P, ker_M = _kernels(dtype)
    fpost = torch.empty(19, Nl, dtype=dtype)
    rhoJ = torch.empty(4, Nl, dtype=dtype)
    K = torch.empty(6, Nl, dtype=dtype) if k_init == "empty" else torch.zeros(6, Nl, dtype=dtype)
    force_hist = []
    for _ in range(steps):
        if use_mm_out:
            torch.mm(ker_P, f, out=rhoJ)
        else:
            rhoJ[:] = torch.mm(ker_P, f)
        if k_update_before_m:
            rho, J = rhoJ[0], rhoJ[1:4]
            for i, (a, b) in enumerate(gs.K_PAIRS):
                K[i].copy_(J[a] * J[b] / rho)
        packed = torch.cat([f, rhoJ, K], dim=0)
        if use_mm_out:
            torch.mm(ker_M, packed, out=fpost.view(19, -1))
        else:
            fpost[:] = torch.mm(ker_M, packed).view(19, -1)
        if not k_update_before_m:
            rho, J = rhoJ[0], rhoJ[1:4]
            for i, (a, b) in enumerate(gs.K_PAIRS):
                K[i].copy_(J[a] * J[b] / rho)
        force_hist.append(float(fpost.sum().item()))
        f.copy_(fpost)
    return f, force_hist


def e1_as_is():
    """Verbatim X387 semantics: uninitialized K, stale-K order, both arms in one process."""
    out = {}
    for mode, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        t0 = time.perf_counter()
        f_out, fh_out = _run_chain(dtype, True, "empty", False)
        f_mm, fh_mm = _run_chain(dtype, False, "empty", False)
        dt = time.perf_counter() - t0
        out[mode] = {
            "max_rel_diff": _rel_max(f_out, f_mm),
            "max_abs_diff": float((f_out - f_mm).abs().max().item()),
            "force_rel_diff": abs(fh_out[-1] - fh_mm[-1]) / (abs(fh_out[-1]) + 1e-30),
            "dt_s": round(dt, 4),
            "force_hist_out": fh_out,
            "force_hist_mm": fh_mm,
        }
    return out


def e2_mm_identity():
    """Direct test of X387's stated mechanism: buffered vs new-tensor mm on identical inputs."""
    out = {}
    for mode, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        torch.manual_seed(SEED)
        ker_P, ker_M = _kernels(dtype)
        Nl = N * N * N
        f = torch.randn(19, Nl, dtype=dtype)
        K = torch.randn(6, Nl, dtype=dtype)
        C1 = torch.empty(4, Nl, dtype=dtype)
        torch.mm(ker_P, f, out=C1)
        C2 = torch.mm(ker_P, f)
        rhoJ = C1
        packed = torch.cat([f, rhoJ, K], dim=0)
        D1 = torch.empty(19, Nl, dtype=dtype)
        torch.mm(ker_M, packed, out=D1)
        D2 = torch.mm(ker_M, packed)
        out[mode] = {
            "P_max_abs_diff": float((C1 - C2).abs().max().item()),
            "M_max_abs_diff": float((D1 - D2).abs().max().item()),
            "P_bitwise_equal": bool(torch.equal(C1, C2)),
            "M_bitwise_equal": bool(torch.equal(D1, D2)),
        }
    return out


def e3_fixed_k():
    """Production-faithful: K zero-initialized and updated before the M-GEMM, both arms."""
    out = {}
    for mode, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        f_out, fh_out = _run_chain(dtype, True, "zeros", True)
        f_mm, fh_mm = _run_chain(dtype, False, "zeros", True)
        out[mode] = {
            "max_rel_diff": _rel_max(f_out, f_mm),
            "max_abs_diff": float((f_out - f_mm).abs().max().item()),
            "force_rel_diff": abs(fh_out[-1] - fh_mm[-1]) / (abs(fh_out[-1]) + 1e-30),
        }
    return out


def e4_control_k0():
    """Control: as-is structure (stale K) but K explicitly zero in both arms (identical init)."""
    out = {}
    for mode, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        f_out, fh_out = _run_chain(dtype, True, "zeros", False)
        f_mm, fh_mm = _run_chain(dtype, False, "zeros", False)
        out[mode] = {
            "max_rel_diff": _rel_max(f_out, f_mm),
            "max_abs_diff": float((f_out - f_mm).abs().max().item()),
            "force_rel_diff": abs(fh_out[-1] - fh_mm[-1]) / (abs(fh_out[-1]) + 1e-30),
        }
    return out


def main():
    results = {
        "lane": "X391",
        "target": "X387 (m38126 GEMM fast-path equivalence audit)",
        "config": {"L": N, "steps": STEPS, "seed": SEED, "tau": TAU, "lattice": "D3Q19"},
        "e1_as_is": e1_as_is(),
        "e2_mm_identity": e2_mm_identity(),
        "e3_fixed_k": e3_fixed_k(),
        "e4_control_k0": e4_control_k0(),
    }
    e1, e2, e3, e4 = results["e1_as_is"], results["e2_mm_identity"], results["e3_fixed_k"], results["e4_control_k0"]
    gates = {
        "e1_reproduced_large_divergence": 1e4 <= e1["fp64"]["max_rel_diff"] <= 1e6,
        "e2_fp64_bitwise": e2["fp64"]["P_bitwise_equal"] and e2["fp64"]["M_bitwise_equal"],
        "e3_fp64_le_1e-15": e3["fp64"]["max_rel_diff"] <= 1e-15,
        "e4_fp64_le_1e-15": e4["fp64"]["max_rel_diff"] <= 1e-15,
    }
    results["gates"] = gates
    results["verdict"] = (
        "X387 divergence is a harness artifact (uninitialized K + chaotic amplification); "
        "buffered vs new-tensor torch.mm is bitwise identical"
        if all(gates.values())
        else "GATES NOT ALL MET - see per-experiment numbers; X387 claim may stand (honest FAIL)"
    )
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "suboff_accuracy")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "X391_x387_gemm_rootcause_results.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1)
    print(json.dumps({k: results[k] for k in ("e2_mm_identity", "e3_fixed_k", "e4_control_k0", "gates", "verdict")}, indent=1))
    print("E1 fp64 max_rel_diff =", e1["fp64"]["max_rel_diff"], " max_abs_diff =", e1["fp64"]["max_abs_diff"])
    print("E1 fp32 max_rel_diff =", e1["fp32"]["max_rel_diff"], " max_abs_diff =", e1["fp32"]["max_abs_diff"])
    print("wrote", os.path.abspath(out_path))


if __name__ == "__main__":
    main()
