#!/usr/bin/env python3
"""X207: production-faithful GEMM-backend equivalence for the SUBOFF fast CPU path.

Runs the production executor ``tensorlbm.suboff_fast_cpu.run_suboff_fast`` (P=1) on a
production-faithful case (soft geometry eps=0.5 + inlet/outlet/side boundaries +
control-volume force observer) under two collision matrix-product backends:

  * TENSORLBM_GEMM_MM=torch   (default; _mm_out keeps the exact torch.mm(..., out=...) path)
  * TENSORLBM_GEMM_MM=smallk  (opt-in small-K GEMM kernel, falls back to torch when unsupported)

and compares the per-step force history and the final 19-population tensor.  A strict gate
rejects counterexample arms (periodic no-geometry probe, tautological timing, missing force
observer) so that a "pass" cannot be produced by a non-production-faithful case.

Container micro-case: L=20, 50 steps, P=1.  No remote compute.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))

L = 20
STEPS = 50
RE = 1000.0
U_IN = 0.06
EPS = 0.5
P = 1
TOL = 1e-6


# --- smallk kernel call counter (verify the kernel is actually used, not falling back) ---
_SMALLK_COUNTER = {"calls": 0, "served": 0, "fallback": 0}


def _install_smallk_counter():
    """Wrap small_k_mm_out to count calls and served/fallback outcomes."""
    import tensorlbm.kernels.small_k_gemm as skg

    orig = skg.small_k_mm_out

    def counted(A, X, out):
        _SMALLK_COUNTER["calls"] += 1
        r = orig(A, X, out)
        if r:
            _SMALLK_COUNTER["served"] += 1
        else:
            _SMALLK_COUNTER["fallback"] += 1
        return r

    skg.small_k_mm_out = counted
    # also patch the reference used by gemm_step._mm_out (it imports the name directly)
    import tensorlbm.gemm_step as gs

    gs.small_k_mm_out = counted


def _run_arm(backend: str, workdir: Path) -> dict:
    """Run one backend arm of the production fast path; return the summary + force history."""
    os.environ["TENSORLBM_GEMM_MM"] = backend
    # fresh interpreter state per arm is not possible in-process; the dispatcher reads the
    # env var at call time, so setting it here is sufficient for the _mm_out routing.
    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    fx_file = str(workdir / f"fx_{backend}.txt")
    dump_final = str(workdir / f"final_{backend}.npy")
    cfg = SuboffFastConfig(
        L=float(L),
        steps=int(STEPS),
        re=float(RE),
        u_in=float(U_IN),
        eps=float(EPS),
        P=int(P),
        threads=2,
        pin="none",
        stream="slice",
        init="uniform",
        warm=0,
        log_every=5,
        fx_file=fx_file,
        dump_final=dump_final,
        tag=f"x207_{backend}_L{L}_{STEPS}",
        max_wall=300.0,
    )
    t0 = time.perf_counter()
    rec = run_suboff_fast(cfg)
    wall = time.perf_counter() - t0
    if "error" in rec:
        raise RuntimeError(f"arm {backend} failed: {rec['error']}")
    # load force history
    hist = []
    if os.path.exists(fx_file):
        for line in open(fx_file):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            hist.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
    # load final populations (the driver returns them in rec["final"], not a .npy file)
    final = rec.get("final", None)
    rec["force_history"] = hist
    rec["final_populations"] = final
    rec["driver_wall_s"] = round(wall, 3)
    return rec


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Max relative difference with a floor to avoid 0/0."""
    denom = np.maximum(np.abs(a), 1e-30)
    return float(np.max(np.abs(a - b) / denom))


def _ct_from_force(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Drag coefficient from the x-force (production drag_coefficient)."""
    from tensorlbm.suboff_fast_cpu import drag_coefficient

    return drag_coefficient(fx, r_over_l, L, u_in, rho0)


def _smallk_shape_support() -> dict:
    """Verify the collision product shapes are supported by the smallk kernel (so the
    worker process actually uses the kernel, not the torch fallback)."""
    import torch

    from tensorlbm.kernels.small_k_gemm import _supported, build_info, last_error

    bi = build_info()
    # P @ f: P is (4, 19), f is (19, N)
    P = torch.zeros(4, 19, dtype=torch.float32)
    f = torch.zeros(19, 100, dtype=torch.float32)
    p_supported = _supported(P, f)
    # M @ [f; rho; J; K]: M is (19, 29), packed is (29, N)
    M = torch.zeros(19, 29, dtype=torch.float32)
    packed = torch.zeros(29, 100, dtype=torch.float32)
    m_supported = _supported(M, packed)
    return {
        "P_at_f_supported": bool(p_supported),
        "M_at_packed_supported": bool(m_supported),
        "both_supported": bool(p_supported and m_supported),
        "build_info": bi,
        "last_error": last_error(),
    }


def _production_faithfulness_gate(rec_a: dict, rec_b: dict) -> dict:
    """Strict gate: the case must be production-faithful (soft geometry + boundaries +
    force observer).  Rejects counterexample arms (periodic no-geometry probe, tautological
    timing, missing force observer)."""
    reasons = []
    # 1. Soft geometry: eps must be > 0.1 (not a no-geometry probe).
    eps = rec_a.get("eps", 0.0)
    if eps <= 0.1:
        reasons.append(f"no soft geometry (eps={eps})")
    # 2. Force observer: force history must be non-empty.
    hist_a = rec_a.get("force_history", [])
    hist_b = rec_b.get("force_history", [])
    if len(hist_a) < 2 or len(hist_b) < 2:
        reasons.append(f"missing force observer (hist_a={len(hist_a)}, hist_b={len(hist_b)})")
    # 3. Boundaries: the grid must not be periodic (check that the force is non-zero,
    #    which requires a hull + boundaries).
    fx_a = [h[1] for h in hist_a]
    if fx_a and all(abs(x) < 1e-12 for x in fx_a):
        reasons.append("zero force (no hull/boundaries)")
    # 4. Timing: ms_per_step must be positive (not tautological).
    ms_a = rec_a.get("ms_per_step", 0.0)
    ms_b = rec_b.get("ms_per_step", 0.0)
    if ms_a <= 0 or ms_b <= 0:
        reasons.append(f"tautological timing (ms_a={ms_a}, ms_b={ms_b})")
    return {"pass": len(reasons) == 0, "reasons": reasons}


def _gate_test() -> dict:
    """Verify the strict gate rejects >=3 counterexample arms and accepts the legal arm."""
    # Counterexample 1: periodic no-geometry probe (eps=1e-6, no hull).
    ce1 = {"eps": 1e-6, "force_history": [(1, 0.0), (2, 0.0)], "ms_per_step": 10.0}
    # Counterexample 2: tautological timing (ms_per_step=0).
    ce2 = {"eps": 0.5, "force_history": [(1, 1.0), (2, 0.5)], "ms_per_step": 0.0}
    # Counterexample 3: missing force observer (empty force history).
    ce3 = {"eps": 0.5, "force_history": [], "ms_per_step": 10.0}
    # Legal arm: production-faithful case.
    legal = {"eps": 0.5, "force_history": [(1, 1.0), (2, 0.5)], "ms_per_step": 10.0}

    results = {}
    n_rejected = 0
    for name, rec in [("ce1_no_geometry", ce1), ("ce2_tautological", ce2), ("ce3_no_force", ce3), ("legal", legal)]:
        # The gate expects two recs (a and b); use the same rec for both.
        g = _production_faithfulness_gate(rec, rec)
        results[name] = g
        if name != "legal" and not g["pass"]:
            n_rejected += 1
        if name == "legal" and g["pass"]:
            n_rejected += 0  # legal should pass
    # All 3 counterexamples must be rejected; the legal arm must pass.
    all_rejected = all(not results[n]["pass"] for n in ["ce1_no_geometry", "ce2_tautological", "ce3_no_force"])
    legal_pass = results["legal"]["pass"]
    return {
        "n_counterexamples": 3,
        "n_rejected": n_rejected,
        "all_rejected": bool(all_rejected),
        "legal_pass": bool(legal_pass),
        "pass": bool(all_rejected and legal_pass),
        "details": results,
    }


def main() -> int:
    workdir = REPO / "runs" / "x207_work"
    workdir.mkdir(parents=True, exist_ok=True)

    print(f"[x207] running torch arm (L={L}, steps={STEPS}, P={P}) ...", flush=True)
    rec_torch = _run_arm("torch", workdir)
    print(f"[x207] torch arm done: ms/step={rec_torch['ms_per_step']}, wall={rec_torch['driver_wall_s']}s", flush=True)

    print(f"[x207] running smallk arm (L={L}, steps={STEPS}, P={P}) ...", flush=True)
    rec_smallk = _run_arm("smallk", workdir)
    print(f"[x207] smallk arm done: ms/step={rec_smallk['ms_per_step']}, wall={rec_smallk['driver_wall_s']}s", flush=True)

    # --- strict gate: production-faithfulness (reject counterexample arms) ---
    gate = _production_faithfulness_gate(rec_torch, rec_smallk)
    if not gate["pass"]:
        print(f"[x207] GATE FAIL: {gate['reasons']}", file=sys.stderr)
        # still write the result for audit, but mark pass=False
    # --- equivalence comparison ---
    hist_t = rec_torch["force_history"]
    hist_s = rec_smallk["force_history"]
    n = min(len(hist_t), len(hist_s))
    if n == 0:
        print("[x207] ERROR: no force history", file=sys.stderr)
        return 2

    # per-step fx relative difference
    fx_t = np.array([h[1] for h in hist_t[:n]])
    fx_s = np.array([h[1] for h in hist_s[:n]])
    denom = np.maximum(np.abs(fx_t), 1e-30)
    fx_rel = np.abs(fx_t - fx_s) / denom
    fx_max_rel = float(np.max(fx_rel)) if len(fx_rel) else 0.0

    # final populations
    fin_t = rec_torch["final_populations"]
    fin_s = rec_smallk["final_populations"]
    pop_max_rel = _max_rel_diff(fin_t, fin_s) if (fin_t is not None and fin_s is not None) else float("nan")

    # C_T from the last force sample
    r_over_l = rec_torch.get("r_over_l", float("nan"))
    ct_t = _ct_from_force(fx_t[-1], r_over_l, L, U_IN)
    ct_s = _ct_from_force(fx_s[-1], r_over_l, L, U_IN)
    ct_rel = abs(ct_t - ct_s) / max(abs(ct_t), 1e-30)

    # timing
    ms_t = rec_torch["ms_per_step"]
    ms_s = rec_smallk["ms_per_step"]
    timing_rel = abs(ms_t - ms_s) / max(ms_t, 1e-30)

    result = {
        "case": {"L": L, "steps": STEPS, "re": RE, "u_in": U_IN, "eps": EPS, "P": P},
        "tol": TOL,
        "torch": {
            "ms_per_step": ms_t,
            "wall_s": rec_torch["driver_wall_s"],
            "finite": rec_torch["finite"],
            "fx_last": float(fx_t[-1]),
            "ct_last": float(ct_t),
        },
        "smallk": {
            "ms_per_step": ms_s,
            "wall_s": rec_smallk["driver_wall_s"],
            "finite": rec_smallk["finite"],
            "fx_last": float(fx_s[-1]),
            "ct_last": float(ct_s),
        },
        "equivalence": {
            "fx_max_rel_diff": fx_max_rel,
            "final_pop_max_rel_diff": pop_max_rel,
            "ct_last_rel_diff": ct_rel,
            "n_force_samples": n,
        },
        "timing": {
            "ms_per_step_torch": ms_t,
            "ms_per_step_smallk": ms_s,
            "timing_rel_diff": timing_rel,
        },
        "smallk_kernel": _smallk_shape_support(),
        "gate": gate,
        "pass": bool(fx_max_rel <= TOL and pop_max_rel <= TOL and ct_rel <= TOL and gate["pass"]),
    }

    # --- gate-test: verify the strict gate rejects counterexample arms ---
    gate_test = _gate_test()
    result["gate_test"] = gate_test
    if not gate_test["pass"]:
        result["pass"] = False

    out = REPO / "docs" / "suboff_accuracy" / "X207_fastpath_gemm.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[x207] result written to {out}")
    print(f"[x207] PASS={result['pass']}  fx_max_rel={fx_max_rel:.3e}  pop_max_rel={pop_max_rel:.3e}  ct_rel={ct_rel:.3e}")
    print(f"[x207] gate_test: {gate_test['n_rejected']}/{gate_test['n_counterexamples']} rejected")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
