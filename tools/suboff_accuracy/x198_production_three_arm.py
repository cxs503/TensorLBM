"""X198: production-faithful three-arm verification of the small-K GEMM backend.

Independent reproduction of the X190 registered claim: the opt-in small-K GEMM
backend (``TENSORLBM_GEMM_MM=smallk``) is reachable end-to-end inside the SUBOFF
production fast-CPU executor and is numerically equivalent to the default torch
backend.

Three arms of the *same* production case (``run_suboff_fast``, P=1, L=12, 50
steps, soft geometry eps=0.5, uniform init, band momentum force observer,
free-slip walls + equilibrium inlet + copy outlet), differing only in the GEMM
backend environment:

  A = torch default            (``TENSORLBM_GEMM_MM=torch``)
  B = smallk                   (``TENSORLBM_GEMM_MM=smallk``)
  C = smallk + kernel disabled (``TENSORLBM_SMALL_K_GEMM=0`` -> ``_mm_out``
                                falls back to the torch output path)

Acceptance (frozen in the X190 prereg):

  * A vs B force history and final field max relative difference <= 1e-6 (fp32);
  * C vs A bit-for-bit identical (the fallback fingerprint);
  * B per-step wall time below A (the kernel is actually reached; a silent
    fallback makes B indistinguishable from C);
  * kernel micro-benchmark on the production shapes (4x19)@(19xN) and
    (19x29)@(29xN), N=45000: speedup >= 2x vs ``torch.mm`` with maxrel <= 1e-6
    (fp32).

Every run is far shorter than one flow-through and is reported as
``not_stationary``; no physical C_T or experimental-accuracy claim is made.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (_ROOT / "src", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

from tensorlbm.gemm_step import build_mats
from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

# --------------------------------------------------------------------------- #
# frozen case (X190 prereg)
# --------------------------------------------------------------------------- #
L = 12.0
STEPS = 50
RE = 1000.0
U_IN = 0.06
EPS = 0.5
RHO0 = 1.0
P = 1
WARM = 0
LOG_EVERY = 1
N_CELLS = 45000  # 25 x 25 x 72 for L=12
REPS = 30


def _quiet_stdout() -> contextlib.AbstractContextManager:
    return contextlib.redirect_stdout(open(os.devnull, "w"))


def _parse_fx_file(path: Path, expected_steps: int) -> list[list[float]]:
    """Parse the ``# step fx fy fz`` rows written by the worker."""
    rows: list[list[float]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 4:
                continue
            rows.append([float(p) for p in parts])
    return rows[:expected_steps]


def _run_arm(backend: str, disable_kernel: bool, tag: str) -> dict:
    """Run one production arm of ``run_suboff_fast``; returns the record.

    The GEMM-backend environment is set for the run and restored afterwards so a
    later arm or the micro-benchmark is not contaminated by a previous arm's
    ``TENSORLBM_SMALL_K_GEMM`` setting.
    """
    saved = {
        "TENSORLBM_GEMM_MM": os.environ.get("TENSORLBM_GEMM_MM"),
        "TENSORLBM_SMALL_K_GEMM": os.environ.get("TENSORLBM_SMALL_K_GEMM"),
    }
    os.environ["TENSORLBM_GEMM_MM"] = backend
    if disable_kernel:
        os.environ["TENSORLBM_SMALL_K_GEMM"] = "0"
    else:
        os.environ.pop("TENSORLBM_SMALL_K_GEMM", None)
    try:
        with tempfile.TemporaryDirectory(prefix="x198_") as tmp:
            fx_path = Path(tmp) / "fx.txt"
            cfg = SuboffFastConfig(
                L=L,
                steps=STEPS,
                re=RE,
                u_in=U_IN,
                eps=EPS,
                rho0=RHO0,
                P=P,
                threads=0,
                pin="none",
                stream="slice",
                init="uniform",
                warm=WARM,
                log_every=LOG_EVERY,
                fx_file=str(fx_path),
                dump_final="final",
                tag=tag,
            )
            with _quiet_stdout():
                rec = run_suboff_fast(cfg)
            if "error" in rec:
                raise RuntimeError(f"{tag}: {rec['error']}")
            hist = _parse_fx_file(fx_path, STEPS)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rec["hist"] = hist
    return rec


def _max_rel_diff_hist(h_a: list, h_b: list) -> float:
    """Max relative difference across all steps and force components."""
    if not h_a or not h_b or len(h_a) != len(h_b):
        return float("nan")
    m = 0.0
    for row_a, row_b in zip(h_a, h_b):
        for a, b in zip(row_a[1:], row_b[1:]):  # fx, fy, fz
            denom = max(abs(a), abs(b), 1e-30)
            m = max(m, abs(a - b) / denom)
    return m


def _max_rel_diff_field(f_a: np.ndarray, f_b: np.ndarray) -> float:
    """Max relative difference across the final (19, nz, ny, nx) field.

    Uses the symmetric denominator ``|a| + |b|`` so near-zero populations do not
    inflate the ratio.
    """
    if f_a is None or f_b is None or f_a.shape != f_b.shape:
        return float("nan")
    a = f_a.astype(np.float64)
    b = f_b.astype(np.float64)
    diff = np.abs(a - b)
    denom = np.abs(a) + np.abs(b) + 1e-30
    return float((diff / denom).max())


def _micro_benchmark() -> dict:
    """Kernel micro-benchmark on the production shapes (fp32, 30 reps).

    The small-K kernel and ``torch.mm`` are timed in the same process with the
    same preallocated outputs; the reported speedup is the per-call wall-time
    ratio (``torch`` / ``smallk``).
    """
    tau = 0.5 + 3.0 * U_IN * L / RE
    P_m, M_m = build_mats(tau, np.float32)
    P_t = torch.from_numpy(P_m)
    M_t = torch.from_numpy(M_m)
    rng = np.random.default_rng(20251230)
    f2 = torch.from_numpy(rng.standard_normal((19, N_CELLS)).astype(np.float32))
    F = torch.from_numpy(rng.standard_normal((29, N_CELLS)).astype(np.float32))
    rhoJ = torch.empty((4, N_CELLS), dtype=torch.float32)
    fpost = torch.empty((19, N_CELLS), dtype=torch.float32)

    from tensorlbm.kernels.small_k_gemm import small_k_mm_out  # noqa: F401

    def _time(fn, *args) -> float:
        for _ in range(3):
            fn(*args)
        t0 = time.perf_counter()
        for _ in range(REPS):
            fn(*args)
        return (time.perf_counter() - t0) / REPS

    # shape 1: (4,19) @ (19,N) -- verify the kernel output *after* the smallk call
    rc_1 = small_k_mm_out(P_t, f2, rhoJ)
    ref_1 = torch.mm(P_t, f2)
    maxrel_1 = float(((rhoJ - ref_1).abs() / (ref_1.abs() + 1e-15)).max())
    t_smallk_1 = _time(small_k_mm_out, P_t, f2, rhoJ)
    t_torch_1 = _time(lambda a, x, o: torch.mm(a, x, out=o), P_t, f2, rhoJ)

    # shape 2: (19,29) @ (29,N)
    rc_2 = small_k_mm_out(M_t, F, fpost)
    ref_2 = torch.mm(M_t, F)
    maxrel_2 = float(((fpost - ref_2).abs() / (ref_2.abs() + 1e-15)).max())
    t_smallk_2 = _time(small_k_mm_out, M_t, F, fpost)
    t_torch_2 = _time(lambda a, x, o: torch.mm(a, x, out=o), M_t, F, fpost)

    return {
        "shape1": {
            "A": [4, 19], "X": [19, N_CELLS],
            "kernel_rc": bool(rc_1),
            "smallk_ms": round(t_smallk_1 * 1e3, 4),
            "torch_ms": round(t_torch_1 * 1e3, 4),
            "speedup": round(t_torch_1 / t_smallk_1, 3),
            "maxrel": maxrel_1,
        },
        "shape2": {
            "A": [19, 29], "X": [29, N_CELLS],
            "kernel_rc": bool(rc_2),
            "smallk_ms": round(t_smallk_2 * 1e3, 4),
            "torch_ms": round(t_torch_2 * 1e3, 4),
            "speedup": round(t_torch_2 / t_smallk_2, 3),
            "maxrel": maxrel_2,
        },
        "reps": REPS,
        "dtype": "float32",
    }


def _verdict(arms: dict, micro: dict) -> dict:
    """Apply the frozen X190 acceptance / falsification conditions."""
    h_a = arms["A"]["hist"]
    h_b = arms["B"]["hist"]
    h_c = arms["C"]["hist"]
    f_a = arms["A"]["final"]
    f_b = arms["B"]["final"]
    f_c = arms["C"]["final"]

    ab_hist = _max_rel_diff_hist(h_a, h_b)
    ab_field = _max_rel_diff_field(f_b, f_a)
    ac_hist = _max_rel_diff_hist(h_a, h_c)
    ac_field = _max_rel_diff_field(f_c, f_a)
    bc_hist = _max_rel_diff_hist(h_b, h_c)
    bc_field = _max_rel_diff_field(f_c, f_b)

    ms_a = arms["A"]["ms_per_step"]
    ms_b = arms["B"]["ms_per_step"]
    ms_c = arms["C"]["ms_per_step"]

    # condition 1: numerical equivalence A vs B
    c1 = ab_hist <= 1e-6 and ab_field <= 1e-6
    # condition 2: C vs A bitwise (fallback fingerprint)
    c2 = ac_hist == 0.0 and ac_field == 0.0
    # condition 3: B faster than A (kernel reached, not silent fallback)
    c3 = ms_b is not None and ms_a is not None and ms_b < ms_a
    # micro-benchmark: speedup >= 2x and maxrel <= 1e-6
    m1 = micro["shape1"]["speedup"] >= 2.0 and micro["shape1"]["maxrel"] <= 1e-6
    m2 = micro["shape2"]["speedup"] >= 2.0 and micro["shape2"]["maxrel"] <= 1e-6

    return {
        "ab_hist_maxrel": ab_hist,
        "ab_field_maxrel": ab_field,
        "ac_hist_maxrel": ac_hist,
        "ac_field_maxrel": ac_field,
        "bc_hist_maxrel": bc_hist,
        "bc_field_maxrel": bc_field,
        "ms_per_step": {"A": ms_a, "B": ms_b, "C": ms_c},
        "equiv_ab_le_1e6": c1,
        "fallback_ac_bitwise": c2,
        "b_faster_than_a": c3,
        "micro_speedup_ge_2x": {"shape1": m1, "shape2": m2},
        "falsified": not (c1 and c2 and c3 and m1 and m2),
        "note": (
            "all runs are micro-smoke (50 steps << one flow-through); "
            "reported as not_stationary; no physical C_T claim"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X198 production-faithful three-arm GEMM backend audit")
    parser.add_argument("--output", type=str, default=str(_ROOT / "docs" / "suboff_accuracy" / "X198_production_three_arm.json"))
    parser.add_argument("--check", action="store_true", help="exit 0 if not falsified, 1 if falsified")
    args = parser.parse_args(argv)

    arms = {}
    for name, backend, disable in (("A", "torch", False), ("B", "smallk", False), ("C", "smallk", True)):
        rec = _run_arm(backend, disable, f"x198_arm{name}")
        arms[name] = {
            "hist": rec.get("hist") or [],
            "final": rec.get("final"),
            "ms_per_step": rec.get("ms_per_step"),
            "ms_min": rec.get("ms_min"),
            "gemm_backend": rec.get("gemm_backend"),
            "finite": rec.get("finite"),
            "wall_s": rec.get("wall_s"),
        }

    micro = _micro_benchmark()
    verdict = _verdict(arms, micro)

    # per-component force-history maxrel (fx / fy / fz) for the A-B and A-C pairs
    def _per_comp(h1: list, h2: list) -> dict:
        out = {}
        for ci, name in ((1, "fx"), (2, "fy"), (3, "fz")):
            v1 = [r[ci] for r in h1]
            v2 = [r[ci] for r in h2]
            out[name] = round(
                max(abs(a - b) / max(abs(a), abs(b), 1e-30) for a, b in zip(v1, v2)), 9
            )
        return out

    # field-diff location analysis for the A-B pair
    field_ab = {}
    if arms["A"]["final"] is not None and arms["B"]["final"] is not None:
        a = arms["A"]["final"].astype(np.float64)
        b = arms["B"]["final"].astype(np.float64)
        diff = np.abs(a - b)
        rel = diff / (np.abs(a) + np.abs(b) + 1e-30)
        field_ab = {
            "maxabs": float(diff.max()),
            "maxrel": float(rel.max()),
            "n_gt_1e6": int((rel > 1e-6).sum()),
            "n_gt_1e5": int((rel > 1e-5).sum()),
            "n_total": int(rel.size),
        }

    payload = {
        "schema": "suboff-acc/x198-production-three-arm/v1",
        "case": {
            "L": L, "steps": STEPS, "re": RE, "u_in": U_IN, "eps": EPS,
            "rho0": RHO0, "P": P, "init": "uniform", "warm": WARM,
            "grid": [25, 25, 72], "n_cells": N_CELLS,
        },
        "arms": {
            name: {
                "backend": arms[name]["gemm_backend"],
                "ms_per_step": arms[name]["ms_per_step"],
                "ms_min": arms[name]["ms_min"],
                "finite": arms[name]["finite"],
                "wall_s": arms[name]["wall_s"],
                "hist_len": len(arms[name]["hist"]),
                "final_shape": list(arms[name]["final"].shape) if arms[name]["final"] is not None else None,
            }
            for name in ("A", "B", "C")
        },
        "force_history": {
            "ab_per_comp": _per_comp(arms["A"]["hist"], arms["B"]["hist"]),
            "ac_per_comp": _per_comp(arms["A"]["hist"], arms["C"]["hist"]),
            "bc_per_comp": _per_comp(arms["B"]["hist"], arms["C"]["hist"]),
        },
        "field_ab": field_ab,
        "micro_benchmark": micro,
        "verdict": verdict,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ok": not verdict["falsified"], "verdict": verdict}, indent=2, ensure_ascii=False))
    return 0 if not verdict["falsified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
