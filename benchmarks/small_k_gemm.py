"""Micro-benchmark: ``torch.matmul`` against the small-K kernel on the LBM collision shapes.

Shapes are the Q-major products of the GEMM-form D3Q19 collision (and their VJPs with respect
to the state): ``(R x K) @ (K x N)`` with N the cell count.

    python benchmarks/small_k_gemm.py --threads 8,16,24,37 --out results.json

``--step`` measures the GEMM step itself (SUBOFF bare hull, split form, no checkpointing) with and
without the kernel: a fresh process per measurement, the two backends alternating ``--pairs``
times, median reported, wall clock and peak RSS of every worker recorded.

    python benchmarks/small_k_gemm.py --step --L 60 --steps 5 --dtype float32 --step-threads 148

For every case the two implementations alternate inside one process (warm-up, then the
repetitions interleaved A/B, median reported), so the comparison does not depend on the
state of a shared machine.  ``--kernel-only`` / ``--torch-only`` drop one side (used when the
kernel is unavailable, or to measure the baseline alone).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.kernels import small_k_gemm as sk  # noqa: E402

#: (name, R, K) -- forward products and the VJPs with respect to the state
SHAPES = [
    ("moments P@f", 4, 19),
    ("packed M@[f;rho;J;K]", 19, 29),
    ("split M4@[rho;J]", 19, 4),
    ("split M6@K", 19, 6),
    ("vjp P^T@g", 19, 4),
    ("vjp M^T@g", 29, 19),
]
N_SMALL = 1_690_000  # L = 40
N_MID = 5_700_000  # L = 60
N_BIG = 45_700_000  # L = 120 (fp32 only: 29 x N x 8 B = 10.6 GB for X alone)


def _time(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def _rel(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def bench_case(
    name: str,
    R: int,
    K: int,
    N: int,
    dtype: torch.dtype,
    threads: int,
    reps: int,
    warmup: int,
    want_torch: bool,
    want_kernel: bool,
    reuse_out: bool = False,
) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(R * 1000 + K)
    A = torch.randn(R, K, dtype=dtype)
    X = torch.randn(K, N, dtype=dtype)
    item = dtype.itemsize
    nbytes = (K * N + R * N + R * K) * item
    row = {
        "name": name,
        "R": R,
        "K": K,
        "N": N,
        "dtype": str(dtype).split(".")[-1],
        "threads": threads,
        "bytes": nbytes,
        "torch_ms": None,
        "kernel_ms": None,
        "torch_gbs": None,
        "kernel_gbs": None,
        "speedup": None,
        "rel_err": None,
        "reuse_out": reuse_out,
    }
    C = torch.zeros((R, N), dtype=dtype) if reuse_out else None
    if want_torch:
        torch.mm(A, X)
    if want_kernel:
        out = sk.small_k_mm(A, X)
        if out is None:
            return row
        row["rel_err"] = _rel(out, torch.mm(A, X))
        del out
    if reuse_out:  # the same preallocated output for both implementations
        t_fn = lambda: torch.mm(A, X, out=C)  # noqa: E731
        k_fn = lambda: sk.small_k_mm_out(A, X, C)  # noqa: E731
    else:
        t_fn = lambda: torch.mm(A, X)  # noqa: E731
        k_fn = lambda: sk.small_k_mm(A, X)  # noqa: E731
    t_ms, k_ms = [], []
    for _ in range(warmup + reps):
        if want_torch:
            t_ms.append(_time(t_fn))
        if want_kernel:
            k_ms.append(_time(k_fn))
    if t_ms:
        row["torch_ms"] = statistics.median(t_ms[warmup:])
        row["torch_gbs"] = nbytes / row["torch_ms"] / 1e6
    if k_ms:
        row["kernel_ms"] = statistics.median(k_ms[warmup:])
        row["kernel_gbs"] = nbytes / row["kernel_ms"] / 1e6
    if t_ms and k_ms:
        row["speedup"] = row["torch_ms"] / row["kernel_ms"]
    return row


def step_worker(args) -> int:
    """One measurement of the GEMM step in this process; prints a ``STEP_JSON`` line."""
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        initial_field,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    torch.set_num_threads(args.step_threads)
    cfg = SuboffAdConfig(
        L=args.L,
        n_steps=args.steps,
        device="cpu",
        dtype=args.dtype,
        solver="gemm",
        form="split",
        checkpoint=False,
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=cfg.dt, device="cpu")
    f0 = initial_field(w, cfg)
    res = {
        "L": args.L,
        "cells": int(cfg.grid.nz * cfg.grid.ny * cfg.grid.nx),
        "steps": args.steps,
        "dtype": args.dtype,
        "threads": args.step_threads,
        "mm": os.environ.get("TENSORLBM_GEMM_MM", "torch"),
        "kernel": sk.build_info(),
    }
    for _ in range(args.warmup + 1):
        t0 = time.perf_counter()
        with torch.no_grad():
            suboff_bare_hull_rollout(geom, cfg, f0=f0)
        res["fwd_s"] = time.perf_counter() - t0
    for _ in range(args.warmup + 1):
        f0g = f0.detach().clone().requires_grad_(True)
        t0 = time.perf_counter()
        run = suboff_bare_hull_rollout(geom, cfg, f0=f0g)
        loss = suboff_drag_loss(run, cfg)
        (g,) = torch.autograd.grad(loss, f0g)
        res["ad_s"] = time.perf_counter() - t0
        res["loss"] = float(loss)
        res["grad_norm"] = float(g.norm())
        del run, loss, g
    res["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0**2
    print("STEP_JSON " + json.dumps(res), flush=True)
    return 0


def step_driver(args) -> int:
    """Alternate the two backends in fresh processes and summarise."""
    rows = []
    for pair in range(args.pairs):
        for mm in ("torch", "smallk"):
            env = dict(os.environ)
            env["TENSORLBM_GEMM_MM"] = mm
            env["OMP_NUM_THREADS"] = str(args.step_threads)
            env["OPENBLAS_NUM_THREADS"] = str(args.step_threads)
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--step-worker",
                "--L",
                str(args.L),
                "--steps",
                str(args.steps),
                "--dtype",
                args.dtype,
                "--step-threads",
                str(args.step_threads),
                "--warmup",
                str(args.warmup),
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("STEP_JSON ")]
            if proc.returncode != 0 or not lines:
                print(
                    f"worker {mm} pair {pair} failed rc={proc.returncode}: {proc.stderr[-600:]}",
                    flush=True,
                )
                continue
            row = json.loads(lines[-1][len("STEP_JSON ") :])
            row["pair"] = pair
            rows.append(row)
            print(
                f"pair {pair} {mm:<6} fwd={row['fwd_s']:.3f} s  ad={row['ad_s']:.3f} s  "
                f"rss={row['peak_rss_gb']:.2f} GB  loss={row['loss']:.6e} |g|={row['grad_norm']:.6e}",
                flush=True,
            )
    summary = {}
    for mm in ("torch", "smallk"):
        sel = [r for r in rows if r["mm"] == mm]
        if not sel:
            continue
        summary[mm] = {
            key: statistics.median(r[key] for r in sel)
            for key in ("fwd_s", "ad_s", "peak_rss_gb", "loss", "grad_norm")
        }
        summary[mm]["n"] = len(sel)
    if "torch" in summary and "smallk" in summary:
        summary["fwd_speedup"] = summary["torch"]["fwd_s"] / summary["smallk"]["fwd_s"]
        summary["ad_speedup"] = summary["torch"]["ad_s"] / summary["smallk"]["ad_s"]
        summary["loss_rel_diff"] = abs(summary["smallk"]["loss"] - summary["torch"]["loss"]) / abs(
            summary["torch"]["loss"]
        )
        summary["grad_norm_rel_diff"] = abs(
            summary["smallk"]["grad_norm"] - summary["torch"]["grad_norm"]
        ) / abs(summary["torch"]["grad_norm"])
    print(json.dumps(summary, indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(
                {
                    "meta": {
                        "L": args.L,
                        "steps": args.steps,
                        "dtype": args.dtype,
                        "step_threads": args.step_threads,
                        "pairs": args.pairs,
                        "warmup": args.warmup,
                        "tag": args.tag,
                        "torch": torch.__version__,
                    },
                    "runs": rows,
                    "summary": summary,
                },
                fh,
                indent=1,
            )
        print("wrote", args.out, flush=True)
    return 0 if rows else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--step", action="store_true", help="measure the GEMM step (SUBOFF bare hull) instead"
    )
    ap.add_argument("--step-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--L", type=float, default=60.0)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--step-threads", type=int, default=148)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--threads", default="8,16,24,37")
    ap.add_argument("--n", default=f"{N_SMALL},{N_MID},{N_BIG}", help="comma separated cell counts")
    ap.add_argument("--dtypes", default="float32,float64")
    ap.add_argument("--dtype", default="float32", help="state dtype of --step")
    ap.add_argument("--shapes", default="", help="restrict to R,K pairs, e.g. 19,29;4,19")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--torch-only", action="store_true")
    ap.add_argument(
        "--reuse-out", action="store_true", help="time into a preallocated output tensor"
    )
    ap.add_argument("--kernel-only", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.step_worker:
        return step_worker(args)
    if args.step:
        return step_driver(args)

    threads = [int(t) for t in args.threads.split(",") if t]
    ns = [int(n) for n in args.n.split(",") if n]
    dtypes = [getattr(torch, d) for d in args.dtypes.split(",") if d]
    shapes = SHAPES
    if args.shapes:
        wanted = {tuple(int(v) for v in s.split(",")) for s in args.shapes.split(";")}
        shapes = [s for s in SHAPES if (s[1], s[2]) in wanted]

    info = sk.build_info()
    meta = {
        "tag": args.tag,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "kernel": info,
        "kernel_error": sk.last_error(),
        "reps": args.reps,
        "warmup": args.warmup,
        "sched_affinity": len(os.sched_getaffinity(0)),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
    }
    print(json.dumps(meta), flush=True)
    results = []
    for dtype in dtypes:
        for N in ns:
            if dtype is torch.float64 and N > N_MID:
                continue  # X alone would be 10.6 GB
            for name, R, K in shapes:
                for t in threads:
                    row = bench_case(
                        name,
                        R,
                        K,
                        N,
                        dtype,
                        t,
                        args.reps,
                        args.warmup,
                        not args.kernel_only,
                        not args.torch_only,
                        args.reuse_out,
                    )
                    results.append(row)
                    print(
                        f"{row['dtype']:>7} N={N:>9} {name:<22} ({R:>2}x{K:<2}) thr={t:<3} "
                        f"torch={row['torch_ms'] or float('nan'):8.3f} ms {row['torch_gbs'] or float('nan'):7.1f} GB/s  "
                        f"kernel={row['kernel_ms'] or float('nan'):8.3f} ms {row['kernel_gbs'] or float('nan'):7.1f} GB/s  "
                        f"x{row['speedup'] or float('nan'):.2f}  rel={row['rel_err']}",
                        flush=True,
                    )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"meta": meta, "results": results}, fh, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
