"""Benchmark the SME FP64 GEMM kernel and an FP64 collision-step A/B.

Microbenchmarks compare the SME kernel, the portable small-K/torch path, the
PyTorch wheel, and the system BLAS.  The application benchmark runs a real
16-process periodic D3Q19 fast-step at L=240 with the common collision matrices;
it is intentionally FP64 so the SME kernel is eligible.  No result is written
until every requested route has been checked against a torch reference.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import multiprocessing
import os
import platform
import queue
import resource
import statistics
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from tensorlbm.kernels import small_k_gemm as smallk
from tensorlbm.kernels import sme_f64_gemm as sme


class _SystemBlas:
    def __init__(self) -> None:
        name = ctypes.util.find_library("blas") or ctypes.util.find_library("openblas")
        self.error = None if name else "system BLAS library not found"
        self.lib = None
        self.dgemm = None
        if name is None:
            return
        try:
            self.lib = ctypes.CDLL(name)
            self.dgemm = self.lib.dgemm_
            self.dgemm.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            self.dgemm.restype = None
        except OSError as exc:
            self.error = type(exc).__name__
            self.lib = None
            self.dgemm = None

    def set_threads(self, threads: int) -> None:
        if self.lib is None:
            return
        for symbol in ("openblas_set_num_threads", "MKL_Set_Num_Threads"):
            try:
                fn = getattr(self.lib, symbol)
            except AttributeError:
                continue
            fn.argtypes = [ctypes.c_int]
            fn.restype = None
            fn(int(threads))
            break

    def mm(self, A: torch.Tensor, X: torch.Tensor, out: torch.Tensor) -> None:
        if self.dgemm is None:
            raise RuntimeError(self.error or "system BLAS unavailable")
        M, K = A.shape
        K2, N = X.shape
        if K != K2:
            raise ValueError("incompatible GEMM shapes")
        m, n, k = ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(K)
        lda, ldb, ldc = ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(N)
        alpha, beta = ctypes.c_double(1.0), ctypes.c_double(0.0)
        trans_n = ctypes.c_char_p(b"N")
        # Row-major C=MxN is column-major C^T=NxM = X^T A^T.
        self.dgemm(
            trans_n,
            trans_n,
            ctypes.byref(m),
            ctypes.byref(n),
            ctypes.byref(k),
            ctypes.byref(alpha),
            X.data_ptr(),
            ctypes.byref(lda),
            A.data_ptr(),
            ctypes.byref(ldb),
            ctypes.byref(beta),
            out.data_ptr(),
            ctypes.byref(ldc),
        )


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def _portable_mm_out(A: torch.Tensor, X: torch.Tensor, out: torch.Tensor) -> None:
    if not smallk.small_k_mm_out(A, X, out):
        torch.mm(A, X, out=out)


def _sme_mm_out(A: torch.Tensor, X: torch.Tensor, out: torch.Tensor, threads: int) -> bool:
    return sme.try_sme_f64_mm_out(A, X, out, threads=threads)


def _measure(fn, repeats: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        if fn() is False:
            raise AssertionError("route became unavailable during warmup")
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        available = fn()
        samples.append(time.perf_counter() - t0)
        if available is False:
            raise AssertionError("route became unavailable during timing")
    return {
        "median_s": statistics.median(samples),
        "min_s": min(samples),
        "max_s": max(samples),
        "samples_s": samples,
    }


def _memory_record() -> dict[str, object]:
    mem_total_kb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
                break
    except OSError:
        pass
    if mem_total_kb is None:
        batch = "unknown"
    elif mem_total_kb >= 580_000_000:
        batch = "slow"
    elif mem_total_kb >= 500_000_000:
        batch = "fast"
    else:
        batch = "other"
    return {
        "mem_total_kb": mem_total_kb,
        "memory_batch": batch,
        "affinity_cpus": len(os.sched_getaffinity(0)),
    }


def run_micro(threads: int, repeats: int, warmup: int, smoke: bool = False) -> dict[str, object]:
    torch.set_num_threads(threads)
    os.environ["TENSORLBM_SMALL_K_THREADS"] = str(threads)
    blas = _SystemBlas()
    blas.set_threads(threads)
    shapes = (
        [(19, 19, 257), (27, 19, 257), (64, 64, 64)]
        if smoke
        else [
            (19, 19, 4096),
            (27, 19, 4096),
            (19, 19, 65536),
            (27, 19, 65536),
            (1024, 1024, 1024),
            (2048, 2048, 2048),
        ]
    )
    rows = []
    for M, K, N in shapes:
        torch.manual_seed(1000 * M + 31 * K + N)
        A = torch.randn(M, K, dtype=torch.float64)
        X = torch.randn(K, N, dtype=torch.float64)
        out = torch.empty(M, N, dtype=torch.float64)
        ref = torch.matmul(A, X)
        routes = {
            "portable": partial(_portable_mm_out, A, X, out),
            "torch_wheel": partial(torch.mm, A, X, out=out),
            "sme": partial(_sme_mm_out, A, X, out, threads),
        }
        if blas.dgemm is not None:
            routes["system_blas"] = partial(blas.mm, A, X, out)
        for name, fn in routes.items():
            available = True
            error = None
            if name == "sme":
                available = _sme_mm_out(A, X, out, threads)
                if not available:
                    error = sme.last_error() or "shape or feature unsupported"
            elif name == "system_blas":
                available = blas.dgemm is not None
                if not available:
                    error = blas.error
            if not available:
                rows.append(
                    {
                        "shape": [M, K, N],
                        "route": name,
                        "threads": threads,
                        "available": False,
                        "error": error,
                    }
                )
                continue
            fn()
            rel = _relative_max_error(out, ref)
            if rel > 1e-12:
                raise AssertionError(f"{name} equivalence failed for {(M, K, N)}: {rel}")
            timing = _measure(fn, repeats, warmup)
            median = timing["median_s"]
            unique_bytes = 8 * (M * K + K * N + M * N)
            rows.append(
                {
                    "shape": [M, K, N],
                    "route": name,
                    "threads": threads,
                    "available": True,
                    "relative_max_error": rel,
                    "gflops": 2.0 * M * K * N / median / 1e9,
                    "min_traffic_gb_s": unique_bytes / median / 1e9,
                    **timing,
                }
            )
        del fn, routes, A, X, out, ref
    return {
        "kind": "micro",
        "threads": threads,
        "repeats": repeats,
        "warmup": warmup,
        "kernel": sme.build_info(),
        "system_blas_error": blas.error,
        "rows": rows,
    }


def _app_worker(rank, cfg, barrier, q, names: dict, threads: int, enabled: bool) -> None:
    from multiprocessing import shared_memory

    shms = []
    try:
        t_setup = time.perf_counter()
        import torch

        from tensorlbm import gemm_step as gs
        from tensorlbm.kernels import sme_f64_gemm as sme

        torch.set_num_threads(threads)
        nz, ny, nx = cfg.shape
        P = cfg.P
        base, rem = divmod(nz, P)
        nzl = base + (1 if rank < rem else 0)
        z0 = rank * base + min(rank, rem)
        Nl = nzl * ny * nx
        shm_lo = [shared_memory.SharedMemory(name=name) for name in names["lo"]]
        shm_hi = [shared_memory.SharedMemory(name=name) for name in names["hi"]]
        shms = shm_lo + shm_hi
        lo_np = [np.ndarray((19, ny, nx), dtype=np.float64, buffer=shm.buf) for shm in shm_lo]
        hi_np = [np.ndarray((19, ny, nx), dtype=np.float64, buffer=shm.buf) for shm in shm_hi]
        nxt, prv = (rank + 1) % P, (rank - 1) % P

        ker = gs.kernels(cfg.tau, dtype=torch.float64)
        feq = gs.equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0, dtype=torch.float64)
        F1 = torch.empty((29, Nl), dtype=torch.float64)
        Fo = torch.empty((29, Nl), dtype=torch.float64)
        F1[:19] = feq.reshape(19, 1)
        F1[19:] = 0.0
        Fo.zero_()
        fpost = torch.empty((19, nzl, ny, nx), dtype=torch.float64)
        hlo = torch.from_numpy(lo_np[rank])
        hhi = torch.from_numpy(hi_np[rank])
        cur, oth = F1, Fo
        setup_s = time.perf_counter() - t_setup
        native_calls = 0
        fallback_calls = 0

        def mm(A, X, out):
            nonlocal native_calls, fallback_calls
            if enabled and sme.try_sme_f64_mm_out(A, X, out, threads=threads):
                native_calls += 1
            else:
                fallback_calls += 1
                torch.mm(A, X, out=out)

        def step():
            nonlocal cur, oth
            F = cur
            f2, rhoJ, K = F[:19], F[19:23], F[23:29]
            mm(ker.P, f2, rhoJ)
            rho, J = rhoJ[0], rhoJ[1:4]
            for i, (a, b) in enumerate(gs.K_PAIRS):
                torch.mul(J[a], J[b], out=K[i])
                K[i].div_(rho)
            mm(ker.M, F, fpost.view(19, -1))
            fp = fpost.view(19, nzl, ny, nx)
            for d in gs.IN_Z_POS:
                lo_np[nxt][d] = fp[d, nzl - 1].numpy()
            for d in gs.IN_Z_NEG:
                hi_np[prv][d] = fp[d, 0].numpy()
            barrier.wait()
            out = oth[:19].view(19, nzl, ny, nx)
            gs.stream_into(out, fp, hlo, hhi, mode="slice")
            barrier.wait()
            cur, oth = oth, cur

        for _ in range(cfg.warm):
            step()
        samples = []
        for _ in range(cfg.steps):
            t0 = time.perf_counter()
            step()
            samples.append(time.perf_counter() - t0)
        q.put(
            {
                "rank": rank,
                "ms_per_step": 1000.0 * statistics.mean(samples),
                "ms_min": 1000.0 * min(samples),
                "ms_max": 1000.0 * max(samples),
                "samples_s": samples,
                "threads": torch.get_num_threads(),
                "cpus": len(os.sched_getaffinity(0)),
                "nzl": nzl,
                "z0": z0,
                "setup_s": setup_s,
                "finite": bool(torch.isfinite(cur[:19]).all()),
                "native_calls": native_calls,
                "fallback_calls": fallback_calls,
            }
        )
    except Exception as exc:  # noqa: BLE001 - parent reports the worker failure
        q.put({"rank": rank, "error": type(exc).__name__ + ": " + str(exc)[-500:]})
    finally:
        for shm in shms:
            shm.close()


def run_app_once(
    *,
    L: float,
    P: int,
    threads: int,
    steps: int,
    warmup: int,
    enabled: bool,
    tag: str,
) -> dict[str, object]:
    from multiprocessing import shared_memory

    from tensorlbm.suboff_fast_cpu import SuboffFastConfig

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["TENSORLBM_SME_F64_GEMM"] = "1" if enabled else "0"
    cfg = SuboffFastConfig(
        L=L,
        P=P,
        threads=threads,
        pin="none",
        stream="slice",
        init="uniform",
        steps=steps,
        warm=warmup,
        log_every=max(1, steps),
        tag=tag,
    )
    nz, ny, nx = cfg.shape
    ctx = multiprocessing.get_context("spawn")
    barrier, q = ctx.Barrier(P), ctx.Queue()
    shm_lo = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 8) for _ in range(P)]
    shm_hi = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 8) for _ in range(P)]
    names = {"lo": [shm.name for shm in shm_lo], "hi": [shm.name for shm in shm_hi]}
    procs = [
        ctx.Process(target=_app_worker, args=(rank, cfg, barrier, q, names, threads, enabled))
        for rank in range(P)
    ]
    records = []
    dead = ""
    t0 = time.perf_counter()
    try:
        for proc in procs:
            proc.start()
        while len(records) < P and not dead:
            for rank, proc in enumerate(procs):
                if proc.exitcode not in (None, 0):
                    dead = f"rank {rank} exited with code {proc.exitcode}"
                    break
            if dead:
                break
            try:
                records.append(q.get(timeout=2.0))
            except queue.Empty:
                continue
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for proc in procs:
            proc.join()
        for shm in shm_lo + shm_hi:
            shm.close()
            shm.unlink()
    wall_s = time.perf_counter() - t0
    errors = [record for record in records if "error" in record]
    if dead or errors or len(records) != P:
        return {
            "kind": "app",
            "tag": tag,
            "enabled": enabled,
            "error": dead or (errors[0] if errors else f"only {len(records)}/{P} workers reported"),
            "wall_s": wall_s,
        }
    return {
        "kind": "app",
        "tag": tag,
        "L": L,
        "P": P,
        "grid": [nz, ny, nx],
        "cells": nz * ny * nx,
        "steps": steps,
        "warmup": warmup,
        "threads_per_worker": threads,
        "dtype": "float64",
        "enabled": enabled,
        "sme_available": sme.available(),
        "ms_per_step_max": max(record["ms_per_step"] for record in records),
        "ms_per_step_mean": statistics.mean(record["ms_per_step"] for record in records),
        "ms_min": min(record["ms_min"] for record in records),
        "finite": all(record["finite"] for record in records),
        "native_calls": sum(record["native_calls"] for record in records),
        "fallback_calls": sum(record["fallback_calls"] for record in records),
        "setup_s_max": max(record["setup_s"] for record in records),
        "wall_s": wall_s,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0**2,
        "memory": _memory_record(),
        "requested_cpus": int(os.environ.get("TENSORLBM_BENCH_REQUESTED_CPUS", "0")) or None,
        "workers": records,
    }


def run_app(args) -> list[dict[str, object]]:
    states = ["off", "on"] if args.sme_state == "both" else [args.sme_state]
    return [
        run_app_once(
            L=args.L,
            P=args.P,
            threads=args.threads_app,
            steps=args.steps,
            warmup=args.warmup,
            enabled=state == "on",
            tag=state,
        )
        for state in states
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("micro", "app", "all"), default="all")
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8, 0])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--L", type=float, default=240.0)
    parser.add_argument("--P", type=int, default=16)
    parser.add_argument("--threads-app", type=int, default=16)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--sme-state", choices=("both", "on", "off"), default="both")
    parser.add_argument("--smoke", action="store_true", help="use small microbenchmark shapes")
    args = parser.parse_args()
    if args.repeats < 3 or args.steps < 40:
        parser.error("at least three repeats and forty application steps are required")

    full_threads = len(os.sched_getaffinity(0))
    thread_list = [full_threads if value == 0 else value for value in args.threads]
    report = {
        "memory": _memory_record(),
        "requested_cpus": int(os.environ.get("TENSORLBM_BENCH_REQUESTED_CPUS", "0")) or None,
        "full_threads": full_threads,
        "torch_version": str(torch.__version__),
        "platform": platform.machine(),
        "micro": [],
        "app": [],
    }
    if args.mode in ("micro", "all"):
        for threads in thread_list:
            report["micro"].append(run_micro(threads, args.repeats, args.warmup, args.smoke))
    if args.mode in ("app", "all"):
        report["app"] = run_app(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "memory": report["memory"]}, allow_nan=False))


if __name__ == "__main__":
    main()
