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
import math
import multiprocessing
import os
import platform
import queue
import resource
import signal
import statistics
import subprocess
import sys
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


def _measure(
    fn,
    repeats: int,
    warmup: int,
    *,
    out: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    tolerance: float | None = None,
    route: str = "route",
) -> dict[str, float]:
    """Time a route and witness every output write outside the timed region.

    A route that stops writing ``out`` after the initial parity probe otherwise
    retains a stale correct result and still reports positive GFLOP/s.  Poisoning
    the output before each call makes a missing write observable; the poison and
    validation are deliberately outside the timed interval.
    """
    witness = out is not None
    if witness != (reference is not None) or witness != (tolerance is not None):
        raise ValueError("out, reference, and tolerance must be supplied together")

    def check_output(phase: str) -> None:
        if not witness:
            return
        assert out is not None and reference is not None and tolerance is not None
        if not bool(torch.isfinite(out).all()):
            raise AssertionError(f"{route} produced non-finite output during {phase}")
        rel = _relative_max_error(out, reference)
        if rel > tolerance:
            raise AssertionError(
                f"{route} output parity failed during {phase}: {rel} > {tolerance}"
            )

    for _ in range(warmup):
        if witness:
            assert out is not None
            out.fill_(float("nan"))
        if fn() is False:
            raise AssertionError("route became unavailable during warmup")
        check_output("warmup")
    samples = []
    for _ in range(repeats):
        if witness:
            assert out is not None
            out.fill_(float("nan"))
        t0 = time.perf_counter()
        available = fn()
        samples.append(time.perf_counter() - t0)
        if available is False:
            raise AssertionError("route became unavailable during timing")
        check_output("timing")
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


def _positive_seconds(value: object, name: str = "max_wall_s") -> float:
    """Return a finite positive wall-clock budget without coercing booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"{name} must be a finite positive number of seconds")
    return seconds


def _enable_child_subreaper() -> bool:
    """Ask Linux to reparent escaped descendants to this process when possible."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return int(libc.prctl(36, 1, 0, 0, 0)) == 0  # PR_SET_CHILD_SUBREAPER
    except (AttributeError, OSError):
        return False


def _process_stat(pid: int) -> tuple[str, int] | None:
    """Return ``(state, ppid)`` for one process, or ``None`` if it disappeared."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        fields = stat[stat.rfind(")") + 2 :].split()
        return fields[0], int(fields[1])
    except (OSError, ValueError, IndexError):
        return None


def _direct_children(pid: int) -> list[int]:
    """Read one process's direct children without scanning the whole procfs."""
    try:
        text = Path(f"/proc/{pid}/task/{pid}/children").read_text(encoding="utf-8")
    except OSError:
        return []
    return [int(value) for value in text.split() if value.isdigit()]


def _descendant_pids(root_pid: int) -> set[int]:
    """Return ``root_pid`` and its current descendants using procfs parent links."""
    seen = {root_pid}
    stack = [root_pid]
    while stack:
        for child in _direct_children(stack.pop()):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


def _pid_alive(pid: int) -> bool:
    """Treat zombies as dead and processes that disappear as dead."""
    stat = _process_stat(pid)
    return stat is not None and stat[0] != "Z"


def _signal_pids(pids: set[int], sig: int) -> None:
    for pid in sorted(pids):
        if pid in (os.getpid(), os.getppid()):
            continue
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def _reap_adopted(pid: int) -> None:
    """Reap one escaped child after the subreaper has adopted it."""
    stat = _process_stat(pid)
    if stat is None or stat[1] != os.getpid():
        return
    try:
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass


def _join_process(proc, timeout: float) -> None:
    """Bound a join for multiprocessing workers or subprocess probes."""
    try:
        if hasattr(proc, "join"):
            proc.join(timeout=timeout)
        else:
            proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


def _process_alive(proc) -> bool:
    if hasattr(proc, "is_alive"):
        return proc.is_alive()
    return proc.poll() is None


def _terminate_workers(procs: list, grace_s: float = 0.25) -> dict[str, object]:
    """Terminate workers and their descendants with bounded joins and escalation."""
    tracked: set[int] = set()
    for proc in procs:
        if proc.pid is not None:
            tracked.update(_descendant_pids(proc.pid))
    _signal_pids(tracked, signal.SIGTERM)
    deadline = time.perf_counter() + grace_s
    for proc in procs:
        if proc.pid is not None:
            _join_process(proc, max(0.0, deadline - time.perf_counter()))
    for proc in procs:
        if proc.pid is not None and _process_alive(proc):
            proc.kill()
    for proc in procs:
        if proc.pid is not None:
            _join_process(proc, 0.5)
    _signal_pids(tracked, signal.SIGKILL)
    reap_deadline = time.perf_counter() + 0.5
    while time.perf_counter() < reap_deadline:
        if not any(_pid_alive(pid) for pid in tracked):
            break
        time.sleep(0.01)
    for pid in tracked:
        _reap_adopted(pid)
    return {
        "terminated_pids": sorted(tracked),
        "surviving_pids": sorted(pid for pid in tracked if _pid_alive(pid)),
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
            "blocked_sme": partial(_blocked_sme_mm_out, A, X, out, threads, block=64),
            "bound_sme": partial(_bound_sme_mm_out, A, X, out, threads),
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
            elif name == "blocked_sme":
                available = _blocked_sme_mm_out(A, X, out, threads, block=64)
                if not available:
                    error = "blocked_sme unsupported for shape"
            elif name == "bound_sme":
                available = _bound_sme_mm_out(A, X, out, threads)
                if not available:
                    error = "bound_sme unsupported for shape"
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
            timing = _measure(
                fn,
                repeats,
                warmup,
                out=out,
                reference=ref,
                tolerance=1e-12,
                route=name,
            )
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


def _poison_app_outputs(cur: torch.Tensor, fpost: torch.Tensor) -> None:
    """Make a missing GEMM write observable before every application step."""
    cur[19:23].fill_(float("nan"))
    fpost.fill_(float("nan"))


def _require_finite_app_outputs(
    cur: torch.Tensor, fpost: torch.Tensor, *, phase: str, step: int
) -> None:
    """Reject stale/no-write or non-finite application outputs outside timing."""
    if not bool(torch.isfinite(cur[:19]).all()) or not bool(torch.isfinite(fpost).all()):
        raise AssertionError(
            f"non-finite application output after {phase} step {step}"
        )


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

        for index in range(cfg.warm):
            _poison_app_outputs(cur, fpost)
            step()
            _require_finite_app_outputs(cur, fpost, phase="warmup", step=index)
        samples = []
        for index in range(cfg.steps):
            _poison_app_outputs(cur, fpost)
            t0 = time.perf_counter()
            step()
            samples.append(time.perf_counter() - t0)
            _require_finite_app_outputs(cur, fpost, phase="timed", step=index)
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
    max_wall_s: float = 0.0,
    _worker_target=None,
) -> dict[str, object]:
    from multiprocessing import shared_memory

    from tensorlbm.suboff_fast_cpu import SuboffFastConfig

    if isinstance(max_wall_s, bool) or not isinstance(max_wall_s, (int, float)):
        raise ValueError("max_wall_s must be a finite non-negative number of seconds")
    max_wall_s = float(max_wall_s)
    if not math.isfinite(max_wall_s) or max_wall_s < 0.0:
        raise ValueError("max_wall_s must be a finite non-negative number of seconds")
    target = _app_worker if _worker_target is None else _worker_target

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
    shm_lo = []
    shm_hi = []
    procs = []
    records = []
    dead = ""
    timed_out = False
    subreaper_enabled = False
    try:
        # Append incrementally so a partial allocation failure still leaves every
        # created segment reachable by the unconditional cleanup below.
        for _ in range(P):
            shm_lo.append(shared_memory.SharedMemory(create=True, size=19 * ny * nx * 8))
        for _ in range(P):
            shm_hi.append(shared_memory.SharedMemory(create=True, size=19 * ny * nx * 8))
        names = {"lo": [shm.name for shm in shm_lo], "hi": [shm.name for shm in shm_hi]}
        procs = [
            ctx.Process(target=target, args=(rank, cfg, barrier, q, names, threads, enabled))
            for rank in range(P)
        ]
        subreaper_enabled = _enable_child_subreaper()
        t0 = time.perf_counter()
        deadline = t0 + max_wall_s if max_wall_s > 0.0 else None
        for proc in procs:
            proc.start()
        while len(records) < P and not dead:
            for rank, proc in enumerate(procs):
                if proc.exitcode not in (None, 0):
                    dead = f"rank {rank} exited with code {proc.exitcode}"
                    break
            if dead:
                break
            timeout = 2.0
            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    timed_out = True
                    dead = f"wall timeout after {max_wall_s:.3f} s"
                    break
                timeout = min(timeout, remaining)
            try:
                records.append(q.get(timeout=timeout))
            except queue.Empty:
                continue
    finally:
        try:
            cleanup = _terminate_workers(procs)
        finally:
            for shm in shm_lo + shm_hi:
                shm.close()
                shm.unlink()
    wall_s = time.perf_counter() - t0
    errors = [record for record in records if "error" in record]
    nonfinite = [
        record for record in records if "error" not in record and record.get("finite") is not True
    ]
    if nonfinite and not dead:
        dead = f"rank {nonfinite[0].get('rank')} reported non-finite or missing finite flag"
    if dead or errors or len(records) != P:
        return {
            "kind": "app",
            "tag": tag,
            "enabled": enabled,
            "error": dead or (errors[0] if errors else f"only {len(records)}/{P} workers reported"),
            "wall_s": wall_s,
            "timed_out": timed_out,
            "max_wall_s": max_wall_s,
            "reported": len(records),
            "subreaper_enabled": subreaper_enabled,
            "cleanup": cleanup,
            "workers": records,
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
            max_wall_s=getattr(args, "max_wall", getattr(args, "max_wall_s", 0.0)),
        )
        for state in states
    ]


def main() -> int:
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
    parser.add_argument(
        "--max-wall",
        type=float,
        default=0.0,
        help="application wall-clock deadline in seconds; 0 disables it",
    )
    parser.add_argument("--smoke", action="store_true", help="use small microbenchmark shapes")
    args = parser.parse_args()
    if args.repeats < 3 or args.steps < 40:
        parser.error("at least three repeats and forty application steps are required")
    if not math.isfinite(args.max_wall) or args.max_wall < 0.0:
        parser.error("--max-wall must be a finite non-negative number of seconds")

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
    return 1 if any("error" in record for record in report["app"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# T02 blocking & binding wrapper routes (SITE_ADAPT)
# ---------------------------------------------------------------------------

def _blocked_sme_mm_out(
    A: torch.Tensor, X: torch.Tensor, out: torch.Tensor, threads: int, block: int = 64
) -> bool:
    """Block-tiled SME GEMM: tile along the K dimension and accumulate SME results.

    This is a *blocking variant* benchmark route.  It exercises the SME kernel
    under realistic tile sizes that production fast-paths typically use.
    """
    M, K, N = A.shape[0], A.shape[1], X.shape[1]
    # Zero out output first
    out.zero_()
    ok = True
    for k_start in range(0, K, block):
        k_end = min(k_start + block, K)
        # Slice views (no copy)
        A_tile = A[:, k_start:k_end]
        X_tile = X[k_start:k_end, :]
        # Call SME on the tile, accumulate into out
        if not sme.try_sme_f64_mm_out(A_tile, X_tile, out, threads=threads):
            ok = False
            break
    return ok


def _bound_sme_mm_out(
    A: torch.Tensor, X: torch.Tensor, out: torch.Tensor, threads: int
) -> bool:
    """SME GEMM with thread-affinity binding (binding variant route).

    Attempts to bind the calling thread to a subset of CPUs via
    ``os.sched_setaffinity`` before invoking SME.  Falls back to the
    unbound SME call if binding is unsupported (e.g., container without
    CAP_SYS_ADMIN).  The route is marked available regardless of binding
    success, as long as SME itself succeeds.
    """
    import os

    original_affinity = None
    try:
        # Bind to the first ``threads`` CPUs (0 .. threads-1)
        mask = (1 << threads) - 1
        original_affinity = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {i for i in range(threads)})
        result = sme.try_sme_f64_mm_out(A, X, out, threads=threads)
    except (OSError, AttributeError):
        # Binding not supported (container / permission); run unbound.
        result = sme.try_sme_f64_mm_out(A, X, out, threads=threads)
    finally:
        # Restore original affinity if we saved it
        if original_affinity is not None:
            try:
                os.sched_setaffinity(0, original_affinity)
            except OSError:
                pass  # Best-effort restore
    return result


def _measure_blocked(
    fn,
    repeats: int,
    warmup: int,
    *,
    out: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    tolerance: float | None = None,
    route: str = "blocked_sme",
) -> dict[str, float]:
    """Wrapper around _measure for blocked/bound routes."""
    return _measure(fn, repeats, warmup, out=out, reference=reference, tolerance=tolerance, route=route)
