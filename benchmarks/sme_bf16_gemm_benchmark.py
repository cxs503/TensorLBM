"""Reproducible equivalence, microbenchmark, and training A/B for SME BF16 GEMM.

The workload is the 518 -> 4096 -> 1024 -> 1 full-batch MLP used by the neural
geometry surrogate example.  Synthetic inputs are used only for timing and
numerical parity; they are not evidence of surrogate-model accuracy.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import gc
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm.kernels import sme_bf16_gemm as sme

_LAYER_SHAPES = ((518, 4096), (4096, 1024), (1024, 1))


def _memory_record(numa_bind: str = "") -> dict[str, object]:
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
        "numa_bind": numa_bind,
    }


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float(
        (got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-300)
    )


def _measure(
    fn,
    repeats: int,
    warmup: int,
    *,
    out: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    tolerance: float | None = None,
    route: str = "route",
) -> dict[str, object]:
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
    samples: list[float] = []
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


class _SystemBlas:
    def __init__(self) -> None:
        name = ctypes.util.find_library("blas") or ctypes.util.find_library("openblas")
        self.error = None if name else "system BLAS library not found"
        self.lib = None
        self.sgemm = None
        if name is None:
            return
        try:
            self.lib = ctypes.CDLL(name)
            self.sgemm = self.lib.sgemm_
            self.sgemm.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            self.sgemm.restype = None
        except OSError as exc:
            self.error = type(exc).__name__
            self.lib = None
            self.sgemm = None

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
        if self.sgemm is None:
            raise RuntimeError(self.error or "system BLAS unavailable")
        M, K = A.shape
        K2, N = X.shape
        if K != K2:
            raise ValueError("incompatible GEMM shapes")
        m, n, k = ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(K)
        lda, ldb, ldc = ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(N)
        alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
        trans_n = ctypes.c_char_p(b"N")
        self.sgemm(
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


def _equivalence_shapes(B: int) -> list[tuple[str, int, int, int]]:
    rows = [
        ("linear1_fwd", B, 518, 4096),
        ("linear2_fwd", B, 4096, 1024),
        ("linear3_fwd", B, 1024, 1),
        ("linear1_dW", 518, B, 4096),
        ("linear1_dX", B, 4096, 518),
        ("linear2_dW", 4096, B, 1024),
        ("linear2_dX", B, 1024, 4096),
        ("linear3_dW", 1024, B, 1),
        ("linear3_dX", B, 1, 1024),
    ]
    return rows


def run_equivalence(batches: list[int], threads: int, out_path: Path) -> dict[str, object]:
    os.environ["TENSORLBM_SME_BF16_GEMM"] = "1"
    sme.reset()
    torch.set_num_threads(threads)
    result: dict[str, object] = {
        "kind": "equivalence",
        "batch": _memory_record(),
        "threads": threads,
        "kernel": sme.build_info(),
        "rows": [],
    }
    rows = result["rows"]
    assert isinstance(rows, list)
    for B in batches:
        for name, M, K, N in _equivalence_shapes(B):
            torch.manual_seed(1000 * M + 31 * K + N)
            A = torch.randn(M, K, dtype=torch.bfloat16)
            X = torch.randn(K, N, dtype=torch.bfloat16)
            got = sme.try_sme_bf16_mm(A, X, threads=threads)
            ref_bf16 = torch.matmul(A, X)
            ref_fp32 = torch.matmul(A.float(), X.float())
            row: dict[str, object] = {
                "batch_size": B,
                "name": name,
                "shape": [M, K, N],
                "available": got is not None,
            }
            if got is None:
                row["error"] = sme.last_error() or "shape or feature unsupported"
            else:
                row["relative_max_error_vs_torch_bf16"] = _relative_max_error(got, ref_bf16)
                row["relative_max_error_vs_fp32"] = _relative_max_error(got, ref_fp32)
                row["output_dtype"] = str(got.dtype)
                if row["relative_max_error_vs_torch_bf16"] > 1e-2:
                    raise AssertionError(f"BF16 parity failed for {name} B={B}")
            rows.append(row)
            del A, X, got, ref_bf16, ref_fp32
            gc.collect()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    return result


def run_micro(
    batches: list[int],
    threads: int,
    repeats: int,
    warmup: int,
    numa_bind: str,
    out_path: Path,
) -> dict[str, object]:
    os.environ["TENSORLBM_SME_BF16_GEMM"] = "1"
    sme.reset()
    torch.set_num_threads(threads)
    blas = _SystemBlas()
    blas.set_threads(threads)
    result: dict[str, object] = {
        "kind": "micro",
        "batch": _memory_record(numa_bind),
        "threads": threads,
        "repeats": repeats,
        "warmup": warmup,
        "kernel": sme.build_info(),
        "system_blas_error": blas.error,
        "rows": [],
    }
    rows = result["rows"]
    assert isinstance(rows, list)
    shape_index = 0
    for B in batches:
        for layer, (K, N) in enumerate(_LAYER_SHAPES, start=1):
            M = B
            torch.manual_seed(1000 * M + 31 * K + N)
            A = torch.randn(M, K, dtype=torch.bfloat16)
            X = torch.randn(K, N, dtype=torch.bfloat16)
            Af = A.float()
            Xf = X.float()
            out_f = torch.empty(M, N, dtype=torch.float32)
            out_b = torch.empty(M, N, dtype=torch.bfloat16)
            ref_bf16 = torch.matmul(A, X)
            ref_fp32 = torch.matmul(Af, Xf)

            def sme_route(A=A, X=X, out_f=out_f) -> bool:
                return sme.try_sme_bf16_mm_out(A, X, out_f, threads=threads)

            routes = {
                "sme_bf16": sme_route,
                "torch_fp32": lambda Af=Af, Xf=Xf, out_f=out_f: torch.mm(Af, Xf, out=out_f),
                "torch_bf16": lambda A=A, X=X, out_b=out_b: torch.mm(A, X, out=out_b),
            }
            if blas.sgemm is not None:
                routes["system_blas"] = lambda Af=Af, Xf=Xf, out_f=out_f: blas.mm(Af, Xf, out_f)
            names = list(routes)
            shift = shape_index % len(names)
            order = names[shift:] + names[:shift]
            shape_index += 1
            for route_name in order:
                fn = routes[route_name]
                row: dict[str, object] = {
                    "batch_size": B,
                    "layer": layer,
                    "shape": [M, K, N],
                    "route": route_name,
                    "threads": threads,
                    "route_order": order,
                }
                if route_name == "sme_bf16":
                    row["available"] = fn()
                    if not row["available"]:
                        row["error"] = sme.last_error() or "shape or feature unsupported"
                        rows.append(row)
                        continue
                    actual = out_f
                    reference = ref_bf16
                elif route_name == "torch_bf16":
                    row["available"] = True
                    actual = out_b
                    reference = ref_bf16
                else:
                    row["available"] = True
                    actual = out_f
                    reference = ref_fp32
                fn()
                rel = _relative_max_error(actual, reference)
                row["relative_max_error"] = rel
                row["relative_max_error_vs_fp32"] = _relative_max_error(actual, ref_fp32)
                if route_name == "sme_bf16":
                    row["relative_max_error_vs_torch_bf16"] = rel
                    if rel > 1e-2:
                        raise AssertionError(f"SME microbenchmark parity failed for {(M, K, N)}")
                if route_name in ("torch_fp32", "system_blas") and rel > 1e-4:
                    raise AssertionError(f"FP32 route failed for {(M, K, N)}: {rel}")
                timing = _measure(
                    fn,
                    repeats,
                    warmup,
                    out=actual,
                    reference=reference,
                    tolerance=1e-2 if route_name in ("sme_bf16", "torch_bf16") else 1e-4,
                    route=route_name,
                )
                median = float(timing["median_s"])
                row.update(
                    {
                        "gflops": 2.0 * M * K * N / median / 1e9,
                        "ms_per_call": median * 1e3,
                        **timing,
                    }
                )
                rows.append(row)
            del A, X, Af, Xf, out_f, out_b, ref_bf16, ref_fp32
            gc.collect()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    return result


def _load_nn_module():
    path = (
        Path(__file__).resolve().parents[1] / "examples" / "hybrid_compute_demo" / "nn_surrogate.py"
    )
    spec = importlib.util.spec_from_file_location("_sme_bf16_nn_surrogate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load nn_surrogate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_data(B: int, seed: int) -> tuple[np.ndarray, ...]:
    generator = torch.Generator().manual_seed(seed)
    X = torch.randn(B, 518, generator=generator)

    def target(values: torch.Tensor) -> torch.Tensor:
        return (
            0.5 * torch.sin(values[:, 0])
            + 0.3 * values[:, 1] * values[:, 2]
            + 0.1 * values[:, 3].square()
            + 0.05 * torch.randn(values.shape[0], generator=generator)
        )

    Y = target(X)
    n_holdout = min(256, max(16, B // 10))
    Xval = torch.randn(n_holdout, 518, generator=generator)
    Yval = target(Xval)
    Xbl = torch.randn(n_holdout, 518, generator=generator)
    Ybl = target(Xbl)
    return X.numpy(), Y.numpy(), Xval.numpy(), Yval.numpy(), Xbl.numpy(), Ybl.numpy()


def _profile_gemm_share(
    nn, dtype: torch.dtype, use_sme: bool, X: np.ndarray, Y: np.ndarray, seed: int
) -> dict[str, object]:
    torch.manual_seed(seed)
    model = nn.make_mlp(X.shape[1], sme=use_sme).to(dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = torch.nn.MSELoss()
    Xt = torch.as_tensor(X, dtype=dtype)
    Yt = torch.as_tensor(Y, dtype=dtype).reshape(-1)
    original = None
    if use_sme:
        original = sme.try_sme_bf16_mm

        def wrapped(*args, **kwargs):
            with torch.autograd.profiler.record_function("sme_bf16_gemm"):
                return original(*args, **kwargs)

        sme.try_sme_bf16_mm = wrapped
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            opt.zero_grad()
            pred = model(Xt).reshape(-1)
            loss = lossf(pred, Yt)
            loss.backward()
            opt.step()
        events = prof.key_averages()
        total_us = sum(float(event.self_cpu_time_total) for event in events)
        gemm_us = 0.0
        gemm_events: list[dict[str, object]] = []
        for event in events:
            key = event.key
            if any(token in key for token in ("aten::mm", "aten::addmm", "sme_bf16_gemm")):
                gemm_us += float(event.self_cpu_time_total)
                gemm_events.append({"key": key, "self_cpu_us": float(event.self_cpu_time_total)})
        return {
            "total_cpu_us": total_us,
            "gemm_cpu_us": gemm_us,
            "gemm_share": gemm_us / max(1.0, total_us),
            "gemm_events": gemm_events,
        }
    finally:
        if original is not None:
            sme.try_sme_bf16_mm = original


def run_ab(
    batches: list[int],
    epochs: int,
    threads: int,
    seed: int,
    numa_bind: str,
    out_path: Path,
) -> dict[str, object]:
    nn = _load_nn_module()
    torch.set_num_threads(threads)
    result: dict[str, object] = {
        "kind": "training_ab",
        "batch": _memory_record(numa_bind),
        "threads": threads,
        "epochs": epochs,
        "seed": seed,
        "in_dim": 518,
        "data_kind": "synthetic timing and parity input; not surrogate accuracy evidence",
        "rows": [],
    }
    rows = result["rows"]
    assert isinstance(rows, list)
    arms = (
        ("fp32", torch.float32, False),
        ("torch_bf16", torch.bfloat16, False),
        ("bf16_sme", torch.bfloat16, True),
    )
    for batch_index, B in enumerate(batches):
        Xtr, Ytr, Xval, Yval, Xbl, Ybl = _synthetic_data(B, seed)
        batch_rows: dict[str, object] = {}
        shift = batch_index % len(arms)
        arm_order = arms[shift:] + arms[:shift]
        for name, dtype, use_sme in arm_order:
            os.environ["TENSORLBM_SME_BF16_GEMM"] = "1" if use_sme else "0"
            sme.reset()
            trained = nn.train_one(
                dtype,
                Xtr,
                Ytr,
                Xval,
                Yval,
                Xbl,
                Ybl,
                epochs,
                seed,
                sme=use_sme,
                return_history=True,
            )
            trained.pop("weights", None)
            trained["all_finite"] = bool(
                np.isfinite([value for epoch in trained["history"] for value in epoch]).all()
            )
            if not trained["all_finite"]:
                raise AssertionError(f"non-finite loss in {name} B={B}")
            profile = _profile_gemm_share(nn, dtype, use_sme, Xtr, Ytr, seed)
            trained["profile"] = profile
            trained["arm"] = name
            trained["batch_size"] = B
            batch_rows[name] = trained
            del trained
            gc.collect()
        fp32 = batch_rows["fp32"]
        assert isinstance(fp32, dict)
        for name in ("torch_bf16", "bf16_sme"):
            arm = batch_rows[name]
            assert isinstance(arm, dict)
            arm["speedup_vs_fp32"] = float(fp32["train_s"]) / max(1e-9, float(arm["train_s"]))
            arm["final_train_loss_ratio_vs_fp32"] = float(arm["final_train_loss"]) / max(
                1e-30, float(fp32["final_train_loss"])
            )
            arm["final_val_loss_ratio_vs_fp32"] = float(arm["final_val_loss"]) / max(
                1e-30, float(fp32["final_val_loss"])
            )
            arm["blind_rmse_ratio_vs_fp32"] = float(arm["blind_rmse"]) / max(
                1e-30, float(fp32["blind_rmse"])
            )
            arm["loss_gate_pass"] = bool(
                arm["all_finite"]
                and arm["final_train_loss_ratio_vs_fp32"] <= 1.02
                and arm["final_val_loss_ratio_vs_fp32"] <= 1.02
            )
        rows.append(
            {"batch_size": B, "arm_order": [name for name, _, _ in arm_order], "arms": batch_rows}
        )
        del Xtr, Ytr, Xval, Yval, Xbl, Ybl, batch_rows
        gc.collect()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    return result


def _parse_batches(text: str) -> list[int]:
    values = [int(item) for item in text.split(",") if item.strip()]
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("batches must be positive integers")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("eq", "micro", "ab", "all"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=_parse_batches, default=_parse_batches("2048,8192"))
    parser.add_argument("--threads", type=int, default=37)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--numa-bind", default="")
    args = parser.parse_args()
    if args.mode in ("eq", "all"):
        run_equivalence(args.batches, args.threads, args.out.with_name(args.out.stem + "_eq.json"))
    if args.mode in ("micro", "all"):
        run_micro(
            args.batches,
            args.threads,
            args.repeats,
            args.warmup,
            args.numa_bind,
            args.out.with_name(args.out.stem + "_micro.json"),
        )
    if args.mode in ("ab", "all"):
        run_ab(
            args.batches,
            args.epochs,
            args.threads,
            args.seed,
            args.numa_bind,
            args.out.with_name(args.out.stem + "_ab.json"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
