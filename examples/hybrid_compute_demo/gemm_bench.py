"""Per-domain dense square GEMM throughput probe (one process per NUMA domain).

Run under ``numactl --cpunodebind=i --membind=i`` with ``OMP_NUM_THREADS`` set by the caller.
Times a steady-state loop of ``C = A @ B`` for a square ``N x N`` matrix in the requested dtype,
drops the first ``--warm`` rounds, and writes a JSON record with the per-GEMM GFLOP/s series so
the caller can take medians / ranges across rounds.

GFLOP/s uses the dense GEMM count ``2 N^3``.  The process prints a one-line JSON summary to stdout
and the full record to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dtype", required=True, choices=["float64", "float32", "bfloat16"])
    ap.add_argument("--n", type=int, required=True, help="square matrix edge")
    ap.add_argument("--duration", type=float, default=12.0, help="steady-state seconds")
    ap.add_argument("--warm", type=int, default=2, help="rounds to drop")
    ap.add_argument("--out", required=True, help="JSON record path")
    ap.add_argument("--label", default="", help="free-form label (precision / backend / domain)")
    a = ap.parse_args()

    dt = getattr(torch, a.dtype)
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))))
    n = a.n
    # deterministic-ish but not worth the cost: random init is fine for a throughput probe
    g = torch.Generator().manual_seed(1234)
    a_mat = torch.randn(n, n, generator=g, dtype=dt)
    b_mat = torch.randn(n, n, generator=g, dtype=dt)
    c_mat = torch.empty(n, n, dtype=dt)

    def one() -> None:
        torch.mm(a_mat, b_mat, out=c_mat)

    # warm-up (also lets the BLAS/SME kernel settle and pages to touch)
    for _ in range(max(1, a.warm)):
        one()

    flops = 2.0 * n**3
    series = []
    t_end = time.perf_counter() + a.duration
    i = 0
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        one()
        dt_s = time.perf_counter() - t0
        series.append(flops / dt_s / 1e9)
        i += 1
    series = series[a.warm :] if len(series) > a.warm else series
    rec = {
        "label": a.label,
        "dtype": a.dtype,
        "n": n,
        "threads": torch.get_num_threads(),
        "affinity": len(os.sched_getaffinity(0)),
        "n_gemm": len(series),
        "duration_s": round(a.duration, 3),
        "gflops_median": float(sorted(series)[len(series) // 2]) if series else None,
        "gflops_min": float(min(series)) if series else None,
        "gflops_max": float(max(series)) if series else None,
        "gflops_series": [round(x, 3) for x in series],
        "torch": torch.__version__,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(a.out, "w") as fh:
        json.dump(rec, fh)
    print(
        json.dumps(
            {
                k: rec[k]
                for k in (
                    "label",
                    "dtype",
                    "n",
                    "threads",
                    "n_gemm",
                    "gflops_median",
                    "gflops_min",
                    "gflops_max",
                )
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
