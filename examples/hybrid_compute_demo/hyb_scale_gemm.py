"""Work-boxed dense GEMM block: a fixed number of square multiplies at production size.

Unlike a duration-boxed throughput probe this item does a fixed amount of arithmetic
(``--reps`` multiplies of ``C = A @ B`` for ``N x N`` matrices), so it is a work item in
the queue and not a timer.  It is the dense linear algebra of the surrogate training step
of the closed loop; the ledger is reported with and without this class.

The process prints a one-line JSON summary and writes the full record to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, required=True, help="square matrix edge")
    ap.add_argument("--reps", type=int, required=True, help="number of multiplies (the work)")
    ap.add_argument("--dtype", default="float32", choices=["float64", "float32", "bfloat16"])
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: env / default)")
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    threads = a.threads or int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    torch.set_num_threads(max(1, threads))
    dt = getattr(torch, a.dtype)
    g = torch.Generator().manual_seed(1234)
    a_mat = torch.randn(a.n, a.n, generator=g, dtype=dt)
    b_mat = torch.randn(a.n, a.n, generator=g, dtype=dt)
    c_mat = torch.empty(a.n, a.n, dtype=dt)

    def one() -> float:
        t0 = time.perf_counter()
        torch.mm(a_mat, b_mat, out=c_mat)
        return time.perf_counter() - t0

    for _ in range(max(1, a.warm)):
        one()
    series = [one() for _ in range(a.reps)]
    flops = 2.0 * a.n**3
    total = sum(series)
    srt = sorted(series)
    rec = {
        "label": a.label,
        "dtype": a.dtype,
        "n": a.n,
        "reps": a.reps,
        "threads": torch.get_num_threads(),
        "affinity": len(os.sched_getaffinity(0)),
        "gemm_total_s": round(total, 4),
        "gflops_mean": round(flops * a.reps / total / 1e9, 3) if total else None,
        "gflops_median": round(flops / srt[len(srt) // 2] / 1e9, 3) if srt else None,
        "flop": flops * a.reps,
        "torch": torch.__version__,
    }
    with open(a.out, "w") as fh:
        json.dump(rec, fh)
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
