"""Frozen four-grid follow-up to the unsuccessful two-level component study."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from adapt import DEGREES, choose
from continuum import moments, reference
from extrapolate import combine
from surface import FP, basis, fixed, mobility

SIZES = (64, 80, 96, 112, 128)
RATIOS = (
    0.125,
    *list(0.085 + 0.08 * (np.arange(12) + np.random.default_rng(322603).random(12)) / 12),
)
STEP = 1.0e-6


def projected(A, B, r, d):
    cols = basis(6)
    active = [cols.index(c) for c in basis(d)]
    M = A[np.ix_(active, active)]
    tangent = B[np.ix_(active, active)]
    rhs = np.eye(len(M))[0]
    t = np.linalg.solve(M, rhs)
    dt = -np.linalg.solve(M, tangent @ t) * r
    n = moments(d)[0]

    def result(x):
        return [x[0], float(n @ x), x[0] - n @ x]

    eig = np.linalg.eigvalsh(M)
    return dict(
        traction=t.tolist(),
        tangent=dt.tolist(),
        forces=result(t),
        slope=result(dt),
        eigmin=float(eig[0]),
        condition=float(eig[-1] / eig[0]),
        residual=float(abs(M @ t - rhs).max()),
        sensitivity_residual=float(abs(M @ dt + r * tangent @ t).max()),
    )


def run(out):
    levels = sorted({L * j // 4 for j in range(1, 5) for L in SIZES})
    store = {}
    fd = {}
    with (out / "ladder_cost.jsonl").open("x") as costs:
        for h in levels:
            start = time.perf_counter_ns()
            fixed(h, 6)
            for r in RATIOS:
                x = torch.tensor(r, dtype=FP)
                value, tan = torch.func.jvp(
                    lambda t: mobility(h, t, 6, 2), (x,), (torch.ones_like(x),)
                )
                store[h, r] = (value.numpy(), tan.numpy())
            ns = time.perf_counter_ns() - start
            print(json.dumps(dict(L=h, ns=ns)), file=costs, flush=True)
            if h in [96, 72, 48, 24]:
                for r in RATIOS:
                    for sign in [-1, 1]:
                        fd[h, r, sign] = mobility(
                            h, torch.tensor(r + sign * STEP, dtype=FP), 6, 2
                        ).numpy()
            print(h, ns, flush=True)
            fixed.cache_clear()
    with (out / "ladder.jsonl").open("x") as results, (out / "stops.jsonl").open("x") as stops:
        for r in RATIOS:

            def get(L, d):
                if (L, d) in cache:
                    return cache[L, d]
                sizes = [L, L * 3 // 4, L // 2, L // 4]
                coeff = combine(sizes)
                A, B = [
                    sum(w * store[h, r][j] for w, h in zip(coeff, sizes, strict=True))
                    for j in [0, 1]
                ]
                rec = projected(A, B, r, d)
                if L == 96 and d == 4:

                    def displaced(sign):
                        C = sum(w * fd[h, r, sign] for w, h in zip(coeff, sizes, strict=True))
                        return projected(C, B, r, d)["forces"]

                    rec.update(minus=displaced(-1), plus=displaced(1), step=STEP)
                rec.update(ratio=r, L=L, degree=d)
                cache[L, d] = rec
                print(json.dumps(rec), file=results, flush=True)
                return rec

            cache = {}
            for method in ["total", "joint"]:
                dec = choose(get, method == "joint", grids=SIZES)
                print(json.dumps(dict(ratio=r, monitor=method, **dec)), file=stops, flush=True)
            for L in SIZES:
                for d in DEGREES:
                    get(L, d)


def independent(out):
    with (out / "reference.jsonl").open("x") as f:
        for degree, width in [(8, 0.05), (8, 0.04), (10, 0.05)]:
            for r in RATIOS:
                print(json.dumps(reference(r, degree, width)), file=f, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    (independent if len(sys.argv) > 2 and sys.argv[2] == "reference" else run)(Path(sys.argv[1]))
