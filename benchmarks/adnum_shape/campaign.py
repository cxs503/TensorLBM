"""Generate the pilot, locked confirmation, band-limit and event records."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from surface import basis, operator, solve

RATIOS = (0.1, 0.1125, 0.125, 0.1375, 0.15)
SIZES = (40, 56, 72, 88)
EPS = 1.0e-6


def row(L, r, power=2, levels=2, degree=4, fd=True):
    tic = time.perf_counter_ns()
    s = solve(L, r, degree, power, levels)
    ns = time.perf_counter_ns() - tic
    if fd:
        pair = [solve(L, r + sign * EPS, degree, power, levels, False)["K"] for sign in [-1, 1]]
        s.update(step=EPS, minus=pair[0], plus=pair[1])
    return dict(L=L, ratio=r, degree=degree, power=power, levels=levels, ns=ns, **s)


def pilot(out):
    with (out / "pilot.jsonl").open("x") as f:
        for L in (16, 24, 32, 48, 64):
            for power in (0, 2, 4):
                for n in (1, 2):
                    print(
                        json.dumps(
                            dict(L=L, power=power, levels=n, **solve(L, power=power, levels=n))
                        ),
                        file=f,
                        flush=True,
                    )


def confirm(out):
    with (out / "confirmation.jsonl").open("x") as f:
        for L in SIZES:
            for r in RATIOS:
                for power, levels in [(2, 2), (2, 1), (0, 2)]:
                    print(json.dumps(row(L, r, power, levels)), file=f, flush=True)
            print("complete", L, flush=True)


def enrichment(out):
    with (out / "enrichment.jsonl").open("x") as f:
        for L in (48, 72, 88):
            for degree in (0, 2, 4, 6, 8):
                for r in RATIOS:
                    v = row(L, r, degree=degree, fd=False)
                    print(json.dumps(v), file=f, flush=True)
            print("degree sweep", L, flush=True)
    with (out / "unresolved.jsonl").open("x") as f:
        for L in (48, 72, 88):
            for r in RATIOS:
                high = basis(8)
                idx = [high.index(c) for c in basis(4)]
                M = operator(L, torch.tensor(r, dtype=torch.float64), 8, 2, 2).numpy()
                b = np.eye(len(M))[0]
                tr = np.zeros_like(b)
                tr[idx] = np.linalg.solve(M[np.ix_(idx, idx)], b[idx])
                print(
                    json.dumps(dict(L=L, ratio=r, low_indices=idx, residual=(M @ tr - b).tolist())),
                    file=f,
                    flush=True,
                )


def events(out):
    with (out / "events.jsonl").open("x") as f:
        for name, sq in [("node", 8.75), ("branch", 8.5)]:
            for j in range(2, 6):
                for sign in [-1, 1]:
                    r = (math.sqrt(sq) + sign * 10**-j) / 24
                    p = row(24, r, fd=False)
                    print(
                        json.dumps(dict(event=name, exponent=j, sign=sign, **p)), file=f, flush=True
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", choices=["pilot", "confirm", "enrichment", "events"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    for fn in (pilot, confirm, events, enrichment):
        if not args.only or args.only == fn.__name__:
            fn(args.out)
