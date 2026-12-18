"""R32. Joint resolution and angular order selection without reference inputs."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from continuum import moments
from surface import FP, operator

FRACTIONS = (0.0875, 0.10625, 0.13125, 0.14375, 0.15625, 0.1625)
GRIDS = (32, 48, 64, 80, 96)
DEGREES = (2, 4, 6)


def candidate(r, L, degree):
    t = time.perf_counter_ns()
    x = torch.tensor(r, dtype=FP, requires_grad=True)
    A = operator(L, x, degree, 2, 2)
    rhs = torch.zeros(len(A), dtype=FP)
    rhs[0] = 1.0
    f = torch.linalg.solve(A, rhs)
    normal = torch.as_tensor(moments(degree)[0], dtype=FP) @ f
    total = f[0]
    dt = torch.autograd.grad(total, x, retain_graph=True)[0] * x
    dn = torch.autograd.grad(normal, x)[0] * x
    ns = time.perf_counter_ns() - t
    return dict(
        ratio=r,
        L=L,
        degree=degree,
        traction=f.detach().tolist(),
        forces=torch.stack([total, normal, total - normal]).detach().tolist(),
        slope=torch.stack([dt, dn, dt - dn]).detach().tolist(),
        ns=ns,
    )


def monitor(v, joint):
    if not joint:
        return np.array([v["forces"][0]])
    return np.array(v["forces"] + v["slope"])


def choose(lookup, joint=True, grids=GRIDS):
    """Online stopping rule. lookup(L, degree) may cache previous calls."""
    records = []
    seen = set()

    def get(L, d):
        seen.add((L, d))
        return monitor(lookup(L, d), joint)

    for i, L in enumerate(grids[1:], 1):
        for j, d in enumerate(DEGREES[1:], 1):
            now = get(L, d)
            denom = np.maximum(abs(now), 1e-10)
            grid = abs(now - get(grids[i - 1], d)) / denom
            angular = abs(now - get(L, DEGREES[j - 1])) / denom
            limits = np.array([0.01] * 3 + [0.025] * 3 if joint else [0.01])
            worst = float((np.maximum(grid, angular) / limits).max())
            records.append(
                dict(L=L, degree=d, grid=grid.tolist(), angular=angular.tolist(), factor=worst)
            )
            if worst <= 1:
                return dict(L=L, degree=d, met=True, evaluations=len(seen), history=records)
    return dict(L=grids[-1], degree=DEGREES[-1], met=False, evaluations=len(seen), history=records)


def run(dest):
    with (
        (dest / "components.jsonl").open("x") as outcomes,
        (dest / "choices.jsonl").open("x") as choices,
    ):
        for r in FRACTIONS:
            cache = {}

            def lookup(L, d):
                if (L, d) not in cache:
                    cache[L, d] = candidate(r, L, d)
                    print(json.dumps(cache[L, d]), file=outcomes, flush=True)
                return cache[L, d]

            for key in ["total", "joint"]:
                decision = choose(lookup, key == "joint")
                print(json.dumps(dict(ratio=r, monitor=key, **decision)), file=choices, flush=True)
            # Complete the rectangle after committing both decisions.
            for L in GRIDS:
                for d in DEGREES:
                    lookup(L, d)
            print(r, decision["L"], decision["degree"], decision["met"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
