"""Post-pilot component follow-up. Combine mobilities before the solve."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adapt import FRACTIONS
from continuum import moments
from surface import FP, mobility


def combine(sizes):
    h = np.array(sizes, dtype=float)
    if min(h) <= 0 or len(set(h)) != len(h):
        raise ValueError("invalid levels")
    return np.array([np.prod([x / (x - y) for y in h if x != y]) for x in h])


def loads(A, ratio, degree, retain=False):
    b = torch.zeros(len(A), dtype=FP)
    b[0] = 1
    f = torch.linalg.solve(A, b)
    n = torch.as_tensor(moments(degree)[0], dtype=FP) @ f
    dt = torch.autograd.grad(f[0], ratio, retain_graph=True)[0] * ratio
    dn = torch.autograd.grad(n, ratio, retain_graph=retain)[0] * ratio
    return dict(
        forces=torch.stack([f[0], n, f[0] - n]).detach().tolist(),
        slope=torch.stack([dt, dn, dt - dn]).detach().tolist(),
        eigmin=float(torch.linalg.eigvalsh(A.detach()).min()),
    )


def explore(out):
    ladders = [[96, 48, 24], [96, 64, 48], [96, 80, 64, 48], [96, 72, 48, 24], [96, 80, 64, 48, 32]]
    with (out / "component_pilot.jsonl").open("x") as f:
        for r in FRACTIONS:
            x = torch.tensor(r, dtype=FP, requires_grad=True)
            D = {L: mobility(L, x, 4, 2) for L in [24, 32, 48, 64, 72, 80, 96]}
            for sizes in ladders:
                w = combine(sizes)
                A = sum(c * D[L] for c, L in zip(w, sizes, strict=True))
                d = loads(A, x, 4, True)
                print(
                    json.dumps(dict(ratio=r, grids=sizes, weights=w.tolist(), **d)),
                    file=f,
                    flush=True,
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    explore(Path(sys.argv[1]))
