"""Additional verification for the actual R32 stopping choices."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from continuum import moments
from extrapolate import combine
from physical import explicit, quadrature, residual
from surface import FP, fixed, mobility


def differences(out):
    stops = [json.loads(s) for s in (out / "stops.jsonl").read_text().splitlines()]
    records = [v for v in stops if v["monitor"] == "joint"]
    with (out / "selected_fd.jsonl").open("x") as f:
        for L in sorted({v["L"] for v in records}):
            for d in sorted({v["degree"] for v in records if v["L"] == L}):
                sizes = [L, L * 3 // 4, L // 2, L // 4]
                fractions = [v["ratio"] for v in records if v["L"] == L and v["degree"] == d]
                offsets = [-1e-6, -5e-7, 5e-7, 1e-6]
                A = {}
                for h, c in zip(sizes, combine(sizes), strict=True):
                    for r in fractions:
                        for delta in offsets:
                            C = mobility(h, torch.tensor(r + delta, dtype=FP), d, 2).numpy()
                            A[r, delta] = A.get((r, delta), 0) + c * C
                    fixed.cache_clear()
                for r in fractions:
                    vals = []
                    for delta in offsets:
                        B = A[r, delta]
                        u = np.linalg.solve(B, np.eye(len(B))[0])
                        n = moments(d)[0] @ u
                        vals.append([u[0], n, u[0] - n])
                    print(
                        json.dumps(dict(L=L, degree=d, ratio=r, offsets=offsets, loads=vals)),
                        file=f,
                        flush=True,
                    )


def fields(out):
    # Full complex modes on every constituent grid. Never load the reduced
    # mobility or the recorded traction from the main campaign.
    L = 80
    ratio = 0.125
    sizes = [80, 60, 40, 20]
    coeff = combine(sizes)
    shift = np.array([0.175, 0.31, 0.41])
    data = [explicit(h, ratio, shift * h / L) for h in sizes]
    B = sum(w * p[0] for w, p in zip(coeff, data, strict=True))
    t = np.linalg.solve(B, np.eye(len(B))[0])
    check = []
    total = 0
    for h, c, (_, arg) in zip(sizes, coeff, data, strict=True):
        result, v = residual(h, ratio, arg, t, order=32)
        check.append(result)
        total = total + c * v
    _, w = quadrature(32)
    proj = coeff @ np.array([z["projected"] for z in check])
    rec = dict(
        L=L,
        ratio=ratio,
        shift=shift.tolist(),
        sizes=sizes,
        coeff=coeff.tolist(),
        traction=t.tolist(),
        details=check,
        proj_max=float(abs(proj).max()),
        rms=float(np.sqrt(w @ (total**2).sum(1))),
        peak=float(np.linalg.norm(total, axis=1).max()),
    )
    (out / "field_check.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    fn = fields if len(sys.argv) > 2 else differences
    fn(Path(sys.argv[1]))
