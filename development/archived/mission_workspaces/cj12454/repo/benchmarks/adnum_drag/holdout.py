"""Frozen masks from t=100 evaluated from t=105 with no reselection."""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def selectors(data, links, state):
    index = data[:, 0].astype(int)
    a = data[:, 1].astype(int)
    q = links[:, 3]
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
    cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
    b = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])[a]
    d = cx[a] + 441 * cy[a]
    h = 2 * q
    z = state[a, index]
    y = state[a, index - d]
    lin = np.where(h < 1, h * z + (1 - h) * y, (z + (h - 1) * state[b, index]) / h)
    quad = np.where(
        h < 1,
        0.5 * h * (h + 1) * z + (1 - h * h) * y + 0.5 * h * (h - 1) * state[a, index - 2 * d],
        2 * z / (h * (h + 1))
        + 2 * (h - 1) * state[b, index] / h
        - (h - 1) * state[b, index - d] / (h + 1),
    )
    scores = np.column_stack([data[:, 2], abs(q - 0.5), cx[a] * (quad - lin)])
    masks = {"baseline": np.zeros(len(a), int), "all": np.ones(len(a), int)}
    for i, k in enumerate(["ad", "geometry", "direct"]):
        sel = np.zeros(len(a), int)
        sel[np.argsort(-abs(scores[:, i]), kind="stable")[:48]] = 1
        masks[k] = sel
    masks["rest"] = 1 - masks["ad"]
    gen = np.random.default_rng(252503)
    for i in range(32):
        sel = np.zeros(len(a), int)
        sel[gen.choice(len(a), 48, replace=False)] = 1
        masks[f"rand{i:02}"] = sel
    return scores, masks


def evaluate(root, bin_dir):
    d = root / "holdout"
    d.mkdir()
    ops = np.loadtxt(root / "adjoint/operators.csv", delimiter=",", skiprows=1)
    links = np.loadtxt(root / "adjoint/links.csv", delimiter=",", skiprows=1)
    state = np.fromfile(bin_dir / "flow.bin").reshape(9, -1)
    scores, masks = selectors(ops, links, state)
    np.savetxt(
        d / "scores.csv",
        scores,
        delimiter=",",
        fmt="%.16g",
        header="ad,geometry,direct",
        comments="",
    )
    np.savetxt(
        d / "masks.csv",
        np.column_stack(list(masks.values())),
        delimiter=",",
        fmt="%d",
        header=",".join(masks),
        comments="",
    )
    with (d / "times.csv").open("x") as f:
        print("name,ns", file=f)
        for name, mask in masks.items():
            s = "".join(
                f"{int(i)} {int(a)} {int(v)}\n" for (i, a, _), v in zip(ops, mask, strict=True)
            )
            tic = time.perf_counter_ns()
            raw = subprocess.check_output(
                [bin_dir / "blend", bin_dir / "second.bin", "42000"], input=s.encode()
            )
            print(name, time.perf_counter_ns() - tic, sep=",", file=f, flush=True)
            (d / f"{name}.csv").write_bytes(raw)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
