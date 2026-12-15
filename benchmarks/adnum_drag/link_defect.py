"""Linear-to-quadratic operator experiment, fixed mask, fixed incoming state."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from adjoint import Replay, forward


def weights(m, f, n=1600, block=16, stride=10, tail=800):
    checkpoints, history = forward(m, f, m.q, n, stride, block)
    blend = torch.zeros_like(m.q, requires_grad=True)
    contribution = torch.zeros_like(m.q)
    cot = torch.zeros_like(f)
    for start in reversed(range(0, n, block)):
        state = checkpoints[start // block].requires_grad_(True)
        x = state
        loss = 0
        for t in range(start, start + block):
            x, force = m.step(x, m.q, blend=blend)
            if (t + 1) % stride == 0 and t + 1 > n - tail:
                loss = loss + force * (stride / tail)
        cot, local = torch.autograd.grad(loss + (x * cot).sum(), (state, blend))
        contribution += local
    return float(history[-(tail // stride) :].mean()), contribution.numpy()


def run(snapshot, folder, solver=None):
    torch.set_num_threads(1)
    m = Replay()
    f = torch.from_numpy(np.fromfile(snapshot).reshape(9, -1))
    tic = time.perf_counter()
    goal, impact = weights(m, f)
    dt = time.perf_counter() - tic
    out = folder / "operators.csv"
    np.savetxt(
        out,
        np.column_stack([m.i, m.a, impact]),
        fmt=["%d", "%d", "%.16g"],
        delimiter=",",
        header="index,a,dJ_dblend",
        comments="",
    )
    print("defect slope", goal, impact.sum(), dt, flush=True)
    (folder / "operator_cost.json").write_text(json.dumps(dict(goal=goal, seconds=dt)) + "\n")
    if solver:
        evaluate(folder, snapshot, solver)


def masks(g):
    ones = np.ones_like(g)
    zero = np.zeros_like(g)
    top = zero.copy()
    top[np.argsort(-np.abs(g), kind="stable")[:48]] = 1
    random = zero.copy()
    random[np.random.default_rng(23125).choice(len(g), 48, replace=False)] = 1
    return dict(
        baseline=zero,
        plus=0.001 * ones,
        minus=-0.001 * ones,
        all=ones,
        top=top,
        rest=ones - top,
        random=random,
    )


def evaluate(folder, snapshot, solver):
    ids = np.loadtxt(folder / "operators.csv", delimiter=",", skiprows=1)
    for name, mask in masks(ids[:, 2]).items():
        s = "".join(
            f"{int(i)} {int(a)} {value:.17g}\n" for (i, a, _), value in zip(ids, mask, strict=True)
        )
        out = subprocess.check_output([solver, snapshot], input=s.encode())
        (folder / f"blend_{name}.csv").write_bytes(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--solver", type=Path)
    args = p.parse_args()
    run(args.snapshot, args.folder, args.solver)
