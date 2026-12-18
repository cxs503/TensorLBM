"""Carry R25 wall sensitivities onto an untouched physical trajectory."""

import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def links(binary, d):
    raw = subprocess.check_output([binary, str(d), "0"])
    return np.loadtxt(io.BytesIO(raw), delimiter=",")


def select(x, n):
    v = np.zeros(len(x), int)
    v[np.argsort(-abs(x), kind="stable")[:n]] = 1
    return v


def policy(binary, prev, d):
    src = links(binary, 20)
    ops = np.loadtxt(prev / "adjoint/operators.csv", delimiter=",", skiprows=1)
    order = {(int(k), int(a)): i for i, (k, a, _) in enumerate(ops)}
    src = src[sorted(range(len(src)), key=lambda i: order[tuple(src[i, :2])])]
    np.testing.assert_array_equal(src[:, :2], ops[:, :2])
    dst = links(binary, d)
    dst = dst[np.lexsort((dst[:, 0], dst[:, 1]))]
    # Nearest wall angle with equal lattice direction. Ties use source order.
    idx = np.array(
        [
            np.argmin(
                np.where(src[:, 1] == a, abs(np.angle(np.exp(1j * (src[:, 3] - theta)))), np.inf)
            )
            for _, a, _, theta in dst
        ]
    )
    score = ops[idx, 2]
    n = int(np.ceil(len(dst) * 48 / 190))
    masks = {
        "linear": np.zeros(len(dst), int),
        "full": np.ones(len(dst), int),
        "ad": select(score, n),
        "geometry": select(dst[:, 2] - 0.5, n),
        "ad90": select(score, int(np.ceil(len(dst) * 0.90))),
    }
    if d == 20:
        r = np.genfromtxt(prev / "holdout/masks.csv", names=True, delimiter=",", dtype=int)
        for name in ["ad", "geometry"]:
            np.testing.assert_array_equal(masks[name], r[name])
        for name in ["direct", "rand00", "rand01", "rand02", "rand03"]:
            masks[name] = r[name]
    return dst, idx, score, masks


def run(out, build, prev, group, names):
    d = int(group[-2:])
    binary = build / ("inc" if group.startswith("inc") else "var")
    dst, idx, score, masks = policy(binary, prev, d)
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"{group}.csv"
    if not path.exists():
        np.savetxt(
            path,
            np.column_stack([dst, idx, score, *masks.values()]),
            fmt="%.17g",
            delimiter=",",
            header="index,a,q,angle,source,score," + ",".join(masks),
            comments="",
        )
    for name in names:
        k = group + "_" + name
        mask = masks[name]
        buf = "".join(f"{int(i)} {int(a)} {v}\n" for (i, a, _, _), v in zip(dst, mask, strict=True))
        n = 6000 * d if group.startswith("inc") else 2200 * d
        cmd = [str(binary), str(d), str(n)]
        with (out / (k + ".csv")).open("xb") as f:
            t = time.perf_counter_ns()
            r = subprocess.run(cmd, input=buf.encode(), stdout=f, check=False)
            ns = time.perf_counter_ns() - t
        record = dict(
            group=group,
            name=name,
            selected=int(mask.sum()),
            links=len(mask),
            steps=n,
            code=r.returncode,
            ns=ns,
        )
        print(record, flush=True)
        (out / (k + ".json")).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4], sys.argv[5:])
