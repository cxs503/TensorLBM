"""Shuffled conditional timings. Keep the raw first-run records separately."""

import hashlib
import io
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def schedule():
    gen = random.Random(250121)
    return [
        (i, k) for i in range(3) for k in gen.sample(["uniform", "fixed", "budget", "strict"], 4)
    ]


def choices(path):
    tiles = np.loadtxt(path, delimiter=",", skiprows=1)[:, 3:].sum(0)

    def select(share):
        return int(np.clip(1 + np.searchsorted(tiles.cumsum(), share * tiles.sum()), 4, 19))

    return dict(fixed=8, budget=select(0.90), strict=select(0.98))


def run(binaries, path):
    splits = choices(path / "adjoint/time.csv")
    alternate = path / "repeats"
    alternate.mkdir(exist_ok=False)
    with (path / "timings.jsonl").open("x") as out:
        for block, method in schedule():
            cmd = [
                str(binaries / ("uniform" if method == "uniform" else "patch")),
                "20",
                ".05",
                "110",
                "10",
                "30",
                "0",
            ]
            if method != "uniform":
                cmd.extend([str(splits[method]), "damp"])
            tic = time.perf_counter_ns()
            p = subprocess.run(cmd, capture_output=True)
            ns = time.perf_counter_ns() - tic
            sample = dict(
                block=block,
                method=method,
                argv=cmd[1:],
                exit=p.returncode,
                ns=ns,
                sha=hashlib.sha256(p.stdout).hexdigest(),
                diagnostic=p.stderr.decode().strip(),
            )
            print(json.dumps(sample), file=out, flush=True)
            print(method, block, ns / 1e9, p.returncode, flush=True)
            key = "matched" if method == "uniform" else "damp" + str(splits[method])
            ref = path / "runs" / (key + ".csv")
            alt = alternate / (key + ".csv")
            if block == 0 and ref.read_bytes() != p.stdout:
                alt.write_bytes(p.stdout)
            reference = np.loadtxt(ref, delimiter=",", skiprows=1)
            got = np.loadtxt(io.BytesIO(p.stdout), delimiter=",", skiprows=1)
            np.testing.assert_allclose(reference, got, atol=1e-9, rtol=0)
            if (alt if alt.exists() else ref).read_bytes() != p.stdout or p.returncode:
                raise RuntimeError("conditional timing mismatch")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
