"""Native gradient, adaptive prefix and independent t=105 wall replays."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from transfer import select


def measures(command, raw, err):
    tic = time.perf_counter_ns()
    with raw.open("xb") as f, err.open("xb") as g:
        subprocess.run(command, stdout=f, stderr=g, check=True)
    return time.perf_counter_ns() - tic


def rank(slope, tile):
    v = np.loadtxt(slope, delimiter=",", skiprows=1)
    v = v[np.lexsort((v[:, 0], v[:, 1]))]
    score = np.loadtxt(tile, delimiter=",", ndmin=2)[::-1, 1:].sum(axis=0)
    if not (np.isfinite(score).all() and np.all(score >= 0) and score.sum() > 0):
        raise ValueError("bad tile weights")
    pct = score.cumsum() / score.sum()
    cuts = [int(np.searchsorted(pct, a) + 1) for a in [0.90, 0.98]]
    mask = select(v[:, 2], 48)
    buf = "".join(f"{int(i)} {int(a)} {k}\n" for (i, a, _, _), k in zip(v, mask, strict=True))
    return cuts, buf


def probe(build, out, snapshot, steps, tag, second):
    p = out / f"{tag}_{steps}"
    tic = time.perf_counter_ns()
    ns = measures(
        [build / "reverse", snapshot, str(steps)], p.with_suffix(".csv"), p.with_suffix(".tiles")
    )
    cuts, buf = rank(p.with_suffix(".csv"), p.with_suffix(".tiles"))
    selection = time.perf_counter_ns() - tic
    with p.with_suffix(".replay").open("xb") as f:
        subprocess.run([build / "blend", second, "42000"], input=buf.encode(), stdout=f, check=True)
    rec = dict(
        steps=steps,
        tag=tag,
        snapshot=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        ns=ns,
        selection_ns=selection,
        prefixes=cuts,
    )
    p.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n")
    print(rec, flush=True)


def run(build, out, checkpoints):
    out.mkdir(exist_ok=True, parents=True)
    for n in [40, 80, 160, 400, 800, 1600]:
        probe(build, out, checkpoints / "flow.bin", n, "late", checkpoints / "second.bin")
    snap = build / "ramp.bin"
    cmd = [build / "uniform", "20", ".05", "30", "10", "30", "0", "12000", snap]
    with (out / "ramp.csv").open("xb") as f:
        t = time.perf_counter_ns()
        subprocess.run(cmd, stdout=f, check=True)
        ns = time.perf_counter_ns() - t
    (out / "ramp.json").write_text(json.dumps(dict(ns=ns, args=cmd[1:-1]), indent=2) + "\n")
    for n in [400, 1600]:
        probe(build, out, snap, n, "early", checkpoints / "second.bin")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
