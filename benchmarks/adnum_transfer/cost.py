"""Three randomized blocks, one child at a time. Include pilot and restart cost."""

import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from windows import rank


def schedule():
    gen = random.Random(290726)
    return [
        (block, kind)
        for block in range(3)
        for kind in gen.sample(["uniform", "fixed", "cold", "reverse1600"], 4)
    ]


def solve(build, out, flow):
    out.mkdir(parents=True, exist_ok=False)

    def child(args):
        t = time.perf_counter_ns()
        r = subprocess.run([build / args[0], *args[1:]], capture_output=True, check=True)
        return r.stdout, r.stderr, time.perf_counter_ns() - t

    def put(buf, suffix):
        key = hashlib.sha256(buf).hexdigest()
        path = out / (key + suffix)
        if not path.exists():
            path.write_bytes(buf)
        if path.read_bytes() != buf:
            raise ValueError("nonmatching output")
        return path

    with (out / "cost.jsonl").open("x") as f:
        for block, kind in schedule():
            details = {}
            cut = 8
            start = time.perf_counter_ns()
            if kind == "cold":
                snapshot = build / "early.bin"
                pilot, _, ns = child(
                    ["uniform", "20", ".05", "30", "10", "30", "0", "12000", snapshot]
                )
                details.update(pilot_ns=ns, pilot=hashlib.sha256(pilot).hexdigest())
            if kind in ("cold", "reverse1600"):
                snap = flow if kind == "reverse1600" else snapshot
                n = "1600" if kind == "reverse1600" else "400"
                slope, tiles, ns = child(["reverse", snap, n])
                a, b = put(slope, ".grad"), put(tiles, ".tiles")
                cuts, _ = rank(a, b)
                cut = min(19, max(4, cuts[1]))
                details.update(gradient_ns=ns, grad=a.name, tiles=b.name, prefix=cuts[1])
            if kind != "reverse1600":
                cmd = (
                    ["uniform", "20", ".05", "110", "10", "30", "0"]
                    if kind == "uniform"
                    else ["interface", str(cut), "44000", "1", "channel"]
                )
                trace, ledger, ns = child(cmd)
                details.update(solve_ns=ns, argv=cmd, ledger=list(map(float, ledger.split())))
            elapsed = time.perf_counter_ns() - start
            if kind != "reverse1600":
                details.update(trace=put(trace, ".csv").name)
            print(
                json.dumps(dict(block=block, kind=kind, total_ns=elapsed, **details)),
                file=f,
                flush=True,
            )
            print(block, kind, elapsed, flush=True)


if __name__ == "__main__":
    solve(*map(Path, sys.argv[1:]))
