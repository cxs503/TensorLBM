"""Measure complete first runs that reuse the pilot state and then switch mesh once."""

import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from windows import rank


def schedule():
    gen = random.Random(292812)
    return [(b, k) for b in range(3) for k in gen.sample(["uniform", "fixed", "reuse", "joint"], 4)]


def run(b, dest, windows):
    dest.mkdir(exist_ok=False)

    def call(name, args, buf=None):
        t = time.perf_counter_ns()
        p = subprocess.run([b / name, *args], input=buf, capture_output=True, check=True)
        return p.stdout, p.stderr, time.perf_counter_ns() - t

    with (dest / "resume.jsonl").open("x") as log:
        for block, method in schedule():
            record = {}
            tic = time.perf_counter_ns()
            if method == "uniform":
                trace, ledger, solve = call("uniform", ["20", ".05", "110", "10", "30", "0"])
            elif method == "fixed":
                trace, ledger, solve = call("joint/interface", ["8", "44000", "1", "channel"])
            else:
                snap = b / "prefix.bin"
                start, _, pt = call("uniform", ["20", ".05", "30", "10", "30", "0", "12000", snap])
                g, m, rt = call("reverse", [snap, "400"])
                a = b / "resume.grad"
                c = b / "resume.tiles"
                a.write_bytes(g)
                c.write_bytes(m)
                cuts, buf = rank(a, c)
                cut = min(19, max(4, cuts[1]))
                flag = method == "joint"
                y, ledger, solve = call(
                    "resume", [str(cut), snap, str(int(flag))], buf.encode() if flag else None
                )
                trace = start + y.split(b"\n", 1)[1]
                record.update(
                    pilot_ns=pt,
                    gradient_ns=rt,
                    cut=cut,
                    mask=hashlib.sha256(buf.encode()).hexdigest() if flag else None,
                )
            elapsed = time.perf_counter_ns() - tic
            if method in ["reuse", "joint"]:
                if (
                    g != (windows / "early_400.csv").read_bytes()
                    or m != (windows / "early_400.tiles").read_bytes()
                ):
                    raise ValueError("prefix inputs changed within the run")
            path = dest / (hashlib.sha256(trace).hexdigest() + ".csv")
            if not path.exists():
                path.write_bytes(trace)
            if path.read_bytes() != trace:
                raise ValueError("trace collision")
            record.update(
                block=block,
                method=method,
                total_ns=elapsed,
                solve_ns=solve,
                ledger=list(map(float, ledger.split())),
                trace=path.name,
            )
            print(json.dumps(record), file=log, flush=True)
            print(method, elapsed, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
