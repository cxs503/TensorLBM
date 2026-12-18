"""Exploratory combination of an early mesh and interpolation mask in one cold run."""

import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from windows import rank


def run(b, out, prev):
    out.mkdir(exist_ok=False, parents=True)
    rng = random.Random(29127)

    def call(cmd, buf=None):
        t = time.perf_counter_ns()
        r = subprocess.run([b / cmd[0], *cmd[1:]], capture_output=True, input=buf, check=True)
        return r.stdout, r.stderr, time.perf_counter_ns() - t

    def save(data, ext):
        name = hashlib.sha256(data).hexdigest() + ext
        path = out / name
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError(name)
        return name

    with (out / "joint.jsonl").open("x") as log:
        for block in range(3):
            for method in rng.sample(["all", "joint", "fixed_all"], 3):
                fields = {}
                begin = time.perf_counter_ns()
                if method == "joint":
                    snap = b / "joint.bin"
                    pilot, _, ns = call(
                        ["uniform", "20", ".05", "30", "10", "30", "0", "12000", snap]
                    )
                    v, m, ns2 = call(["reverse", snap, "400"])
                    # Verify every selection against the archived window.
                    a, c = save(v, ".grad"), save(m, ".tiles")
                    cuts, buf = rank(out / a, out / c)
                    cut = min(19, max(4, cuts[1]))
                    fields.update(
                        pilot=hashlib.sha256(pilot).hexdigest(),
                        pilot_ns=ns,
                        gradient_ns=ns2,
                        grad=a,
                        tiles=c,
                    )
                    cmd = ["joint/interface", str(cut), "44000", "1", "channel", "mask"]
                else:
                    buf = "".join(f"{int(v[0])} {int(v[1])} 1\n" for v in prev)
                    cmd = (
                        ["joint/select", "20", "44000"]
                        if method == "all"
                        else ["joint/interface", "8", "44000", "1", "channel", "mask"]
                    )
                trace, ledger, solve = call(cmd, buf.encode())
                elapsed = time.perf_counter_ns() - begin
                fields.update(
                    argv=cmd,
                    ledger=list(map(float, ledger.split())),
                    trace=save(trace, ".csv"),
                    solve_ns=solve,
                    mask=save(buf.encode(), ".mask"),
                )
                print(
                    json.dumps(dict(block=block, method=method, total_ns=elapsed, **fields)),
                    file=log,
                    flush=True,
                )
                print(block, method, elapsed, flush=True)


if __name__ == "__main__":
    import numpy as np

    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        np.loadtxt(Path(sys.argv[3]) / "adjoint/operators.csv", delimiter=",", skiprows=1),
    )
