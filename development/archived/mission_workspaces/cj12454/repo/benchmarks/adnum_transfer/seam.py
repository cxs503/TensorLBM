"""Save the full channel and closed-box control trajectories and interface ledger."""

import json
import subprocess
import sys
import time
from pathlib import Path


def record(binary, out, cut, mode="channel", damp=1):
    out.mkdir(exist_ok=True, parents=True)
    n = 44000 if mode == "channel" else 1000
    args = [str(cut), str(n), str(damp), mode]
    stem = out / f"{mode}{cut}_{damp}"
    with stem.with_suffix(".csv").open("xb") as f:
        tic = time.perf_counter_ns()
        r = subprocess.run([binary, *args], stdout=f, stderr=subprocess.PIPE, check=False)
        ns = time.perf_counter_ns() - tic
    v = dict(args=args, ns=ns, code=r.returncode, peaks=list(map(float, r.stderr.split())))
    stem.with_suffix(".json").write_text(json.dumps(v, indent=2) + "\n")
    print(stem, v, flush=True)


if __name__ == "__main__":
    for arg in sys.argv[3:]:
        k = int(arg)
        if k == 0:
            for kind in ("pulse", "rest"):
                for flag in [0, 1]:
                    record(sys.argv[1], Path(sys.argv[2]), 8, kind, flag)
        else:
            record(sys.argv[1], Path(sys.argv[2]), abs(k), damp=int(k > 0))
