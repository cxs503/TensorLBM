"""Post-pilot equal-count D40 controls for both transfer budgets."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from transfer import select


def run(b, root, method):
    dst = root / "controls"
    dst.mkdir(exist_ok=True)
    table = np.genfromtxt(root / "transfer/inc40.csv", delimiter=",", names=True)
    n = int(table["ad90" if method.endswith("90") else "ad"].sum())
    if method == "geometry90":
        mask = select(table["q"] - 0.5, n)
    elif method in ["random", "random90"]:
        mask = np.zeros(len(table), int)
        mask[np.random.default_rng(262503).permutation(len(table))[:n]] = 1
    else:
        raise ValueError(method)
    buf = "".join(
        f"{int(p['index'])} {int(p['a'])} {v}\n" for p, v in zip(table, mask, strict=True)
    )
    (dst / f"{method}.mask").write_text(buf)
    with (dst / f"{method}.csv").open("xb") as f:
        t = time.perf_counter_ns()
        r = subprocess.run([b / "inc", "40", "240000"], input=buf.encode(), stdout=f, check=False)
        ns = time.perf_counter_ns() - t
    (dst / f"{method}.json").write_text(
        json.dumps(dict(code=r.returncode, ns=ns, selected=n), indent=2) + "\n"
    )
    print(method, ns, r.returncode, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
