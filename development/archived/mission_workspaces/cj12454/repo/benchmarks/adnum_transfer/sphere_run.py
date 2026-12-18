"""D3Q19 sphere campaign. All finite differences hold box size and pressure gradient fixed."""

import json
import subprocess
import sys
import time
from pathlib import Path


def simulate(binary, out, side, shift, scale=1):
    out.mkdir(exist_ok=True, parents=True)
    radius = side / 8 + shift
    steps = 30 * side**2
    label = f"s{side}_{shift:g}_{scale}"
    cmd = [
        str(binary),
        str(side),
        str(radius),
        str(steps),
        str(int(shift == 0)),
        str(0.001 * scale),
    ]
    with (out / f"{label}.csv").open("xb") as f:
        t = time.perf_counter_ns()
        r = subprocess.run(cmd, stdout=f, check=False)
        ns = time.perf_counter_ns() - t
    print(label, r.returncode, ns, flush=True)
    (out / f"{label}.json").write_text(
        json.dumps(dict(args=cmd[1:], ns=ns, code=r.returncode), indent=2) + "\n"
    )


if __name__ == "__main__":
    for s in sys.argv[3:]:
        for h in [0.0, -1.0e-4, 1.0e-4]:
            simulate(sys.argv[1], Path(sys.argv[2]), int(s), h)
        if int(s) == 16:
            for a in [-1, 0.5]:
                simulate(sys.argv[1], Path(sys.argv[2]), 16, 0.0, a)
