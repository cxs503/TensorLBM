"""R30. Vary only the lattice origin, then isolate two different wall events."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

SHIFTS = {
    "center": (0, 0, 0),
    "x1": (0.125, 0, 0),
    "x2": (0.25, 0, 0),
    "x3": (0.375, 0, 0),
    "x4": (0.5, 0, 0),
    "y2": (0, 0.25, 0),
    "xyz": (0.25, 0.25, 0.25),
    "oblique": (0.175, 0.31, 0.41),
}


def cases():
    for side in (16, 24, 32):
        for key in SHIFTS:
            yield f"L{side}_{key}", side, side / 8, key
    for side in (40, 48):
        for key in ("x2", "xyz"):
            yield f"L{side}_{key}", side, side / 8, key
    # L=24 at the origin. The nearest node radius is sqrt(8.75).
    # Axis-aligned link midpoints at e.g. (2,1.5,1.5) have r^2=8.5.
    for label, r2 in [("node", 8.75), ("branch", 8.5)]:
        for k in range(2, 6):
            for sign in [-1, 1]:
                yield (
                    f"{label}_{k}_{'lo' if sign < 0 else 'hi'}",
                    24,
                    math.sqrt(r2) + sign * 10**-k,
                    "center",
                )
    for direction in ["x2", "xyz", "oblique"]:
        for sign in [-1, 1]:
            yield f"fd_{direction}_{'lo' if sign < 0 else 'hi'}", 24, 3 + sign * 1e-5, direction

    for key in ("x2", "oblique"):
        yield "mirror_" + key, 24, 3.0, key


def run(binary, out, label, side, radius, key):
    out.mkdir(exist_ok=True, parents=True)
    dx = SHIFTS[key]
    if label.startswith("mirror_"):
        dx = tuple(-v for v in dx)
    args = [str(x) for x in [side, radius, 30 * side**2, 1, 0.001, *dx]]
    with (out / (label + ".csv")).open("xb") as stream:
        start = time.perf_counter_ns()
        proc = subprocess.run([binary, *args], stdout=stream, capture_output=False, check=False)
        elapsed = time.perf_counter_ns() - start
    (out / (label + ".json")).write_text(
        json.dumps(dict(args=args, code=proc.returncode, ns=elapsed), indent=2) + "\n"
    )
    print(label, proc.returncode, elapsed, flush=True)
    proc.check_returncode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--group", default="")
    opt = p.parse_args()
    for c in cases():
        if c[0].startswith(opt.group):
            run(opt.binary, opt.out, *c)
