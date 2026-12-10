"""Replay the mixed channel with opposing forcing and verify its internal zero."""

import argparse
import json
from pathlib import Path

from run import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for height in (16, 32):
        speed = 0.02
        # g = -12 nu U/H² gives u/U = s(6s-5), with s = y/H.
        result = run_case(
            ny=height + 2,
            nx=8,
            u_wall=speed,
            accel=-12 * 0.1 * speed / height**2,
            steps=20 * height**2,
            checkpoint=height**2,
            dtype="float64",
            return_field=True,
        )
        del result["metrics"]["walltime_s"]
        y = result["profile"]["y_star"]
        velocity = result["profile"]["u_num"]
        zeros = [pos / height for pos, u in zip(y, velocity) if u == 0]
        for a, b, ua, ub in zip(y, y[1:], velocity, velocity[1:]):
            if ua * ub < 0:
                zeros.append((a - ua * (b - a) / (ub - ua)) / height)
        error = abs(zeros[0] - 5 / 6) if len(zeros) == 1 else None
        passed = result["all_ok"] and error is not None and error < 0.005
        rows.append(
            dict(height=height, gate=0.005, crossings=zeros, error=error, passed=passed, raw=result)
        )
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
