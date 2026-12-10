"""Compare balanced channel flows with independent signed flux integrals."""

import argparse
import json
from pathlib import Path

import numpy as np
from run import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for height in (16, 32):
        speed = 0.02
        result = run_case(
            ny=height + 2,
            nx=8,
            u_wall=speed,
            accel=-6 * 0.1 * speed / height**2,
            steps=20 * height**2,
            checkpoint=height**2,
            dtype="float64",
            return_field=True,
        )
        del result["metrics"]["walltime_s"]
        velocity = np.asarray(result["profile"]["u_num"]) / speed
        # Integrating 3s²-2s on either side of its internal zero s=2/3
        # gives equal and opposite contributions of magnitude 4/27.
        positive = float(np.maximum(velocity, 0).mean())
        negative = float(np.minimum(velocity, 0).mean())
        flux_error = max(abs(positive - 4 / 27), abs(negative + 4 / 27))
        passed = result["all_ok"] and flux_error < 0.005
        rows.append(
            dict(
                height=height,
                positive=positive,
                negative=negative,
                flux_error=flux_error,
                flux_limit=0.005,
                passed=passed,
                raw=result,
            )
        )
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
