"""Resolve the midpoint integration error in the balanced-channel energy budget."""
import argparse
import json
from pathlib import Path

from verify_wall_power import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for height in (16, 24, 32):
        power = measure(height)
        # For u/U=3s²-2s the squared gradient has constant second derivative 72.
        # Composite midpoint integration therefore misses exactly 72/(24 H²).
        midpoint = 4 - 3 / height**2
        discrepancy = abs(power["dissipation"] - midpoint) / 4
        rows.append(dict(height=height, midpoint=midpoint, discrepancy=discrepancy,
                         limit=1e-8, passed=power["passed"] and discrepancy < 1e-8,
                         power=power))
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
