"""Independently solve the selected rows via the TensorFEM CLI and verify identity."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path


def compare(result, folder, fem, out):
    source = json.loads(result.read_text())
    winner = source["summary"]["selected"]
    if winner not in source["inputs"] or winner == "0.12_0.000":
        raise ValueError("unidentified or unchanged design")
    comparisons = []
    levels = [1, 2, 3, 4]
    for extent in (2, 4):
        cases = []
        for name in ("0.12_0.000", winner):
            path = folder / (name + ".csv")
            expected = source["inputs"][name]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected["csv_sha256"]:
                raise ValueError("geometry changed after LBM")
            cmd = [
                sys.executable,
                str(fem / "benchmarks" / "symmetric_airfoil.py"),
                str(path),
                "--re",
                "40",
                "--extent",
                str(extent),
                "--levels",
                *map(str, levels),
            ]
            case = json.loads(subprocess.check_output(cmd, text=True))
            if (
                case["csv_sha256"] != expected["csv_sha256"]
                or case["angle_rad"] != 0
                or case["extent"] != extent
                or case["re"] != 40
                or [r["level"] for r in case["runs"]] != levels
                or not abs(case["area_by_trapezoids"] - expected["area"]) < 1.0e-12
            ):
                raise ValueError("FEM geometry or flow metadata do not match")
            cases.append(case)
        reductions = []
        for a, b in zip(cases[0]["runs"], cases[1]["runs"], strict=True):
            if not (0 < b["cd"] < a["cd"] and math.isfinite(a["cd"])):
                raise ArithmeticError("no independent drag reduction")
            reductions.append(100 * (1 - b["cd"] / a["cd"]))
        comparisons.append(dict(extent=extent, drop_percent=reductions, cases=cases))
        levels = [3, 4]
    out.write_text(
        json.dumps(dict(selected=winner, comparison=comparisons), indent=2, allow_nan=False) + "\n"
    )
    for item in comparisons:
        print(item["extent"], item["drop_percent"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("result", "inputs", "fem", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    compare(a.result, a.inputs, a.fem, a.out)
