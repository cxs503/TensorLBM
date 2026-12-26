"""Prepare the frozen input set with TensorCAD's section exporter on PYTHONPATH."""

import argparse
from pathlib import Path

import torch

Z_VALUES = (-0.65, 0.0, 0.325, 0.5, 0.575, 0.65)
T_VALUES = (0.10, 0.11, 0.12, 0.13, 0.14)
BASE = "0.12_0.000"
EPS = 1e-5


def controls():
    # A z sweep, t refinement at the upper z bound and two t-only controls.
    for t, z in (
        [(0.12, z) for z in Z_VALUES]
        + [(t, 0.65) for t in T_VALUES if t != 0.12]
        + [(0.10, 0.0), (0.14, 0.0)]
    ):
        yield f"{t:.2f}_{z:.3f}", t, z
    for key, d in (("p", EPS), ("m", -EPS)):
        yield "dt" + key, round(0.12 + d, 5), 0.0
        yield "dz" + key, 0.12, d


if __name__ == "__main__":
    # Separate invocation keeps TensorLBM independent of CAD model dependencies.
    from section import export

    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    for label, t, z in controls():
        export(args.weights, args.out / (label + ".csv"), t, z)
