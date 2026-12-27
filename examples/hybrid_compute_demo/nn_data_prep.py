"""Convert a dumped final field into the compact surrogate feature vector.

The production forward path can save the final ``(19, nz, ny, nx)`` fp32 field
(``--dump-final``).  The surrogate only needs the density downsampled to a
``D**3`` cube, so this helper turns ``final_<tag>.npy`` into ``feat_<tag>.npy``
(``D**3`` float32 values in C order) and removes the large field, which keeps a
full P2 run from needing tens of GB of scratch disk.

Usage:
  python3 nn_data_prep.py --final <final_tag.npy> --out <feat_tag.npy> --down 8 [--keep]
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--final", required=True, help="(19, nz, ny, nx) fp32 field written by --dump-final"
    )
    ap.add_argument("--out", required=True, help="destination .npy with the downsampled density")
    ap.add_argument("--down", type=int, default=8, help="cube edge D of the downsampled density")
    ap.add_argument("--keep", action="store_true", help="keep the large final field")
    a = ap.parse_args()

    field = np.load(a.final, mmap_mode="r")
    if field.ndim != 4 or field.shape[0] < 1:
        raise SystemExit("unexpected field shape %s" % (field.shape,))
    rho = np.asarray(field[0], dtype=np.float32)  # population 0 == density
    nz, ny, nx = rho.shape
    d = int(a.down)
    dz, dy, dx = max(1, nz // d), max(1, ny // d), max(1, nx // d)
    cube = rho[::dz, ::dy, ::dx][:d, :d, :d]
    if cube.shape != (d, d, d):
        raise SystemExit("downsample produced %s, expected (%d, %d, %d)" % (cube.shape, d, d, d))
    np.save(a.out, np.ascontiguousarray(cube, dtype=np.float32).reshape(-1))
    if not a.keep:
        os.remove(a.final)
    print(
        "FEAT %s grid=(%d,%d,%d) stride=(%d,%d,%d) D=%d mean=%.6f"
        % (os.path.basename(a.out), nz, ny, nx, dz, dy, dx, d, float(cube.mean())),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
