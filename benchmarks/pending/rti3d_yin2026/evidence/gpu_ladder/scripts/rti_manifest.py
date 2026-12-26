"""Build manifest.json + SHA256SUMS for RTI3D run directories.

Usage: python rti_manifest.py <workdir> <out_prefix> <run> [<run> ...]
Writes <out_prefix>.json (per file: bytes, sha256, npz keys/shapes/dtypes, frame step/t_star/stride)
and <out_prefix>.sha256 ("<sha256>  <run>/<file>" lines). Sub-directories are walked recursively.
"""

import hashlib
import json
import os
import sys

import numpy as np

CONVENTIONS = {
    "grid": "(nz, ny, nx) = (7*NL, 2*NL, 2*NL) cells; array axis order (z, y, x)",
    "slice_<step>.npz": {
        "fields": "float array (6, nz, nx) on the y = ny//2 mid-plane: [phi, rho, u_z, u_y, u_x, p]",
        "profile": "float array (4, nz) of horizontal means: [phi, rho, p, |u|]",
        "units": "lattice units (dx = dt = 1, c = 1): velocities in c, density with rho_heavy = 1, "
        "rho_light = (1-At)/(1+At); pressure in rho c^2 around p0; t* = step*u_star/nx with u_star = 0.04",
    },
    "volume_<step>.npz": {
        "phi": "float array phi[::stride, ::stride, ::stride] (z, y, x), phi = 1 heavy fluid, 0 light fluid",
        "stride": "integer subsampling stride in every direction",
        "step": "integer step index of the frame",
        "t_star": "float nondimensional time step*u_star/nx",
    },
    "history.csv": "one row per --every steps; see result.json / README for the column definitions",
    "state.pt": "torch checkpoint of the full distribution function (device tensor), restartable",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path):
    d = {"bytes": os.path.getsize(path), "sha256": sha256(path)}
    if path.endswith(".npz"):
        z = np.load(path)
        d["npz"] = {
            k: {"shape": [int(s) for s in z[k].shape], "dtype": str(z[k].dtype)} for k in z.files
        }
        for k in ("step", "t_star", "stride"):
            if k in z.files and z[k].shape == ():
                v = z[k].item()
                d[k] = float(v) if isinstance(v, (float, np.floating)) else int(v)
    return d


def main():
    work, out = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or sorted(os.listdir(work))
    man = {"conventions": CONVENTIONS, "runs": {}}
    lines = []
    for n in names:
        rd = os.path.join(work, n)
        if not os.path.isdir(rd):
            print(n, "not a directory, skipped")
            continue
        files = {}
        for root, _dirs, fs in os.walk(rd):
            for f in sorted(fs):
                p = os.path.join(root, f)
                rel = os.path.relpath(p, rd)
                files[rel] = describe(p)
                lines.append(f"{files[rel]['sha256']}  {n}/{rel}")
        man["runs"][n] = {
            "files": files,
            "total_bytes": sum(v["bytes"] for v in files.values()),
        }
        print(n, len(files), "files", "%.1f MiB" % (man["runs"][n]["total_bytes"] / 2**20))
    json.dump(man, open(out + ".json", "w"), indent=1)
    with open(out + ".sha256", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out + ".json", out + ".sha256", len(lines), "entries")


if __name__ == "__main__":
    main()
