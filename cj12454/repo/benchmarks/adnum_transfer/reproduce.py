"""Compile the optional R26-R29 benchmarks and generate a fresh evidence tree."""

import argparse
import subprocess
from pathlib import Path

import controls
import cost
import factorial
import joint
import numpy as np
import resume
import seam
import sphere_run
import transfer
import windows

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "adnum_drag"
FLAGS = "-std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp-simd -Wall -Wextra".split()


def compile_all(b):
    b.mkdir(parents=True, exist_ok=False)
    (b / "joint").mkdir()
    for name, file in [
        ("var", HERE / "select.cpp"),
        ("inc", HERE / "select.cpp"),
        ("interface", HERE / "interface.cpp"),
        ("sphere", HERE / "sphere.cpp"),
        ("resume", HERE / "resume.cpp"),
        ("reverse", HERE / "reverse.cpp"),
        ("uniform", PREV / "uniform.cpp"),
        ("blend", PREV / "blend.cpp"),
    ]:
        extra = ["-DCONSTANT_DENSITY"] if name == "inc" else []
        subprocess.run(["g++", *FLAGS, *extra, file, "-o", b / name], check=True)
    (b / "joint/select").hardlink_to(b / "var")
    (b / "joint/interface").hardlink_to(b / "interface")


def generate(b, out, prev):
    out.mkdir(parents=True, exist_ok=False)
    for name, step in [("flow", 40000), ("second", 42000)]:
        subprocess.run(
            [b / "uniform", "20", ".05", "110", "10", "30", "0", str(step), b / (name + ".bin")],
            stdout=subprocess.DEVNULL,
            check=True,
        )
    windows.run(b, out / "windows", b)
    for group, names in [
        ("var20", "ad full geometry direct rand00 rand01 rand02 rand03"),
        ("inc20", "ad linear geometry ad90"),
        ("inc40", "ad linear geometry ad90"),
    ]:
        transfer.run(out / "transfer", b, prev, group, names.split())
    for method in ["geometry90", "random", "random90"]:
        controls.run(b, out, method)
    for cut in [4, 8, 10, 19]:
        seam.record(b / "interface", out / "seam", cut)
    seam.record(b / "interface", out / "seam", 8, damp=0)
    for kind in ["rest", "pulse"]:
        for flag in [0, 1]:
            seam.record(b / "interface", out / "seam", 8, kind, flag)
    cost.solve(b, out / "cost", b / "flow.bin")
    joint.run(
        b, out / "joint", np.loadtxt(prev / "adjoint/operators.csv", delimiter=",", skiprows=1)
    )
    factorial.run(b, out)
    resume.run(b, out / "resume", out / "windows")
    for side in [16, 24, 32, 40, 48]:
        for h in [0.0, -1.0e-4, 1.0e-4]:
            sphere_run.simulate(b / "sphere", out / "sphere", side, h)
        if side == 16:
            for scale in [-1, 0.5]:
                sphere_run.simulate(b / "sphere", out / "sphere", 16, 0.0, scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if bool(args.out) != bool(args.previous):
        parser.error("--out and --previous must be given together")
    compile_all(args.build)
    if args.out:
        generate(args.build, args.out, args.previous)
