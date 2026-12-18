"""R21-R25 protocol. All paths are local, no downloads or third-party code execution."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from holdout import evaluate as holdout
from timing import choices
from timing import run as timings

HERE = Path(__file__).resolve().parent
FLAGS = [
    "-std=c++17",
    "-O3",
    "-march=native",
    "-mprefer-vector-width=512",
    "-fopenmp-simd",
    "-Wall",
    "-Wextra",
]
PATCHES = {
    "patch": "",
    "bounded": "bounded",
    "regular": "project",
    "filtered": "filtered",
    "smooth": "smooth",
    "damp": "damp",
}


def compile_drivers(dest):
    dest.mkdir(exist_ok=False)
    for name, unit, more in [
        ("uniform", "uniform.cpp", []),
        ("constant", "uniform.cpp", ["-DCONSTANT_DENSITY"]),
        ("patch", "patch.cpp", []),
        ("blend", "blend.cpp", []),
        ("pulse", "pulse.cpp", []),
        ("original", "../adnum_r20_cylinder/channel.cpp", []),
    ]:
        args = FLAGS + more if name != "original" else FLAGS[:3]
        subprocess.run(["g++", *args, str(HERE / unit), "-o", str(dest / name)], check=True)


def cases():
    plan = {
        "u.04": ("original", "20 .04 100 110 10 5"),
        "u.06": ("original", "20 .06 100 110 10 5"),
        "matched": ("uniform", "20 .05 110 10 30 0 40000 flow.bin"),
        "impulse": ("uniform", "20 .05 110 10 5 1"),
        "pressure": ("uniform", "20 .025 150 20 30 0"),
        "low20": ("uniform", "20 .0125 150 40 30 1"),
        "bgk20": ("uniform", "20 .025 150 20 30 1 bgk"),
        "trtquad30": ("constant", "30 .025 150 30 30 1 quadratic"),
        "trtquad40": ("constant", "40 .025 150 40 30 1 quadratic"),
    }
    for d in (20, 30, 40):
        args = f"{d} .025 150 {d} 30 1"
        plan["d" + str(d)] = ("uniform", args)
        plan["project" + str(d)] = ("uniform", args + " project")
        plan["inc" + str(d)] = ("constant", args + " quadproject")
        if d != 40:
            plan["quad" + str(d)] = ("uniform", args + " quadproject")
    plan["inc50"] = ("constant", "50 .025 150 50 30 1 quadproject")
    for name, kind in PATCHES.items():
        for cut in (4, 8, 19):
            plan[name + str(cut)] = ("patch", f"20 .05 110 10 30 0 {cut} {kind}".strip())
    plan["damp10"] = ("patch", "20 .05 110 10 30 0 10 damp")
    return plan


def record(out, key, entry, ns, code, diagnostic):
    binary, params = entry
    result = dict(
        binary=binary,
        args=params.split(),
        ns=ns,
        exit=code,
        diagnostic=diagnostic.strip(),
        sha256=hashlib.sha256((out / "runs" / (key + ".csv")).read_bytes()).hexdigest(),
    )
    (out / "records").mkdir(exist_ok=True)
    (out / "records" / (key + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    return result


def collect(out, bin_dir, key, entry):
    binary, params = entry
    cmd = [str(bin_dir / binary), *params.split()]
    if key == "matched":
        cmd[-1] = str(bin_dir / "flow.bin")
    with (out / "runs" / (key + ".csv")).open("xb") as f:
        tic = time.perf_counter_ns()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE)
        ns = time.perf_counter_ns() - tic
    record(out, key, entry, ns, p.returncode, p.stderr.decode())
    print(key, p.returncode, ns / 1e9, flush=True)
    if p.returncode not in (0, 3):
        p.check_returncode()


def pulses(out, b):
    (out / "pulse").mkdir()
    for bc in (0, 1):
        for amp in ("1e-5", "-1e-5", "5e-6", "-5e-6"):
            with (out / "pulse" / f"{bc}_{amp}.csv").open("xb") as f:
                subprocess.run([b / "pulse", b / "flow.bin", str(bc), amp], stdout=f, check=True)


def main(out):
    out.mkdir(exist_ok=False)
    (out / "runs").mkdir()
    b = out / "scratch"
    compile_drivers(b)
    protocol = cases()
    collect(out, b, "matched", protocol.pop("matched"))
    pulses(out, b)
    subprocess.run(
        [sys.executable, "-B", str(HERE / "adjoint.py"), str(b / "flow.bin"), str(out / "adjoint")],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(HERE / "link_defect.py"),
            str(b / "flow.bin"),
            str(out / "adjoint"),
            "--solver",
            str(b / "blend"),
        ],
        check=True,
    )
    subprocess.run(
        [b / "uniform", "20", ".05", "110", "10", "30", "0", "42000", b / "second.bin"],
        stdout=subprocess.DEVNULL,
        check=True,
    )
    holdout(out, b)
    cuts = choices(out / "adjoint/time.csv")
    if (cuts["strict"], cuts["budget"]) != (19, 10):
        raise RuntimeError(
            "region changed. Inspect the new indicator before reproducing the frozen timing panel."
        )
    for k, entry in protocol.items():
        collect(out, b, k, entry)
    timings(b, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
