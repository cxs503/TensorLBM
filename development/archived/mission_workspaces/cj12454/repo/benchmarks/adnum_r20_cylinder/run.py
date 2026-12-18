"""Build and record the independent cylinder ladder. Use a fresh output directory."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path


def collect(output, levels, rise):
    output.mkdir(exist_ok=False)
    source = Path(__file__).with_name("channel.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "channel"
        flags = ["-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra"]
        subprocess.run(["g++", *flags, str(source), "-o", str(binary)], check=True)
        compiler = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
        for d in levels:
            args = [str(d), ".05", "100", "110", str(d // 2)]
            if rise is not None:
                args.append(str(rise))
            with (output / f"d{d}.csv").open("x") as stream:
                start = time.perf_counter_ns()
                result = subprocess.run([str(binary), *args], stdout=stream)
                ns = time.perf_counter_ns() - start
            record = dict(compiler=compiler, flags=flags, args=args, ns=ns, exit=result.returncode)
            (output / f"d{d}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(d, result.returncode, ns / 1e9, flush=True)
            if result.returncode != 3:
                result.check_returncode()
            else:
                print("INCOMPLETE: density or finiteness guard tripped", d, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--levels", nargs="+", type=int, default=[10, 20, 30])
    p.add_argument("--rise", type=float)
    args = p.parse_args()
    collect(args.out, args.levels, args.rise)
