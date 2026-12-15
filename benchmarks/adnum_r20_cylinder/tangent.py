"""Three complete runs with identical start, force samples and time horizon."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path


def run(out):
    out.mkdir(exist_ok=False)
    code = Path(__file__).with_name("channel.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        for name, re in (("dual", 100.0), ("minus", 99.99), ("plus", 100.01)):
            binary = Path(tmp) / "channel"
            flags = ["-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra"]
            if name == "dual":
                flags.append("-DRE_TANGENT")
            subprocess.run(["g++", *flags, str(code), "-o", str(binary)], check=True)
            args = ["20", ".05", str(re), "110", "50", "30"]
            with (out / (name + ".csv")).open("x") as f:
                start = time.perf_counter_ns()
                ret = subprocess.run([str(binary), *args], stdout=f)
                elapsed = time.perf_counter_ns() - start
            row = dict(flags=flags, args=args, ns=elapsed, exit=ret.returncode)
            (out / (name + ".json")).write_text(json.dumps(row, indent=2) + "\n")
            print(name, ret.returncode, elapsed / 1e9, flush=True)
            ret.check_returncode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
