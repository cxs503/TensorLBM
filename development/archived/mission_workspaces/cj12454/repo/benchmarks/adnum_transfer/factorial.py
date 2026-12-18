"""Fill the missing cells of the joint study and test a longer early window."""

import json
import subprocess
import sys
import time
from pathlib import Path

from windows import rank


def run(build, root, followup=False):
    dest = root / "factorial"
    dest.mkdir(exist_ok=followup)
    w = root / "windows"
    for name, cut, n in [
        ("wall", 0, 400),
        ("mesh", 10, 400),
        ("long", 19, 1600),
        ("long_mesh", 19, 1600),
        ("late_wall_mesh", 10, 1600),
        ("short19", 19, 400),
        ("long10", 10, 1600),
        ("long_wall", 0, 1600),
    ]:
        if followup and name not in ["short19", "long10", "long_wall"]:
            continue
        tag = ("late" if name == "late_wall_mesh" else "early") + f"_{n}"
        cuts, buf = rank(w / (tag + ".csv"), w / (tag + ".tiles"))
        if name in ["mesh", "long_mesh"]:
            buf = "".join(" ".join(s.split()[:2]) + " 1\n" for s in buf.splitlines())
        if name == "long" and min(19, cuts[1]) != cut:
            raise ValueError("long-window prefix changed")
        cmd = (
            ["interface", str(cut), "44000", "1", "channel", "mask"]
            if cut
            else ["select", "20", "44000"]
        )
        with (dest / f"{name}.csv").open("xb") as f:
            tic = time.perf_counter_ns()
            r = subprocess.run(
                [build / "joint" / cmd[0], *cmd[1:]],
                input=buf.encode(),
                stdout=f,
                stderr=subprocess.PIPE,
                check=True,
            )
            ns = time.perf_counter_ns() - tic
        rec = dict(ns=ns, window=tag, cmd=cmd, ledger=list(map(float, r.stderr.split())))
        (dest / f"{name}.mask").write_text(buf)
        (dest / f"{name}.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(name, ns, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
