"""Sample per-NUMA-domain CPU utilisation from /proc/stat while a concurrent phase runs.

Every ``--interval`` seconds: read /proc/stat, compute the busy fraction per CPU since the previous
sample, aggregate per NUMA domain (CPU->domain map from /sys/devices/system/node/node*/cpulist),
and append a record.  The JSON is rewritten after every sample (the file is small), so the data
survives any kill; a SIGTERM/SIGINT handler additionally appends the final partial interval.  The
per-domain mean busy fraction over the window is the "all domains were actually busy at the same
time" evidence for the simultaneous phase.
"""

from __future__ import annotations

import argparse
import glob
import json
import signal
import sys
import time


def cpu_list(node_dir: str) -> list[int]:
    out: list[int] = []
    for part in open(node_dir + "/cpulist").read().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def read_stat() -> dict[int, tuple[int, int]]:
    """cpu index -> (busy, total) jiffies since boot."""
    out: dict[int, tuple[int, int]] = {}
    with open("/proc/stat") as fh:
        for line in fh:
            if not line.startswith("cpu"):
                continue
            fields = line.split()
            if not fields[0][3:].isdigit():  # skip the aggregate "cpu" line
                continue
            idx = int(fields[0][3:])
            vals = [int(x) for x in fields[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            out[idx] = (total - idle, total)
    return out


def domain_busy(
    prev: dict[int, tuple[int, int]], cur: dict[int, tuple[int, int]], domains: dict[int, list[int]]
) -> dict[int, float | None]:
    out: dict[int, float | None] = {}
    for d, cpus in domains.items():
        busy = tot = 0
        for c in cpus:
            if c in cur and c in prev:
                busy += cur[c][0] - prev[c][0]
                tot += cur[c][1] - prev[c][1]
        out[d] = round(busy / tot, 4) if tot else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    domains: dict[int, list[int]] = {}
    for nd in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
        name = nd.rsplit("/", 1)[-1]
        try:
            domains[int(name.replace("node", ""))] = cpu_list(nd)
        except (OSError, ValueError):
            continue
    if not domains:  # no NUMA topology visible: one pseudo-domain with all CPUs
        domains[0] = list(range(len(read_stat())))

    state = {"series": [], "prev": read_stat(), "t0": time.time()}

    def write(final: bool = False) -> None:
        means: dict[str, float | None] = {}
        for d in domains:
            vals = [r["domains"].get(d) for r in state["series"] if r["domains"].get(d) is not None]
            means[str(d)] = round(sum(vals) / len(vals), 4) if vals else None
        with open(a.out, "w") as fh:
            json.dump(
                {
                    "tag": a.tag,
                    "interval": a.interval,
                    "n_samples": len(state["series"]),
                    "final": final,
                    "domain_mean_busy": means,
                    "domain_cpus": {str(d): len(c) for d, c in sorted(domains.items())},
                    "n_cpus": sum(len(c) for c in domains.values()),
                    "series": state["series"],
                },
                fh,
            )

    def dump(signum=None, frame=None):  # noqa: ANN001 - signal handler
        cur = read_stat()
        state["series"].append(
            {
                "t": round(time.time() - state["t0"], 2),
                "domains": domain_busy(state["prev"], cur, domains),
            }
        )
        write(final=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, dump)
    signal.signal(signal.SIGINT, dump)
    while True:
        time.sleep(a.interval)
        cur = read_stat()
        state["series"].append(
            {
                "t": round(time.time() - state["t0"], 2),
                "domains": domain_busy(state["prev"], cur, domains),
            }
        )
        state["prev"] = cur
        write()


if __name__ == "__main__":
    raise SystemExit(main())
