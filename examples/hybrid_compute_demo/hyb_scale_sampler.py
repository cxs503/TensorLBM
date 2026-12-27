"""Per-process CPU-time sampler for the node-filling orchestrator (1 s interval).

Every tick the sampler

* reads ``/proc/<pid>/stat`` for every process and sums ``utime + stime`` over all processes
  whose **process group** is a registered work item (the orchestrator starts every item in its
  own session, so the item's process group id is the item's pid and the sum covers the item's
  own children, e.g. the spawned forward rank);
* turns the per-domain CPU-time delta into a busy fraction
  ``delta_cpu_s / (delta_t * cores_of_domain)`` -- this is the "own work" utilisation of the
  domain, the numerator of the ledger;
* reads ``/proc/stat`` for the total busy fraction of the same domain (all processes,
  including anything that is not ours) -- the difference to the own-work fraction is foreign
  load on a shared node;
* records whether the domain had **no** work item process at all (queue starvation) or had a
  process that used only part of the cores (item granularity).

Output JSON (rewritten every 10 ticks and on SIGTERM, so the data survives a kill):
  series            [{t, own:{d:frac}, stat:{d:frac}, nproc:{d:n}}]
  domain_own_cpu_s  {d: cpu seconds of our item processes}
  domain_starved_s  {d: seconds with no item process on the domain}
  domain_mean_own   {d: mean own busy fraction over the sampled window}
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import sys
import time

HZ = os.sysconf("SC_CLK_TCK")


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


def node_cpus() -> dict[int, list[int]]:
    dom: dict[int, list[int]] = {}
    for nd in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
        name = nd.rsplit("/", 1)[-1]
        try:
            dom[int(name.replace("node", ""))] = cpu_list(nd)
        except (OSError, ValueError):
            continue
    return dom


def read_stat() -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    with open("/proc/stat") as fh:
        for line in fh:
            if not line.startswith("cpu"):
                continue
            fields = line.split()
            if not fields[0][3:].isdigit():
                continue
            idx = int(fields[0][3:])
            vals = [int(x) for x in fields[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            out[idx] = (total - idle, total)
    return out


def stat_busy(prev, cur, dom_cpus) -> dict[int, float | None]:
    out: dict[int, float | None] = {}
    for d, cpus in dom_cpus.items():
        busy = tot = 0
        for c in cpus:
            if c in cur and c in prev:
                busy += cur[c][0] - prev[c][0]
                tot += cur[c][1] - prev[c][1]
        out[d] = round(busy / tot, 4) if tot else None
    return out


def read_pg_cpu() -> dict[int, tuple[int, float]]:
    """process group id -> (number of processes, cpu seconds)."""
    out: dict[int, tuple[int, float]] = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % name) as fh:
                s = fh.read()
        except OSError:
            continue
        rp = s.rfind(")")
        if rp < 0:
            continue
        f = s[rp + 2 :].split()
        try:
            pgrp = int(f[2])
            ticks = int(f[11]) + int(f[12])
        except (IndexError, ValueError):
            continue
        n, c = out.get(pgrp, (0, 0.0))
        out[pgrp] = (n + 1, c + ticks / HZ)
    return out


def read_registry(path: str) -> dict[int, int]:
    """pid (== process group of the item) -> domain, from the orchestrator's JSONL registry."""
    reg: dict[int, int] = {}
    try:
        with open(path) as fh:
            lines = fh.read().splitlines()
    except OSError:
        return reg
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except ValueError:
            continue  # partially written last line
        if r.get("done"):
            reg.pop(int(r["pid"]), None)
        else:
            reg[int(r["pid"])] = int(r["domain"])
    return reg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="JSON: domains, cores, registry, out")
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    domains = [int(d) for d in cfg["domains"]]
    cores = {int(k): int(v) for k, v in cfg["cores"].items()}
    registry = cfg["registry"]
    out_path = cfg["out"]
    node = node_cpus()
    dom_cpus = {d: node.get(d, []) for d in domains}

    state = {
        "series": [],
        "own_cpu": {d: 0.0 for d in domains},
        "starved_s": {d: 0.0 for d in domains},
        "prev_pg": {},  # pid -> cumulative cpu seconds of the item process group
        "prev_stat": read_stat(),
        "prev_t": time.time(),
        "t0": time.time(),
        "n": 0,
    }

    def write(final: bool = False) -> None:
        means = {}
        for d in domains:
            vals = [
                r["own"].get(str(d)) for r in state["series"] if r["own"].get(str(d)) is not None
            ]
            means[str(d)] = round(sum(vals) / len(vals), 4) if vals else None
        with open(out_path, "w") as fh:
            json.dump(
                {
                    "interval": a.interval,
                    "n_samples": len(state["series"]),
                    "final": final,
                    "domains": domains,
                    "cores": {str(d): cores[d] for d in domains},
                    "domain_mean_own": means,
                    "domain_own_cpu_s": {str(d): round(state["own_cpu"][d], 2) for d in domains},
                    "domain_starved_s": {str(d): round(state["starved_s"][d], 2) for d in domains},
                    "series": state["series"],
                },
                fh,
            )

    def dump(signum=None, frame=None):  # noqa: ANN001
        write(final=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, dump)
    signal.signal(signal.SIGINT, dump)
    while True:
        time.sleep(a.interval)
        now = time.time()
        dt = now - state["prev_t"]
        state["prev_t"] = now
        if dt <= 0:
            continue
        reg = read_registry(registry)
        pg = read_pg_cpu()
        own, nproc = {}, {}
        delta_d = {d: 0.0 for d in domains}
        cnt_d = {d: 0 for d in domains}
        for pid, dom in reg.items():
            n, c = pg.get(pid, (0, 0.0))
            delta_d[dom] = delta_d.get(dom, 0.0) + max(0.0, c - state["prev_pg"].get(pid, 0.0))
            state["prev_pg"][pid] = c
            cnt_d[dom] = cnt_d.get(dom, 0) + n
        for d in domains:
            delta = delta_d[d]
            state["own_cpu"][d] += delta
            own[d] = round(min(1.0, delta / (dt * cores[d])), 4)
            nproc[d] = cnt_d[d]
            if cnt_d[d] == 0:
                state["starved_s"][d] += dt
        cur_stat = read_stat()
        sb = stat_busy(state["prev_stat"], cur_stat, dom_cpus)
        state["prev_stat"] = cur_stat
        state["series"].append(
            {
                "t": round(now - state["t0"], 2),
                "own": {str(d): own[d] for d in domains},
                "stat": {str(d): sb.get(d) for d in domains},
                "nproc": {str(d): nproc[d] for d in domains},
            }
        )
        state["n"] += 1
        if state["n"] % 10 == 0:
            write()


if __name__ == "__main__":
    raise SystemExit(main())
