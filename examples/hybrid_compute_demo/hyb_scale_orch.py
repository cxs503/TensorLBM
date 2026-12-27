"""Node-filling work-conserving orchestrator (HYB-SCALE1).

Every NUMA domain of the node is a worker with ``--slots`` concurrent slots; every slot
pulls the next item of ONE global queue as soon as it is free (work-conserving, FIFO in plan
order).  Items are single-process, single-domain computations (forward run ``--P 1``, AD
check, dense GEMM block) bound with ``numactl --cpunodebind/--membind`` to the slot's domain
and given a fixed thread count, so that ``slots x threads <= cores of the domain``.

Modes
  orch   the orchestrated run on all usable domains (the measured phase)
  solo   the same scheduler restricted to ONE domain, over a class subset: the
         single-domain baseline that is the denominator of the effective efficiency
  probe  slot calibration on one domain: for K in {1, 2, 3} run K forward items at once
         with floor(cores / K) threads each and report the domain busy fraction and the
         useful throughput; the runner picks the slot count from this

Per item the orchestrator records wall time, CPU time (utime + stime of the item and of all
its reaped descendants, from ``os.wait4``), peak RSS and the solver record; a sampler
process (``hyb_scale_sampler.py``) records the per-process CPU time of every running item at
1 s intervals and turns it into a per-domain busy timeline.

No padding: the queue only holds the plan's real items; a slot with no item idles and the
sampler books that time as starved.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FWD = "tensorlbm.suboff_fast_cpu"
AD = os.path.join(REPO, "examples", "suboff_ad_big.py")
GEMM = os.path.join(HERE, "hyb_scale_gemm.py")


# --------------------------------------------------------------------------- node
def usable_domains() -> tuple[list[int], dict[int, int]]:
    """NUMA domains that intersect the job's CPU affinity -> cores per domain."""
    try:
        aff = set(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover
        aff = set(range(os.cpu_count() or 1))
    dom, cores = [], {}
    for nd in sorted(
        glob.glob("/sys/devices/system/node/node[0-9]*"), key=lambda p: int(p.rsplit("node", 1)[1])
    ):
        cpus: set[int] = set()
        for part in open(nd + "/cpulist").read().strip().split(","):
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-")
                cpus.update(range(int(lo), int(hi) + 1))
            else:
                cpus.add(int(part))
        inter = cpus & aff
        if inter:
            d = int(nd.rsplit("node", 1)[1])
            dom.append(d)
            cores[d] = len(inter)
    if not dom:  # no NUMA topology visible: one pseudo domain
        dom, cores = [0], {0: len(aff)}
    return dom, cores


def node_info() -> dict:
    info = {
        "affinity": len(os.sched_getaffinity(0)),
        "loadavg": open("/proc/loadavg").read().split()[:3],
    }
    mem = {}
    for line in open("/proc/meminfo"):
        if line.startswith(("MemTotal", "MemAvailable")):
            k, v = line.split(":", 1)
            mem[k] = int(v.split()[0])
    info["meminfo_kb"] = mem
    return info


# --------------------------------------------------------------------------- items
def build_cmd(item: dict, threads: int, out_dir: str) -> list[str]:
    py = os.environ["PYB"]
    t, p = item["type"], item["params"]
    if t == "fwd":
        cmd = [
            py,
            "-m",
            FWD,
            "--L",
            str(p["L"]),
            "--P",
            "1",
            "--pin",
            "none",
            "--init",
            "rest",
            "--steps",
            str(p["steps"]),
            "--threads",
            str(threads),
            "--warm",
            str(p.get("warm", 20)),
            "--log-every",
            str(p.get("log_every", 40)),
            "--fx-file",
            os.path.join(out_dir, "fx_%s.txt" % item["id"]),
            "--tag",
            item["id"],
        ]
        for k in ("eps", "u_in", "re", "rho0"):
            if k in p:
                cmd += ["--" + k.replace("_", "-"), str(p[k])]
        return cmd
    if t == "ad":
        cmd = [
            py,
            AD,
            "adcheck",
            "--device",
            "cpu",
            "--dtype",
            "float64",
            "--solver",
            "gemm",
            "--form",
            p.get("form", "packed"),
            "--threads",
            str(threads),
            "--L",
            str(p["L"]),
            "--ad-window",
            str(p.get("W", 4)),
        ]
        if p.get("params"):
            cmd += ["--params", p["params"]]
        if p.get("fd_h"):
            cmd += ["--fd-h", str(p["fd_h"])]
        return cmd
    if t == "gemm":
        return [
            py,
            GEMM,
            "--n",
            str(p["n"]),
            "--reps",
            str(p["reps"]),
            "--dtype",
            p.get("dtype", "float32"),
            "--threads",
            str(threads),
            "--out",
            os.path.join(out_dir, "gemm_%s.json" % item["id"]),
            "--label",
            item["id"],
        ]
    raise ValueError("unknown item type %s" % t)


def parse_sres(log_path: str) -> dict | None:
    try:
        with open(log_path) as fh:
            for line in fh:
                if line.startswith("SRES "):
                    return json.loads(line[5:])
    except (OSError, ValueError):
        return None
    return None


class Launcher:
    def __init__(self, out_dir: str, no_numactl: bool = False):
        self.out_dir = os.path.abspath(out_dir)
        self.log_dir = os.path.join(self.out_dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.no_numactl = no_numactl
        self.registry = os.path.join(self.out_dir, "registry.jsonl")
        self.reg_fh = open(self.registry, "a")

    def launch(self, item: dict, domain: int, slot: int, threads: int) -> dict:
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[k] = str(threads)
        env["PYTHONPATH"] = REPO + "/src:" + REPO
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.setdefault("MALLOC_ARENA_MAX", "4")
        cmd = build_cmd(item, threads, self.out_dir)
        prefix = (
            []
            if self.no_numactl
            else ["numactl", "--cpunodebind=%d" % domain, "--membind=%d" % domain]
        )
        log_path = os.path.join(self.log_dir, "item_%s.log" % item["id"])
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(
                prefix + cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=REPO,
                start_new_session=True,
            )
        rec = {
            "id": item["id"],
            "type": item["type"],
            "cls": item.get("cls", item["type"]),
            "domain": domain,
            "slot": slot,
            "threads": threads,
            "pid": proc.pid,
            "t_start": time.time(),
            "t0": time.perf_counter(),
            "log": log_path,
            "work": item.get("work"),
            "work_unit": item.get("work_unit"),
            "mem_gb": item.get("mem_gb"),
        }
        self.reg_fh.write(
            json.dumps({"pid": proc.pid, "domain": domain, "item": item["id"], "t": rec["t_start"]})
            + "\n"
        )
        self.reg_fh.flush()
        return rec

    def reap(self, rec: dict) -> bool:
        """Non-blocking wait4; returns True when the item has finished."""
        try:
            wpid, status, ru = os.wait4(rec["pid"], os.WNOHANG)
        except ChildProcessError:
            wpid, status, ru = rec["pid"], 0, None
        if wpid != rec["pid"]:
            return False
        rec["t_end"] = time.time()
        rec["wall_s"] = round(time.perf_counter() - rec["t0"], 3)
        if os.WIFEXITED(status):
            rec["rc"] = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            rec["rc"] = -os.WTERMSIG(status)
        else:
            rec["rc"] = -999
        if ru is not None:
            rec["cpu_s"] = round(ru.ru_utime + ru.ru_stime, 3)
            rec["maxrss_kb"] = int(ru.ru_maxrss)
        sres = parse_sres(rec["log"])
        if sres is not None:
            rec["sres"] = sres
            if "mlups" in sres:
                rec["mlups"] = sres["mlups"]
        self.reg_fh.write(json.dumps({"pid": rec["pid"], "done": True, "t": rec["t_end"]}) + "\n")
        self.reg_fh.flush()
        return True

    def close(self) -> None:
        try:
            self.reg_fh.close()
        except OSError:
            pass


def run_queue(
    items: list[dict],
    slots: list[tuple[int, int]],
    threads: int,
    out_dir: str,
    wall_budget: float,
    no_numactl: bool,
    sampler: bool,
    cores: dict[int, int],
    tag: str,
    mem_budget: float = 1e9,
) -> dict:
    """Run the items over the slots (work-conserving FIFO, memory-aware admission).

    An item is admitted to a domain only if the memory already in flight on that domain plus
    the item's ``mem_gb`` fits ``mem_budget``; a slot never waits for an item that does not
    fit while a later item of the queue does (the queue is scanned in order).
    """
    lau = Launcher(out_dir, no_numactl)
    mem_inflight = {d: 0.0 for d, _ in slots}
    sampler_proc = None
    if sampler:
        cfg_path = os.path.join(out_dir, "sampler_config.json")
        with open(cfg_path, "w") as fh:
            json.dump(
                {
                    "domains": sorted({d for d, _ in slots}),
                    "cores": {str(d): cores[d] for d, _ in slots},
                    "registry": lau.registry,
                    "out": os.path.join(out_dir, "sampler.json"),
                },
                fh,
            )
        sampler_proc = subprocess.Popen(
            [
                os.environ["PYB"],
                os.path.join(HERE, "hyb_scale_sampler.py"),
                "--config",
                cfg_path,
                "--interval",
                "1.0",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    pending = list(items)
    free = list(slots)
    running: dict[int, dict] = {}
    recs: list[dict] = []
    done_ids: set[str] = set()
    t0 = time.perf_counter()
    truncated = False
    n_not_run = 0
    items_fh = open(os.path.join(out_dir, "items.jsonl"), "a")
    try:
        while pending or running:
            for pid in list(running):
                rec = running[pid]
                if lau.reap(rec):
                    del running[pid]
                    free.append((rec["domain"], rec["slot"]))
                    mem_inflight[rec["domain"]] = max(
                        0.0, mem_inflight.get(rec["domain"], 0.0) - float(rec.get("mem_gb") or 0.0)
                    )
                    recs.append(rec)
                    done_ids.add(rec["id"])
                    items_fh.write(json.dumps(rec) + "\n")
                    items_fh.flush()
                    print(
                        "DONE %-16s d%-2d s%d rc=%d wall=%.1fs cpu=%.1fs"
                        % (
                            rec["id"],
                            rec["domain"],
                            rec["slot"],
                            rec["rc"],
                            rec["wall_s"],
                            rec.get("cpu_s", -1),
                        ),
                        flush=True,
                    )
            if wall_budget and time.perf_counter() - t0 > wall_budget and pending:
                truncated = True
                n_not_run = len(pending)
                pending = []
            while free and pending:
                pick = None
                for i, it in enumerate(pending):
                    if not all(d in done_ids for d in it.get("deps", [])):
                        continue
                    need = float(it.get("mem_gb") or 0.0)
                    for j, (dom, slot) in enumerate(free):
                        if mem_inflight.get(dom, 0.0) + need <= mem_budget:
                            pick = (i, j)
                            break
                    if pick:
                        break
                if pick is None:
                    break
                item = pending.pop(pick[0])
                dom, slot = free.pop(pick[1])
                mem_inflight[dom] = mem_inflight.get(dom, 0.0) + float(item.get("mem_gb") or 0.0)
                running[item["id"]] = lau.launch(item, dom, slot, threads)
            time.sleep(0.2)
    finally:
        items_fh.close()
        if sampler_proc is not None:
            sampler_proc.send_signal(15)
            try:
                sampler_proc.wait(timeout=15)
            except Exception:
                sampler_proc.kill()
        lau.close()
    wall = time.perf_counter() - t0
    per_cls: dict[str, dict] = {}
    per_dom: dict[str, dict] = {}
    for r in recs:
        c = per_cls.setdefault(r["cls"], {"n": 0, "n_ok": 0, "wall_s": 0.0, "cpu_s": 0.0})
        c["n"] += 1
        c["n_ok"] += int(r["rc"] == 0)
        c["wall_s"] = round(c["wall_s"] + r["wall_s"], 2)
        c["cpu_s"] = round(c["cpu_s"] + r.get("cpu_s", 0.0), 2)
        d = per_dom.setdefault(str(r["domain"]), {"n": 0, "wall_s": 0.0, "cpu_s": 0.0})
        d["n"] += 1
        d["wall_s"] = round(d["wall_s"] + r["wall_s"], 2)
        d["cpu_s"] = round(d["cpu_s"] + r.get("cpu_s", 0.0), 2)
    return {
        "tag": tag,
        "wall_s": round(wall, 2),
        "n_items": len(items),
        "n_done": len(recs),
        "n_ok": sum(1 for r in recs if r["rc"] == 0),
        "budget_truncated": truncated,
        "n_not_run": n_not_run,
        "slots": [{"domain": d, "slot": s} for d, s in slots],
        "threads": threads,
        "mem_budget_gb": mem_budget,
        "per_class": per_cls,
        "per_domain": per_dom,
        "node": node_info(),
        "items": recs,
    }


def class_subset(items: list[dict], per_class: int) -> list[dict]:
    seen: dict[str, int] = {}
    out = []
    for it in items:
        c = it.get("cls", it["type"])
        if seen.get(c, 0) < per_class:
            seen[c] = seen.get(c, 0) + 1
            out.append(it)
    return out


def probe(
    domains: list[int],
    cores: dict[int, int],
    ks: list[int],
    out_dir: str,
    no_numactl: bool,
    L: float,
    steps: int,
    warm: int,
) -> list[dict]:
    """Slot calibration on the first domain: K concurrent forward items, floor(cores/K) threads."""
    d0 = domains[0]
    ncore = cores[d0]
    cells = int(round(6 * L)) * int(round(2.1 * L)) ** 2
    res = []
    for K in ks:
        threads = max(1, ncore // K)
        items = [
            {
                "id": "probe_K%d_%d" % (K, i),
                "type": "fwd",
                "cls": "probe",
                "params": {
                    "L": L,
                    "steps": steps,
                    "warm": warm,
                    "eps": 0.5,
                    "u_in": 0.06,
                    "re": 1000.0,
                    "log_every": steps,
                },
            }
            for i in range(K)
        ]
        od = os.path.join(out_dir, "probe_K%d" % K)
        s = run_queue(
            items,
            [(d0, i) for i in range(K)],
            threads,
            od,
            0.0,
            no_numactl,
            False,
            cores,
            "probe_K%d" % K,
        )
        cpu = sum(r.get("cpu_s", 0.0) for r in s["items"])
        wall = s["wall_s"]
        mlups = [r.get("mlups") for r in s["items"] if r.get("mlups")]
        rec = {
            "K": K,
            "threads": threads,
            "cores": ncore,
            "domain": d0,
            "wall_s": wall,
            "cpu_s": round(cpu, 2),
            "busy_fraction": round(cpu / (wall * ncore), 4) if wall else None,
            "mlups_item": mlups[0] if mlups else None,
            "mlups_domain": round(sum(mlups), 1) if mlups else None,
            "cells": cells,
            "steps": steps,
            "n_ok": s["n_ok"],
        }
        print("PROBE " + json.dumps(rec), flush=True)
        res.append(rec)
    return res


def probe_node_wide(
    domains: list[int],
    cores: dict[int, int],
    ks: list[int],
    out_dir: str,
    no_numactl: bool,
    L: float,
    steps: int,
    warm: int,
) -> list[dict]:
    """Node-wide reference: K concurrent forward items on EVERY domain at once.

    This is the measurement the single-domain probe cannot give: the useful throughput of the
    whole node (and the busy fraction of all its cores) for the same item size, per slot
    count.  It is a calibration item, not part of the ledger.
    """
    ncore = min(cores.values())
    ndom = len(domains)
    cells = int(round(6 * L)) * int(round(2.1 * L)) ** 2
    res = []
    for K in ks:
        threads = max(1, ncore // K)
        items = [
            {
                "id": "nw_K%d_d%d_%d" % (K, d, i),
                "type": "fwd",
                "cls": "probe_nodewide",
                "params": {
                    "L": L,
                    "steps": steps,
                    "warm": warm,
                    "eps": 0.5,
                    "u_in": 0.06,
                    "re": 1000.0,
                    "log_every": steps,
                },
            }
            for d in domains
            for i in range(K)
        ]
        od = os.path.join(out_dir, "nodewide_K%d" % K)
        s = run_queue(
            items,
            [(d, i) for d in domains for i in range(K)],
            threads,
            od,
            0.0,
            no_numactl,
            False,
            cores,
            "nodewide_K%d" % K,
        )
        cpu = sum(r.get("cpu_s", 0.0) for r in s["items"])
        wall = s["wall_s"]
        mlups = [r.get("mlups") for r in s["items"] if r.get("mlups")]
        rec = {
            "K": K,
            "threads": threads,
            "cores": ncore,
            "n_domains": ndom,
            "wall_s": wall,
            "cpu_s": round(cpu, 2),
            "n_items": len(items),
            "n_ok": s["n_ok"],
            "busy_fraction": round(cpu / (wall * ncore * ndom), 4) if wall else None,
            "mlups_node": round(sum(mlups), 1) if mlups else None,
            "mlups_per_domain": round(sum(mlups) / ndom, 2) if mlups else None,
            "cells": cells,
            "steps": steps,
        }
        print("PROBE_NODEWIDE " + json.dumps(rec), flush=True)
        res.append(rec)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", required=True, choices=["orch", "solo", "probe"])
    ap.add_argument("--plan", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slots", type=int, default=1, help="concurrent items per domain")
    ap.add_argument("--threads", type=int, default=0, help="threads per item (0: plan value)")
    ap.add_argument(
        "--domains", default="", help="comma separated domain ids (default: all usable)"
    )
    ap.add_argument("--solo-per-class", type=int, default=1)
    ap.add_argument("--wall-budget", type=float, default=0.0)
    ap.add_argument("--probe-ks", default="1,2,3")
    ap.add_argument("--probe-l", type=float, default=90.0)
    ap.add_argument("--probe-steps", type=int, default=60)
    ap.add_argument("--probe-warm", type=int, default=10)
    ap.add_argument(
        "--with-node-wide",
        action="store_true",
        help="also measure the node-wide throughput of the same items per slot count",
    )
    ap.add_argument("--probe-nw-steps", type=int, default=30)
    ap.add_argument(
        "--mem-budget",
        type=float,
        default=0.0,
        help="per-domain memory budget in GB (0: plan value)",
    )
    ap.add_argument("--no-numactl", action="store_true")
    ap.add_argument("--no-sampler", action="store_true")
    a = ap.parse_args()

    dom_all, cores_all = usable_domains()
    if a.domains:
        dom = [int(x) for x in a.domains.split(",") if x != ""]
        cores = {d: cores_all.get(d, 1) for d in dom}
    else:
        dom, cores = dom_all, cores_all
    os.makedirs(a.out_dir, exist_ok=True)

    if a.mode == "probe":
        ks = [int(x) for x in a.probe_ks.split(",") if x]
        res = probe(dom, cores, ks, a.out_dir, a.no_numactl, a.probe_l, a.probe_steps, a.probe_warm)
        nw = []
        if a.with_node_wide:
            nw = probe_node_wide(
                dom, cores, ks, a.out_dir, a.no_numactl, a.probe_l, a.probe_nw_steps, a.probe_warm
            )
        with open(os.path.join(a.out_dir, "probe.json"), "w") as fh:
            json.dump(
                {
                    "domain": dom[0],
                    "cores": cores[dom[0]],
                    "results": res,
                    "node_wide": nw,
                    "node": node_info(),
                },
                fh,
                indent=1,
            )
        return 0

    plan = json.load(open(a.plan))
    threads = a.threads or int(plan.get("threads", 1))
    items = plan["items"]
    if a.mode == "solo":
        items = class_subset(items, a.solo_per_class)
        slots = [(dom[0], i) for i in range(a.slots)]
        tag = "solo"
    else:
        slots = [(d, i) for d in dom for i in range(a.slots)]
        tag = "orch"
    summary = run_queue(
        items,
        slots,
        threads,
        a.out_dir,
        a.wall_budget,
        a.no_numactl,
        (not a.no_sampler) and a.mode == "orch",
        cores,
        tag,
        mem_budget=a.mem_budget or float(plan.get("mem_budget_gb", 1e9)),
    )
    summary["mode"] = a.mode
    summary["scale"] = plan.get("scale")
    summary["domains"] = dom
    summary["cores"] = {str(d): cores[d] for d in dom}
    summary["slots_per_domain"] = a.slots
    with open(os.path.join(a.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(
        "ORCH_SUMMARY %s"
        % json.dumps(
            {
                k: summary[k]
                for k in ("mode", "wall_s", "n_items", "n_done", "n_ok", "budget_truncated")
            }
        ),
        flush=True,
    )
    return 0 if (summary["n_ok"] == summary["n_done"] == summary["n_items"]) else 1


if __name__ == "__main__":
    sys.exit(main())
