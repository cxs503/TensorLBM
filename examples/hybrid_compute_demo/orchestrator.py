"""P2: global work-conserving queue + domain-group scheduler for the SUBOFF
resistance-optimization closed loop on a 608-core Armv9 CPU node (16 NUMA
domains, SVE-512 + SME bf16 matrix units).

Four engine groups run on disjoint domain sets and pull real closed-loop work
items from ONE global queue; each group takes the next item as soon as it
finishes the current one (work-conserving).  When the queue is about to run
dry the scheduler regenerates a batch of design points (seeded RNG, runtime
generation) and appends the items.

Item types (all real computation, no padding):
  fwd   design-point forward (production FP32 path, P processes); items with
        ``dump`` also save the final field, which nn_data_prep.py turns into the
        surrogate feature vector
  ad    geometry gradient check (suboff_ad_big.py adcheck, FP64, AD vs FD)
  nn    surrogate training batch (nn_surrogate.py, FP32/BF16, continued)
  fd    central-difference gradient (eval_check.py fdgrad, FP32)
  blind surrogate blind test (eval_check.py blindtest)

Modes:
  serial      groups run one after another (same item list); the idle time of
              the other domains is the wasted-compute baseline
  concurrent  all four groups at once, queue-driven (one orchestrated round)

Outputs (under --out-dir):
  items.jsonl        one record per item (rc, wall_s, cpu_s, useful work)
  summary.json       per-group wall/cpu, per-item table, sampler reference
  sampler.json       per-domain CPU busy fraction time series (1 Hz)

The interpreter path is injected as the PYB env var (stage-dir only, never
committed).  Domain binding: numactl --cpunodebind/--membind + OMP_NUM_THREADS
per group, exactly as in the P1 calibration.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from multiprocessing import Process, Queue

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
AD = os.path.join(REPO, "examples", "suboff_ad_big.py")
FWD = "tensorlbm.suboff_fast_cpu"


def build_cmd(item: dict, g: dict, out_dir: str, data_dir: str) -> list[str]:
    """Command line for one work item (executed inside the group's binding)."""
    py = os.environ["PYB"]
    t = item["type"]
    p = item["params"]
    if t == "fwd":
        cmd = [
            py,
            "-m",
            FWD,
            "--L",
            str(p["L"]),
            "--P",
            str(p.get("P", len(g["domains"]))),
            "--pin",
            p.get("pin", "numa"),
            "--init",
            "rest",
            "--steps",
            str(p["steps"]),
            "--threads",
            str(p.get("threads", g["threads"])),
            "--warm",
            str(p.get("warm", 20)),
            "--log-every",
            "1",
            "--fx-file",
            os.path.join(out_dir, "fx_%s.txt" % item["id"]),
            "--tag",
            item["id"],
        ]
        for k in ("eps", "u_in", "re", "rho0"):
            if k in p:
                cmd += ["--" + k.replace("_", "-"), str(p[k])]
        if p.get("dump"):
            cmd += ["--dump-final", os.path.join(data_dir, "final_%s.npy" % item["id"])]
        return cmd
    if t == "ad":
        # the AD entry point takes the shape-parameter subset through --params; the
        # geometry itself is the baseline hull (no multiplier flag on this path)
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
            str(g["threads"]),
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
    if t == "nn":
        cmd = [
            py,
            os.path.join(HERE, "nn_surrogate.py"),
            "--data-dir",
            data_dir,
            "--fx-dir",
            out_dir,
            "--out-dir",
            os.path.join(out_dir, item["id"]),
            "--epochs",
            str(p.get("epochs", 60)),
            "--threads",
            str(g["threads"]),
            "--dtype",
            p.get("dtype", "fp32"),
            "--seed",
            str(p.get("seed", 7)),
        ]
        if p.get("init_weights"):
            cmd += ["--init-weights", os.path.join(out_dir, p["init_weights"])]
        if p.get("data_tags"):
            cmd += ["--data-tags", p["data_tags"]]
        return cmd
    if t == "fd":
        cmd = [
            py,
            os.path.join(HERE, "eval_check.py"),
            "fdgrad",
            "--L",
            str(p["L"]),
            "--steps",
            str(p.get("steps", 4)),
            "--P",
            str(p.get("P", len(g["domains"]))),
            "--threads",
            str(g["threads"]),
            "--out",
            os.path.join(out_dir, "fd_%s.json" % item["id"]),
        ]
        for k in ("eps", "u_in"):
            if k in p:
                cmd += ["--" + k.replace("_", "-"), str(p[k])]
        if p.get("param"):
            cmd += ["--param", p["param"]]
        if p.get("pin"):
            cmd += ["--pin", p["pin"]]
        if p.get("h"):
            cmd += ["--h", str(p["h"])]
        return cmd
    if t == "blind":
        cmd = [
            py,
            os.path.join(HERE, "eval_check.py"),
            "blindtest",
            "--weights",
            os.path.join(out_dir, p["weights"]),
            "--data-dir",
            data_dir,
            "--fx-dir",
            out_dir,
            "--out",
            os.path.join(out_dir, "blind_%s.json" % item["id"]),
            "--threads",
            str(g["threads"]),
        ]
        return cmd
    raise ValueError("unknown item type %s" % t)


def worker(
    group: str, g: dict, task_q: Queue, result_q: Queue, out_dir: str, data_dir: str
) -> None:
    """One engine group: pull items from the global queue, execute, report."""
    bind = ",".join(str(d) for d in g["domains"])
    py = os.environ["PYB"]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(g["threads"])
    no_numactl = os.environ.get("ORCH_NO_NUMACTL") == "1"
    env["PYTHONPATH"] = REPO + "/src:" + REPO
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    while True:
        item = task_q.get()
        if item is None:
            return
        cmd = build_cmd(item, g, out_dir, data_dir)
        logf = os.path.join(out_dir, "item_%s.log" % item["id"])
        t0 = time.perf_counter()
        ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        prefix = [] if no_numactl else ["numactl", "--cpunodebind=%s" % bind, "--membind=%s" % bind]
        with open(logf, "w") as lf:
            rc = subprocess.call(
                prefix + cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=REPO
            )
        wall = time.perf_counter() - t0
        ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
        prep_rc = 0
        if rc == 0 and item["type"] == "fwd" and item["params"].get("dump"):
            final = os.path.join(data_dir, "final_%s.npy" % item["id"])
            feat = os.path.join(data_dir, "feat_%s.npy" % item["id"])
            if os.path.exists(final):
                with open(logf, "a") as lf:
                    prep_rc = subprocess.call(
                        [
                            py,
                            os.path.join(HERE, "nn_data_prep.py"),
                            "--final",
                            final,
                            "--out",
                            feat,
                            "--down",
                            str(item["params"].get("dump_down", 8)),
                        ],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                        cwd=REPO,
                    )
            else:
                prep_rc = 3
        result_q.put(
            {
                "id": item["id"],
                "group": group,
                "type": item["type"],
                "rc": rc,
                "prep_rc": prep_rc,
                "wall_s": round(wall, 2),
                "cpu_s": round(cpu, 2),
                "log": logf,
                "ts": time.time(),
            }
        )


def gen_design_batch(
    rng, batch_no: int, n: int, L: float, steps: int, dump: bool, re: float = 1000.0
) -> list[dict]:
    """Runtime design-point generation (the queue-refill 'useful work')."""
    eps_grid = [0.3, 0.5, 0.7]
    u_grid = [0.03, 0.04, 0.06, 0.08, 0.10]
    items = []
    for i in range(n):
        e = eps_grid[rng.randrange(len(eps_grid))]
        u = u_grid[rng.randrange(len(u_grid))]
        tag = "b%d_%d_e%d_u%d" % (batch_no, i, int(e * 10), int(u * 100))
        items.append(
            {
                "id": "fwd_%s" % tag,
                "group": "fwd",
                "type": "fwd",
                "params": {
                    "L": L,
                    "steps": steps,
                    "eps": e,
                    "u_in": u,
                    "re": re,
                    "dump": bool(dump),
                    "dump_down": 8,
                },
                "deps": [],
            }
        )
    return items


def write_design(data_dir: str, items: dict, only_new: bool = False) -> None:
    """design.json maps tag -> case params for every dumped fwd item (NN input)."""
    path = os.path.join(data_dir, "design.json")
    design = json.load(open(path)) if (only_new and os.path.exists(path)) else {}
    for it in items.values():
        if it["type"] != "fwd" or not it["params"].get("dump"):
            continue
        p = it["params"]
        design[it["id"]] = {
            "eps": p.get("eps", 0.5),
            "u_in": p.get("u_in", 0.06),
            "re": p.get("re", 1000.0),
            "rho0": p.get("rho0", 1.0),
            "L": p["L"],
            "steps": p["steps"],
        }
    with open(path, "w") as fh:
        json.dump(design, fh, indent=1)


def run_orchestrator(
    plan: dict, mode: str, out_dir: str, data_dir: str, sampler_interval: float, wall_budget: float
) -> dict:
    # absolute paths: item subprocesses run with cwd=repo root
    out_dir = os.path.abspath(out_dir)
    data_dir = os.path.abspath(data_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    groups = plan["groups"]
    items = {it["id"]: it for it in plan["items"]}
    done: dict[str, dict] = {}
    in_flight: dict[str, str] = {}  # group -> item id
    pending = set(items)
    refill_batches = plan.get("refill_batches", [])
    refill_idx = 0
    threshold = plan.get("refill_threshold", 2)
    rng = __import__("random").Random(plan.get("seed", 11))

    write_design(data_dir, items)
    # sampler (per-domain /proc/stat busy fraction)
    sampler = subprocess.Popen(
        [
            os.environ["PYB"],
            os.path.join(HERE, "numa_sampler.py"),
            "--interval",
            str(sampler_interval),
            "--out",
            os.path.join(out_dir, "sampler.json"),
            "--tag",
            mode,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    task_qs = {g: Queue() for g in groups}
    result_q = Queue()
    procs = {
        g: Process(target=worker, args=(g, groups[g], task_qs[g], result_q, out_dir, data_dir))
        for g in groups
    }
    t_start = time.perf_counter()
    recs = []
    serial_order = plan.get("serial_order", ["fwd", "ad", "nn", "eval"])
    serial_group = None
    if mode == "serial":
        serial_group = serial_order[0]

    def eligible(it: dict) -> bool:
        return all(d in done for d in it.get("deps", []))

    def dispatchable_groups() -> list[str]:
        if mode == "serial":
            return [serial_group] if serial_group else []
        return list(groups)

    try:
        for g in procs:
            procs[g].start()
        while len(done) < len(items) or any(in_flight.values()):
            if wall_budget and time.perf_counter() - t_start > wall_budget:
                print("WALL_BUDGET_EXCEEDED", flush=True)
                break
            # dispatch: give each active group its next eligible item
            for g in dispatchable_groups():
                if g in in_flight:
                    continue
                for iid in sorted(pending):
                    it = items[iid]
                    if it["group"] != g or not eligible(it):
                        continue
                    pending.discard(iid)
                    in_flight[g] = iid
                    task_qs[g].put(it)
                    break
            # refill: queue about to run dry -> regenerate a design-point batch.  The
            # measured plans carry no refill batches (both modes must execute the very
            # same item list); the guard keeps a refill-enabled serial run from
            # generating forward items after the forward group has been switched off.
            depth = sum(1 for i in pending if items[i]["group"] == "fwd") + sum(
                1 for g, i in in_flight.items() if items[i]["group"] == "fwd"
            )
            fwd_active = (mode != "serial") or (serial_group == "fwd")
            if fwd_active and depth < threshold and refill_idx < len(refill_batches):
                batch = refill_batches[refill_idx]
                refill_idx += 1
                new_items = gen_design_batch(
                    rng,
                    refill_idx,
                    batch["n"],
                    batch["L"],
                    batch["steps"],
                    batch.get("dump_every", 0),
                    batch.get("re", 1000.0),
                )
                for it in new_items:
                    items[it["id"]] = it
                    pending.add(it["id"])
                # keep the NN dataset deterministic across runs: every not-yet-
                # dispatched nn item must also wait for the new *dumped* fwd items
                dumped = [x["id"] for x in new_items if x["params"].get("dump")]
                for iid, it in items.items():
                    if it["type"] == "nn" and iid not in done and iid not in in_flight.values():
                        it["deps"] = list(dict.fromkeys(it.get("deps", []) + dumped))
                write_design(data_dir, {it["id"]: it for it in new_items}, only_new=True)
                print(
                    "REFILL batch=%d n=%d depth=%d" % (refill_idx, len(new_items), depth),
                    flush=True,
                )
            if mode == "serial" and serial_group is None and not in_flight:
                break
            # collect one result (1 s poll)
            try:
                r = result_q.get(timeout=1.0)
            except Exception:
                if not any(p.is_alive() for p in procs.values()) and not in_flight:
                    break
                continue
            done[r["id"]] = r
            in_flight.pop(r["group"], None)
            recs.append(r)
            with open(os.path.join(out_dir, "items.jsonl"), "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(
                "DONE %s %s rc=%d wall=%.1fs cpu=%.1fs"
                % (r["group"], r["id"], r["rc"], r["wall_s"], r["cpu_s"]),
                flush=True,
            )
            if mode == "serial":
                # next group once the current one has no more work
                if (
                    not any(items[i]["group"] == serial_group for i in pending)
                    and r["group"] not in in_flight
                ):
                    idx = serial_order.index(serial_group)
                    serial_group = serial_order[idx + 1] if idx + 1 < len(serial_order) else None
                    print("SERIAL_NEXT %s" % (serial_group or "<end>"), flush=True)
    finally:
        for g in procs:
            task_qs[g].put(None)
        for g in procs:
            procs[g].join(timeout=30)
            if procs[g].is_alive():
                procs[g].terminate()
        sampler.send_signal(15)
        try:
            sampler.wait(timeout=10)
        except Exception:
            sampler.kill()

    wall = time.perf_counter() - t_start
    per_group = {}
    for g in groups:
        rs = [r for r in recs if r["group"] == g]
        per_group[g] = {
            "n_items": len(rs),
            "n_ok": sum(1 for r in rs if r["rc"] == 0),
            "wall_s": round(sum(r["wall_s"] for r in rs), 2),
            "cpu_s": round(sum(r["cpu_s"] for r in rs), 2),
            "domains": groups[g]["domains"],
            "threads": groups[g]["threads"],
        }
    summary = {
        "mode": mode,
        "wall_s": round(wall, 2),
        "n_items": len(items),
        "n_done": len(done),
        "n_ok": sum(1 for r in recs if r["rc"] == 0),
        "per_group": per_group,
        "items": recs,
        "sampler": os.path.join(out_dir, "sampler.json"),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--mode", required=True, choices=["serial", "concurrent"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--sampler-interval", type=float, default=1.0)
    ap.add_argument("--wall-budget", type=float, default=0)
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    data_dir = a.data_dir or os.path.join(a.out_dir, "nn_data")
    summary = run_orchestrator(plan, a.mode, a.out_dir, data_dir, a.sampler_interval, a.wall_budget)
    print(
        "ORCH_SUMMARY %s"
        % json.dumps({k: summary[k] for k in ("mode", "wall_s", "n_done", "n_ok")}),
        flush=True,
    )
    return 0 if summary["n_ok"] == summary["n_done"] == summary["n_items"] else 1


if __name__ == "__main__":
    sys.exit(main())
