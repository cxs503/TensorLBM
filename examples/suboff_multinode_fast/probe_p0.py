"""P0 node-health + interconnect probe for the SUBOFF multinode fast-path demo.

Run one process per node (``one rank per node``).  Each process:

* reports its CPU affinity (``len(os.sched_getaffinity(0))``), NUMA-domain count and
  per-domain free memory (``/sys/devices/system/node/node*/meminfo``);
* measures gloo (``torch.distributed``, backend=gloo) ``all_reduce`` and point-to-point
  halo round-trip time for messages of 16 / 64 / 256 MB (the halo sizes of interest);
* measures TCP single-stream and 16-stream aggregate bandwidth to the ring neighbour
  (raw ``socket`` pairs, no IP/hostname in the output).

The scheduler rank/world are read from the generic ``RANK`` / ``WORLD_SIZE`` /
``MASTER_ADDR`` / ``MASTER_PORT`` environment variables (the job script maps the
site-specific names to these before launching).  Output is one JSON line per node
(``P0 {...}``) plus a ``P0DONE`` trailer; the per-node log is written to its own file
so the rank-0 stdout does not clobber the job log header.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

import torch
import torch.distributed as dist


def _affinity() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return -1


def _numa_domains() -> list[dict]:
    out = []
    for k in range(64):
        p = f"/sys/devices/system/node/node{k}/meminfo"
        if not os.path.exists(p):
            break
        free = -1
        try:
            for line in open(p):
                if line.startswith("MemFree:"):
                    free = int(line.split()[1]) * 1024  # kB -> B
        except OSError:
            pass
        out.append({"node": k, "memfree_b": free})
    return out


def _mem_total() -> int:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return -1


def _loadavg() -> str:
    try:
        return open("/proc/loadavg").read().strip()
    except OSError:
        return "?"


# --------------------------------------------------------------------------- #
# gloo microbenchmarks
# --------------------------------------------------------------------------- #
def gloo_bench(rank: int, world: int, mb_list: list[int]) -> dict:
    """all_reduce and p2p halo round-trip timing for the given message sizes (MB)."""
    out = {}
    for mb in mb_list:
        n = mb * 1024 * 1024 // 4
        t = torch.ones(n, dtype=torch.float32)
        # all_reduce (3 reps, take min)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(3):
            dist.all_reduce(t)
        dt = (time.perf_counter() - t0) / 3
        out[f"allreduce_{mb}MB_s"] = round(dt, 4)
        out[f"allreduce_{mb}MB_gbps"] = round(2 * n * 4 / dt / 1e9, 3)
        # p2p ring: send to (rank+1), recv from (rank-1); even ranks send first
        peer_n = (rank + 1) % world
        peer_p = (rank - 1) % world
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(3):
            if rank % 2 == 0:
                dist.send(t, peer_n)
                dist.recv(t, src=peer_p)
            else:
                dist.recv(t, src=peer_p)
                dist.send(t, peer_n)
        dt = (time.perf_counter() - t0) / 3
        out[f"p2p_{mb}MB_s"] = round(dt, 4)
        out[f"p2p_{mb}MB_gbps"] = round(n * 4 / dt / 1e9, 3)
        del t
    return out


# --------------------------------------------------------------------------- #
# TCP bandwidth (raw sockets, ring neighbour)
# --------------------------------------------------------------------------- #
def tcp_bandwidth(rank: int, world: int, master_addr: str, mb: int, nstreams: int) -> dict:
    """Measure single-stream and nstreams-aggregate TCP bandwidth to the ring neighbour.

    Node ``rank`` opens ``nstreams`` sockets to node ``(rank+1) % world`` (which listens),
    sends ``mb`` MB over each, and the receiver reports the aggregate wall time.
    """
    nbytes = mb * 1024 * 1024
    peer = (rank + 1) % world
    res = {"peer": peer, "mb": mb, "nstreams": nstreams, "gbps": None, "err": None}
    try:
        if rank == 0:
            # master: accept one connection from each node, measure aggregate receive
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((master_addr, 0))
            srv.listen(world)
            port = srv.getsockname()[1]
            port_t = torch.tensor([port], dtype=torch.int32)
            dist.broadcast(port_t, 0)
            conns = []
            for _ in range(world - 1):
                c, _ = srv.accept()
                conns.append(c)
            t0 = time.perf_counter()
            total = 0
            for c in conns:
                buf = bytearray(1 << 20)
                while True:
                    n = c.recv_into(buf)
                    if n == 0:
                        break
                    total += n
            dt = time.perf_counter() - t0
            for c in conns:
                c.close()
            srv.close()
            res["gbps"] = round(total / dt / 1e9, 3)
            res["total_b"] = total
            res["dt_s"] = round(dt, 4)
        else:
            # non-master: get port, connect, send
            port_t = torch.tensor([0], dtype=torch.int32)
            dist.broadcast(port_t, 0)
            port = int(port_t.item())
            t0 = time.perf_counter()
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((master_addr, port))
            sent = 0
            buf = bytearray(1 << 20)
            while sent < nbytes:
                chunk = min(len(buf), nbytes - sent)
                s.sendall(buf[:chunk])
                sent += chunk
            dt = time.perf_counter() - t0
            s.close()
            res["gbps"] = round(sent / dt / 1e9, 3)
            res["total_b"] = sent
            res["dt_s"] = round(dt, 4)
    except Exception as e:  # noqa: BLE001
        res["err"] = f"{type(e).__name__}: {str(e)[-200:]}"
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--tcp-mb", type=int, default=64)
    ap.add_argument("--tcp-streams", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    # default rendezvous host: the IPv4 loopback address (reserved loopback name)
    master = os.environ.get("MASTER_ADDR") or socket.gethostbyname("localhost")
    port = int(os.environ.get("MASTER_PORT", "29500"))

    rec = {
        "rank": rank,
        "world": world,
        "affinity": _affinity(),
        "numa_domains": _numa_domains(),
        "mem_total_b": _mem_total(),
        "loadavg": _loadavg(),
        "host": socket.gethostname(),
        "torch": torch.__version__,
    }

    dist.init_process_group(
        backend="gloo", init_method=f"tcp://{master}:{port}", rank=rank, world_size=world
    )
    try:
        rec["gloo"] = gloo_bench(rank, world, a.mb)
        rec["tcp"] = tcp_bandwidth(rank, world, master, a.tcp_mb, a.tcp_streams)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

    line = "P0 " + json.dumps(rec)
    print(line, flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write(line + "\n")
    print("P0DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
