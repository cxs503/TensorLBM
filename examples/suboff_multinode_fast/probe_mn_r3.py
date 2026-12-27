"""Inter-node micro-benchmark for the SUBOFF multi-node fast path (MN-R3).

Two ranks (one per node) measure what the halo exchange of the full-node path can actually get:

* gloo point-to-point bandwidth, one message per iteration (``--sizes`` in MB);
* gloo with ``K`` messages per iteration posted together (what the solver does: one message per
  lattice direction with ``c_z != 0``);
* gloo with ``K`` sub-groups (one gloo worker thread each) and one message per group;
* raw TCP, one stream and ``N`` threaded streams;
* raw TCP over the loopback interface (the ceiling of the intra-node halo links);
* optionally (``--ifaces``) the same gloo point-to-point number with the rendezvous socket bound
  to each candidate interface, to separate "slow network" from "slow default route".

The interface names are never printed: candidates are labelled ``if#k`` (index into the sorted
list of non-loopback interfaces that are up and carry an IPv4 address) and the mapping is written
to ``<out>/ifmap.json`` for the operator.  Host identity is reported as a salted hash.

Environment: ``RANK``, ``WORLD_SIZE`` (2), ``MASTER_ADDR``, ``MASTER_PORT`` (generic launcher
variables).  Output: one ``PROBE {...}`` JSON line per rank.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import threading
import time

import torch
import torch.distributed as dist


def host_id() -> str:
    return hashlib.md5(
        (socket.gethostname() + os.environ.get("MASTER_PORT", "0")).encode()
    ).hexdigest()[:8]


def my_ip_towards(peer: str) -> str:
    """Local IPv4 address on the route to ``peer`` (a UDP connect does not send anything)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((peer, 1))
        return s.getsockname()[0]
    finally:
        s.close()


def cand_ifaces() -> list[str]:
    out = []
    for n in sorted(os.listdir("/sys/class/net")):
        if n == "lo":
            continue
        try:
            with open("/sys/class/net/%s/operstate" % n) as fh:
                if fh.read().strip() != "up":
                    continue
        except OSError:
            continue
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind((n, 0))
            s.close()
        except OSError:
            continue
        out.append(n)
    return out


def gloo_one(nbytes: int, iters: int, tag: int) -> float:
    """Blocking single-message bandwidth rank0 -> rank1 in GB/s."""
    buf = torch.empty(max(1, nbytes // 4), dtype=torch.float32)
    for _ in range(3):
        if dist.get_rank() == 0:
            dist.send(buf, dst=1, tag=tag)
        else:
            dist.recv(buf, src=0, tag=tag)
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        if dist.get_rank() == 0:
            dist.send(buf, dst=1, tag=tag)
        else:
            dist.recv(buf, src=0, tag=tag)
    dist.barrier()
    dt = time.perf_counter() - t0
    return iters * nbytes / dt / 1e9


def gloo_multi(nbytes: int, k: int, iters: int, groups: list) -> float:
    """``k`` messages of ``nbytes/k`` each, one per group (a group has its own worker thread)."""
    per = max(4, nbytes // k)
    bufs = [torch.empty(per // 4, dtype=torch.float32) for _ in range(k)]

    def once() -> None:
        works = []
        for i, b in enumerate(bufs):
            if dist.get_rank() == 0:
                works.append(dist.isend(b, dst=1, group=groups[i % len(groups)]))
            else:
                works.append(dist.irecv(b, src=0, group=groups[i % len(groups)]))
        for w in works:
            w.wait()

    for _ in range(3):
        once()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        once()
    dist.barrier()
    dt = time.perf_counter() - t0
    return iters * per * k / dt / 1e9


def _send_all(sock: socket.socket, per: int) -> None:
    sock.sendall(b"\x01" * per)


def _recv_all(sock: socket.socket, per: int) -> None:
    got = 0
    while got < per:
        b = sock.recv(min(1 << 20, per - got))
        if not b:
            break
        got += len(b)


def _exchange(socks: list, per: int, server: bool, iters: int) -> float:
    fn = _recv_all if server else _send_all

    def once() -> None:
        ts = [threading.Thread(target=fn, args=(s, per)) for s in socks]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    for _ in range(2):
        once()
    t0 = time.perf_counter()
    for _ in range(iters):
        once()
    dt = time.perf_counter() - t0
    for s in socks:
        try:
            s.close()
        except OSError:
            pass
    return iters * per * len(socks) / dt / 1e9


def tcp_peer(peer_ip: str, nbytes: int, nstream: int, iters: int, server: bool) -> float:
    """Raw TCP to the peer rank: ``nstream`` connections, ``nbytes`` per iteration."""
    per = nbytes // nstream
    srv = None
    port = 0
    if server:
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", 0))
        srv.listen(64)
        srv.settimeout(60.0)
        port = srv.getsockname()[1]
    meta = [None, None]
    dist.all_gather_object(meta, {"port": port})
    port = meta[1]["port"]
    if server:
        socks = [srv.accept()[0] for _ in range(nstream)]
        srv.close()
    else:
        socks = []
        for _ in range(nstream):
            c = socket.socket()
            c.settimeout(30.0)
            c.connect((peer_ip, port))
            c.settimeout(None)
            socks.append(c)
    return _exchange(socks, per, server, iters)


def tcp_local(nbytes: int, nstream: int, iters: int) -> float:
    """Loopback reference: server and client threads inside this process."""
    per = nbytes // nstream
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    port = srv.getsockname()[1]
    accepted: list = []

    def accept_all() -> None:
        for _ in range(nstream):
            accepted.append(srv.accept()[0])

    ta = threading.Thread(target=accept_all)
    ta.start()
    clients = []
    for _ in range(nstream):
        c = socket.socket()
        c.connect(("127.0.0.1", port))
        clients.append(c)
    ta.join()
    srv.close()
    t0 = time.perf_counter()
    for _ in range(iters):
        ts = [threading.Thread(target=_recv_all, args=(s, per)) for s in accepted]
        ts += [threading.Thread(target=_send_all, args=(s, per)) for s in clients]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    dt = time.perf_counter() - t0
    for s in accepted + clients:
        try:
            s.close()
        except OSError:
            pass
    return iters * per * nstream / dt / 1e9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sizes", type=float, nargs="+", default=[1.0, 4.0, 19.3, 64.0])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--streams", type=int, default=5)
    ap.add_argument("--tcp-streams", type=int, nargs="+", default=[1, 5, 16])
    ap.add_argument(
        "--iface-list",
        default="",
        help="comma separated interface names to re-bind the rendezvous socket to (opt-in)",
    )
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    addr = os.environ.get("MASTER_ADDR") or "127.0.0.1"
    port = int(os.environ.get("MASTER_PORT", "29500"))
    world = int(os.environ.get("WORLD_SIZE", "2"))
    rank_env = os.environ.get("RANK")
    if rank_env is not None and rank_env.isdigit():
        rank = int(rank_env)
    else:
        # launcher-agnostic fallback: the process on the rendezvous host is rank 0
        try:
            master_ip = socket.gethostbyname(addr)
        except OSError:
            master_ip = addr
        rank = 0 if my_ip_towards(addr) == master_ip else 1
    rec: dict = {
        "rank": rank,
        "world": world,
        "host_id": host_id(),
        "env_rank": os.environ.get("RANK"),
        "env_local_rank": os.environ.get("LOCAL_RANK"),
        "env_world": os.environ.get("WORLD_SIZE"),
        "ifname_env": os.environ.get("GLOO_SOCKET_IFNAME", ""),
        "affinity": len(os.sched_getaffinity(0)),
        "torch": str(torch.__version__),
    }
    dist.init_process_group(
        backend="gloo", init_method="tcp://%s:%d" % (addr, port), rank=rank, world_size=world
    )
    if world != 2:
        print("PROBE " + json.dumps(dict(rec, error="probe needs exactly 2 ranks")))
        return 1
    ifaces = cand_ifaces()
    rec["n_ifaces"] = len(ifaces)
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "ifmap.json"), "w") as fh:
            json.dump({"ifaces": ifaces}, fh)

    # ---- latency (4 KB round trip)
    small = torch.zeros(1024, dtype=torch.float32)
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(200):
        if rank == 0:
            dist.send(small, dst=1, tag=900)
            dist.recv(small, src=1, tag=901)
        else:
            dist.recv(small, src=0, tag=900)
            dist.send(small, dst=0, tag=901)
    rec["latency_us"] = round((time.perf_counter() - t0) / 200 * 1e6, 2)

    # ---- single message
    rec["gloo_1msg_gbps"] = {}
    for mb in a.sizes:
        n = int(mb * 1e6) // 4 * 4
        rec["gloo_1msg_gbps"]["%.1f" % mb] = round(gloo_one(n, a.iters, 10), 4)

    # ---- k messages in the default group (what the solver posts today)
    groups = [dist.group.WORLD]
    rec["gloo_%dmsg_gbps" % a.streams] = {}
    for mb in a.sizes:
        n = int(mb * 1e6) // 4 * 4
        rec["gloo_%dmsg_gbps" % a.streams]["%.1f" % mb] = round(
            gloo_multi(n, a.streams, a.iters, groups), 4
        )

    # ---- k messages in k sub-groups (one worker thread each)
    kgroups = [dist.new_group(ranks=[0, 1]) for _ in range(a.streams)]
    rec["gloo_%dgrp_gbps" % a.streams] = {}
    for mb in a.sizes:
        n = int(mb * 1e6) // 4 * 4
        rec["gloo_%dgrp_gbps" % a.streams]["%.1f" % mb] = round(
            gloo_multi(n, a.streams, a.iters, kgroups), 4
        )

    # ---- raw TCP (inter-node) and loopback
    meta = [None, None]
    dist.all_gather_object(meta, {"ip": my_ip_towards(addr)})
    peer_ip = meta[1]["ip"] if rank == 0 else meta[0]["ip"]
    rec["tcp_gbps"] = {}
    rec["tcp_loopback_gbps"] = {}
    for ns in a.tcp_streams:
        try:
            rec["tcp_gbps"]["%d" % ns] = round(
                tcp_peer(peer_ip, int(19.3e6), ns, max(2, a.iters // 2), rank == 1), 4
            )
        except Exception as exc:  # noqa: BLE001
            rec["tcp_gbps"]["%d" % ns] = "FAILED %s" % type(exc).__name__
        try:
            rec["tcp_loopback_gbps"]["%d" % ns] = round(
                tcp_local(int(19.3e6), ns, max(2, a.iters // 2)), 4
            )
        except Exception as exc:  # noqa: BLE001
            rec["tcp_loopback_gbps"]["%d" % ns] = "FAILED %s" % type(exc).__name__

    # ---- per-interface gloo bandwidth (re-initialise the group with the socket bound)
    if a.iface_list:
        ifaces = [n for n in a.iface_list.split(",") if n]
        rec["iface_gloo_gbps"] = {}
        base = int(os.environ.get("MASTER_PORT", "29500"))
        for i, name in enumerate(ifaces):
            dist.barrier()
            dist.destroy_process_group()
            os.environ["GLOO_SOCKET_IFNAME"] = name
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://%s:%d" % (addr, base),
                rank=rank,
                world_size=world,
            )
            rec["iface_gloo_gbps"]["if#%d" % i] = round(
                gloo_one(int(19.3e6) // 4 * 4, max(2, a.iters // 2), 20), 4
            )
        del os.environ["GLOO_SOCKET_IFNAME"]

    print("PROBE " + json.dumps(rec), flush=True)
    with open(os.path.join(a.out, "probe_rank%d.json" % rank), "w") as fh:
        json.dump(rec, fh, indent=1)
    print("PROBEDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
