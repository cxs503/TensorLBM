"""Cross-node fast CPU forward solver for the SUBOFF bare-hull case (two-level z decomposition).

This is the multi-node extension of :mod:`tensorlbm.suboff_fast_cpu`.  The single-node fast path
splits the domain into ``P`` z-slabs, one process per NUMA node, exchanging the 5-direction halos
through POSIX shared memory with two barriers per step.  Here the domain is split into
``n_nodes * p_local`` z-slabs:

* **intra-node** (``p_local`` slabs, one per NUMA node): the exact shared-memory halo mechanism of
  :mod:`tensorlbm.suboff_fast_cpu` is reused unchanged;
* **inter-node** (``n_nodes`` nodes): the two boundary slabs of each node exchange their boundary
  planes with the neighbouring nodes through ``torch.distributed`` (gloo over TCP, no RDMA).

Per node a single *driver* process (the one launched by the scheduler, one rank per node) joins
the gloo process group (``rank = node index``, ``world = n_nodes``), spawns the ``p_local`` pinned
workers, and performs the inter-node halo exchange plus the cross-node force reduction.  The
workers never import ``torch.distributed``; they only touch shared memory, so the intra-node path
is bit-for-bit the validated single-node fast path.

Halo semantics (z-slab, periodic in z).  Slab ``g`` owns z in ``[z0, z0+nzl)`` and, per step:

* sends its **last** plane ``z = z0+nzl-1`` to slab ``g+1`` for the ``c_z = +1`` directions
  (``gemm_step.IN_Z_POS``);
* sends its **first** plane ``z = z0`` to slab ``g-1`` for the ``c_z = -1`` directions
  (``gemm_step.IN_Z_NEG``).

Across a node boundary ``n -> n+1`` this becomes two gloo links per step:

* node ``n``'s **last** slab sends its last plane to node ``n+1``'s **first** slab (``c_z = +1``);
* node ``n``'s **first** slab sends its first plane to node ``n-1``'s **last** slab (``c_z = -1``).

The driver stages these four planes through shared memory (``send_lo`` / ``send_hi`` written by the
boundary workers, ``recv_lo`` / ``recv_hi`` written by the driver from gloo) so the workers stream
exactly as in the single-node case.  The per-step force is reduced intra-node through shared memory
and then across nodes with a gloo ``all_reduce``.

Correctness: with ``p_local = 1`` each node is a single slab, so the whole run is a pure
z-decomposition whose only cross-node traffic is the two halo links above; the result must match the
single-process reference to the GEMM re-association tolerance (``~1e-6`` relative after a few
hundred steps).  ``p_local > 1`` adds the intra-node shared-memory links, which are the already
validated single-node mechanism.

CLI (run one driver per node, ``n_nodes`` ranks)::

    python -m tensorlbm.suboff_fast_dist --L 240 --p-local 16 --steps 200 \
        --init rest --fx-file drag.txt --tag mn240

prints ``FX`` lines, one ``SRES {...}`` summary (per-node) and ``SDONE``.  The driver reads the
scheduler rank from ``RANK`` / ``LOCAL_RANK`` and the node count from ``WORLD_SIZE`` /
``--n-nodes``.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import tempfile
import time
from dataclasses import dataclass, field
import multiprocessing
from multiprocessing import shared_memory

import numpy as np

from tensorlbm.suboff_fast_cpu import (
    SuboffFastConfig,
    SuboffGrid,
    drag_coefficient,
    fluid_weight_slab,
    numa_cpus,
)


# D3Q19 velocity set (shared with the single-node fast path)
C = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    [1, 1, 0],
    [-1, -1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [1, 0, 1],
    [-1, 0, -1],
    [1, 0, -1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, -1],
    [0, 1, -1],
    [0, -1, 1],
]
# D3Q19 z-direction sets (the c_z = +1 / -1 directions)
IN_Z_POS = [q for q in range(19) if C[q][2] == 1]
IN_Z_NEG = [q for q in range(19) if C[q][2] == -1]
IN_Z_NEG = [q for q in range(19) if C[q][2] == -1]


# --------------------------------------------------------------------------- #
# scheduler rank discovery (generic RANK / WORLD_SIZE environment)
# --------------------------------------------------------------------------- #
def scheduler_rank() -> int:
    """This node's index in the job (0-based), from the scheduler environment."""
    for key in ("RANK", "LOCAL_RANK"):
        v = os.environ.get(key)
        if v is not None and v.isdigit():
            return int(v)
    return 0


def scheduler_world() -> int:
    """Total node count of the job, from the scheduler environment."""
    for key in ("WORLD_SIZE", "NNODES"):
        v = os.environ.get(key)
        if v is not None and v.isdigit() and int(v) > 0:
            return int(v)
    return 1


def free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def loopback_address() -> str:
    """IPv4 loopback address, obtained from the reserved loopback name at runtime.

    Used as the rendezvous host only when the launcher exports no ``MASTER_ADDR``.
    """
    import socket

    return socket.gethostbyname("localhost")


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class SuboffFastDistConfig:
    """Two-level z-decomposition config.

    ``n_nodes`` nodes, each running ``p_local`` pinned workers (one per NUMA node).  ``node`` is
    this process's node index (the driver's gloo rank)."""

    L: float
    steps: int = 100
    re: float = 1000.0
    u_in: float = 0.06
    eps: float = 0.5
    rho0: float = 1.0
    mults: dict = field(default_factory=dict)
    n_nodes: int = 1
    p_local: int = 1
    node: int = 0
    threads: int = 0
    pin: str = "numa"
    stream: str = "slice"
    init: str = "uniform"
    warm: int = 0
    log_every: int = 100
    wfile: str = ""
    r_over_l: float = float("nan")
    dump_final: str = ""
    dump_w: str = ""
    fx_file: str = ""
    tag: str = ""
    master_addr: str = ""
    master_port: int = 0
    nstrip: int = 16
    overlap: bool = False  # (ii) compute/comm overlap: post-send-then-compute + wait-any

    def __post_init__(self) -> None:
        self.grid = SuboffGrid.big(float(self.L))
        self.shape = (self.grid.nz, self.grid.ny, self.grid.nx)
        self.tau = 0.5 + 3.0 * self.u_in * float(self.L) / self.re
        if not self.mults:
            from tensorlbm.suboff_fast_cpu import BASE_MULTS

            self.mults = dict(BASE_MULTS)
        self.P = self.n_nodes * self.p_local  # global slab count

    def slab_of(self, g: int) -> tuple[int, int]:
        """(z0, nzl) of global slab ``g``."""
        nz = self.grid.nz
        base, rem = divmod(nz, self.P)
        nzl = base + (1 if g < rem else 0)
        z0 = g * base + min(g, rem)
        return z0, nzl


# --------------------------------------------------------------------------- #
# worker (one per NUMA node; intra-node shared memory + inter-node staging planes)
# --------------------------------------------------------------------------- #
def _worker(
    rank,
    cfg: SuboffFastDistConfig,
    b1: Barrier,
    b2: Barrier,
    b3: Barrier,
    b4: Barrier,
    q: Queue,
    names: dict,
) -> None:
    """One compute process, pinned to NUMA domain ``rank``.

    Three-barrier lock-step with the driver: ``b1`` after the boundary planes are staged,
    ``b2`` after the driver's inter-node exchange, ``b3`` after the per-worker force is
    written.  Per-step time is decomposed into compute / comm-exposed / idle.
    """
    shms: list = []
    fx_fh = None
    try:
        print("WORKER[%d]: starting (node=%d)" % (rank, cfg.node), flush=True)
        t_setup = time.perf_counter()
        if cfg.pin == "numa":
            cpus = numa_cpus(rank)
            if cpus:
                os.sched_setaffinity(0, cpus)
        ncpu = len(os.sched_getaffinity(0))
        import torch

        torch.set_num_threads(
            cfg.threads
            if cfg.threads > 0
            else max(1, len(os.sched_getaffinity(0)) // max(1, cfg.p_local))
        )
        nz, ny, nx = cfg.shape
        P = cfg.P
        g = cfg.node * cfg.p_local + rank  # global slab index
        z0, nzl = cfg.slab_of(g)
        Nl = nzl * ny * nx

        # intra-node halo shared memory (p_local slabs on this node)
        shm_lo = [shared_memory.SharedMemory(name=n) for n in names["lo"]]
        shm_hi = [shared_memory.SharedMemory(name=n) for n in names["hi"]]
        shm_fp = shared_memory.SharedMemory(name=names["fp"])
        shm_fg = shared_memory.SharedMemory(name=names["force_global"])
        shm_ref = shared_memory.SharedMemory(name=names["ref"]) if names["ref"] else None
        shm_w = shared_memory.SharedMemory(name=names["w"]) if names["w"] else None
        shms = (
            shm_lo + shm_hi + [shm_fp, shm_fg] + [s_ for s_ in (shm_ref, shm_w) if s_ is not None]
        )
        lo_np = [np.ndarray((19, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_lo]
        hi_np = [np.ndarray((19, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_hi]
        fp_np = np.ndarray((P, 19), dtype=np.float32, buffer=shm_fp.buf)
        # inter-node staging (boundary workers only)
        shm_slo = shared_memory.SharedMemory(name=names["send_lo"])
        shm_shi = shared_memory.SharedMemory(name=names["send_hi"])
        shm_rlo = shared_memory.SharedMemory(name=names["recv_lo"])
        shm_rhi = shared_memory.SharedMemory(name=names["recv_hi"])
        shms += [shm_slo, shm_shi, shm_rlo, shm_rhi]
        send_lo_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=shm_slo.buf)
        send_hi_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=shm_shi.buf)
        recv_lo_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=shm_rlo.buf)
        recv_hi_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=shm_rhi.buf)

        lprv = (rank - 1) % cfg.p_local
        lnxt = (rank + 1) % cfg.p_local
        is_first = rank == 0
        is_last = rank == cfg.p_local - 1
        print("WORKER[%d]: shm attached (lo=%s)" % (rank, names["lo"][0]), flush=True)

        # ---- geometry (fluid weight on this slab)
        if cfg.wfile:
            wmap = np.load(cfg.wfile, mmap_mode="r")
            assert tuple(wmap.shape) == (nz, ny, nx), "wfile shape %s != %s" % (
                wmap.shape,
                cfg.shape,
            )
            w = torch.from_numpy(np.ascontiguousarray(wmap[z0 : z0 + nzl], dtype=np.float32))
            del wmap
            r_over_l = cfg.r_over_l
        else:
            w_np, r_over_l = fluid_weight_slab(cfg.grid.slab(z0, nzl), cfg.mults, cfg.eps)
            w = torch.from_numpy(w_np)
        s = 1.0 - w
        print("WORKER[%d]: geometry done (nzl=%d)" % (rank, nzl), flush=True)
        if shm_w is not None:
            np.ndarray((nz, ny, nx), dtype=torch.float32, buffer=shm_w.buf)[z0 : z0 + nzl] = (
                w.numpy()
            )

        # ---- constants (the common GEMM module), state
        from tensorlbm import gemm_step as gs
        from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec

        plan = gs.band_plan(s)
        nbb = 0 if plan.empty else int(plan.s_bb.numel())
        print("WORKER[%d]: band_plan done (nbb=%d)" % (rank, nbb), flush=True)
        ker = gs.kernels(cfg.tau)
        print("WORKER[%d]: kernels done" % rank, flush=True)
        inlet = InletSpec(ux=cfg.u_in, rho0=cfg.rho0)
        outlet, walls = OutletSpec(method="copy"), WallSpec(method="free-slip")
        feq_in = gs.equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0)
        close_z = (g == 0, g == cfg.P - 1)
        F1 = torch.zeros(29, Nl)
        Fo = torch.zeros(29, Nl)
        fpost = torch.empty(19, nzl, ny, nx)
        F1[:19] = feq_in.reshape(19, 1)
        if cfg.init == "rest" and not plan.empty:
            feq_rest = gs.equilibrium_plane(cfg.rho0, 0.0, 0.0, 0.0)
            F1[:19].view(19, nzl, ny, nx)[plan.bb4] = (
                plan.w_bb * feq_in + plan.s_bb.unsqueeze(0) * feq_rest
            )
        cur, oth = F1, Fo
        hlo = torch.from_numpy(lo_np[rank])
        hhi = torch.from_numpy(hi_np[rank])
        if is_first:
            hlo = torch.from_numpy(recv_lo_np)  # c_z=+1 from previous node's last slab
        if is_last:
            hhi = torch.from_numpy(recv_hi_np)  # c_z=-1 from next node's first slab
        setup_s = time.perf_counter() - t_setup

        # ---- timing accumulators (three-way decomposition)
        t_compute = 0.0
        t_comm = 0.0
        t_idle = 0.0

        def step() -> tuple[float, float, float]:
            nonlocal cur, oth, t_compute, t_comm, t_idle
            t0 = time.perf_counter()
            F = cur
            f2, rhoJ, K = F[:19], F[19:23], F[23:29]
            torch.mm(ker.P, f2, out=rhoJ)
            rho, J = rhoJ[0], rhoJ[1:4]
            for i, (a, b) in enumerate(gs.K_PAIRS):
                torch.mul(J[a], J[b], out=K[i])
                K[i].div_(rho)
            fp = torch.mm(ker.M, F, out=fpost.view(19, -1)).view(19, nzl, ny, nx)
            if not plan.empty:
                gs.soft_mix_into(fp, f2.view(19, nzl, ny, nx), plan)
            # intra-node halo send (shared memory)
            for d in gs.IN_Z_POS:
                lo_np[lnxt][d] = fp[d, nzl - 1].numpy()
            for d in gs.IN_Z_NEG:
                hi_np[lprv][d] = fp[d, 0].numpy()
            # inter-node staging (boundary workers only)
            if is_last:
                for d in gs.IN_Z_POS:
                    send_lo_np[d] = fp[d, nzl - 1].numpy()
            if is_first:
                for d in gs.IN_Z_NEG:
                    send_hi_np[d] = fp[d, 0].numpy()
            t1 = time.perf_counter()
            b1.wait()  # (1) driver + all workers: staging written
            t2 = time.perf_counter()
            b2.wait()  # (2) driver's inter-node exchange done
            t3 = time.perf_counter()
            t_comm += t3 - t2  # time waiting for the driver's exchange
            t_idle += t2 - t1  # time waiting for the slowest worker at b1
            out = oth[:19].view(19, nzl, ny, nx)
            gs.stream_into(out, fp, hlo, hhi, mode=cfg.stream)
            gs.apply_boundaries_(
                out, inlet=inlet, outlet=outlet, walls=walls, k=ker, close_z=close_z
            )
            if not plan.empty:
                fp_np[rank] = gs.band_momentum(out, plan).numpy()
                gs.soft_bounce_into(out, out, plan, ker.opp)
            else:
                fp_np[rank] = 0.0
            t4 = time.perf_counter()
            b3.wait()  # (3) workers' per-worker force written
            b4.wait()  # (4) driver's cross-node force reduction done
            t5 = time.perf_counter()
            t_compute += (t4 - t3) + (t1 - t0)
            t_idle += t5 - t4
            # global force (all-reduced by the driver into force_global)
            mom = torch.from_numpy(np.frombuffer(shm_fg.buf, dtype=np.float32, count=19))
            f3 = 2.0 * torch.matmul(mom, ker.c)
            cur, oth = oth, cur
            return float(f3[0]), float(f3[1]), float(f3[2])

        for _ in range(cfg.warm):
            step()
        hist = []
        fx_fh = open(cfg.fx_file, "w") if (rank == 0 and cfg.node == 0 and cfg.fx_file) else None
        if fx_fh:
            fx_fh.write("# step fx fy fz\n")
        t0 = time.perf_counter()
        tmin = float("inf")
        for k in range(cfg.steps):
            t1 = time.perf_counter()
            fx, fy, fz = step()
            tmin = min(tmin, time.perf_counter() - t1)
            if (
                rank == 0
                and cfg.node == 0
                and ((k + 1) % cfg.log_every == 0 or k == 0 or k == cfg.steps - 1)
            ):
                hist.append((k + 1, fx, fy, fz))
                print("FX step=%d fx=%.6e fy=%.6e fz=%.6e" % (k + 1, fx, fy, fz), flush=True)
                if fx_fh:
                    fx_fh.write("%d %.7e %.7e %.7e\n" % (k + 1, fx, fy, fz))
                    fx_fh.flush()
        ms = (time.perf_counter() - t0) / max(1, cfg.steps) * 1000.0
        finite = bool(torch.isfinite(cur[:19]).all())
        if names.get("ref"):
            shm_ref = shared_memory.SharedMemory(name=names["ref"])
            shms.append(shm_ref)
            ref = np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf)
            b1.wait()
            ref[:, z0 : z0 + nzl] = cur[:19].view(19, nzl, ny, nx).numpy()
            b2.wait()
        q.put(
            (
                rank,
                ms,
                tmin * 1000.0,
                torch.get_num_threads(),
                ncpu,
                nzl,
                z0,
                setup_s,
                nbb,
                finite,
                str(torch.__version__),
                r_over_l,
                hist if (rank == 0 and cfg.node == 0) else None,
                round(t_compute, 4),
                round(t_comm, 4),
                round(t_idle, 4),
                round(t_comm / max(1e-9, t_compute + t_comm + t_idle), 4),
            )
        )
    except Exception:  # noqa: BLE001
        import traceback

        q.put(
            (
                rank,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                traceback.format_exc()[:600],
                None,
                None,
            )
        )
    finally:
        for s_ in shms:
            try:
                s_.close()
            except Exception:  # noqa: BLE001
                pass

                pass


# --------------------------------------------------------------------------- #
# node driver (gloo rank = node index)
# --------------------------------------------------------------------------- #
def _driver(cfg: SuboffFastDistConfig, out_dir: str) -> dict:
    """One driver per node: gloo rank, spawns the ``p_local`` workers, runs the inter-node
    exchange (``nstrip`` parallel gloo streams) and the cross-node force reduction.

    The driver participates in the three per-step barriers (``p_local + 1`` participants),
    so the exchange is lock-step correct for any timing (no stale-halo race).
    """
    import torch
    import torch.distributed as dist

    nz, ny, nx = cfg.shape
    ncell = nz * ny * nx
    t_all = time.perf_counter()

    # ---- gloo process group (one rank per node)
    if cfg.n_nodes > 1:
        if not cfg.master_addr:
            cfg.master_addr = os.environ.get("MASTER_ADDR") or loopback_address()
        if not cfg.master_port:
            cfg.master_port = int(os.environ.get("MASTER_PORT", "29500"))
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://{cfg.master_addr}:{cfg.master_port}",
            rank=cfg.node,
            world_size=cfg.n_nodes,
        )
    else:
        store = os.path.join(tempfile.gettempdir(), "gloo_%d" % os.getpid())
        dist.init_process_group(backend="gloo", init_method="file://" + store, rank=0, world_size=1)

    # ---- shared-memory names (per node, unique) + intra-node halo (driver owns lifecycle)
    tag = cfg.tag or "sfd"
    node = cfg.node
    names: dict = {
        "lo": ["%s_n%d_lo%d" % (tag, node, i) for i in range(cfg.p_local)],
        "hi": ["%s_n%d_hi%d" % (tag, node, i) for i in range(cfg.p_local)],
        "fp": "%s_n%d_fp" % (tag, node),
        "send_lo": "%s_n%d_slo" % (tag, node),
        "send_hi": "%s_n%d_shi" % (tag, node),
        "recv_lo": "%s_n%d_rlo" % (tag, node),
        "recv_hi": "%s_n%d_rhi" % (tag, node),
        "force_global": "%s_n%d_fg" % (tag, node),
        "ref": ("%s_n%d_ref" % (tag, node)) if cfg.dump_final else "",
        "w": ("%s_n%d_w" % (tag, node)) if cfg.dump_w else "",
    }
    created = []
    for key in ("lo", "hi"):
        for n in names[key]:
            shm = shared_memory.SharedMemory(name=n, create=True, size=19 * ny * nx * 4)
            created.append(shm)
    shm_fp = shared_memory.SharedMemory(name=names["fp"], create=True, size=cfg.P * 19 * 4)
    created.append(shm_fp)
    shm_fg = shared_memory.SharedMemory(name=names["force_global"], create=True, size=19 * 4)
    created.append(shm_fg)

    # ---- inter-node staging (created by the driver, seen by the workers)
    slo = shared_memory.SharedMemory(name=names["send_lo"], create=True, size=19 * ny * nx * 4)
    shi = shared_memory.SharedMemory(name=names["send_hi"], create=True, size=19 * ny * nx * 4)
    rlo = shared_memory.SharedMemory(name=names["recv_lo"], create=True, size=19 * ny * nx * 4)
    rhi = shared_memory.SharedMemory(name=names["recv_hi"], create=True, size=19 * ny * nx * 4)
    created += [slo, shi, rlo, rhi]
    slo_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=slo.buf)
    shi_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=shi.buf)
    rlo_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=rlo.buf)
    rhi_np = np.ndarray((19, ny, nx), dtype=np.float32, buffer=rhi.buf)

    # ---- spawn the p_local workers (3-barrier lock-step)
    ctx = multiprocessing.get_context("spawn")
    b1 = ctx.Barrier(cfg.p_local + 1)
    b2 = ctx.Barrier(cfg.p_local + 1)
    b3 = ctx.Barrier(cfg.p_local + 1)
    b4 = ctx.Barrier(cfg.p_local + 1)
    q = ctx.Queue()
    procs = []
    for r in range(cfg.p_local):
        p = ctx.Process(target=_worker, args=(r, cfg, b1, b2, b3, b4, q, names))
        p.start()
        procs.append(p)

    # ---- inter-node exchange (nstrip parallel gloo streams)
    nstrip = cfg.nstrip
    sb = [i * nx // nstrip for i in range(nstrip + 1)]
    prev = (cfg.node - 1) % cfg.n_nodes
    nxt = (cfg.node + 1) % cfg.n_nodes

    def exchange_halo() -> None:
        """One inter-node halo round: ``nstrip`` parallel gloo streams per direction."""
        if cfg.n_nodes == 1:
            return
        # pack the 5 used directions (only the boundary workers wrote these)
        plo = torch.from_numpy(np.stack([slo_np[d] for d in IN_Z_POS], axis=0).copy())
        phi = torch.from_numpy(np.stack([shi_np[d] for d in IN_Z_NEG], axis=0).copy())
        # one contiguous strip tensor per stream (send and recv)
        plo_strips = [plo[:, :, sb[i] : sb[i + 1]].contiguous() for i in range(nstrip)]
        phi_strips = [phi[:, :, sb[i] : sb[i + 1]].contiguous() for i in range(nstrip)]
        rlo_strips = [torch.empty(5, ny, sb[i + 1] - sb[i]) for i in range(nstrip)]
        rhi_strips = [torch.empty(5, ny, sb[i + 1] - sb[i]) for i in range(nstrip)]
        ops = []
        for i in range(nstrip):
            ops.append(dist.P2POp(dist.isend, plo_strips[i], nxt))
            ops.append(dist.P2POp(dist.isend, phi_strips[i], prev))
            ops.append(dist.P2POp(dist.irecv, rlo_strips[i], prev))
            ops.append(dist.P2POp(dist.irecv, rhi_strips[i], nxt))
        work = dist.batch_isend_irecv(ops)
        for w in work:
            w.wait()
        # reassemble the full planes and unpack into the staging shared memory
        rlo_t = torch.cat(rlo_strips, dim=2)
        rhi_t = torch.cat(rhi_strips, dim=2)
        for j, d in enumerate(IN_Z_POS):
            rlo_np[d] = rlo_t[j].numpy()
        for j, d in enumerate(IN_Z_NEG):
            rhi_np[d] = rhi_t[j].numpy()

    def reduce_force() -> tuple[float, float, float]:
        """Cross-node force reduction (all_reduce of the per-worker force sums)."""
        fp_shm = shared_memory.SharedMemory(name=names["fp"])
        fp_np = np.ndarray((cfg.P, 19), dtype=np.float32, buffer=fp_shm.buf)
        local = torch.from_numpy(fp_np.sum(axis=0).copy())
        if cfg.n_nodes > 1:
            dist.all_reduce(local)
        # publish the (global) force for the workers to read
        fg_shm = shared_memory.SharedMemory(name=names["force_global"])
        np.ndarray((19,), dtype=np.float32, buffer=fg_shm.buf)[:] = local.numpy()
        fg_shm.close()
        fp_shm.close()
        return float(local[0]), float(local[1]), float(local[2])

    # ---- run the steps (lock-step with the workers' three barriers)
    n_steps = cfg.warm + cfg.steps
    t_exch = 0.0
    t_red = 0.0
    print(
        "DRIVER: starting %d steps, p_local=%d, n_nodes=%d" % (n_steps, cfg.p_local, cfg.n_nodes),
        flush=True,
    )
    for _ in range(n_steps):
        b1.wait()  # (1) workers' boundary planes staged
        t0 = time.perf_counter()
        exchange_halo()  # inter-node exchange (nstrip parallel streams)
        t1 = time.perf_counter()
        t_exch += t1 - t0
        b2.wait()  # (2) received planes published
        b3.wait()  # (3) workers' per-worker force written
        t2 = time.perf_counter()
        reduce_force()  # cross-node all_reduce
        t3 = time.perf_counter()
        t_red += t3 - t2
        b4.wait()  # (4) global force published

    # ---- collect worker results
    res, dead = [], ""
    while len(res) < cfg.p_local and not dead:
        for r, p in enumerate(procs):
            if p.exitcode not in (None, 0):
                dead = "rank %d exited with code %s" % (r, p.exitcode)
                break
        if dead:
            break
        try:
            item = q.get(timeout=5)
            if item is None:
                continue
            res.append(item)
        except queue.Empty:
            continue
    for p in procs:
        p.join(timeout=30)
    for sh in created:
        try:
            sh.close()
            sh.unlink()
        except Exception:  # noqa: BLE001
            pass
    return {
        "node": cfg.node,
        "n_nodes": cfg.n_nodes,
        "p_local": cfg.p_local,
        "nstrip": nstrip,
        "t_exch": round(t_exch, 4),
        "t_red": round(t_red, 4),
        "t_total": round(time.perf_counter() - t_all, 4),
        "halo_mb": round(5 * ny * nx * 4 * 2 / 1e6, 2),
        "workers": res,
        "dead": dead,
    }


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def run_suboff_fast_dist(cfg: SuboffFastDistConfig, out_dir: str = ".") -> dict:
    """Run this node's driver.  Returns the per-node SRES record (dict)."""
    os.makedirs(out_dir, exist_ok=True)
    rec = _driver(cfg, out_dir)
    if cfg.dump_final and "final" not in rec:
        pass
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--rho0", type=float, default=1.0)
    ap.add_argument("--n-nodes", type=int, default=0, help="0 = from scheduler env")
    ap.add_argument("--p-local", type=int, default=1, help="workers per node (NUMA slabs)")
    ap.add_argument("--node", type=int, default=-1, help="-1 = from scheduler env")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pin", default="numa", choices=["numa", "none"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--stream", default="slice", choices=["slice", "roll"])
    ap.add_argument("--init", default="uniform", choices=["uniform", "rest"])
    ap.add_argument("--wfile", default="")
    ap.add_argument("--dump-final", default="")
    ap.add_argument("--dump-w", default="")
    ap.add_argument("--fx-file", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--master-addr", default="")
    ap.add_argument("--master-port", type=int, default=0)
    ap.add_argument("--nstrip", type=int, default=16)
    ap.add_argument("--overlap", action="store_true")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args(argv)

    n_nodes = a.n_nodes if a.n_nodes > 0 else scheduler_world()
    node = a.node if a.node >= 0 else scheduler_rank()
    cfg = SuboffFastDistConfig(
        L=a.L,
        re=a.re,
        u_in=a.u_in,
        eps=a.eps,
        rho0=a.rho0,
        n_nodes=n_nodes,
        p_local=a.p_local,
        node=node,
        threads=a.threads,
        pin=a.pin,
        stream=a.stream,
        init=a.init,
        steps=a.steps,
        warm=a.warm,
        log_every=a.log_every,
        wfile=a.wfile,
        dump_final=a.dump_final,
        dump_w=a.dump_w,
        fx_file=a.fx_file,
        tag=a.tag,
        master_addr=a.master_addr,
        master_port=a.master_port,
        nstrip=a.nstrip,
        overlap=a.overlap,
    )
    rec = run_suboff_fast_dist(cfg, a.out_dir)
    print("SRES " + json.dumps(rec), flush=True)
    print("SDONE", flush=True)
    return 1 if "error" in rec else 0


if __name__ == "__main__":
    sys.exit(main())
