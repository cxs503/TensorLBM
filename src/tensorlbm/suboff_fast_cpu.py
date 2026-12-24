"""Fast CPU forward solver for the SUBOFF bare-hull soft-geometry case of :mod:`tensorlbm.autograd_path`.

The production chain (``differentiable_step(..., soft=SuboffAdGeometry(fixed_weight))`` +
``obstacle_force(probe, 1 - w)``) is reproduced step by step:

    BGK collision (all cells) -> soft NoDynamics mix ``w f_col + (1-w) f`` -> pull streaming
    -> free-slip lateral walls (y = 0, y = ny-1, z = 0, z = nz-1) -> equilibrium inlet (x = 0)
    -> copy outlet (x = nx-1, c_x = -1 populations) -> probe -> soft bounce-back ``w p + (1-w) p[opp]``,
    force on the probe ``F = 2 sum_x s(x) sum_q c_q f_q(x)``, ``s = 1 - w``.

What makes it fast (the eager chain moves ~3.4 kB/cell/step; this form ~0.6 kB/cell/step):

* collision as two small GEMMs — ``[rho, J] = P(4x19) @ f``, ``K_ij = J_i J_j / rho``,
  ``f_col = M(19x29) @ [f; rho; J; K]`` — with every tensor written in place;
* the soft operators (mix, bounce-back, force) only visit the bounding box of the band ``w < 1``;
* streaming by slice copies (no per-direction allocation);
* z-slab domain decomposition, one process per NUMA node (spawned workers pin their node with
  ``sched_setaffinity`` before torch is imported), 5-direction halos through POSIX shared memory,
  two barriers per step, and the per-step force reduced across ranks.  The periodic wrap at the
  slab faces is exchanged through the halos, so the global field is the single-process field (which
  the z free-slip closures then overwrite, exactly as in production).

The fluid weight of a slab is the production SDF -> sigmoid mapping evaluated on the slab's grid
object (``cz`` shifted by the slab offset), which is bit-for-bit the slab of the full-grid weight.

Differences to the eager chain are pure floating-point re-association (GEMM summation order):
~1e-7 relative after one step, ~1e-6 after 100 steps, force ~1e-6 relative; the process count P
does not change the result.

CLI (``python -m tensorlbm.suboff_fast_cpu --L 120 --P 16 --steps 20000 --fx-file drag.txt``)
prints ``FX step=... fx=... fy=... fz=...`` lines, one ``SRES {...}`` summary and ``SDONE``;
``--fx-file`` receives every logged row as it is printed (a killed run keeps its partial history).
Run ``python -m tensorlbm.suboff_fast_cpu -h`` for the grid/physics knobs.  Grid:
``nx = 6L, ny = nz = 2.1L`` (hull centred at ``cx = 2L``), ``tau = 0.5 + 3 u_in L / Re``.

Initial field: ``--init uniform`` (default) is the production field, the free-stream equilibrium
everywhere.  It leaves that equilibrium frozen inside the hull, where every node bounces back
every step (``w = 0``), so the interior probe momentum flips sign each step: the force shows a
period-2 transient whose decay time grows steeply with the hull size in cells (gone within
~4000 steps at L = 60, still 200x the physical drag after 20000 steps at L = 120).  ``--init rest``
starts the solid interior at rest (``w feq(u_in) + (1-w) feq(0)``) and removes the transient;
the two converge to the same drag once the transient has died.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import queue
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import shared_memory

import numpy as np

# D3Q19 in the tensorlbm.d3q19.C order: (cx, cy, cz)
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
W = [1.0 / 3.0] + [1.0 / 18.0] * 6 + [1.0 / 36.0] * 12
_CL = [list(c) for c in C]
OPP = [_CL.index([-c[0], -c[1], -c[2]]) for c in C]
FLIP_Y = [_CL.index([c[0], -c[1], c[2]]) for c in C]
FLIP_Z = [_CL.index([c[0], c[1], -c[2]]) for c in C]
SHIFTS = [(c[2], c[1], c[0]) for c in C]  # pull shifts (sz, sy, sx) on a (nz, ny, nx) plane
IN_Y_POS = [q for q in range(19) if C[q][1] == 1]  # unknown (wrapped) at y = 0
IN_Y_NEG = [q for q in range(19) if C[q][1] == -1]  # unknown at y = ny - 1
IN_Z_POS = [q for q in range(19) if C[q][2] == 1]  # unknown at z = 0    (halo from rank-1)
IN_Z_NEG = [q for q in range(19) if C[q][2] == -1]  # unknown at z = nz-1 (halo from rank+1)
OUTGOING_X = [q for q in range(19) if C[q][0] == -1]  # unknown at the outlet x = nx - 1
BASE_MULTS = {"l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}


# --------------------------------------------------------------------------- #
# case definition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SuboffGrid:
    """Voxel grid of the SUBOFF case in lattice units (the production BigGrid)."""

    L: float
    nz: int
    ny: int
    nx: int
    cx: float
    cy: float
    cz: float

    @property
    def length(self) -> float:
        return float(self.L)

    @classmethod
    def big(cls, L: float) -> SuboffGrid:
        nx, ny = int(round(6.0 * L)), int(round(2.1 * L))
        return cls(L=L, nz=ny, ny=ny, nx=nx, cx=2.0 * L, cy=ny / 2.0, cz=ny / 2.0)

    def slab(self, z0: int, nzl: int) -> SuboffGrid:
        """The same grid seen by slab ``[z0, z0+nzl)``: ``cz`` shifted so every per-cell coordinate is unchanged."""
        return SuboffGrid(
            L=self.L, nz=nzl, ny=self.ny, nx=self.nx, cx=self.cx, cy=self.cy, cz=self.nz / 2.0 - z0
        )


@dataclass
class SuboffFastConfig:
    L: float
    steps: int = 100
    re: float = 1000.0
    u_in: float = 0.06
    eps: float = 0.5
    rho0: float = 1.0
    mults: dict = field(default_factory=dict)
    P: int = 1
    threads: int = 0  # torch threads per rank; 0 = cpus of one NUMA node (pin) or affinity // P
    pin: str = "numa"  # "numa": rank k runs on NUMA node k
    stream: str = "slice"  # "slice" (copy pieces) or "roll" (torch.roll per direction)
    init: str = "uniform"  # production field; "rest": solid interior starts at rest
    warm: int = 0
    log_every: int = 100
    wfile: str = ""  # .npy (nz, ny, nx) fp32 fluid weight (+ optional .json sidecar with r_over_l)
    r_over_l: float = float("nan")
    dump_final: str = ""
    dump_w: str = ""
    fx_file: str = ""
    tag: str = ""

    def __post_init__(self) -> None:
        self.grid = SuboffGrid.big(float(self.L))
        self.shape = (self.grid.nz, self.grid.ny, self.grid.nx)
        self.tau = 0.5 + 3.0 * self.u_in * float(self.L) / self.re
        if not self.mults:
            self.mults = dict(BASE_MULTS)


# --------------------------------------------------------------------------- #
# kernels (numpy only; torch enters in the workers)
# --------------------------------------------------------------------------- #
def build_mats(tau: float) -> tuple[np.ndarray, np.ndarray]:
    """``P`` (4,19): ``[rho, J] = P @ f``;  ``M`` (19,29): ``f_col = M @ [f; rho; J; K]``, ``K_ij = J_i J_j / rho``.

    Exact algebraic form of ``feq = w_q rho (1 + 3 cu + 4.5 cu^2 - 1.5 u^2)`` and
    ``f_col = f - (f - feq) / tau`` (fp64 build, fp32 result)."""
    c64 = np.array(C, dtype=np.float64)
    P = np.vstack([np.ones((1, 19)), c64.T])
    A = np.zeros((19, 10))
    for q in range(19):
        cx, cy, cz = C[q]
        A[q, 0] = 1.0
        A[q, 1:4] = 3.0 * np.array([cx, cy, cz], dtype=np.float64)
        A[q, 4] = 4.5 * cx * cx - 1.5
        A[q, 5] = 4.5 * cy * cy - 1.5
        A[q, 6] = 4.5 * cz * cz - 1.5
        A[q, 7] = 9.0 * cx * cy
        A[q, 8] = 9.0 * cx * cz
        A[q, 9] = 9.0 * cy * cz
        A[q] *= W[q]
    M = np.hstack([(1.0 - 1.0 / tau) * np.eye(19), A / tau])
    return P.astype(np.float32), M.astype(np.float32)


def numa_cpus(k: int) -> list[int] | None:
    """CPU ids of NUMA node ``k`` (from sysfs) intersected with the current affinity mask."""
    try:
        s = open("/sys/devices/system/node/node%d/cpulist" % k).read().strip()
    except OSError:
        return None
    cpus: set[int] = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    cpus &= os.sched_getaffinity(0)
    return sorted(cpus) or None


def _ranges(n: int, s: int) -> list[tuple[tuple[slice, slice], bool]]:
    """(src, dst, is_wrap) pieces of ``dst[i] = src[i - s]`` with periodic wrap on an axis of length ``n``."""
    if s == 0:
        return [((slice(0, n), slice(0, n)), False)]
    if s > 0:
        return [((slice(0, n - s), slice(s, n)), False), ((slice(n - s, n), slice(0, s)), True)]
    return [((slice(-s, n), slice(0, n + s)), False), ((slice(0, -s), slice(n + s, n)), True)]


def roll_into(dst, src, s0: int, s1: int, s2: int, wrap0: bool = True) -> None:
    """``dst = roll(src, (s0, s1, s2), dims=(0, 1, 2))`` without allocation; ``wrap0=False`` leaves the axis-0 wrap piece."""
    n0, n1, n2 = src.shape
    for (a0, b0), w0 in _ranges(n0, s0):
        if w0 and not wrap0:
            continue
        for (a1, b1), _ in _ranges(n1, s1):
            for (a2, b2), _ in _ranges(n2, s2):
                dst[b0, b1, b2] = src[a0, a1, a2]


def fluid_weight_slab(grid: SuboffGrid, mults: dict, eps: float) -> tuple[np.ndarray, float]:
    """Fluid weight ``w = sigmoid(phi / eps)`` (saturated beyond ``|phi/eps| = 30``) of the SUBOFF hull on ``grid``.

    The production SDF->weight mapping (``tensorlbm.diff_voxelize.suboff_component_sdfs``, hull
    component in ft, scaled by ``ft_per_lu = L_ft / L``), evaluated on the given (possibly slab) grid.
    Imports torch; the caller is a pinned worker."""
    import torch

    from tensorlbm.diff_voxelize import _SUBOFF_L_FT, DiffParams, suboff_component_sdfs

    params = DiffParams.from_values(mults, requires_grad=False, device="cpu", dtype=torch.float32)
    sdf_ft = suboff_component_sdfs(
        grid=grid, params=params, smooth_k=0.01, device="cpu", dtype=torch.float32
    )["hull"]
    ratio = sdf_ft / (float(_SUBOFF_L_FT) / float(grid.length)) / eps
    w = torch.sigmoid(ratio)
    w = torch.where(
        ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)
    )
    return w.detach().numpy(), float(params.r_over_l)


def feq_const(torch, rho: float, ux: float, uy: float, uz: float):
    """``tensorlbm.d3q19.equilibrium3d`` on 0-dim inputs: (19, 1, 1, 1), same operation order."""
    c = torch.tensor(C).view(19, 3)
    w = torch.tensor(W, dtype=torch.float32).view(19, 1, 1, 1)
    rho = torch.tensor(rho, dtype=torch.float32)
    ux, uy, uz = (torch.tensor(v, dtype=torch.float32) for v in (ux, uy, uz))
    u_sq = ux * ux + uy * uy + uz * uz
    cu = (
        c[:, 0].view(19, 1, 1, 1) * ux
        + c[:, 1].view(19, 1, 1, 1) * uy
        + c[:, 2].view(19, 1, 1, 1) * uz
    )
    return w * rho.unsqueeze(0) * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u_sq.unsqueeze(0))


def dir_sel(torch, idx: list[int]):
    sel = torch.zeros((19, 1, 1, 1), dtype=torch.bool)
    sel[idx, 0, 0, 0] = True
    return sel


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
def _worker(rank, cfg: SuboffFastConfig, barrier, q, names: dict) -> None:
    shms: list = []
    fx_fh = None
    try:
        t_setup = time.perf_counter()
        if cfg.pin == "numa":
            cpus = numa_cpus(rank)
            if cpus:
                os.sched_setaffinity(0, cpus)
        ncpu = len(os.sched_getaffinity(0))
        import torch

        torch.set_num_threads(cfg.threads)
        nz, ny, nx = cfg.shape
        P = cfg.P
        base, rem = divmod(nz, P)
        nzl = base + (1 if rank < rem else 0)
        z0 = rank * base + min(rank, rem)
        Nl = nzl * ny * nx
        shm_lo = [shared_memory.SharedMemory(name=n) for n in names["lo"]]
        shm_hi = [shared_memory.SharedMemory(name=n) for n in names["hi"]]
        shm_fp = shared_memory.SharedMemory(name=names["fp"])
        shm_ref = shared_memory.SharedMemory(name=names["ref"]) if names["ref"] else None
        shm_w = shared_memory.SharedMemory(name=names["w"]) if names["w"] else None
        shms = shm_lo + shm_hi + [shm_fp] + [s_ for s_ in (shm_ref, shm_w) if s_ is not None]
        lo_np = [np.ndarray((19, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_lo]
        hi_np = [np.ndarray((19, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_hi]
        fp_np = np.ndarray((P, 19), dtype=np.float32, buffer=shm_fp.buf)
        nxt, prv = (rank + 1) % P, (rank - 1) % P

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
        if shm_w is not None:
            np.ndarray((nz, ny, nx), dtype=np.float32, buffer=shm_w.buf)[z0 : z0 + nzl] = w.numpy()
        # bounding box of the band w < 1 (the soft operators are identities elsewhere)
        sel = s > 0
        zi = sel.flatten(1).any(1).nonzero().flatten()
        bb4 = None
        nbb = 0
        if zi.numel():
            yi = sel.any(2).any(0).nonzero().flatten()
            xi = sel.any(0).any(0).nonzero().flatten()
            bb = (
                slice(int(zi[0]), int(zi[-1]) + 1),
                slice(int(yi[0]), int(yi[-1]) + 1),
                slice(int(xi[0]), int(xi[-1]) + 1),
            )
            bb4 = (slice(None),) + bb
            w_bb = w[bb].contiguous().unsqueeze(0)
            s_bb = s[bb].contiguous()
            s_bb3 = s_bb.unsqueeze(0)
            nbb = int(s_bb.numel())
        del sel

        # ---- constants, state
        Pm, Mm = (torch.from_numpy(x) for x in build_mats(cfg.tau))
        opp_t = torch.tensor(OPP)
        flip_y, flip_z = torch.tensor(FLIP_Y), torch.tensor(FLIP_Z)
        sel_ypos, sel_yneg = dir_sel(torch, IN_Y_POS), dir_sel(torch, IN_Y_NEG)
        sel_zpos, sel_zneg = dir_sel(torch, IN_Z_POS), dir_sel(torch, IN_Z_NEG)
        sel_out = dir_sel(torch, OUTGOING_X)
        feq_in = feq_const(torch, cfg.rho0, cfg.u_in, 0.0, 0.0)
        cxyz = torch.tensor(C, dtype=torch.float32)
        F1 = torch.zeros(29, Nl)
        Fo = torch.zeros(29, Nl)
        fpost = torch.empty(19, nzl, ny, nx)
        F1[:19] = feq_in.reshape(
            19, 1
        )  # uniform equilibrium (rho0, u_in, 0, 0): the production initial field
        if cfg.init == "rest" and bb4 is not None:
            # Solid interior starts at rest: w feq(u_in) + (1-w) feq(0).  The uniform field leaves the
            # frozen free-stream equilibrium inside the hull, where every node bounces back every step
            # (w = 0), so the probe momentum of the interior flips sign each step and the force shows a
            # period-2 transient that decays the slower the larger the hull is in cells.
            feq_rest = feq_const(torch, cfg.rho0, 0.0, 0.0, 0.0)
            F1[:19].view(19, nzl, ny, nx)[bb4] = w_bb * feq_in + (1.0 - w_bb) * feq_rest
        cur, oth = F1, Fo
        hlo = torch.from_numpy(lo_np[rank])
        hhi = torch.from_numpy(hi_np[rank])
        setup_s = time.perf_counter() - t_setup

        def step() -> tuple[float, float, float]:
            nonlocal cur, oth
            F = cur
            f2, rhoJ, K = F[:19], F[19:23], F[23:29]
            torch.mm(Pm, f2, out=rhoJ)
            rho, Jx, Jy, Jz = rhoJ[0], rhoJ[1], rhoJ[2], rhoJ[3]
            for i, (a, b) in enumerate(
                ((Jx, Jx), (Jy, Jy), (Jz, Jz), (Jx, Jy), (Jx, Jz), (Jy, Jz))
            ):
                torch.mul(a, b, out=K[i])
                K[i].div_(rho)
            fp = torch.mm(Mm, F, out=fpost.view(19, -1)).view(19, nzl, ny, nx)
            if bb4 is not None:  # soft NoDynamics mix, band only
                f2v = f2.view(19, nzl, ny, nx)
                fp[bb4] = w_bb * fp[bb4] + s_bb3 * f2v[bb4]
            for d in IN_Z_POS:  # halo send: the periodic wrap pieces
                lo_np[nxt][d] = fp[d, nzl - 1].numpy()
            for d in IN_Z_NEG:
                hi_np[prv][d] = fp[d, 0].numpy()
            barrier.wait()
            out = oth[:19].view(19, nzl, ny, nx)
            if cfg.stream == "roll":
                for d in range(19):
                    sz, sy, sx = SHIFTS[d]
                    if sz == 0:
                        out[d] = fp[d] if d == 0 else torch.roll(fp[d], (sy, sx), (1, 2))
                    elif sz == 1:
                        out[d] = torch.roll(fp[d], (1, sy, sx), (0, 1, 2))
                        out[d][0] = torch.roll(hlo[d], (sy, sx), (0, 1))
                    else:
                        out[d] = torch.roll(fp[d], (-1, sy, sx), (0, 1, 2))
                        out[d][nzl - 1] = torch.roll(hhi[d], (sy, sx), (0, 1))
            else:
                for d in range(19):
                    sz, sy, sx = SHIFTS[d]
                    if sz == 0:
                        roll_into(out[d], fp[d], 0, sy, sx)
                    elif sz == 1:
                        roll_into(out[d], fp[d], 1, sy, sx, wrap0=False)
                        roll_into(out[d][0:1], hlo[d].unsqueeze(0), 0, sy, sx)
                    else:
                        roll_into(out[d], fp[d], -1, sy, sx, wrap0=False)
                        roll_into(out[d][nzl - 1 : nzl], hhi[d].unsqueeze(0), 0, sy, sx)
            # ---- boundary phase: walls (y=0, y=ny-1, z=0, z=nz-1) -> inlet -> outlet
            pl = out[:, :, :1]
            out[:, :, :1] = torch.where(sel_ypos, pl[flip_y], pl)
            pl = out[:, :, -1:]
            out[:, :, -1:] = torch.where(sel_yneg, pl[flip_y], pl)
            if rank == 0:
                pl = out[:, :1]
                out[:, :1] = torch.where(sel_zpos, pl[flip_z], pl)
            if rank == P - 1:
                pl = out[:, -1:]
                out[:, -1:] = torch.where(sel_zneg, pl[flip_z], pl)
            out[..., :1] = feq_in
            out[..., -1:] = torch.where(sel_out, out[..., -2:-1], out[..., -1:])
            # ---- probe force (post-stream / post-BC / pre-bounce-back) and soft bounce-back, band only
            if bb4 is not None:
                fp_np[rank] = (out[bb4] * s_bb).sum(dim=(1, 2, 3)).numpy()
                out[bb4] = w_bb * out[bb4] + s_bb3 * out[bb4][opp_t]
            else:
                fp_np[rank] = 0.0
            barrier.wait()
            mom = torch.from_numpy(np.asarray(fp_np.sum(axis=0), dtype=np.float32))
            f3 = 2.0 * torch.matmul(mom, cxyz)
            cur, oth = oth, cur
            return float(f3[0]), float(f3[1]), float(f3[2])

        for _ in range(cfg.warm):
            step()
        hist = []
        fx_fh = open(cfg.fx_file, "w") if (rank == 0 and cfg.fx_file) else None
        if fx_fh:
            fx_fh.write("# step fx fy fz\n")
        t0 = time.perf_counter()
        tmin = float("inf")
        for k in range(cfg.steps):
            t1 = time.perf_counter()
            fx, fy, fz = step()
            tmin = min(tmin, time.perf_counter() - t1)
            if rank == 0 and ((k + 1) % cfg.log_every == 0 or k == 0 or k == cfg.steps - 1):
                hist.append((k + 1, fx, fy, fz))
                print("FX step=%d fx=%.6e fy=%.6e fz=%.6e" % (k + 1, fx, fy, fz), flush=True)
                if fx_fh:  # flushed row by row: a wall-clock kill keeps the partial history
                    fx_fh.write("%d %.7e %.7e %.7e\n" % (k + 1, fx, fy, fz))
                    fx_fh.flush()
        ms = (time.perf_counter() - t0) / max(1, cfg.steps) * 1000.0
        finite = bool(torch.isfinite(cur[:19]).all())
        if shm_ref is not None:
            ref = np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf)
            barrier.wait()
            ref[:, z0 : z0 + nzl] = cur[:19].view(19, nzl, ny, nx).numpy()
            barrier.wait()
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
                hist if rank == 0 else None,
            )
        )
    except Exception as e:  # noqa: BLE001 - the parent reports the first failure verbatim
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
                "%s: %s | %s" % (type(e).__name__, str(e)[-300:], traceback.format_exc()[-600:]),
                None,
                None,
            )
        )
    finally:
        if fx_fh:
            fx_fh.close()
        for s_ in shms:
            s_.close()


# --------------------------------------------------------------------------- #
# driver (never imports torch; workers are spawned, so the parent may have used torch/OpenMP itself)
# --------------------------------------------------------------------------- #
def run_suboff_fast(cfg: SuboffFastConfig) -> dict:
    """Run the case; returns the summary record (``error`` key set if a worker failed).

    Workers are started with the ``spawn`` method: a forked child of a parent that has already
    run OpenMP code inherits a dead thread pool and hangs in its first parallel region.  The
    price is a fresh interpreter per rank (``_worker`` pins its NUMA node before importing
    torch).  Caller scripts need the usual ``if __name__ == "__main__":`` guard."""
    assert 1 <= cfg.P <= cfg.shape[0], "P must be in 1..nz"
    if cfg.wfile:
        meta = os.path.splitext(cfg.wfile)[0] + ".json"
        if os.path.exists(meta):
            cfg.r_over_l = float(json.load(open(meta)).get("r_over_l", "nan"))
    if cfg.threads:
        nthreads = cfg.threads
    elif cfg.pin == "numa" and numa_cpus(0):
        nthreads = max(1, len(numa_cpus(0)) - 2)
    else:
        nthreads = max(1, len(os.sched_getaffinity(0)) // cfg.P)
    cfg.threads = nthreads
    os.environ["OMP_NUM_THREADS"] = str(nthreads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(nthreads)
    os.environ["MKL_NUM_THREADS"] = str(nthreads)
    nz, ny, nx = cfg.shape
    P = cfg.P
    ncell = nz * ny * nx
    t_all = time.perf_counter()
    shm_ref = (
        shared_memory.SharedMemory(create=True, size=19 * ncell * 4) if cfg.dump_final else None
    )
    shm_w = shared_memory.SharedMemory(create=True, size=ncell * 4) if cfg.dump_w else None
    shm_lo = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 4) for _ in range(P)]
    shm_hi = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 4) for _ in range(P)]
    shm_fp = shared_memory.SharedMemory(create=True, size=P * 19 * 4)
    names = {
        "lo": [s.name for s in shm_lo],
        "hi": [s.name for s in shm_hi],
        "fp": shm_fp.name,
        "ref": shm_ref.name if shm_ref else "",
        "w": shm_w.name if shm_w else "",
    }
    ctx = multiprocessing.get_context("spawn")
    barrier, q = ctx.Barrier(P), ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, cfg, barrier, q, names)) for r in range(P)]
    try:
        for p in procs:
            p.start()
        res, dead = [], ""
        while len(res) < P and not dead:
            for r, p in enumerate(procs):
                if p.exitcode not in (None, 0):
                    dead = "rank %d exited with code %s" % (r, p.exitcode)
                    break
            if dead:
                break
            try:
                res.append(q.get(timeout=2.0))
            except queue.Empty:
                continue
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join()
    dumps = {}
    if shm_ref is not None:
        dumps["final"] = np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf).copy()
    if shm_w is not None:
        dumps["w"] = np.ndarray(cfg.shape, dtype=np.float32, buffer=shm_w.buf).copy()
    for s_ in (
        shm_lo + shm_hi + [shm_fp] + ([shm_ref] if shm_ref else []) + ([shm_w] if shm_w else [])
    ):
        s_.close()
        s_.unlink()
    errs = [r for r in res if r[1] is None]
    if errs:
        return {"tag": cfg.tag, "error": errs[0][10][:600], "nerr": len(errs)}
    if dead or len(res) < P:
        return {
            "tag": cfg.tag,
            "error": dead or "only %d of %d ranks reported" % (len(res), P),
            "nerr": P - len(res),
        }
    ms = max(r[1] for r in res)
    hist = next(r[12] for r in res if r[0] == 0) or []
    tail = [h[1] for h in hist[-max(1, len(hist) // 10) :]]
    rec = {
        "tag": cfg.tag,
        "L": cfg.L,
        "grid": [nz, ny, nx],
        "n_cells": ncell,
        "P": P,
        "pin": cfg.pin,
        "stream": cfg.stream,
        "init": cfg.init,
        "threads": sorted({r[3] for r in res}),
        "cpus": sorted({r[4] for r in res}),
        "nzl": sorted({r[5] for r in res}),
        "tau": round(cfg.tau, 6),
        "u_in": cfg.u_in,
        "re": cfg.re,
        "eps": cfg.eps,
        "warm": cfg.warm,
        "steps": cfg.steps,
        "ms_per_step": round(ms, 3),
        "ms_min": round(min(r[2] for r in res), 3),
        "mlups": round(ncell / ms / 1000.0, 3),
        "setup_s_max": round(max(r[7] for r in res), 1),
        "bbox_cells": max(r[8] for r in res),
        "finite": all(r[9] for r in res),
        "torch": res[0][10],
        "r_over_l": res[0][11],
        "fx_last": hist[-1][1] if hist else None,
        "fx_mean_tail": (sum(tail) / len(tail)) if tail else None,
        "fx_min_tail": min(tail) if tail else None,
        "fx_max_tail": max(tail) if tail else None,
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    rec.update({k: v for k, v in dumps.items() if v is not None})
    return rec


def drag_coefficient(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """``Cd = fx / (0.5 rho u_in^2 S_wetted)``, ``S_wetted = pi D L`` with ``D = 2 r_over_l L`` (bare hull)."""
    return fx / (0.5 * rho0 * u_in * u_in * math.pi * 2.0 * r_over_l * L * L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--L",
        type=float,
        required=True,
        help="hull length in lattice units (grid nx=6L, ny=nz=2.1L)",
    )
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument(
        "--eps", type=float, default=0.5, help="soft boundary band width (lattice units)"
    )
    ap.add_argument("--rho0", type=float, default=1.0)
    ap.add_argument("--P", type=int, default=1, help="processes (z slabs)")
    ap.add_argument(
        "--threads",
        type=int,
        default=0,
        help="torch threads per rank (0 = cpus of one NUMA node, or affinity//P)",
    )
    ap.add_argument("--pin", default="numa", choices=["numa", "none"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--stream", default="slice", choices=["slice", "roll"])
    ap.add_argument(
        "--init",
        default="uniform",
        choices=["uniform", "rest"],
        help="initial field: uniform free-stream equilibrium (production) or solid interior at rest",
    )
    ap.add_argument(
        "--wfile",
        default="",
        help="optional .npy with the full-grid fluid weight (nz, ny, nx) fp32",
    )
    ap.add_argument(
        "--dump-final", default="", help="save the final (19, nz, ny, nx) field here (.npy)"
    )
    ap.add_argument("--dump-w", default="", help="save the assembled fluid weight here (.npy)")
    ap.add_argument("--fx-file", default="", help="write the drag history (step fx fy fz) here")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    cfg = SuboffFastConfig(
        L=a.L,
        re=a.re,
        u_in=a.u_in,
        eps=a.eps,
        rho0=a.rho0,
        P=a.P,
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
    )
    rec = run_suboff_fast(cfg)
    if "error" in rec:
        print("SRES " + json.dumps(rec), flush=True)
        print("SDONE", flush=True)
        return 1
    if "final" in rec:
        np.save(cfg.dump_final, rec.pop("final"))
    if "w" in rec:
        np.save(cfg.dump_w, rec.pop("w"))
    print("SRES " + json.dumps(rec), flush=True)
    print("SDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
