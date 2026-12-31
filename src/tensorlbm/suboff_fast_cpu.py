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

The lattice tables, GEMM matrices, band plan and per-step kernels are those of
:mod:`tensorlbm.gemm_step` (the device-independent common module; its autograd form
``differentiable_step_gemm`` is the differentiable twin of this executor).

Differences to the eager chain are pure floating-point re-association (GEMM summation order).
Measured on an identical L=12 grid over 50 steps
(``docs/theme-siteadapt-1231-2127-29_gemm_eager_bound_evidence.json``): the fp64 production reference
differs by ~1e-15 per step (~1e-14 after 50 steps, force ~1e-14); fp32 differs by ~5e-7 per step
(~6e-6 after 50 steps, force ~7e-6).  The process count P does not change the result.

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
from numbers import Integral, Real

import numpy as np

# The lattice tables, the GEMM matrices and the per-step kernels live in tensorlbm.gemm_step (the
# common, device-independent module); the workers import it after torch.
BASE_MULTS = {"l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}

# Keep the fast-path parent process torch-free while enforcing the same geometry
# domain as ``SuboffConfig``.  The parity test in
# ``test_theme_siteadapt_1230_1934_07_fast_mults_contract.py`` checks these constants
# and predicates against the CAD implementation over deterministic combinations.
_FAST_MULT_NAMES = (
    "r_over_l",
    "sail_scale",
    "fin_scale",
    "l_over_d_mult",
    "nose_len_mult",
    "stern_len_mult",
    "sail_x_mult",
)
_FAST_SUBOFF_L_FT = 14.291667
_FAST_BOW_END_FT = 3.333333
_FAST_MID_END_FT = 10.645833
_FAST_STERN_END_FT = 13.979167
_FAST_SAIL_X1_START = 3.032986
_FAST_SAIL_X3_END = 4.241319
_FAST_SAIL_X_CENTER = 0.5 * (_FAST_SAIL_X1_START + _FAST_SAIL_X3_END)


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


def _require_positive_real(name: str, value: object) -> float:
    """Reject non-numeric, boolean, non-finite and non-positive physical scalars."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive real scalar")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return numeric


def _require_finite_real(name: str, value: object) -> float:
    """Reject non-numeric, boolean and non-finite physical scalars (either sign is allowed)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite real scalar")
    return numeric


def _require_optional_positive_real(name: str, value: object) -> float:
    """``nan`` is the "not provided" sentinel; every other value must be a finite positive real."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive real scalar (or nan when not provided)")
    numeric = float(value)
    if math.isnan(numeric):
        return numeric
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar (or nan when not provided)")
    return numeric


def _require_integer(name: str, value: object, minimum: int) -> int:
    """Reject booleans, non-integral numbers and values below ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_fast_mults(mults: dict) -> dict:
    """Return a validated copy of the fast-path geometry overrides.

    The AD entry point already rejects unknown keys, non-real or non-positive
    scalars, collapsed hull segments and sail footprints outside the supported
    deck window.  The fast path must make the same decision before shared
    memory is allocated, but its parent process deliberately does not import
    torch, so tensor values are not part of this non-differentiable contract.
    """
    if not isinstance(mults, dict):
        raise ValueError("mults must be a dict")
    unknown = sorted(repr(name) for name in mults if name not in _FAST_MULT_NAMES)
    if unknown:
        raise ValueError(f"unknown SUBOFF geometry multiplier(s): {', '.join(unknown)}")

    validated: dict[str, float] = {}
    for name, value in mults.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"mults.{name} must be a finite positive real scalar")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"mults.{name} must be finite and positive")
        validated[name] = numeric

    # Mirror SuboffConfig's combined-value physical-domain checks without
    # importing the torch-dependent CAD module in the driver process.
    l_over_d = validated.get("l_over_d_mult", 1.0)
    nose_len = validated.get("nose_len_mult", 1.0)
    stern_len = validated.get("stern_len_mult", 1.0)
    sail_x = validated.get("sail_x_mult", 1.0)
    total = _FAST_SUBOFF_L_FT * l_over_d
    nodes = (
        0.0,
        _FAST_BOW_END_FT * nose_len,
        total - (_FAST_SUBOFF_L_FT - _FAST_MID_END_FT) * stern_len,
        total - (_FAST_SUBOFF_L_FT - _FAST_STERN_END_FT) * stern_len,
        total,
    )
    if not (nodes[0] < nodes[1] < nodes[2] < nodes[3] < nodes[4]):
        raise ValueError(
            "invalid SUBOFF geometry multipliers: hull-form multipliers collapse "
            f"the segment layout (nodes {nodes}); keep the midbody length positive"
        )
    shift = (sail_x - 1.0) * _FAST_SAIL_X_CENTER
    x1 = _FAST_SAIL_X1_START + shift
    x3 = _FAST_SAIL_X3_END + shift
    if not (0.5 * _FAST_BOW_END_FT <= x1 and x3 <= _FAST_MID_END_FT):
        raise ValueError(
            "invalid SUBOFF geometry multipliers: "
            f"sail_x_mult={sail_x!r} moves the sail footprint [{x1:.3f}, {x3:.3f}] ft "
            f"outside the supported window [{0.5 * _FAST_BOW_END_FT:.3f}, "
            f"{_FAST_MID_END_FT:.3f}] ft; the sail base would leave the hull deck"
        )
    return validated


def _validate_fast_config(cfg, *, check_deadline: bool = True) -> SuboffGrid:
    """Fail-closed contract for the physical, count and placement fields shared by the CPU
    and distributed SUBOFF fast paths.  Returns the grid derived from ``L``.

    Called at construction (``check_deadline=False`` keeps the wall-clock deadline checked
    by the driver, as established for ``max_wall``) and again before the driver allocates
    shared memory or spawns workers, so a config mutated after construction cannot reach
    the solver either."""
    length = _require_positive_real("L", cfg.L)
    for name in ("re", "u_in", "eps", "rho0"):
        _require_positive_real(name, getattr(cfg, name))
    cfg.r_over_l = _require_optional_positive_real("r_over_l", cfg.r_over_l)
    if check_deadline:
        cfg.max_wall = _coerce_max_wall(cfg.max_wall)
    _require_integer("steps", cfg.steps, 0)  # 0 = legal zero-step dump run
    _require_integer("warm", cfg.warm, 0)
    _require_integer("log_every", cfg.log_every, 1)
    _require_integer("threads", cfg.threads, 0)
    cfg.mults = _validate_fast_mults(cfg.mults)
    if cfg.init not in ("uniform", "rest"):
        raise ValueError(f"init must be 'uniform' or 'rest', got {cfg.init!r}")
    if cfg.stream not in ("slice", "roll"):
        raise ValueError(f"stream must be 'slice' or 'roll', got {cfg.stream!r}")
    if cfg.pin not in ("numa", "none"):
        raise ValueError(f"pin must be 'numa' or 'none', got {cfg.pin!r}")
    for name in ("wfile", "dump_final", "dump_w", "fx_file", "tag"):
        if not isinstance(getattr(cfg, name), str):
            raise ValueError(f"{name} must be a string")
    grid = SuboffGrid.big(length)
    if min(grid.nz, grid.ny, grid.nx) < 1:
        raise ValueError("L is too small for at least one cell on every axis")
    return grid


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
    disable_mix: bool = False  # X277 experimental flag: skip soft NoDynamics mix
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
    max_wall: float = 0.0  # wall-clock deadline in seconds; 0 disables it

    def __post_init__(self) -> None:
        grid = _validate_fast_config(self, check_deadline=False)
        _require_integer("P", self.P, 1)
        if self.P > grid.nz:
            raise ValueError("P must be in 1..%d, got %r" % (grid.nz, self.P))
        self.grid = grid
        self.shape = (grid.nz, grid.ny, grid.nx)
        self.tau = 0.5 + 3.0 * float(self.u_in) * float(self.L) / float(self.re)
        if not self.mults:
            self.mults = dict(BASE_MULTS)


# --------------------------------------------------------------------------- #
# process placement (numpy only; torch enters in the workers)
# --------------------------------------------------------------------------- #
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


def _resolve_thread_budget(cfg: SuboffFastConfig) -> dict[str, int | str]:
    """Resolve and validate the per-rank CPU thread budget before any allocation.

    A pinned rank may use the CPUs of its NUMA node when every rank has one.  If
    NUMA information is incomplete, the ranks share the current affinity mask and
    the budget is divided by the rank count.  Explicit thread counts above that
    budget fail closed instead of silently oversubscribing the node.
    """
    ranks = _require_integer("P", cfg.P, 1)
    requested = _require_integer("threads", cfg.threads, 0)
    affinity_cpus = len(os.sched_getaffinity(0))
    node_cpus = [numa_cpus(rank) for rank in range(ranks)] if cfg.pin == "numa" else []
    if node_cpus and all(node_cpus):
        allowed_per_rank = min(len(cpus) for cpus in node_cpus if cpus is not None)
        total_allowed_cpus = sum(len(cpus) for cpus in node_cpus if cpus is not None)
        placement = "numa"
        automatic = max(1, allowed_per_rank - 2)
    else:
        allowed_per_rank = affinity_cpus // ranks
        total_allowed_cpus = affinity_cpus
        placement = "affinity"
        automatic = max(1, allowed_per_rank)
    if allowed_per_rank < 1:
        raise ValueError(
            "P=%d requires at least one CPU per rank but affinity exposes only %d CPUs"
            % (ranks, affinity_cpus)
        )
    effective = requested or automatic
    if effective > allowed_per_rank:
        raise ValueError(
            "threads=%d exceeds per-rank CPU budget=%d (P=%d, affinity=%d, placement=%s)"
            % (effective, allowed_per_rank, ranks, affinity_cpus, placement)
        )
    return {
        "requested": requested,
        "allowed_per_rank": allowed_per_rank,
        "effective": effective,
        "affinity_cpus": affinity_cpus,
        "ranks": ranks,
        "placement": placement,
        "total_allowed_cpus": total_allowed_cpus,
    }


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
            np.ndarray((nz, ny, nx), dtype=np.float32, buffer=shm_w.buf)[z0 : z0 + nzl] = (
                w.numpy()
            )

        # ---- constants (the common GEMM module), state
        from tensorlbm import gemm_step as gs
        from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec

        plan = gs.band_plan(
            s
        )  # bounding box of the band w < 1; the soft operators are identities outside
        nbb = 0 if plan.empty else int(plan.s_bb.numel())
        ker = gs.kernels(cfg.tau)
        inlet = InletSpec(ux=cfg.u_in, rho0=cfg.rho0)
        outlet, walls = OutletSpec(method="copy"), WallSpec(method="free-slip")
        feq_in = gs.equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0)
        close_z = (rank == 0, rank == P - 1)  # the global z faces this slab owns
        F1 = torch.zeros(29, Nl)
        Fo = torch.zeros(29, Nl)
        fpost = torch.empty(19, nzl, ny, nx)
        F1[:19] = feq_in.reshape(
            19, 1
        )  # uniform equilibrium (rho0, u_in, 0, 0): the production initial field
        if cfg.init == "rest" and not plan.empty:
            # Solid interior starts at rest: w feq(u_in) + (1-w) feq(0).  The uniform field leaves the
            # frozen free-stream equilibrium inside the hull, where every node bounces back every step
            # (w = 0), so the probe momentum of the interior flips sign each step and the force shows a
            # period-2 transient that decays the slower the larger the hull is in cells.
            feq_rest = gs.equilibrium_plane(cfg.rho0, 0.0, 0.0, 0.0)
            F1[:19].view(19, nzl, ny, nx)[plan.bb4] = (
                plan.w_bb * feq_in + plan.s_bb.unsqueeze(0) * feq_rest
            )
        cur, oth = F1, Fo
        hlo = torch.from_numpy(lo_np[rank])
        hhi = torch.from_numpy(hi_np[rank])
        setup_s = time.perf_counter() - t_setup

        def step() -> tuple[float, float, float]:
            nonlocal cur, oth
            F = cur
            f2, rhoJ, K = F[:19], F[19:23], F[23:29]
            gs._mm_out(ker.P, f2, rhoJ)
            rho, J = rhoJ[0], rhoJ[1:4]
            for i, (a, b) in enumerate(gs.K_PAIRS):  # K_ij = J_i J_j / rho
                torch.mul(J[a], J[b], out=K[i])
                K[i].div_(rho)
            fp = gs._mm_out(ker.M, F, fpost.view(19, -1)).view(19, nzl, ny, nx)
            if not plan.empty and not cfg.disable_mix:  # soft NoDynamics mix, band only
                gs.soft_mix_into(fp, f2.view(19, nzl, ny, nx), plan)
            for d in gs.IN_Z_POS:  # halo send: the periodic wrap pieces
                lo_np[nxt][d] = fp[d, nzl - 1].numpy()
            for d in gs.IN_Z_NEG:
                hi_np[prv][d] = fp[d, 0].numpy()
            barrier.wait()
            out = oth[:19].view(19, nzl, ny, nx)
            gs.stream_into(out, fp, hlo, hhi, mode=cfg.stream)
            # walls (y=0, y=ny-1, z=0, z=nz-1) -> inlet -> outlet
            gs.apply_boundaries_(
                out, inlet=inlet, outlet=outlet, walls=walls, k=ker, close_z=close_z
            )
            # ---- probe force (post-stream / post-BC / pre-bounce-back) and soft bounce-back, band only
            if not plan.empty:
                fp_np[rank] = gs.band_momentum(out, plan).numpy()
                gs.soft_bounce_into(out, out, plan, ker.opp)
            else:
                fp_np[rank] = 0.0
            barrier.wait()
            mom = torch.from_numpy(np.asarray(fp_np.sum(axis=0), dtype=np.float32))
            f3 = 2.0 * torch.matmul(mom, ker.c)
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
                (0.0 if tmin == float("inf") else tmin * 1000.0),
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
def _coerce_max_wall(value: object) -> float:
    """Validate a wall-clock deadline without silently accepting booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("max_wall must be a finite non-negative real scalar")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError("max_wall must be a finite non-negative real scalar")
    return result


def _stop_processes(procs: list) -> None:
    """Terminate and reap every started worker, escalating to kill if necessary."""
    started = [proc for proc in procs if proc.pid is not None]
    for proc in started:
        if proc.is_alive():
            proc.terminate()
    deadline = time.perf_counter() + 5.0
    for proc in started:
        proc.join(timeout=max(0.0, deadline - time.perf_counter()))
    for proc in started:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5.0)


def _release_shared_memory(shms: list) -> None:
    """Close and unlink every shared-memory segment owned by the driver."""
    for shm in shms:
        shm.close()
        shm.unlink()


def _load_weight_sidecar(meta_path: str) -> float:
    """Read ``r_over_l`` from a weight sidecar; fail-closed on any malformed document.

    The sidecar must be a JSON object carrying a finite positive real ``r_over_l``: JSON
    booleans, null, strings (including ``"nan"``/``"inf"``), zero, negative and non-finite
    numbers are rejected, as are unparsable documents and non-object roots."""
    try:
        with open(meta_path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ValueError(f"weight sidecar {meta_path!r} is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("weight sidecar must be a JSON object carrying r_over_l")
    if "r_over_l" not in doc:
        raise ValueError("weight sidecar must carry r_over_l")
    return _require_positive_real("r_over_l", doc["r_over_l"])


def run_suboff_fast(cfg: SuboffFastConfig) -> dict:
    """Run the case; returns the summary record (``error`` key set if a worker failed).

    Workers are started with the ``spawn`` method: a forked child of a parent that has already
    run OpenMP code inherits a dead thread pool and hangs in its first parallel region.  The
    price is a fresh interpreter per rank (``_worker`` pins its NUMA node before importing
    torch).  Caller scripts need the usual ``if __name__ == "__main__":`` guard.  A positive
    ``max_wall`` bounds the complete driver wait; expiry terminates and reaps all workers,
    releases shared memory, and returns a structured error instead of hanging indefinitely.
    """
    grid = _validate_fast_config(cfg)
    _require_integer("P", cfg.P, 1)
    if cfg.P > grid.nz:
        raise ValueError("P must be in 1..%d, got %r" % (grid.nz, cfg.P))
    cfg.grid = grid
    cfg.shape = (grid.nz, grid.ny, grid.nx)
    cfg.tau = 0.5 + 3.0 * float(cfg.u_in) * float(cfg.L) / float(cfg.re)
    if not cfg.mults:
        cfg.mults = dict(BASE_MULTS)
    r_over_l_source = "cfg" if math.isfinite(float(cfg.r_over_l)) else "none"
    if cfg.wfile:
        meta = os.path.splitext(cfg.wfile)[0] + ".json"
        if os.path.exists(meta):
            cfg.r_over_l = _load_weight_sidecar(meta)
            r_over_l_source = "sidecar"
    thread_budget = _resolve_thread_budget(cfg)
    cfg.threads = int(thread_budget["effective"])
    os.environ["OMP_NUM_THREADS"] = str(cfg.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg.threads)
    os.environ["MKL_NUM_THREADS"] = str(cfg.threads)
    nz, ny, nx = cfg.shape
    P = cfg.P
    ncell = nz * ny * nx
    t_all = time.perf_counter()
    deadline = t_all + cfg.max_wall if cfg.max_wall > 0.0 else None
    shm_ref = (
        shared_memory.SharedMemory(create=True, size=19 * ncell * 4) if cfg.dump_final else None
    )
    shm_w = shared_memory.SharedMemory(create=True, size=ncell * 4) if cfg.dump_w else None
    shm_lo = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 4) for _ in range(P)]
    shm_hi = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 4) for _ in range(P)]
    shm_fp = shared_memory.SharedMemory(create=True, size=P * 19 * 4)
    shms = shm_lo + shm_hi + [shm_fp] + ([shm_ref] if shm_ref else []) + ([shm_w] if shm_w else [])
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
            timeout = 2.0
            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    dead = "wall timeout after %.3f s" % cfg.max_wall
                    break
                timeout = min(timeout, remaining)
            try:
                res.append(q.get(timeout=timeout))
            except queue.Empty:
                continue
    finally:
        _stop_processes(procs)
    errs = [r for r in res if r[1] is None]
    if errs:
        _release_shared_memory(shms)
        return {
            "tag": cfg.tag,
            "error": errs[0][10][:600],
            "nerr": len(errs),
            "reported": len(res),
            "dead": dead,
            "wall_s": round(time.perf_counter() - t_all, 3),
        }
    if dead or len(res) < P:
        _release_shared_memory(shms)
        return {
            "tag": cfg.tag,
            "error": dead or "only %d of %d ranks reported" % (len(res), P),
            "nerr": P - len(res),
            "reported": len(res),
            "dead": dead,
            "max_wall_s": cfg.max_wall,
            "wall_s": round(time.perf_counter() - t_all, 3),
        }
    dumps = {}
    if shm_ref is not None:
        dumps["final"] = np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf).copy()
    if shm_w is not None:
        dumps["w"] = np.ndarray(cfg.shape, dtype=np.float32, buffer=shm_w.buf).copy()
    _release_shared_memory(shms)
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
        "gemm_backend": os.environ.get("TENSORLBM_GEMM_MM", "torch"),
        "threads": sorted({r[3] for r in res}),
        "cpus": sorted({r[4] for r in res}),
        "thread_budget": thread_budget,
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
        "r_over_l_source": r_over_l_source,
        "drag_normalization_ready": bool(math.isfinite(float(cfg.r_over_l))),
        "fx_last": hist[-1][1] if hist else None,
        "fx_mean_tail": (sum(tail) / len(tail)) if tail else None,
        "fx_min_tail": min(tail) if tail else None,
        "fx_max_tail": max(tail) if tail else None,
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    rec.update({k: v for k, v in dumps.items() if v is not None})
    return rec


def drag_coefficient(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """``Cd = fx / (0.5 rho u_in^2 S_wetted)``, ``S_wetted = pi D L`` with ``D = 2 r_over_l L`` (bare hull).

    Fail-closed normalisation contract: ``fx`` must be a finite real (either sign is legal), and
    ``r_over_l``, ``L``, ``u_in`` and ``rho0`` must be finite positive reals.  Non-finite values,
    zero, negative numbers, booleans and non-numeric objects raise ``ValueError`` instead of
    silently returning ``nan``/``inf`` or a finite coefficient with the wrong sign."""
    num = _require_finite_real("fx", fx)
    r = _require_positive_real("r_over_l", r_over_l)
    length = _require_positive_real("L", L)
    u = _require_positive_real("u_in", u_in)
    rho = _require_positive_real("rho0", rho0)
    return num / (0.5 * rho * u * u * math.pi * 2.0 * r * length * length)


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
        help="torch threads per rank (0 = automatic; values above the per-rank CPU budget are rejected)",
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
    ap.add_argument(
        "--max-wall",
        type=float,
        default=0.0,
        help="wall-clock deadline in seconds for the driver wait (0 disables it)",
    )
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
        max_wall=a.max_wall,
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
