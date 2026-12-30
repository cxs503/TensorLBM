"""Shape-parameter drag minimization of the bare-hull SUBOFF on the sharded differentiable step.

This module drives the NUMA-domain sharded differentiable step of :mod:`tensorlbm.suboff_ad_shard`
with a fixed initial field (a converged field of the forward-only fast path) and optimises the
shape parameters of the bare hull for the window-mean drag force under a displacement (volume)
constraint.  It only adds files: the sharded step, the single-process rollout and the fast path are
used unchanged.

Definitions (lattice units; the hull length is fixed at ``L`` by the geometry for every parameter
set, see :func:`tensorlbm.diff_voxelize.suboff_component_sdfs`):

* displaced volume ``V = sum(1 - w)`` of the fluid weight ``w`` the solver sees;
* wetted area ``S = sum |grad w|`` -- the discrete co-area estimate of the hull surface in the
  solver's own soft weight;
* objective ``J(theta) = C_S(theta) + lam * ((V(theta) - V0) / V0)^2`` with
  ``C_S = mean_window(fx) / (0.5 rho0 u_in^2 S_ref)``; ``S_ref`` and ``V0`` are the wetted area and
  the volume of the baseline shape and are constants, so a smaller hull is not an improvement;
* scaled variables ``x = theta / theta0`` (relative change of every parameter), box bounds
  ``1 - bound <= x <= 1 + bound`` and the feasible set ``|V / V0 - 1| <= tol``.

The gradient is the exact gradient of ``J`` for the window rollout started from the fixed field
(the same field for every parameter set).  A finite window makes it a biased estimate of the
gradient of the steady drag; the bias is measured, not assumed, by the audit (AD against central
differences, and the window-length sensitivity).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from typing import Any, Callable

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch
import torch.distributed as dist

from .diff_voxelize import DIFF_PARAM_NAMES
from .suboff_ad import SuboffAdConfig, SuboffAdGeometry
from .suboff_ad_shard import (
    AllReduceSum,
    HaloExchange,
    ShardPlan,
    collect_fx,
    free_port,
    merge_results,
    plan_shards,
    sharded_backward,
    sharded_rollout,
)

__all__ = [
    "HULL_PARAMS",
    "Evaluator",
    "LoopOptions",
    "load_slab",
    "project_volume",
    "revolved_hull_measure",
    "run_audit",
    "run_loop",
    "run_rank_request",
    "theta_of",
]

#: parameters that move the bare hull (the sail / fin axes do not enter the bare-hull SDF)
HULL_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _barrier(comm: HaloExchange | None) -> None:
    if comm is not None:
        dist.barrier()


def _max_over_ranks(value: float, comm: HaloExchange | None) -> float:
    if comm is None:
        return float(value)
    t = torch.tensor([float(value)], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t[0])


def _sum_over_ranks(
    grads: tuple[torch.Tensor | None, ...], comm: HaloExchange | None
) -> dict[str, float]:
    """Sum per-rank gradients of the geometry parameters over the ranks."""
    vals = torch.tensor([0.0 if g is None else float(g) for g in grads], dtype=torch.float64)
    if comm is not None:
        dist.all_reduce(vals)
    return {n: float(v) for n, v in zip(DIFF_PARAM_NAMES, vals.tolist())}


def load_slab(path: str, plan: ShardPlan, grid: Any, dtype: torch.dtype) -> torch.Tensor:
    """Local slab ``(19, nzl, ny, nx)`` of a dumped global field ``(19, nz, ny, nx)`` (``.npy``)."""
    arr = np.load(path, mmap_mode="r")
    expected = (19, int(grid.nz), int(grid.ny), int(grid.nx))
    if tuple(arr.shape) != expected:
        raise ValueError(f"{path}: shape {tuple(arr.shape)} is not {expected}")
    sl = np.ascontiguousarray(arr[:, plan.z0 : plan.z0 + plan.nzl])
    return torch.from_numpy(sl).to(dtype)


def _wetted_area(w: torch.Tensor) -> torch.Tensor:
    """``sum |grad w|`` of a (padded) weight with central differences, in lattice units."""
    gz = 0.5 * (w[2:] - w[:-2])
    gy = 0.5 * (w[:, 2:] - w[:, :-2])
    gx = 0.5 * (w[:, :, 2:] - w[:, :, :-2])
    core = (
        gz[:, 1:-1, 1:-1].square() + gy[1:-1, :, 1:-1].square() + gx[1:-1, 1:-1, :].square()
    ).sqrt()
    return core.sum()


def _volume(w: torch.Tensor, comm: HaloExchange | None) -> torch.Tensor:
    """Global displaced volume of a local weight (differentiable)."""
    v_loc = (1.0 - w).sum()
    return v_loc if comm is None else AllReduceSum.apply(v_loc, comm)


def _wetted_area_global(w: torch.Tensor, comm: HaloExchange | None) -> torch.Tensor:
    """Global wetted area of a local weight (detached; pads the slab with the neighbours' planes).

    Called after the backward pass of a window, so that its halo exchange is not part of the
    exchange count the sharded step verifies.
    """
    with torch.no_grad():
        w_ext = w.detach() if comm is None else comm.pad(w.detach())
        s_loc = _wetted_area(w_ext)
        return s_loc if comm is None else AllReduceSum.apply(s_loc, comm)


def revolved_hull_measure(
    theta: dict[str, float] | None, L: float, *, refine: int = 8, return_profile: bool = False
) -> dict[str, Any]:
    """Volume and wetted area of the hull as a surface of revolution.

    Independent of the solver grid: the fp64 hull SDF is sampled on a fine ``(r, x)`` plane
    (``refine`` samples per lattice unit), the surface radius ``r(x)`` is read off the zero level
    set and ``V = pi int r^2 dx``, ``S = 2 pi int r sqrt(1 + r'^2) dx``.  A check of the discrete
    quantities the optimiser uses, not part of the optimisation.
    """
    from .diff_voxelize import DiffParams, suboff_component_sdfs

    cfg = SuboffAdConfig(L=L, device="cpu")
    p = DiffParams.from_values(theta or {}, device="cpu", dtype=torch.float64)
    r_max = float(p.r_over_l) * float(L) / float(p.l_over_d_mult)
    # a grid of the same physical size sampled ``refine`` times finer in x and r
    lf = float(L) * refine
    nr = int(1.3 * r_max * refine) + 2
    nx = int(round(lf)) + 1
    grid = type(cfg.grid)(L=lf, nz=1, ny=nr, nx=nx, cx=lf / 2.0, cy=0.0, cz=0.0)
    sdf = suboff_component_sdfs(
        grid=grid, params=p, smooth_k=0.01, device="cpu", dtype=torch.float64
    )["hull"][0]
    r = (sdf < 0).sum(dim=0).to(torch.float64) / refine  # solid from the axis outwards
    dx = 1.0 / refine
    dr = (r[2:] - r[:-2]) / (2.0 * dx)
    rc = r[1:-1]
    volume = math.pi * float((r * r).sum()) * dx
    area = 2.0 * math.pi * float((rc * (1.0 + dr * dr).sqrt()).sum()) * dx
    out: dict[str, Any] = {
        "volume": volume,
        "wetted_area": area,
        "r_max_lu": r_max,
        "samples": [nr, nx],
    }
    if return_profile:
        out["x"] = [i * dx for i in range(nx)]
        out["r"] = [float(v) for v in r]
    return out


def theta_of(x: dict[str, float], theta0: dict[str, float]) -> dict[str, float]:
    """Scaled variables -> parameter values."""
    return {n: float(theta0[n]) * float(x[n]) for n in theta0}


# --------------------------------------------------------------------------- #
# one rank
# --------------------------------------------------------------------------- #
def _objective(
    cfg: SuboffAdConfig,
    plan: ShardPlan,
    comm: HaloExchange | None,
    sdf_dtype: str,
    *,
    theta: dict[str, float] | None,
    f0: torch.Tensor | None,
    n_steps: int,
    ref: dict[str, float],
    want_grad: bool,
) -> dict[str, Any]:
    """Window rollout from *f0* and its objective (plus the gradient when *want_grad*)."""
    dev = torch.device(cfg.device)
    geom = SuboffAdGeometry(
        cfg.grid.slab(plan.z0, plan.nzl),
        theta or {},
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=getattr(torch, sdf_dtype),
    )
    params = [getattr(geom.params, n) for n in DIFF_PARAM_NAMES]
    s_ref = float(ref.get("S_ref", 1.0))
    v0 = float(ref.get("V0", 1.0))
    lam = float(ref.get("lam", 0.0))
    ctx = torch.enable_grad() if want_grad else torch.no_grad()
    with ctx:
        t0 = time.perf_counter()
        run = sharded_rollout(
            cfg,
            plan,
            comm,
            n_steps=n_steps,
            geom=geom,
            f0=f0,
            sdf_dtype=sdf_dtype if getattr(torch, sdf_dtype) != cfg.dt else None,
        )
        vol = _volume(run.weight, comm)
        fx_loc = torch.stack(run.fx_local).mean()
        fx = fx_loc if comm is None else AllReduceSum.apply(fx_loc, comm)
        cs = fx / (0.5 * cfg.rho0 * cfg.u_in**2 * s_ref)
        dv = (vol - v0) / v0
        loss = cs + lam * dv * dv
        if run.w_touch is not None:  # keeps the weight halo exchange in the graph of every rank
            loss = loss + run.w_touch
        out: dict[str, Any] = {
            "theta": {n: float(getattr(geom.params, n).detach()) for n in DIFF_PARAM_NAMES},
            "steps": int(n_steps),
            "volume": float(vol.detach()),
            "cs": float(cs.detach()),
            "dv": float(dv.detach()),
            "J": float(loss.detach()),
        }
        if want_grad:
            gv = torch.autograd.grad(dv, params, retain_graph=True, allow_unused=True)
            out["grad_volume"] = _sum_over_ranks(gv, comm)
            out["ad_fwd_s"] = _max_over_ranks(time.perf_counter() - t0, comm)
            t1 = time.perf_counter()
            sharded_backward(loss, run, comm)
            out["ad_bwd_s"] = _max_over_ranks(time.perf_counter() - t1, comm)
            out["ad_s"] = out["ad_fwd_s"] + out["ad_bwd_s"]
            out["grads"] = {
                n: (0.0 if p.grad is None else float(p.grad))
                for n, p in zip(DIFF_PARAM_NAMES, params)
            }
        else:
            out["fwd_s"] = _max_over_ranks(time.perf_counter() - t0, comm)
    out["fx"] = collect_fx(run, comm)
    out["halo_s"] = comm.halo_s if comm is not None else 0.0
    out["wetted_area"] = float(_wetted_area_global(run.weight, comm))
    return out


def run_rank_request(
    req: dict[str, Any],
    rank: int,
    world_size: int,
    *,
    threads: int = 0,
    master_port: int | None = None,
) -> dict[str, Any]:
    """Evaluate one request (see :class:`Evaluator`) on one rank and return its record."""
    if threads:
        torch.set_num_threads(int(threads))
    cfg = SuboffAdConfig(**req["cfg"])
    sdf_dtype = req.get("sdf_dtype") or cfg.dtype
    plan = plan_shards(cfg.grid.nz, world_size)[rank]
    comm = None
    if world_size > 1:
        addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        dist.init_process_group(
            "gloo", rank=rank, world_size=world_size, init_method=f"tcp://{addr}:{master_port}"
        )
        comm = HaloExchange(plan)
    out: dict[str, Any] = {
        "rank": rank,
        "world_size": world_size,
        "L": float(cfg.L),
        "grid": [int(cfg.grid.nz), int(cfg.grid.ny), int(cfg.grid.nx)],
        "z0": plan.z0,
        "nzl": plan.nzl,
        "dtype": cfg.dtype,
        "sdf_dtype": sdf_dtype,
        "checkpoint": bool(cfg.checkpoint),
        "threads": int(torch.get_num_threads()),
        "mode": req["mode"],
        "steps": int(req.get("n_steps") or 0),
    }
    try:
        f0 = load_slab(req["f0_path"], plan, cfg.grid, cfg.dt) if req.get("f0_path") else None
        ref = req.get("ref") or {}
        mode = req["mode"]
        n_steps = int(req.get("n_steps") or 0)
        if mode == "geometry":
            geom = SuboffAdGeometry(
                cfg.grid.slab(plan.z0, plan.nzl),
                req.get("theta") or {},
                epsilon=cfg.epsilon,
                device=cfg.device,
                dtype=getattr(torch, sdf_dtype),
            )
            t0 = time.perf_counter()
            w = geom.fluid_weight(dtype=getattr(torch, sdf_dtype), device=torch.device(cfg.device))
            vol = _volume(w, comm)
            out["theta"] = {n: float(getattr(geom.params, n).detach()) for n in DIFF_PARAM_NAMES}
            out["volume"] = float(vol.detach())
            out["geometry_s"] = _max_over_ranks(time.perf_counter() - t0, comm)
            if req.get("grad"):
                params = [getattr(geom.params, n) for n in DIFF_PARAM_NAMES]
                gv = torch.autograd.grad(vol, params, allow_unused=True)
                out["grad_volume"] = _sum_over_ranks(gv, comm)
            out["wetted_area"] = float(_wetted_area_global(w, comm))
        elif mode in ("grad", "forward"):
            out.update(
                _objective(
                    cfg,
                    plan,
                    comm,
                    sdf_dtype,
                    theta=req.get("theta"),
                    f0=f0,
                    n_steps=n_steps,
                    ref=ref,
                    want_grad=(mode == "grad"),
                )
            )
        elif mode == "forward_many":
            res = []
            for th in req.get("thetas") or []:
                r = _objective(
                    cfg,
                    plan,
                    comm,
                    sdf_dtype,
                    theta=th,
                    f0=f0,
                    n_steps=n_steps,
                    ref=ref,
                    want_grad=False,
                )
                r.pop("fx", None)
                res.append(r)
            out["results"] = res
        elif mode == "audit":
            base = _objective(
                cfg,
                plan,
                comm,
                sdf_dtype,
                theta=req.get("theta"),
                f0=f0,
                n_steps=n_steps,
                ref=ref,
                want_grad=True,
            )
            out.update(base)
            fd: dict[str, Any] = {}
            theta = base["theta"]
            pairs: list[tuple[str, float]] = []
            for group in (req.get("fd") or {}).get("groups", []):
                for rel in [float(x) for x in group.get("rel_steps", [])]:
                    for name in group.get("params", []):
                        if (name, rel) not in pairs:
                            pairs.append((name, rel))
            for name, rel in pairs:
                vals = []
                for sgn in (+1.0, -1.0):
                    th = dict(theta)
                    th[name] = theta[name] * (1.0 + sgn * rel)
                    r = _objective(
                        cfg,
                        plan,
                        comm,
                        sdf_dtype,
                        theta=th,
                        f0=f0,
                        n_steps=n_steps,
                        ref=ref,
                        want_grad=False,
                    )
                    vals.append(r["J"])
                h = theta[name] * rel
                g_fd = (vals[0] - vals[1]) / (2.0 * h)
                g_ad = base["grads"][name]
                fd.setdefault(name, {})[f"{rel:g}"] = {
                    "rel_step": rel,
                    "J_plus": vals[0],
                    "J_minus": vals[1],
                    "g_fd": g_fd,
                    "g_ad": g_ad,
                    "rel_err": abs(g_fd - g_ad) / max(abs(g_ad), 1e-300),
                }
            out["fd"] = fd
        else:
            raise ValueError(f"unknown mode {mode!r}")
        out["peak_rss_mb"] = _peak_rss_mb()
    finally:
        if comm is not None:
            dist.destroy_process_group()
    return out


# --------------------------------------------------------------------------- #
# evaluator (driver side)
# --------------------------------------------------------------------------- #
class Evaluator:
    """Launch one evaluation on *world_size* ranks (in-process when ``world_size == 1``)."""

    def __init__(
        self,
        cfg_dict: dict[str, Any],
        world_size: int,
        out_dir: str,
        *,
        threads: int = 0,
        bind: str = "none",
        f0_path: str = "",
        sdf_dtype: str = "float64",
        timeout_s: float | None = None,
    ) -> None:
        self.cfg_dict = dict(cfg_dict)
        self.world_size = int(world_size)
        self.out_dir = out_dir
        self.threads = int(threads)
        self.bind = bind
        self.f0_path = f0_path
        self.sdf_dtype = sdf_dtype
        self.timeout_s = timeout_s
        self.n = 0
        os.makedirs(out_dir, exist_ok=True)

    def __call__(
        self,
        mode: str,
        *,
        theta: dict[str, float] | None = None,
        thetas: list[dict[str, float]] | None = None,
        n_steps: int = 0,
        ref: dict[str, float] | None = None,
        fd: dict[str, Any] | None = None,
        grad: bool = False,
        keep_ranks: bool = False,
    ) -> dict[str, Any]:
        self.n += 1
        req = {
            "cfg": self.cfg_dict,
            "mode": mode,
            "n_steps": int(n_steps),
            "f0_path": self.f0_path,
            "sdf_dtype": self.sdf_dtype,
            "ref": ref or {},
            "theta": theta,
            "thetas": thetas,
            "fd": fd,
            "grad": grad,
        }
        t0 = time.perf_counter()
        if self.world_size == 1:
            results = [run_rank_request(req, 0, 1, threads=self.threads)]
        else:
            tag = f"eval{self.n:04d}"
            od = os.path.join(self.out_dir, tag)
            os.makedirs(od, exist_ok=True)
            req_path = os.path.join(od, "request.json")
            with open(req_path, "w") as fh:
                json.dump(req, fh)
            port = free_port()
            use_numactl = self.bind == "numa" and shutil.which("numactl") is not None
            env = os.environ.copy()
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                env[var] = str(self.threads)
            # the ranks import the package this module was loaded from, whatever the working directory
            pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            env["PYTHONPATH"] = os.pathsep.join(
                x for x in (pkg_parent, env.get("PYTHONPATH", "")) if x
            )
            procs = []
            for r in range(self.world_size):
                cmd: list[str] = []
                if use_numactl:
                    cmd += ["numactl", f"--cpunodebind={r}", f"--membind={r}"]
                cmd += [
                    sys.executable,
                    "-m",
                    "tensorlbm.suboff_shape_opt",
                    "--role",
                    "rank",
                    "--rank",
                    str(r),
                    "--world-size",
                    str(self.world_size),
                    "--request",
                    req_path,
                    "--out-dir",
                    od,
                    "--threads",
                    str(self.threads),
                    "--master-port",
                    str(port),
                ]
                log = open(os.path.join(od, f"rank{r}.log"), "w")
                procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
            deadline = None if self.timeout_s is None else time.time() + float(self.timeout_s)
            aborted = ""
            while True:
                codes = [p.poll() for p in procs]
                if all(c is not None for c in codes):
                    break
                if deadline is not None and time.time() > deadline:
                    aborted = f"timeout after {self.timeout_s}s"
                elif any(c not in (None, 0) for c in codes):
                    aborted = "a rank exited with a non-zero status"
                if aborted:
                    time.sleep(1.0)
                    for p in procs:
                        if p.poll() is None:
                            p.kill()
                    for p in procs:
                        p.wait()
                    break
                time.sleep(0.5)
            rcs = [p.returncode for p in procs]
            results = []
            for r in range(self.world_size):
                path = os.path.join(od, f"rank{r}.json")
                if os.path.exists(path):
                    with open(path) as fh:
                        results.append(json.load(fh))
            if aborted or len(results) != self.world_size:
                raise RuntimeError(
                    f"evaluation {tag} failed ({aborted or 'missing rank records'}); return codes {rcs}"
                )
        merged = merge_results(results)
        if not keep_ranks:
            merged.pop("ranks", None)
        merged["wall_s"] = time.perf_counter() - t0
        merged["numactl"] = self.bind == "numa" and shutil.which("numactl") is not None
        return merged


# --------------------------------------------------------------------------- #
# optimiser
# --------------------------------------------------------------------------- #
def project_volume(
    x: dict[str, float],
    gv: dict[str, float],
    tol: float,
    lo: dict[str, float],
    hi: dict[str, float],
) -> dict[str, float]:
    """Euclidean projection onto a box and the linearised volume band.

    ``gv`` is the gradient of ``V / V0`` at the baseline in scaled variables; the first-order
    model is ``V / V0 ~ 1 + gv . (x - 1)``.  The historical implementation made one gradient
    correction and then clamped again, which could leave the band when the correction hit an
    active box face.  Here the box projection is checked first; if it violates the band, the
    exact projection onto the violated boundary hyperplane is found by a monotone scalar solve.
    If that hyperplane does not intersect the box, the box projection is returned.

    Inputs must be finite real mappings with identical keys, ordered bounds, and a non-negative
    finite tolerance.  Booleans and strings are rejected rather than silently coerced.  The band
    comparison uses the displacement ``gv . (point - 1)`` directly, so a small nonzero gradient
    is not mistaken for zero when ``sum(gv**2)`` underflows.
    """
    maps = (x, gv, lo, hi)
    if not all(isinstance(value, Mapping) for value in maps):
        raise TypeError("x, gv, lo, and hi must be mappings")
    if not x:
        raise ValueError("x must contain at least one parameter")
    names = tuple(x)
    expected = set(names)
    if any(set(value) != expected for value in maps[1:]):
        raise ValueError("x, gv, lo, and hi must have identical keys")

    def finite_real(value: Any, label: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{label} must be a real number, not {type(value).__name__}")
        try:
            converted = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{label} must be representable as a finite float") from error
        if not math.isfinite(converted):
            raise ValueError(f"{label} must be finite")
        return converted

    xv = {n: finite_real(x[n], f"x[{n!r}]") for n in names}
    g = {n: finite_real(gv[n], f"gv[{n!r}]") for n in names}
    lower = {n: finite_real(lo[n], f"lo[{n!r}]") for n in names}
    upper = {n: finite_real(hi[n], f"hi[{n!r}]") for n in names}
    tolerance = finite_real(tol, "tol")
    if tolerance < 0.0:
        raise ValueError("tol must be non-negative")
    for n in names:
        if lower[n] > upper[n]:
            raise ValueError(f"lo[{n!r}] must not exceed hi[{n!r}]")

    def clip(value: float, n: str) -> float:
        return min(max(value, lower[n]), upper[n])

    out = {n: clip(xv[n], n) for n in names}
    if tolerance == 0.0 or all(g[n] == 0.0 for n in names):
        return out

    def displacement(point: Mapping[str, float]) -> float:
        try:
            value = math.fsum(g[n] * (point[n] - 1.0) for n in names)
        except OverflowError as error:
            raise ValueError("linearised volume displacement overflowed") from error
        if not math.isfinite(value):
            raise ValueError("linearised volume displacement must be finite")
        return value

    # Compare the displacement itself with [-tol, tol].  Forming 1 + displacement
    # would round small but meaningful displacements back to exactly 1.
    d_box = displacement(out)
    if -tolerance <= d_box <= tolerance:
        return out
    target = tolerance if d_box > tolerance else -tolerance

    # Extremal linearised displacements attainable in the box.  A boundary outside
    # this interval means the band and box are disjoint, so the box projection is
    # the closest admissible point under the historical "box wins" convention.
    d_min = displacement({n: lower[n] if g[n] >= 0.0 else upper[n] for n in names})
    d_max = displacement({n: upper[n] if g[n] >= 0.0 else lower[n] for n in names})
    if target < d_min or target > d_max:
        return out

    # For a multiplier lambda, the box-constrained hyperplane projection has the
    # form clamp(x + lambda*gv).  Its displacement is monotone and piecewise
    # linear.  Solve the exact active set between sorted breakpoints instead of
    # bisecting the global bracket: a tiny-gradient breakpoint can otherwise
    # dominate the bracket and hide the root set by a large-gradient coordinate.
    events: list[tuple[float, str, float | None]] = []
    for n in names:
        if g[n] > 0.0:
            events.append(((lower[n] - xv[n]) / g[n], n, None))
            events.append(((upper[n] - xv[n]) / g[n], n, upper[n]))
        elif g[n] < 0.0:
            events.append(((upper[n] - xv[n]) / g[n], n, None))
            events.append(((lower[n] - xv[n]) / g[n], n, lower[n]))
    if any(not math.isfinite(event[0]) for event in events):
        raise ValueError("projection multiplier breakpoint overflowed")
    events.sort(key=lambda event: event[0])

    # State as lambda -> -infinity: positive gradients sit at their lower bound,
    # negative gradients at their upper bound, and zero gradients are irrelevant.
    active: dict[str, float | None] = {
        n: (lower[n] if g[n] > 0.0 else upper[n] if g[n] < 0.0 else None) for n in names
    }

    def point_at(multiplier: float) -> dict[str, float]:
        return {
            n: (active[n] if active[n] is not None else clip(xv[n] + multiplier * g[n], n))
            for n in names
        }

    def interval_multiplier() -> float | None:
        free = [n for n in names if active[n] is None and g[n] != 0.0]
        if not free:
            return None
        try:
            fixed = math.fsum(g[n] * (active[n] - 1.0) for n in names if active[n] is not None)
            baseline = math.fsum(g[n] * (xv[n] - 1.0) for n in free)
            delta = math.fsum((target, -fixed, -baseline))
        except (OverflowError, ValueError) as error:
            raise ValueError("projection active-set arithmetic overflowed") from error
        if not math.isfinite(delta):
            raise ValueError("projection active-set arithmetic must be finite")
        scale = max(abs(g[n]) for n in free)
        denominator = math.fsum((g[n] / scale) ** 2 for n in free)
        scaled_delta = delta / scale
        if not math.isfinite(scaled_delta):
            return math.copysign(math.inf, scaled_delta)
        multiplier = scaled_delta / scale / denominator
        if not math.isfinite(multiplier):
            return math.copysign(math.inf, multiplier)
        return multiplier

    def clamp_to_interval(multiplier: float, left: float, right: float) -> float | None:
        slack_left = (
            64.0 * sys.float_info.epsilon * max(1.0, abs(left)) if math.isfinite(left) else 0.0
        )
        slack_right = (
            64.0 * sys.float_info.epsilon * max(1.0, abs(right)) if math.isfinite(right) else 0.0
        )
        if math.isfinite(left) and multiplier < left:
            if multiplier < left - slack_left:
                return None
            multiplier = left
        if math.isfinite(right) and multiplier > right:
            if multiplier > right + slack_right:
                return None
            multiplier = right
        return multiplier

    left = -math.inf
    index = 0
    solved: float | None = None
    while index < len(events):
        right = events[index][0]
        candidate = interval_multiplier()
        if candidate is not None:
            candidate = clamp_to_interval(candidate, left, right)
            if candidate is not None:
                solved = candidate
                break
        while index < len(events) and events[index][0] == right:
            _breakpoint, name, bound = events[index]
            active[name] = bound
            index += 1
        left = right

    if solved is None:
        candidate = interval_multiplier()
        if candidate is None:
            solved = left
        else:
            solved = clamp_to_interval(candidate, left, math.inf)
            if solved is None or not math.isfinite(solved):
                raise ValueError("projection active set did not bracket the target")
    projected = point_at(solved)
    if not all(math.isfinite(projected[n]) for n in names):
        raise ValueError("projection produced a non-finite coordinate")

    # A finite box can still have no float64 point inside an extremely narrow
    # band.  Fail closed rather than returning a silently infeasible candidate.
    final_displacement = displacement(projected)
    if abs(final_displacement) > tolerance + 1.0e-12:
        raise ValueError("projection residual exceeds the absolute feasibility tolerance")
    return projected


def _directions(
    gj: dict[str, float], gv: dict[str, float], active: tuple[str, ...]
) -> list[tuple[str, dict[str, float], float]]:
    """Steepest descent and reduced (volume-tangent) gradient, both unit norm in scaled variables.

    The reduced gradient removes the component along the volume normal ``gv / |gv|``: it is the
    steepest descent direction of the objective on the surface ``V = const`` (first order).
    """
    names = list(gj)
    gnorm = math.sqrt(sum(gj[n] ** 2 for n in active))
    full = {n: (-gj[n] / gnorm if n in active else 0.0) for n in names}
    out = [("steepest", full, gnorm)]
    g2 = sum(gv[n] * gv[n] for n in names)
    if g2 <= 0.0:
        return out
    gn = math.sqrt(g2)
    gvn = sum(gj[n] * gv[n] for n in names) / gn
    red = {n: (gj[n] - gvn * gv[n] / gn) if n in active else 0.0 for n in names}
    rn = math.sqrt(sum(red[n] ** 2 for n in active))
    if rn > 1e-9 * gnorm:
        out.append(("reduced", {n: -red[n] / rn if n in active else 0.0 for n in names}, rn))
    return out


def _validate_loop_real(
    name: str,
    value: Any,
    *,
    lower: float | None = None,
    upper: float | None = None,
    strict_lower: bool = False,
    strict_upper: bool = False,
) -> float:
    """Validate one finite real optimisation control without coercing strings or booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if lower is not None and (numeric < lower or (strict_lower and numeric == lower)):
        op = ">" if strict_lower else ">="
        raise ValueError(f"{name} must be {op} {lower}")
    if upper is not None and (numeric > upper or (strict_upper and numeric == upper)):
        op = "<" if strict_upper else "<="
        raise ValueError(f"{name} must be {op} {upper}")
    return numeric


def _validate_loop_integer(name: str, value: Any, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_loop_options(opts: LoopOptions) -> None:
    """Fail closed before a loop can evaluate an empty, non-finite or unsafe request."""
    _validate_loop_integer("iters", opts.iters, minimum=0)
    _validate_loop_integer("window", opts.window, minimum=1)
    _validate_loop_integer("backtracks", opts.backtracks, minimum=0)
    _validate_loop_real("alpha0", opts.alpha0, lower=0.0, strict_lower=True)
    _validate_loop_real("tol_volume", opts.tol_volume, lower=0.0, strict_lower=True)
    _validate_loop_real(
        "bound", opts.bound, lower=0.0, upper=1.0, strict_lower=True, strict_upper=True
    )
    _validate_loop_real(
        "c1", opts.c1, lower=0.0, upper=1.0, strict_lower=True, strict_upper=True
    )
    _validate_loop_real(
        "margin", opts.margin, lower=0.0, upper=1.0, strict_lower=True, strict_upper=True
    )
    _validate_loop_real("lam_rel", opts.lam_rel, lower=0.0)
    if opts.lam is not None:
        _validate_loop_real("lam", opts.lam, lower=0.0)

    if not isinstance(opts.active, (tuple, list)) or not opts.active:
        raise ValueError("active must be a non-empty tuple or list of hull parameter names")
    if any(not isinstance(name, str) for name in opts.active):
        raise ValueError("active must contain only hull parameter names")
    if len(set(opts.active)) != len(opts.active):
        raise ValueError("active must not contain duplicate parameter names")
    unknown = sorted(set(opts.active) - set(HULL_PARAMS))
    if unknown:
        raise ValueError(f"active contains unknown hull parameter(s): {', '.join(unknown)}")
    opts.active = tuple(opts.active)

    if opts.x_start is not None:
        if not isinstance(opts.x_start, Mapping):
            raise ValueError("x_start must be a mapping of scaled parameter names to finite values")
        lo = 1.0 - float(opts.bound)
        hi = 1.0 + float(opts.bound)
        validated: dict[str, float] = {}
        for name, value in opts.x_start.items():
            if not isinstance(name, str):
                raise ValueError("x_start must contain only parameter names")
            numeric = _validate_loop_real(f"x_start.{name}", value, lower=lo, upper=hi)
            validated[name] = numeric
        opts.x_start = validated


@dataclass
class LoopOptions:
    iters: int = 6
    window: int = 4
    alpha0: float = 0.02
    backtracks: int = 6
    tol_volume: float = 0.01
    bound: float = 0.10
    c1: float = 1e-4
    margin: float = 0.95  # the linearised projection aims at margin * tol, the true dv is checked
    lam_rel: float = 10.0
    active: tuple[str, ...] = HULL_PARAMS
    x_start: dict[str, float] | None = None  # resume from scaled variables
    lam: float | None = None  # fixed penalty weight (resume: the weight of the first run)

    def __post_init__(self) -> None:
        _validate_loop_options(self)


def run_loop(
    evaluate: Callable[..., dict[str, Any]],
    theta0: dict[str, float],
    ref0: dict[str, float],
    opts: LoopOptions,
    *,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Projected gradient with backtracking on the window objective.

    ``evaluate(mode, ...)`` is an :class:`Evaluator`.  One gradient evaluation and one batch of
    forward-only trial evaluations per iteration; the feasible Armijo trial with the lowest
    objective is accepted.
    """
    if not isinstance(opts, LoopOptions):
        raise ValueError("opts must be a LoopOptions instance")
    if not callable(evaluate):
        raise ValueError("evaluate must be callable")
    # Revalidate mutable dataclass fields at the public entry point as well as at construction.
    _validate_loop_options(opts)
    if not isinstance(theta0, Mapping) or set(theta0) != set(DIFF_PARAM_NAMES):
        raise ValueError("theta0 must contain exactly the differentiable SUBOFF parameter names")
    for name in DIFF_PARAM_NAMES:
        _validate_loop_real(f"theta0.{name}", theta0[name], lower=0.0, strict_lower=True)
    if not isinstance(ref0, Mapping):
        raise ValueError("ref0 must be a mapping")
    for name in ("V0", "S_ref"):
        if name not in ref0:
            raise ValueError(f"ref0 is missing required key {name!r}")
        _validate_loop_real(f"ref0.{name}", ref0[name], lower=0.0, strict_lower=True)
    if "lam" in ref0:
        _validate_loop_real("ref0.lam", ref0["lam"], lower=0.0)
    if opts.x_start is not None and set(opts.x_start) != set(theta0):
        raise ValueError("x_start must contain exactly the same parameter names as theta0")

    names = list(theta0)
    lo = {n: 1.0 - opts.bound for n in names}
    hi = {n: 1.0 + opts.bound for n in names}
    x = (
        {n: 1.0 for n in names}
        if opts.x_start is None
        else {n: float(opts.x_start[n]) for n in names}
    )
    ref = dict(ref0)
    if opts.lam is not None:
        ref["lam"] = float(opts.lam)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    cs0: float | None = None
    stop = ""
    for it in range(opts.iters + 1):
        t0 = time.perf_counter()
        r = evaluate("grad", theta=theta_of(x, theta0), n_steps=opts.window, ref=ref)
        if cs0 is None:
            cs0 = r["cs"]
            if opts.lam is None:
                ref["lam"] = (
                    opts.lam_rel * cs0
                )  # dv = 0 at the baseline: J and its gradient are unchanged
        lam = float(ref.get("lam", 0.0))
        gv = {n: r["grad_volume"][n] * theta0[n] for n in names}
        gj = {n: r["grads"][n] * theta0[n] for n in names}
        gcs = {n: gj[n] - 2.0 * lam * r["dv"] * gv[n] for n in names}
        gnorm = math.sqrt(sum(gj[n] ** 2 for n in opts.active))
        rec: dict[str, Any] = {
            "iter": it,
            "x": dict(x),
            "theta": r["theta"],
            "J": r["J"],
            "cs": r["cs"],
            "dv": r["dv"],
            "volume": r["volume"],
            "wetted_area": r["wetted_area"],
            "grad_norm": gnorm,
            "grad_J_scaled": gj,
            "grad_cs_scaled": gcs,
            "grad_volume_scaled": gv,
            "fx_window": r.get("fx"),
            "ad_s": r.get("ad_s"),
            "peak_rss_mb_max": r.get("peak_rss_mb_max"),
            "threads": r.get("threads"),
        }
        if best is None or r["J"] < best["J"]:
            best = dict(rec)
        if it == opts.iters:
            rec["accepted"] = "final evaluation"
            history.append(rec)
            if log:
                log(rec)
            break
        if not math.isfinite(gnorm) or gnorm <= 0.0:
            stop = "zero or non-finite gradient"
            rec["accepted"] = stop
            history.append(rec)
            if log:
                log(rec)
            break
        dirs = _directions(gj, gv, opts.active)
        rec["grad_norm_reduced"] = dirs[-1][2] if dirs[-1][0] == "reduced" else 0.0
        cands = []
        for label, d, _ in dirs:
            for k in range(opts.backtracks + 1):
                alpha = opts.alpha0 * 0.5**k
                xt = project_volume(
                    {n: x[n] + alpha * d[n] for n in names},
                    gv,
                    opts.tol_volume * opts.margin,
                    lo,
                    hi,
                )
                cands.append((label, alpha, xt))
        rf = evaluate(
            "forward_many",
            thetas=[theta_of(xt, theta0) for _, _, xt in cands],
            n_steps=opts.window,
            ref=ref,
        )
        chosen = None
        relaxed = None
        trials = []
        for (label, alpha, xt), rr in zip(cands, rf["results"]):
            slope = sum(gj[n] * (xt[n] - x[n]) for n in names)
            feasible = abs(rr["dv"]) <= opts.tol_volume + 1e-9
            armijo = rr["J"] <= r["J"] + opts.c1 * slope
            trials.append(
                {
                    "direction": label,
                    "alpha": alpha,
                    "x": xt,
                    "J": rr["J"],
                    "cs": rr["cs"],
                    "dv": rr["dv"],
                    "slope": slope,
                    "feasible": feasible,
                    "armijo": armijo,
                }
            )
            if feasible and armijo and (chosen is None or rr["J"] < chosen[3]["J"]):
                chosen = (label, alpha, xt, rr, "armijo")
            if feasible and rr["J"] < r["J"] and (relaxed is None or rr["J"] < relaxed[3]["J"]):
                relaxed = (label, alpha, xt, rr, "relaxed")
        if chosen is None:
            chosen = relaxed
        if chosen is None:
            stop = "no feasible trial decreased J"
            rec["trials"] = trials
            rec["accepted"] = stop
            history.append(rec)
            if log:
                log(rec)
            break
        label, alpha, xt, rr, how = chosen
        rec["trials"] = trials
        rec["direction"] = label
        rec["alpha"] = alpha
        rec["accepted"] = how
        rec["J_next"] = rr["J"]
        rec["wall_s"] = time.perf_counter() - t0
        history.append(rec)
        if log:
            log(rec)
        x = xt
    return {
        "options": {**asdict(opts), "active": list(opts.active)},
        "reference": ref,
        "theta0": theta0,
        "history": history,
        "best": best,
        "theta_final": theta_of(x, theta0),
        "x_final": x,
        "stop": stop,
    }


def run_loop_state(record: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Partial loop record after one iteration (the driver saves it after every iteration)."""
    loop = record.get("loop") or {"history": []}
    hist = [h for h in loop["history"] if h["iter"] != rec["iter"]] + [rec]
    hist.sort(key=lambda h: h["iter"])
    x = rec["x"] if rec.get("direction") else loop.get("x_final", rec["x"])
    return {
        "history": hist,
        "theta_final": theta_of(x, record["theta0"]),
        "x_final": x,
        "stop": "" if rec.get("direction") else rec["accepted"],
        "reference": loop.get("reference", record["reference"]),
    }


def run_audit(
    evaluate: Callable[..., dict[str, Any]],
    theta: dict[str, float] | None,
    windows: list[int],
    fd_groups: list[dict[str, Any]],
    ref: dict[str, float],
    log: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """AD gradient against central differences for every window of *windows*.

    ``fd_groups`` is a list of ``{"params": [...], "rel_steps": [...]}``; every (parameter, relative
    step) pair is differenced once per window.
    """
    rows = []
    for w in windows:
        r = evaluate(
            "audit",
            theta=theta,
            n_steps=int(w),
            ref=ref,
            fd={"groups": [dict(g) for g in fd_groups]},
        )
        rows.append(r)
        if log:
            log({"windows": rows, "fd_groups": [dict(g) for g in fd_groups]})
    return {"windows": rows, "fd_groups": [dict(g) for g in fd_groups]}


# --------------------------------------------------------------------------- #
# analysis of a finished audit (evidence tables; no hand-copied numbers)
# --------------------------------------------------------------------------- #
def _read_fx(path: str) -> dict[int, float]:
    out: dict[int, float] = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            out[int(p[0])] = float(p[1])
    return out


def fx_consistency(row: dict[str, Any], fx_fast: dict[int, float], f0_step: int) -> dict[str, Any]:
    """Relative deviation of the differentiable step from the fast path on the same field.

    Only the steps present in *fx_fast* are compared (the fast-path history may end before the
    window does); the record states how many steps were compared.
    """
    w = int(row["steps"])
    first = f0_step + 1
    ks = [k for k in range(first, first + w) if k in fx_fast]
    rel = [abs(a - fx_fast[k]) / abs(fx_fast[k]) for k, a in zip(ks, row["fx"])]
    return {
        "W": w,
        "f0_step": f0_step,
        "n_compared": len(ks),
        "fx_ad_first": row["fx"][0],
        "fx_fast_first": fx_fast[first] if first in fx_fast else None,
        "rel_first": rel[0] if rel else None,
        "max_rel": max(rel) if rel else None,
    }


def summarize_audit(
    raw: dict[str, Any],
    *,
    fx_fast: dict[int, float] | None = None,
    fx_history: dict[int, float] | None = None,
    fp64_raw: dict[str, Any] | None = None,
    flow_through: int = 2000,
    f0_step: int | None = None,
    consistency: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Turn the driver records of an audit into the evidence tables.

    ``consistency`` = ``{"raw": <audit record>, "fx_fast": {step: fx}, "f0_step": n}`` is the
    separate forward window used for the consistency check against the fast path.
    """
    rows = raw["audit"]["windows"]
    theta0 = raw["theta0"]
    ref = raw["reference"]
    rv = raw.get("revolved_measure") or {}
    out: dict[str, Any] = {
        "L": raw["L"],
        "grid": raw["grid"],
        "world_size": raw["world_size"],
        "threads": raw["threads"],
        "dtype": raw.get("dtype", "float32"),
        "f0": raw.get("f0"),
        "theta0": theta0,
        "reference": {
            "V0": ref["V0"],
            "S_ref": ref["S_ref"],
            "volume_revolved": rv.get("volume"),
            "wetted_area_revolved": rv.get("wetted_area"),
            "volume_rel": (ref["V0"] / rv["volume"] - 1.0) if rv.get("volume") else None,
            "wetted_area_rel": (ref["S_ref"] / rv["wetted_area"] - 1.0)
            if rv.get("wetted_area")
            else None,
        },
        "windows": [int(r["steps"]) for r in rows],
    }
    table = []
    for r in rows:
        w = int(r["steps"])
        for name in DIFF_PARAM_NAMES:
            cell = {
                "param": name,
                "W": w,
                "g_ad": r["grads"][name],
                "g_ad_scaled": r["grads"][name] * theta0[name],
                "J": r["J"],
                "cs": r["cs"],
                "ad_fwd_s": r.get("ad_fwd_s"),
                "ad_bwd_s": r.get("ad_bwd_s"),
                "ad_s": r.get("ad_s"),
                "halo_s": r.get("halo_s"),
                "peak_rss_mb_max": r.get("peak_rss_mb_max"),
                "wall_s": r.get("wall_s"),
            }
            for step, v in sorted(
                (r.get("fd") or {}).get(name, {}).items(), key=lambda kv: float(kv[0])
            ):
                cell[f"g_fd_{step}"] = v["g_fd"]
                cell[f"rel_{step}"] = v["rel_err"]
            table.append(cell)
    out["table"] = table
    # window sensitivity in scaled variables (relative change of every hull parameter)
    sens: dict[str, Any] = {"params": list(HULL_PARAMS), "scaled_grad": {}, "rel_change": {}}
    for r in rows:
        sens["scaled_grad"][str(int(r["steps"]))] = [r["grads"][n] * theta0[n] for n in HULL_PARAMS]
    ws = [int(r["steps"]) for r in rows]
    for a, b in zip(ws[:-1], ws[1:]):
        ga, gb = sens["scaled_grad"][str(a)], sens["scaled_grad"][str(b)]
        sens["rel_change"][f"{a}_to_{b}"] = [
            (gb[i] - ga[i]) / abs(gb[i]) if abs(gb[i]) > 0 else None for i in range(len(ga))
        ]
        na = math.sqrt(sum(x * x for x in ga))
        nb = math.sqrt(sum(x * x for x in gb))
        sens[f"cosine_{a}_{b}"] = (
            sum(x * y for x, y in zip(ga, gb)) / (na * nb) if na and nb else None
        )
    sens["rel_change_last_vs_first"] = [
        (sens["scaled_grad"][str(ws[-1])][i] - sens["scaled_grad"][str(ws[0])][i])
        / abs(sens["scaled_grad"][str(ws[-1])][i])
        for i in range(len(HULL_PARAMS))
    ]
    out["window_sensitivity"] = sens
    # one-step consistency of the differentiable step with the fast path on the same field
    if consistency is not None:
        row = consistency["raw"]["audit"]["windows"][0]
        out["fx_consistency"] = [
            fx_consistency(row, consistency["fx_fast"], int(consistency["f0_step"]))
        ]
    elif fx_fast:
        if f0_step is None:
            f0_step = max(fx_history) if fx_history else 8000
        out["fx_consistency"] = [fx_consistency(r, fx_fast, f0_step) for r in rows]
    if fx_history:
        steps = sorted(fx_history)
        n_ft = steps[-1] // flow_through
        means = []
        for k in range(n_ft):
            vals = [fx_history[s] for s in steps if k * flow_through < s <= (k + 1) * flow_through]
            means.append(sum(vals) / len(vals))
        out["fast_path"] = {
            "steps": steps[-1],
            "flow_through_steps": flow_through,
            "flow_through_mean_fx": means,
            "last_fx": fx_history[steps[-1]],
            "drift_last_two": (means[-1] - means[-2]) / abs(means[-1]) if n_ft >= 2 else None,
        }
    if fp64_raw:
        r = fp64_raw["audit"]["windows"][0]
        out["fp64_check"] = {
            "W": int(r["steps"]),
            "J": r["J"],
            "params": {
                n: {
                    "g_ad": r["grads"][n],
                    "g_fd": r["fd"][n]["0.001"]["g_fd"],
                    "rel_err": r["fd"][n]["0.001"]["rel_err"],
                }
                for n in (r.get("fd") or {})
            },
            "ad_s": r.get("ad_s"),
        }
    return out


def summarize_loop(raw: dict[str, Any]) -> dict[str, Any]:
    """Compact record of an optimisation loop (one row per iteration)."""
    loop = raw["loop"]
    rows = []
    for r in loop["history"]:
        trials = r.get("trials") or []
        rows.append(
            {
                "iter": r["iter"],
                "J": r["J"],
                "cs": r["cs"],
                "dv": r["dv"],
                "volume": r["volume"],
                "wetted_area": r["wetted_area"],
                "grad_norm": r["grad_norm"],
                "grad_norm_reduced": r.get("grad_norm_reduced"),
                "direction": r.get("direction"),
                "alpha": r.get("alpha"),
                "accepted": r["accepted"],
                "n_trials": len(trials),
                "n_feasible": sum(1 for t in trials if t["feasible"]),
                "n_armijo": sum(1 for t in trials if t["feasible"] and t["armijo"]),
                "ad_s": r.get("ad_s"),
                "wall_s": r.get("wall_s"),
                "peak_rss_mb_max": r.get("peak_rss_mb_max"),
                "theta": r["theta"],
                "grad_cs_scaled": r["grad_cs_scaled"],
                "grad_volume_scaled": r["grad_volume_scaled"],
                "trials": trials,
            }
        )
    return {
        "L": raw["L"],
        "grid": raw["grid"],
        "world_size": raw["world_size"],
        "threads": raw["threads"],
        "dtype": raw.get("dtype"),
        "f0": raw.get("f0"),
        "options": loop["options"],
        "reference": loop["reference"],
        "revolved_measure": raw.get("revolved_measure"),
        "theta0": loop["theta0"],
        "theta_final": loop["theta_final"],
        "x_final": loop["x_final"],
        "stop": loop["stop"],
        "wall_s": raw.get("wall_s"),
        "history": rows,
    }


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Markdown table with a fixed number of significant digits (program output)."""

    def fmt(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            if v != 0.0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
                return f"{v:.3e}"
            return f"{v:.4f}"
        return str(v)

    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(out)


def geometry_markdown(rows: list[dict[str, Any]]) -> str:
    """Markdown table of the geometry check (grid measures against the revolved hull)."""
    return md_table(
        ["L", "grid", "V grid", "V revolved", "rel.", "S grid", "S revolved", "rel."],
        [
            [
                r["L"],
                "x".join(str(v) for v in r["grid"]),
                r["volume_grid"],
                r["volume_revolved"],
                r["volume_rel"],
                r["wetted_area_grid"],
                r["wetted_area_revolved"],
                r["wetted_area_rel"],
            ]
            for r in rows
        ],
    )


def audit_markdown(out: dict[str, Any]) -> str:
    """Markdown tables of :func:`summarize_audit` (generated from the evidence record)."""
    ref = out["reference"]
    parts = ["**Reference geometry (baseline shape).**", ""]
    parts.append(
        md_table(
            ["V0 (cells)", "S_ref (cells^2)", "V revolved", "rel.", "S revolved", "rel."],
            [
                [
                    ref["V0"],
                    ref["S_ref"],
                    ref["volume_revolved"],
                    ref["volume_rel"],
                    ref["wetted_area_revolved"],
                    ref["wetted_area_rel"],
                ]
            ],
        )
    )
    parts += [
        "",
        "**Gradient audit: AD against central differences** (scaled variables x = theta / theta0).",
        "",
    ]
    rows = []
    for c in out["table"]:
        rows.append(
            [
                c["param"],
                c["W"],
                c["g_ad_scaled"],
                c.get("g_fd_0.001", 0.0) * out["theta0"][c["param"]],
                c.get("rel_0.001"),
                c.get("g_fd_0.01", 0.0) * out["theta0"][c["param"]] if "g_fd_0.01" in c else None,
                c.get("rel_0.01"),
            ]
        )
    parts.append(
        md_table(
            ["param", "W", "g_AD", "g_FD (1e-3)", "rel. dev.", "g_FD (1e-2)", "rel. dev."], rows
        )
    )
    sens = out["window_sensitivity"]
    ws = [str(w) for w in out["windows"]]
    rows = []
    for i, name in enumerate(sens["params"]):
        rows.append(
            [name]
            + [sens["scaled_grad"][w][i] for w in ws]
            + [
                sens["rel_change"].get(f"{a}_to_{b}", [None] * 4)[i]
                for a, b in zip(ws[:-1], ws[1:])
            ]
        )
    parts += [
        "",
        "**Window-length sensitivity** (scaled gradient, relative change between consecutive windows).",
        "",
    ]
    parts.append(
        md_table(
            ["param"] + [f"W={w}" for w in ws] + [f"{a}->{b}" for a, b in zip(ws[:-1], ws[1:])],
            rows,
        )
    )
    parts += [
        "",
        "Cosine between the scaled gradient vectors: "
        + ", ".join(f"{a}-{b}: {sens.get(f'cosine_{a}_{b}'):.4f}" for a, b in zip(ws[:-1], ws[1:]))
        + ".",
        "",
    ]
    rows = []
    for w in out["table"][:: len(out["theta0"])]:
        rows.append(
            [
                w["W"],
                w["J"],
                w["ad_fwd_s"],
                w["ad_bwd_s"],
                w["ad_s"],
                w["halo_s"],
                w["peak_rss_mb_max"],
                w["wall_s"],
            ]
        )
    parts += [
        "**Cost of one AD step** (worst rank; wall clock of the whole evaluation in the last column).",
        "",
    ]
    parts.append(
        md_table(
            [
                "W",
                "J",
                "AD fwd (s)",
                "AD bwd (s)",
                "AD total (s)",
                "halo (s)",
                "peak RSS (MB)",
                "eval wall (s)",
            ],
            rows,
        )
    )
    if "fx_consistency" in out:
        rows = [
            [c["W"], c["fx_ad_first"], c["fx_fast_first"], c["rel_first"], c["max_rel"]]
            for c in out["fx_consistency"]
        ]
        parts += [
            "",
            f"**Consistency of the differentiable step with the fast path on the same field** (first step of the window; the field is the state after step {out['fx_consistency'][0]['f0_step']} of the fast path).",
            "",
        ]
        parts.append(
            md_table(
                [
                    "W",
                    "fx AD",
                    "fx fast path",
                    "rel. dev. first step",
                    "max rel. dev. over the window",
                ],
                rows,
            )
        )
    if "fast_path" in out:
        fp = out["fast_path"]
        rows = [[k + 1, m] for k, m in enumerate(fp["flow_through_mean_fx"])]
        parts += [
            "",
            f"**Fast-path baseline from rest** ({fp['steps']} steps, {fp['flow_through_steps']} steps per flow-through).",
            "",
        ]
        parts.append(md_table(["flow-through", "mean fx"], rows))
        parts.append("")
        parts.append(
            f"Drift between the last two flow-throughs: {fp['drift_last_two']:.3e} (relative)."
        )
    if "fp64_check" in out:
        rows = [
            [n, v["g_ad"] * out["theta0"][n], v["g_fd"] * out["theta0"][n], v["rel_err"]]
            for n, v in out["fp64_check"]["params"].items()
        ]
        parts += [
            "",
            f"**fp64 state, W={out['fp64_check']['W']}**: AD against central differences at 1e-3.",
            "",
        ]
        parts.append(md_table(["param", "g_AD", "g_FD (1e-3)", "rel. dev."], rows))
    return "\n".join(parts) + "\n"


def loop_markdown(out: dict[str, Any]) -> str:
    """Markdown table of the loop trajectory."""
    rows = []
    for r in out["history"]:
        rows.append(
            [
                r["iter"],
                r["J"],
                r["cs"],
                r["dv"],
                r["grad_norm"],
                r["grad_norm_reduced"],
                r["direction"],
                r["alpha"],
                r["accepted"],
                r["n_feasible"],
                r["n_armijo"],
                r["n_trials"],
                r["wall_s"],
            ]
        )
    parts = [
        "**Loop trajectory** (W = %d, %d iterations requested; `cs` is the drag coefficient on the baseline wetted area, `dv` the relative volume change)."
        % (out["options"]["window"], out["options"]["iters"]),
        "",
    ]
    parts.append(
        md_table(
            [
                "iter",
                "J",
                "C_S",
                "dV/V",
                "|g|",
                "|g_red|",
                "direction",
                "step",
                "accepted",
                "feasible",
                "Armijo",
                "trials",
                "wall (s)",
            ],
            rows,
        )
    )
    t0, t1 = out["theta0"], out["theta_final"]
    parts += ["", "**Parameters** (baseline -> final).", ""]
    parts.append(
        md_table(
            ["param", "theta0", "theta final", "x final"],
            [[n, t0[n], t1[n], out["x_final"][n]] for n in t0],
        )
    )
    return "\n".join(parts) + "\n"


def final_markdown(out: dict[str, Any]) -> str:
    """Markdown table of the final fast-path evaluation."""
    rows = []
    for name, r in out["runs"].items():
        rows.append(
            [name, r["steps"], r["last_fx"], r["converged_fx"], r.get("cs"), r["drift_last_two"]]
            + [m for m in r["flow_through_mean_fx"]]
        )
    n_ft = max(len(r["flow_through_mean_fx"]) for r in out["runs"].values())
    parts = [
        "**Final evaluation with the fast path from rest** (converged fx = mean of the last flow-through).",
        "",
    ]
    parts.append(
        md_table(
            ["run", "steps", "last fx", "converged fx", "C_S", "drift (last two FT)"]
            + [f"FT{k + 1} mean fx" for k in range(n_ft)],
            rows,
        )
    )
    parts += ["", "**Groups.**", ""]
    parts.append(
        md_table(
            ["group", "runs", "mean converged fx", "repeat spread (rel.)", "max drift (rel.)"],
            [
                [g, len(v["runs"]), v["mean"], v["spread_rel"], v["max_abs_drift"]]
                for g, v in out["groups"].items()
            ],
        )
    )
    if "improvement_rel" in out:
        parts += [
            "",
            f"Improvement of the second group over the first: {out['improvement_rel']:.4e} (relative). Ratio to the repeat spread: {out['improvement_vs_spread']}; ratio to the convergence drift: {out['improvement_vs_drift']}.",
        ]
    return "\n".join(parts) + "\n"


def summarize_final(
    runs: dict[str, dict[int, float]],
    *,
    flow_through: int = 2000,
    s_ref: float | None = None,
    rho0: float = 1.0,
    u_in: float = 0.06,
) -> dict[str, Any]:
    """Converged drag of several fast-path runs of the same length.

    Every run is summarised by its flow-through means; the converged drag is the mean of the last
    flow-through.  Runs are grouped by the prefix of their name (``base_...``, ``opt_...``); the
    spread inside a group is the repeat noise, the drift between the last two flow-throughs is the
    convergence uncertainty.
    """
    q = 0.5 * rho0 * u_in**2
    out: dict[str, Any] = {"flow_through_steps": flow_through, "runs": {}, "groups": {}}
    for name, hist in runs.items():
        steps = sorted(hist)
        last = steps[-1]
        n_ft = last // flow_through
        means = []
        for k in range(n_ft - 1, -1, -1):  # flow-throughs counted back from the end of the run
            vals = [
                hist[s]
                for s in steps
                if last - (k + 1) * flow_through < s <= last - k * flow_through
            ]
            if vals:
                means.append(sum(vals) / len(vals))
        n_ft = len(means)
        rec = {
            "steps": steps[-1],
            "flow_through_mean_fx": means,
            "last_fx": hist[steps[-1]],
            "converged_fx": means[-1],
            "drift_last_two": (means[-1] - means[-2]) / abs(means[-1]) if n_ft >= 2 else None,
        }
        if s_ref:
            rec["cs"] = means[-1] / (q * s_ref)
        out["runs"][name] = rec
        out["groups"].setdefault(name.split("_")[0], []).append(name)
    for group, names in out["groups"].items():
        vals = [out["runs"][n]["converged_fx"] for n in names]
        mean = sum(vals) / len(vals)
        out["groups"][group] = {
            "runs": names,
            "converged_fx": vals,
            "mean": mean,
            "spread_rel": (max(vals) - min(vals)) / abs(mean) if len(vals) > 1 else 0.0,
            "max_abs_drift": max(abs(out["runs"][n]["drift_last_two"] or 0.0) for n in names),
        }
    groups = list(out["groups"])
    if len(groups) >= 2:
        base, opt = out["groups"][groups[0]]["mean"], out["groups"][groups[1]]["mean"]
        out["improvement_rel"] = (base - opt) / abs(base)
        spread = max(out["groups"][g]["spread_rel"] for g in groups[:2])
        out["improvement_vs_spread"] = (
            None if spread <= 0.0 else abs(base - opt) / (abs(base) * spread)
        )
        out["improvement_vs_drift"] = abs(base - opt) / max(
            abs(base) * max(out["groups"][g]["max_abs_drift"] for g in groups[:2]), 1e-300
        )
    return out


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #
def _cfg_dict(
    L: float, *, n_steps: int = 1, checkpoint: bool = True, dtype: str = "float32"
) -> dict[str, Any]:
    return {
        "L": float(L),
        "n_steps": int(n_steps),
        "device": "cpu",
        "dtype": dtype,
        "form": "split",
        "init": "rest",
        "checkpoint": bool(checkpoint),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--role",
        default="micro",
        choices=["rank", "micro", "audit", "loop", "geometry", "summarize"],
    )
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--bind", default="none", choices=["none", "numa"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--f0", default="", help="dumped global field (19, nz, ny, nx) .npy")
    ap.add_argument("--out-dir", default="shape_opt_out")
    ap.add_argument("--out", default="", help="write the driver record here (JSON)")
    ap.add_argument(
        "--final", default="", help="'<name>=<fx file>,...' runs of the final evaluation"
    )
    ap.add_argument("--s-ref", type=float, default=0.0)
    ap.add_argument("--markdown", action="store_true", help="print markdown tables instead of JSON")
    ap.add_argument("--loop-raw", default="")
    ap.add_argument("--geometry", default="")
    ap.add_argument("--consistency-raw", default="")
    ap.add_argument("--consistency-fx", default="")
    ap.add_argument("--consistency-f0-step", type=int, default=0)
    ap.add_argument("--audit-raw", default="")
    ap.add_argument("--audit-fp64", default="")
    ap.add_argument("--fx-fast", default="")
    ap.add_argument("--fx-history", default="")
    ap.add_argument("--flow-through", type=int, default=2000)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument(
        "--no-geom-grad",
        action="store_true",
        help="skip the volume gradient of the baseline geometry (the audit and loop roles do not "
        "use it; it keeps the fp64 SDF graph alive and roughly doubles the geometry peak memory)",
    )
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--theta0", default="", help="JSON object of baseline parameter values")
    ap.add_argument("--windows", default="4", help="AD window length(s), comma separated")
    ap.add_argument("--fd-params", default=",".join(DIFF_PARAM_NAMES))
    ap.add_argument("--fd-steps", default="1e-3")
    ap.add_argument(
        "--fd-extra", default="", help="second difference group '<p1,p2>:<step>' (e.g. 'a,b:1e-2')"
    )
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--alpha0", type=float, default=0.02)
    ap.add_argument("--backtracks", type=int, default=4)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--bound", type=float, default=0.10)
    ap.add_argument("--lam-rel", type=float, default=10.0)
    ap.add_argument("--x-start", default="", help="JSON object of scaled variables to resume from")
    ap.add_argument("--lam", type=float, default=0.0, help="fixed penalty weight (resume)")
    ap.add_argument("--timeout", type=float, default=None)
    # rank
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--request", default="")
    ap.add_argument("--master-port", type=int, default=0)
    args = ap.parse_args(argv)

    if args.role == "rank":
        with open(args.request) as fh:
            req = json.load(fh)
        res = run_rank_request(
            req,
            args.rank,
            args.world_size,
            threads=args.threads,
            master_port=args.master_port or None,
        )
        with open(os.path.join(args.out_dir, f"rank{args.rank}.json"), "w") as fh:
            json.dump(res, fh)
        return 0

    if args.role == "summarize" and args.geometry:
        with open(args.geometry) as fh:
            rows = json.load(fh)["rows"]
        print(geometry_markdown(rows))
        return 0

    if args.role == "summarize" and args.final:
        runs = {}
        for item in args.final.split(","):
            name, path = item.split("=")
            runs[name] = _read_fx(path)
        out = summarize_final(runs, flow_through=args.flow_through, s_ref=args.s_ref or None)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(final_markdown(out) if args.markdown else json.dumps(out, indent=1)[:3500])
        return 0

    if args.role == "summarize" and args.loop_raw:
        with open(args.loop_raw) as fh:
            raw = json.load(fh)
        out = summarize_loop(raw)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(
            loop_markdown(out)
            if args.markdown
            else json.dumps({k: v for k, v in out.items() if k != "history"}, indent=1)[:3500]
        )
        return 0

    if args.role == "summarize":
        with open(args.audit_raw) as fh:
            raw = json.load(fh)
        fp64 = None
        if args.audit_fp64:
            with open(args.audit_fp64) as fh:
                fp64 = json.load(fh)
        cons = None
        if args.consistency_raw:
            with open(args.consistency_raw) as fh:
                cons = {
                    "raw": json.load(fh),
                    "fx_fast": _read_fx(args.consistency_fx),
                    "f0_step": args.consistency_f0_step,
                }
        out = summarize_audit(
            raw,
            fx_fast=_read_fx(args.fx_fast) if args.fx_fast else None,
            fx_history=_read_fx(args.fx_history) if args.fx_history else None,
            fp64_raw=fp64,
            flow_through=args.flow_through,
            consistency=cons,
        )
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(
            audit_markdown(out)
            if args.markdown
            else json.dumps({k: out[k] for k in out if k != "table"}, indent=1)[:3000]
        )
        return 0

    if args.role == "geometry":
        rows = []
        for L in [float(x) for x in args.windows.split(",") if x]:
            cfg = _cfg_dict(L, checkpoint=not args.no_checkpoint)
            g = Evaluator(cfg, 1, args.out_dir, threads=args.threads)("geometry", theta=None)
            rv = revolved_hull_measure(None, L)
            rows.append(
                {
                    "L": L,
                    "grid": g["grid"],
                    "volume_grid": g["volume"],
                    "wetted_area_grid": g["wetted_area"],
                    "volume_revolved": rv["volume"],
                    "wetted_area_revolved": rv["wetted_area"],
                    "volume_rel": g["volume"] / rv["volume"] - 1.0,
                    "wetted_area_rel": g["wetted_area"] / rv["wetted_area"] - 1.0,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump({"rows": rows}, fh, indent=1)
        return 0

    cfg = _cfg_dict(args.L, checkpoint=not args.no_checkpoint, dtype=args.dtype)
    ev = Evaluator(
        cfg,
        args.world_size,
        args.out_dir,
        threads=args.threads,
        bind=args.bind,
        f0_path=args.f0,
        timeout_s=args.timeout,
    )
    theta0 = json.loads(args.theta0) if args.theta0 else None
    t0 = time.perf_counter()
    g = ev("geometry", theta=theta0, grad=not args.no_geom_grad, keep_ranks=True)
    theta0 = g["theta"]
    ref = {"V0": g["volume"], "S_ref": g["wetted_area"], "lam": 0.0}
    record: dict[str, Any] = {
        "role": args.role,
        "L": args.L,
        "world_size": args.world_size,
        "threads": args.threads,
        "grid": g["grid"],
        "dtype": args.dtype,
        "f0": os.path.basename(args.f0) if args.f0 else "initial_field(rest)",
        "theta0": theta0,
        "reference": ref,
        "revolved_measure": revolved_hull_measure(theta0, args.L),
        "geometry_s": g.get("geometry_s"),
    }

    def save() -> None:
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as fh:
                json.dump(record, fh, indent=1)

    if args.role == "audit":
        windows = [int(x) for x in args.windows.split(",") if x]
        groups = [
            {
                "params": [x for x in args.fd_params.split(",") if x],
                "rel_steps": [float(x) for x in args.fd_steps.split(",") if x],
            }
        ]
        if args.fd_extra:
            names, step = args.fd_extra.split(":")
            groups.append(
                {"params": [x for x in names.split(",") if x], "rel_steps": [float(step)]}
            )
        record["audit"] = run_audit(
            ev, theta0, windows, groups, ref, log=lambda a: (record.update(audit=a), save())
        )
    else:
        opts = LoopOptions(
            iters=args.iters,
            window=int(args.windows.split(",")[0]),
            alpha0=args.alpha0,
            backtracks=args.backtracks,
            tol_volume=args.tol,
            bound=args.bound,
            lam_rel=args.lam_rel,
        )
        if args.x_start:
            opts.x_start = {n: float(args.x_start[n]) for n in theta0}
        if args.lam:
            opts.lam = float(args.lam)
        record["loop"] = run_loop(
            ev,
            theta0,
            ref,
            opts,
            log=lambda r: (
                print(
                    json.dumps({k: r[k] for k in ("iter", "J", "cs", "dv", "grad_norm") if k in r}),
                    flush=True,
                ),
                record.update(loop=run_loop_state(record, r)),
                save(),
            ),
        )
        save()
    record["wall_s"] = time.perf_counter() - t0
    save()
    print(json.dumps({k: v for k, v in record.items() if k not in ("audit", "loop")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
