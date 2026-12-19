"""Armaly-caliber backward-facing step (BFS) benchmark -- reusable library API.

Why this module exists
----------------------
:mod:`tensorlbm.backward_facing_step` already ships a BFS driver, but its caliber
is *not* the one used by the Armaly et al. (1983) experiment and its reattachment
diagnostic is a single-row velocity sign test at ``y = 1``:

* inlet velocity **uniform** (experiment: fully developed parabolic profile),
* Reynolds number ``Re = u_in * step_h / nu`` (experiment: ``Re = u_bar * D_h / nu``
  with ``D_h = 2 * inlet height`` of the *inlet* channel),
* expansion ratio fixed at ``H / h_in = 2`` (experiment: 10.1 mm / 5.2 mm = 1.9423),
* reattachment from ``ux`` at one row only -- sensitive to the step-corner
  singularity, which produces spurious early sign changes (recorded in
  ``docs/CASE_BACKWARD_STEP_LBM.md`` of the first round: Re=400 gave X1/S = 0.34).

This module provides the calibrated variant plus a robust wall-shear
reattachment estimator.  Everything is built from the ordinary library kernels
(:mod:`tensorlbm.d2q9`, :mod:`tensorlbm.solver`, :mod:`tensorlbm.boundary`) -- no
new solver is introduced.

Caliber (Armaly et al. 1983, J. Fluid Mech. 127:473-496)
-------------------------------------------------------
======================  ====================================================
quantity                definition used here
======================  ====================================================
geometry                inlet channel ``h_in`` cells, step ``s`` cells,
                        downstream ``H = h_in + s``; default ``h_in=52, s=49``
                        gives ``H/h_in = 101/52 = 1.9423077`` exactly the
                        experimental 10.1/5.2 (deviation 0.000 %)
inlet                   fully developed plane-Poiseuille profile, row mean
                        exactly ``u_bar``
Reynolds number         ``Re = u_bar * D_h / nu``, ``D_h = 2 * h_in``
walls                   half-way bounce-back (pre-stream formulation)
inlet BC                Zou/He velocity, applied to the inlet rows only
outlet BC               Zou/He pressure + non-equilibrium sponge layer
collision               TRT with magic parameter Lambda = 3/16 (removes the
                        half-way bounce-back wall-position error), BGK optional
reattachment           zero crossing of the time-averaged **wall shear**
                        ``tau_w(x) ~ du_x/dy|_wall = -2 u_1 + 3 u_2 - u_3``
                        (exact for a quadratic near-wall profile), located by
                        linear interpolation between columns
======================  ====================================================

The measured observable is ``X1 / s`` (step-height units), the primary lower-wall
reattachment length.  Upper-wall separation/detachment (present for Re >= 400) is
also reported when found.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .boundary.boundaries import (
    bounce_back_stream,
    make_sponge_strength,
    solid_source_mask,
)
from .d2q9 import equilibrium, macroscopic
from .solver import collide_bgk, collide_trt

__all__ = [
    "ARMALY_EXPANSION_RATIO",
    "ArmalyConfig",
    "armaly_geometry",
    "parabolic_inlet_profile",
    "wall_shear_from_near_wall",
    "zero_crossing",
    "reattachment_from_wall_shear",
    "make_armaly_solid_mask",
    "run_armaly_case",
]

#: Armaly et al. (1983) measured expansion ratio: outlet 10.1 mm / inlet 5.2 mm.
ARMALY_EXPANSION_RATIO = 10.1 / 5.2  # 1.9423077


def armaly_geometry(scale: int = 1) -> tuple[int, int]:
    """Return ``(h_in, s)`` in lattice cells for the Armaly expansion ratio.

    ``h_in = 52 * scale`` and ``s = 49 * scale`` reproduce ``H / h_in =
    101 / 52 = 10.1 / 5.2`` exactly, so the only geometric deviation from the
    experiment is the staircase representation of the step corner.
    """
    if scale < 1:
        raise ValueError("scale must be >= 1")
    return 52 * scale, 49 * scale


def parabolic_inlet_profile(n_rows: int, u_bar: float) -> torch.Tensor:
    """Fully developed plane-Poiseuille profile with exact row mean ``u_bar``.

    Values are placed at fluid-node centres ``y = i + 1/2`` between the two
    channel walls (``y = 0`` and ``y = n_rows``) and renormalised so that the
    discrete row mean is exactly ``u_bar`` (zero net mass-flux bias).
    """
    i = np.arange(n_rows, dtype=np.float64) + 0.5
    h = float(n_rows)
    prof = 4.0 * i * (h - i) / (h * h)  # parabola, max 1.0 at centre
    prof *= u_bar / prof.mean()
    return torch.tensor(prof, dtype=torch.float32)


def wall_shear_from_near_wall(u1: np.ndarray, u2: np.ndarray, u3: np.ndarray) -> np.ndarray:
    """Wall-normal derivative ``du_x/dy`` at the wall (half-cell below row 1).

    Three-point one-sided Lagrange derivative for nodes at ``y = 1, 2, 3``
    evaluated at the wall ``y = 1/2``: ``f'(1/2) = -2 f(1) + 3 f(2) - f(3)``.
    Exact for quadratic profiles, i.e. the leading wall-shear error is
    ``O(dy^3)`` and no fitting window has to be chosen.
    """
    return -2.0 * np.asarray(u1) + 3.0 * np.asarray(u2) - np.asarray(u3)


def zero_crossing(values: np.ndarray, start: int = 0) -> float:
    """First ``- -> +`` zero crossing index (linear interpolation), or NaN."""
    v = np.asarray(values, dtype=np.float64)
    for i in range(max(start, 0), len(v) - 1):
        a, b = v[i], v[i + 1]
        if a <= 0.0 < b:
            return float(i + (0.0 - a) / (b - a))
        if a < 0.0 and b == 0.0:
            return float(i + 1)
    return float("nan")


def reattachment_from_wall_shear(tau_w: np.ndarray, x_step: int, s: int) -> float:
    """Primary reattachment length ``X1/s`` from a wall-shear array.

    ``tau_w`` is indexed by column and covers the whole domain; the search starts
    at the step face ``x_step``.  The reported crossing is the first ``- -> +``
    zero crossing *downstream of the wall-shear minimum* (the core of the
    recirculation bubble): sub-1e-5 positive noise right behind the step corner
    would otherwise be mistaken for reattachment.  Returns NaN when no
    recirculation or no reattachment is found inside the domain (the honest
    answer: the recirculation is not closed).
    """
    v = np.asarray(tau_w, dtype=np.float64)
    seg = v[x_step:]
    if seg.size == 0 or not np.any(np.isfinite(seg)):
        return float("nan")
    if not (np.nanmin(seg) < 0.0):
        return float("nan")
    i_min = int(np.nanargmin(seg)) + x_step
    idx = zero_crossing(v, start=i_min)
    if not math.isfinite(idx):
        return float("nan")
    return (idx - (x_step - 0.5)) / float(s)


def reversed_flow_extent(
    ux_mean: np.ndarray, solid: np.ndarray, x_step: int, s: int, n_rows: int = 3
) -> float:
    """Near-wall reversed-flow extent in step heights (shear-independent caliber).

    Takes the *last* column downstream of the step face whose first ``n_rows``
    fluid rows contain ``u_x < 0``.  That column is the trailing edge of the
    recirculation; the true reattachment point lies within one cell further
    downstream, so this quantity is a lower bound with ``1/s`` resolution.  It
    never relies on a sign change of a reconstructed wall shear, so it is a
    genuine cross-check of :func:`reattachment_from_wall_shear` (a wrong shear
    stencil or a spurious multiple crossing cannot fool both).
    """
    u = np.asarray(ux_mean, dtype=np.float64)
    mask = np.asarray(solid, dtype=bool)
    rows = slice(1, 1 + n_rows)
    reversed_cols = ((u[rows] < 0.0) & ~mask[rows]).any(axis=0)
    reversed_cols[:x_step] = False
    idx = np.flatnonzero(reversed_cols)
    if idx.size == 0:
        return float("nan")
    return (float(idx[-1]) - x_step + 1.0) / float(s)


def make_armaly_solid_mask(ny: int, nx: int, h_in: int, s: int, x_step: int) -> torch.Tensor:
    """Boolean solid mask ``(ny, nx)`` for the Armaly geometry.

    Fluid rows downstream of the step are ``1 .. ny-2`` (height ``H = h_in + s``),
    fluid rows in the inlet channel are ``s+1 .. ny-2`` (height ``h_in``); the
    walls therefore sit at half-cell positions ``y = 0.5`` and ``y = ny-1.5`` and
    the expansion ratio is exactly ``H / h_in``.
    """
    solid = torch.zeros((ny, nx), dtype=torch.bool)
    solid[-1, :] = True  # top wall
    solid[0, x_step:] = True  # downstream lower wall
    solid[0 : s + 1, :x_step] = True  # step block + upstream lower wall
    return solid


@dataclass
class ArmalyConfig:
    """Configuration of one Armaly-caliber BFS run."""

    re: float
    hi: int = 52  # inlet channel height (cells)
    s: int = 49  # step height (cells)
    u_bar: float = 0.1  # mean inlet velocity (lattice units)
    l_over_h: float = 14.0  # downstream length / outlet height
    up_over_hi: float = 4.0  # upstream length / inlet height
    n_steps: int = 90000  # hard step budget
    avg_from: float = 0.45  # start of the averaging window (fraction of budget)
    avg_stride: int = 200  # sampling stride inside the averaging window
    check_interval: int = 4000  # steadiness check interval
    steady_tol: float = 5e-3  # relative X1 drift below which the run stops
    steady_hits: int = 3
    collision: str = "trt"  # "trt" (magic Lambda = 3/16) or "bgk"
    sponge_width_h: float = 3.0  # sponge width in outlet heights
    checkpoint_every: int = 0  # >0: save/restore state every N steps (resume)
    seed: int = 0
    tag: str = ""

    def validate(self) -> None:
        if self.re <= 0 or self.u_bar <= 0:
            raise ValueError("re and u_bar must be > 0")
        if self.hi < 4 or self.s < 2:
            raise ValueError("hi >= 4 and s >= 2 required")
        if self.collision not in {"trt", "bgk"}:
            raise ValueError(f"unknown collision {self.collision!r}")
        if self.tau <= 0.5:
            raise ValueError(f"tau={self.tau:.4f} <= 0.5: lower u_bar or raise hi")

    @property
    def H(self) -> int:
        return self.hi + self.s

    @property
    def expansion_ratio(self) -> float:
        return self.H / float(self.hi)

    @property
    def nu(self) -> float:
        """Kinematic viscosity from Re = u_bar * D_h / nu, D_h = 2 * h_in."""
        return self.u_bar * 2.0 * self.hi / self.re

    @property
    def tau(self) -> float:
        return 0.5 + 3.0 * self.nu

    @property
    def x_step(self) -> int:
        return int(round(self.up_over_hi * self.hi))

    @property
    def nx(self) -> int:
        return self.x_step + int(round(self.l_over_h * self.H))

    @property
    def ny(self) -> int:
        return self.H + 2

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    def derived(self) -> dict:
        return {
            "H": self.H,
            "nx": self.nx,
            "ny": self.ny,
            "n_cells": self.n_cells,
            "x_step": self.x_step,
            "expansion_ratio": self.expansion_ratio,
            "expansion_ratio_deviation_pct": 100.0
            * (self.expansion_ratio / ARMALY_EXPANSION_RATIO - 1.0),
            "nu": self.nu,
            "tau": self.tau,
            "d_h_inlet": 2 * self.hi,
            "u_max_inlet": 1.5 * self.u_bar,
            "mach_inlet": 1.5 * self.u_bar / math.sqrt(1.0 / 3.0),
            "reynolds": self.re,
        }


def run_armaly_case(cfg: ArmalyConfig, out_dir: Path | None = None) -> dict:
    """Run one Armaly-caliber BFS case and return the measured result.

    The returned dictionary is JSON-serialisable and contains the configuration,
    the derived dimensionless table, the measured observable ``X1/s`` (wall-shear
    criterion), cross-check observables, convergence history and diagnostics.
    When ``out_dir`` is given, ``result.json``, ``wall_shear.csv`` and
    ``field.npz`` (time-averaged ``ux``) are written there.
    """
    cfg.validate()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    nx, ny, s, hi = cfg.nx, cfg.ny, cfg.s, cfg.hi
    x_step = cfg.x_step
    solid = make_armaly_solid_mask(ny, nx, hi, s, x_step)
    solid_src = solid_source_mask(solid)  # static geometry: compute once

    prof = parabolic_inlet_profile(hi, cfg.u_bar)
    inlet_full = torch.zeros(ny, dtype=torch.float32)
    inlet_full[s + 1 : ny - 1] = prof
    inlet_rows = slice(s + 1, ny - 1)
    outlet_rows = slice(1, ny - 1)
    u_b = inlet_full.unsqueeze(1)  # (ny, 1) prescribed inlet velocity profile
    v_b = torch.zeros((hi, 1), dtype=torch.float32)  # prescribed inlet uy = 0
    rho_out_col = torch.full((ny, 1), 1.0, dtype=torch.float32)

    rho = torch.ones((ny, nx))
    ux = torch.zeros((ny, nx))
    ux[s + 1 : ny - 1, :x_step] = prof.view(hi, 1)
    # downstream: continue the inlet jet profile over the step with the rest of
    # the expanded channel at rest.  Mass flux is exactly the inlet flux (no
    # start-up pressure pulse from an over-filled channel) and the initial
    # shear layer sits where the steady one will be, which shortens the spin-up.
    ux[s + 1 : ny - 1, x_step:] = prof.view(hi, 1)
    ux[solid] = 0.0
    uy = torch.zeros((ny, nx))
    f = equilibrium(rho, ux, uy)

    sw = max(4, int(round(cfg.sponge_width_h * cfg.H)))
    sigma = make_sponge_strength(
        ny, nx, nx - sw, sw, power=2.0, device=torch.device("cpu")
    ).unsqueeze(0)
    # The sponge support is the last ``sw`` columns; the outlet column (nx-1) is
    # set by the NEE pressure condition, so damp columns nx-sw .. nx-2 only.
    sponge_cols = slice(nx - sw, nx - 1)

    if cfg.collision == "trt":
        collide = lambda f, tau: collide_trt(f, tau_plus=tau)  # noqa: E731
    else:
        collide = lambda f, tau: collide_bgk(f, tau=tau)  # noqa: E731
    tau = cfg.tau

    n_avg_start = int(cfg.avg_from * cfg.n_steps)
    acc = np.zeros((3, nx), dtype=np.float64)  # near-wall rows 1,2,3
    acc_field = np.zeros((ny, nx), dtype=np.float64)
    n_acc = 0
    history: list[dict] = []
    x1_check: list[float] = []
    steady_at = None
    t0 = time.time()
    step_done = 0

    def _accumulate() -> None:
        """Add the current state to the time-averaging accumulators."""
        nonlocal n_acc, acc_field
        _, ux_now, _ = macroscopic(f)
        ux_now = ux_now.masked_fill(solid, 0.0)
        acc[0] += ux_now[1].numpy()
        acc[1] += ux_now[2].numpy()
        acc[2] += ux_now[3].numpy()
        acc_field += ux_now.numpy()
        n_acc += 1

    def _save_checkpoint(completed: bool = False) -> None:
        if ckpt_path is None:
            return
        np.savez(
            ckpt_path,
            f=np.ascontiguousarray(f.numpy()),
            step=np.int64(step_done),
            n_acc=np.int64(n_acc),
            acc=acc,
            acc_field=acc_field,
            history=np.array(json.dumps(history)),
            steady_at=np.int64(-1 if steady_at is None else steady_at),
            n_avg_start=np.int64(n_avg_start),
            completed=np.bool_(completed),
            nx=np.int64(nx),
            ny=np.int64(ny),
            re=np.float64(cfg.re),
            n_steps=np.int64(cfg.n_steps),
            u_bar=np.float64(cfg.u_bar),
            collision=np.array(cfg.collision),
        )

    # checkpoint / resume: long runs (e.g. the 512x64 convergence grid) may
    # exceed a single compute-job timeout; the state (f, step, accumulators,
    # history) is saved every ``checkpoint_every`` steps and reloaded here.
    out_dir = Path(out_dir) if out_dir is not None else None
    ckpt_path = (
        out_dir / "checkpoint.npz" if (out_dir is not None and cfg.checkpoint_every > 0) else None
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    completed = False
    if ckpt_path is not None and ckpt_path.exists():
        ck = np.load(ckpt_path)
        # geometry/physics must match to resume; n_steps is a budget and may
        # legitimately differ (extending or truncating the run)
        ck_cfg = {
            "nx": int(ck["nx"]),
            "ny": int(ck["ny"]),
            "re": float(ck["re"]),
            "u_bar": float(ck["u_bar"]),
            "collision": str(ck["collision"]),
        }
        cur_cfg = {
            "nx": nx,
            "ny": ny,
            "re": cfg.re,
            "u_bar": cfg.u_bar,
            "collision": cfg.collision,
        }
        if ck_cfg == cur_cfg:
            f = torch.from_numpy(np.ascontiguousarray(ck["f"])).clone()
            start_step = int(ck["step"])
            n_acc = int(ck["n_acc"])
            acc = np.asarray(ck["acc"], dtype=np.float64)
            acc_field = np.asarray(ck["acc_field"], dtype=np.float64)
            history = json.loads(str(ck["history"]))
            steady_at = int(ck["steady_at"])
            steady_at = None if steady_at < 0 else steady_at
            # A checkpoint saved at the end of a shorter budget must NOT skip a
            # larger budget: extending n_steps (e.g. 60k -> 180k to reach a
            # steady time-average) resumes from the stored state.  Re-running
            # the exact same or a shorter budget still returns the stored state.
            completed = bool(ck["completed"]) and start_step >= cfg.n_steps
            step_done = start_step
            if int(ck["n_avg_start"]) != n_avg_start:
                # the averaging window moved (n_steps/avg_from changed): the
                # stored samples belong to the old window and must not leak
                # into the new measurement
                acc = np.zeros((3, nx), dtype=np.float64)
                acc_field = np.zeros((ny, nx), dtype=np.float64)
                n_acc = 0
                print(
                    f"[bfs {cfg.tag or 'run'}] resume: averaging window moved "
                    f"({int(ck['n_avg_start'])} -> {n_avg_start}); accumulator reset",
                    flush=True,
                )
            print(
                f"[bfs {cfg.tag or 'run'}] resume: checkpoint step={start_step} "
                f"completed={completed}",
                flush=True,
            )
            if not completed and start_step >= n_avg_start and start_step % cfg.avg_stride == 0:
                # a continuous run would have averaged the state at the resume
                # point; the loop below starts at start_step + 1, so take the
                # sample from the loaded state to keep the window identical
                _accumulate()
        else:
            print(
                f"[bfs {cfg.tag or 'run'}] checkpoint config mismatch "
                f"({ck_cfg} != {cur_cfg}); starting fresh",
                flush=True,
            )

    if completed:
        pass  # state restored from a completed checkpoint; skip the time loop
    else:
        for step in range(start_step + 1, cfg.n_steps + 1):
            step_done = step
            # collide -> stream -> boundary conditions -> bounce-back on the
            # solid cells.  The bounce-back must act on the *streamed*
            # distribution so the wall reflects the population that just
            # arrived at it in the same time step (exact halfway bounce-back);
            # the earlier pre-stream reflection reflected a one-step-old
            # population and destabilised low-tau runs.
            f = collide(f, tau=tau)
            f = bounce_back_stream(f, solid, solid_src=solid_src)
            # One macroscopic + one full equilibrium per step, shared by both
            # NEE boundary conditions and the sponge (the previous code
            # recomputed both three times per step).  The NEE conditions read
            # columns 1 and nx-2 (untouched by the sponge) and the sponge reads
            # the pre-BC state, so the interior is bit-identical to the
            # per-condition formulation; the only state difference is the
            # outlet column, which feeds only the overwritten inlet column.
            rho_s, ux_s, uy_s = macroscopic(f)
            feq_s = equilibrium(rho_s, ux_s, uy_s)
            # inlet NEE (Guo, Zheng & Shi 2002) at column 0, rows s+1..ny-2:
            # f_b = f_eq(rho_d, u_b) + (f_d - f_eq(rho_d, u_d)), d = column 1
            f_neq = f[:, inlet_rows, 1] - feq_s[:, inlet_rows, 1]
            f[:, inlet_rows, 0] = (
                equilibrium(rho_s[inlet_rows, 1:2], u_b[inlet_rows], v_b)[:, :, 0] + f_neq
            )
            # outlet NEE at column nx-1, rows 1..ny-2:
            # f_b = f_eq(rho_out, u_d) + (f_d - f_eq(rho_d, u_d)), d = column nx-2
            f_neq = f[:, outlet_rows, -2] - feq_s[:, outlet_rows, -2]
            feq_out = equilibrium(
                rho_out_col[outlet_rows],
                ux_s[outlet_rows, -2:-1],
                uy_s[outlet_rows, -2:-1],
            )
            f[:, outlet_rows, -1] = feq_out[:, :, 0] + f_neq
            # sponge on the non-equilibrium part: applied from step 1 so the
            # outflow region is governed by the same operator during the
            # transient and the averaging window (no operator switch at
            # n_avg_start).  Columns nx-sw .. nx-2 use the pre-BC equilibrium;
            # the outlet column is sponged with its post-BC equilibrium
            # f_eq(1, u_d) (the NEE macroscopic is exactly (1, u_d)), which is
            # bit-identical to the original full-grid sponge operator.
            f[:, :, sponge_cols] = f[:, :, sponge_cols] - sigma[:, :, sponge_cols] * (
                f[:, :, sponge_cols] - feq_s[:, :, sponge_cols]
            )
            f[:, outlet_rows, -1] = feq_out[:, :, 0] + (1.0 - sigma[:, outlet_rows, -1]) * (
                f[:, outlet_rows, -1] - feq_out[:, :, 0]
            )

            if step >= n_avg_start and step % cfg.avg_stride == 0:
                _accumulate()

            if step % cfg.check_interval == 0 or step == cfg.n_steps:
                rho_now, ux_now, uy_now = macroscopic(f)
                ux_np = ux_now.masked_fill(solid, 0.0).numpy()
                tau_inst = wall_shear_from_near_wall(ux_np[1], ux_np[2], ux_np[3])
                x1_inst = reattachment_from_wall_shear(tau_inst, x_step, s)
                speed_fluid = torch.sqrt(ux_now.pow(2) + uy_now.pow(2))
                rec = {
                    "step": step,
                    "max_speed": float(speed_fluid.masked_fill(solid, 0.0).max()),
                    "mean_rho": float(rho_now[~solid].mean()),
                    "x1_over_s_instant": x1_inst,
                    "wall_time_s": time.time() - t0,
                }
                history.append(rec)
                if os.environ.get("BFS_PROGRESS", "1") != "0":
                    # throughput / steadiness telemetry (stderr only, no API
                    # change): lets a long ladder be watched and its
                    # convergence audited.
                    rate = step / max(rec["wall_time_s"], 1e-9)
                    print(
                        f"[bfs {cfg.tag or 'run'}] step {step}/{cfg.n_steps} "
                        f"x1/s={x1_inst:.3f} maxu={rec['max_speed']:.4f} "
                        f"{rate:.1f} steps/s eta={max(cfg.n_steps - step, 0) / max(rate, 1e-9):.0f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                if step > n_avg_start:
                    x1_check.append(x1_inst)
                    if len(x1_check) > cfg.steady_hits:
                        recent = x1_check[-cfg.steady_hits :]
                        if all(math.isfinite(v) for v in recent) and recent[0] > 0:
                            drift = max(abs(v - recent[0]) for v in recent) / recent[0]
                            if drift < cfg.steady_tol:
                                steady_at = step
                                break

            if ckpt_path is not None and step % cfg.checkpoint_every == 0:
                _save_checkpoint()

    if ckpt_path is not None:
        _save_checkpoint(completed=True)

    if n_acc == 0:
        raise RuntimeError("no averaging samples collected -- increase n_steps")

    ux_mean = acc_field / n_acc
    u1, u2, u3 = acc[0] / n_acc, acc[1] / n_acc, acc[2] / n_acc
    tau_mean = wall_shear_from_near_wall(u1, u2, u3)
    x1 = reattachment_from_wall_shear(tau_mean, x_step, s)
    x1_row1 = float("nan")
    zc = zero_crossing(u1, start=x_step + int(np.nanargmin(u1[x_step:])))
    if math.isfinite(zc):
        x1_row1 = (zc - (x_step - 0.5)) / float(s)

    # upper-wall secondary bubble: shear at the top wall, sign flipped
    tau_top = np.zeros(nx)
    tau_top = -wall_shear_from_near_wall(ux_mean[ny - 2], ux_mean[ny - 3], ux_mean[ny - 4])

    # one macroscopic pass on the final state feeds the diagnostics below (the same
    # state used to be re-transformed three times: pure redundancy, no physics)
    rho_final, ux_final, uy_final = macroscopic(f)

    # mass-flux conservation check over the *fluid* rows only (solid rows carry
    # bounce-back populations whose macroscopic velocity is not a flux).
    def _flux(col: int, rows) -> float:
        return float((rho_final[rows, col] * ux_final[rows, col]).sum())

    out = {
        "case": "CASE-BACKWARD-STEP-LBM",
        "caliber": "Armaly et al. 1983: parabolic inlet, Re = u_bar*D_h/nu (D_h = 2*h_in), ER = H/h_in",
        "config": asdict(cfg),
        "derived": cfg.derived(),
        "result": {
            "x1_over_s": x1,
            "x1_over_s_row1": x1_row1,
            "x1_over_H": (x1 * s / float(cfg.H)) if math.isfinite(x1) else float("nan"),
            "n_averaged_samples": n_acc,
            "average_window_steps": [n_avg_start, step_done],
            "steps_run": step_done,
            "steady_at_step": steady_at,
            "max_speed_final": float(
                torch.sqrt(ux_final.pow(2) + uy_final.pow(2)).masked_fill(solid, 0.0).max()
            ),
            "rho_min": float(rho_final[~solid].min()),
            "rho_max": float(rho_final[~solid].max()),
            "mass_flux_inlet": _flux(0, slice(s + 1, ny - 1)),
            "mass_flux_outlet": _flux(nx - 1, slice(1, ny - 1)),
            "mass_flux_target": cfg.u_bar * hi,
            "mass_flux_rel_error": abs(
                _flux(0, slice(s + 1, ny - 1)) - _flux(nx - 1, slice(1, ny - 1))
            )
            / max(abs(cfg.u_bar * hi), 1e-30),
            "x1_over_s_reverse_extent": reversed_flow_extent(ux_mean, solid.numpy(), x_step, s),
            "u1_min_over_u_bar": float(np.nanmin(u1[x_step:]) / cfg.u_bar),
            "min_tau_w": float(np.nanmin(tau_mean[x_step:])),
            "max_tau_w": float(np.nanmax(tau_mean[x_step:])),
        },
        "convergence_history": history,
        "wall_time_s": time.time() - t0,
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps(out, indent=2, default=str))
        xs = np.arange(x_step, nx)
        np.savetxt(
            out_dir / "wall_shear.csv",
            np.column_stack([xs, tau_mean[x_step:], tau_top[x_step:], u1[x_step:]]),
            delimiter=",",
            header="x,tau_w_bottom,tau_w_top,u1",
            comments="",
        )
        np.savez_compressed(
            out_dir / "field.npz",
            ux_mean=ux_mean.astype(np.float32),
            solid=solid.numpy(),
            x_step=x_step,
            s=s,
            hi=hi,
        )
    return out
