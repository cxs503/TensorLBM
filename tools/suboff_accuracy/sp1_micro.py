#!/usr/bin/env python3
"""SP1 in-container micro-run driver with field-level period-2 diagnostics.

The driver runs the *production* SUBOFF wall-model LES runner
(``tensorlbm.suboff_wallmodel_les_runner.run_suboff_wallmodel_les``) with a
small grid (L <= 60) and installs three passive recorder hooks into the
runner module namespace, so the time-stepping loop itself is untouched:

``observe_control_volume_force`` hook
    records the field state (``old`` = state at the start of the step) --
    kinetic energy of the fluid in a region of interest and in the whole
    domain, mean density / velocity, the ROI density and velocity fields
    (float32), full-domain Nyquist accumulators, and the control-volume
    force;
``bounce_back_cells_3d`` hook
    records the momentum-exchange force (momentum of the populations that
    streamed from fluid into solid cells, measured immediately before the
    in-place bounce-back) -- the sampling-method contrast of experiment E3;
``bfl_wall_function_3d`` hook
    records the wall-model friction and BFL link force.

A soft wall-clock budget stops the loop by raising ``_TimeBudget`` inside the
observer hook; the records collected so far are still analysed.

Experiment knobs (all through the runner configuration or the geometry hook):
``--nu-scale`` (collision viscosity multiplied, via ``resolved_reynolds``),
``--kernel``, ``--ramp-steps``, ``--wall-mode``, ``--geometry channel``
(flat channel walls instead of the hull, ``build_suboff_mask`` hook).

Everything written to the output JSON is computed by
``sp1_period2`` from the recorded arrays (no hand-entered numbers).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / ".." / ".." / "src"))

import sp1_period2 as p2  # noqa: E402
from tensorlbm import suboff_wallmodel_les_runner as R  # noqa: E402
from tensorlbm.d3q19 import C, macroscopic3d  # noqa: E402
from tensorlbm.drag_pressure import get_near_wall_3d  # noqa: E402

CS = 1.0 / math.sqrt(3.0)


class _TimeBudget(Exception):
    """Raised inside the observer hook when the wall-clock budget is spent."""


def _channel_mask(*, nx: int, ny: int, nz: int, device: str = "cpu", **_: Any):
    """Flat-wall channel geometry (two 2-cell walls inside the domain)."""
    solid = torch.zeros((nz, ny, nx), dtype=torch.bool, device=device)
    solid[:, 2:4, :] = True
    solid[:, ny - 4 : ny - 2, :] = True
    return solid, {"geometry": "channel", "wall_cells": 2}


class Recorder:
    """Passive recorders installed into the runner module."""

    def __init__(
        self,
        *,
        u_lu: float,
        denominator: float,
        budget_s: float,
        roi_margin: int,
        max_roi_cells: int,
        steps_planned: int = 0,
        max_field_samples: int = 30_000_000,
        inlet_sponge: bool = False,
    ) -> None:
        self.u_lu = float(u_lu)
        self.denominator = float(denominator)
        self.budget_s = float(budget_s)
        self.roi_margin = int(roi_margin)
        self.max_roi_cells = int(max_roi_cells)
        self.steps_planned = int(steps_planned)
        self.max_field_samples = int(max_field_samples)
        self.inlet_sponge = bool(inlet_sponge)
        self.store_full = False
        self.rho_field: list[np.ndarray] = []
        self.ux_field: list[np.ndarray] = []
        self.field_fluid: np.ndarray | None = None
        self.field_near: np.ndarray | None = None
        self.t0 = time.time()
        self.steps = 0
        self.roi: tuple[slice, slice, slice] | None = None
        self.near: torch.Tensor | None = None
        self.fluid: torch.Tensor | None = None
        self.links: list[torch.Tensor] | None = None
        self.ke_roi: list[float] = []
        self.ke_total: list[float] = []
        self.rho_roi_mean: list[float] = []
        self.ux_roi_mean: list[float] = []
        self.rho_far_mean: list[float] = []
        self.ct_cv: list[float] = []
        self.ct_me: list[float] = []
        self.ct_fric: list[float] = []
        self.ct_bfl: list[float] = []
        self.limited: list[float] = []
        self.rho_roi: list[np.ndarray] = []
        self.ux_roi: list[np.ndarray] = []
        self._acc: dict[str, torch.Tensor] = {}
        self._acc_last: dict[str, torch.Tensor] = {}
        self._orig_observer = R.observe_control_volume_force
        self._orig_bounce = R.bounce_back_cells_3d
        self._orig_wall = R.bfl_wall_function_3d
        self._orig_limit = R.limit_nonequilibrium_for_positivity
        self._orig_mask = R.build_suboff_mask
        self._orig_sponge = R.build_sponge_sigma_3d

    # -- installation -------------------------------------------------------
    def install(self, geometry: str) -> None:
        R.observe_control_volume_force = self._observer
        R.bounce_back_cells_3d = self._bounce
        R.bfl_wall_function_3d = self._wall
        R.limit_nonequilibrium_for_positivity = self._limit
        if geometry == "channel":
            R.build_suboff_mask = _channel_mask
        if self.inlet_sponge:
            R.build_sponge_sigma_3d = self._sponge

    def restore(self) -> None:
        R.observe_control_volume_force = self._orig_observer
        R.bounce_back_cells_3d = self._orig_bounce
        R.bfl_wall_function_3d = self._orig_wall
        R.limit_nonequilibrium_for_positivity = self._orig_limit
        R.build_suboff_mask = self._orig_mask
        R.build_sponge_sigma_3d = self._orig_sponge

    def _sponge(self, shape, *, faces=(), **kw):
        """Sponge with the inlet face added (absorbing inlet, experiment E7)."""
        faces = tuple(dict.fromkeys(tuple(faces) + ("x-",)))
        return self._orig_sponge(shape, faces=faces, **kw)

    # -- geometry helpers ---------------------------------------------------
    def _prepare(self, solid: torch.Tensor) -> None:
        nz, ny, nx = solid.shape
        self.fluid = ~solid
        near = get_near_wall_3d(solid) & ~solid
        self.near = near
        xs, ys, zs = torch.nonzero(solid, as_tuple=True)
        m = self.roi_margin
        z0, z1 = max(0, int(zs.min()) - m), min(nz, int(zs.max()) + m + 1)
        y0, y1 = max(0, int(ys.min()) - m), min(ny, int(ys.max()) + m + 1)
        x0, x1 = max(0, int(xs.min()) - m), min(nx, int(xs.max()) + m + 1)
        if (z1 - z0) * (y1 - y0) * (x1 - x0) > self.max_roi_cells:
            side = int(round(self.max_roi_cells ** (1.0 / 3.0)))
            cz, cy, cx = (z0 + z1) // 2, (y0 + y1) // 2, (x0 + x1) // 2
            z0, z1 = max(0, cz - side // 2), min(nz, cz + side // 2)
            y0, y1 = max(0, cy - side // 2), min(ny, cy + side // 2)
            x0, x1 = max(0, cx - side // 2), min(nx, cx + side // 2)
        self.roi = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        self.store_full = (
            self.steps_planned * int(solid.numel()) <= self.max_field_samples
        )
        self.field_fluid = (
            self.fluid.detach().cpu().numpy()
            if self.store_full
            else self.fluid[self.roi].detach().cpu().numpy()
        )
        self.field_near = (
            near.detach().cpu().numpy() if self.store_full else near[self.roi].detach().cpu().numpy()
        )
        interior = torch.zeros_like(solid)
        interior[1:-1, 1:-1, 1:-1] = True
        links = []
        for i in range(19):
            cx, cy, cz = (int(v) for v in C[i])
            shifted = torch.roll(solid, shifts=(cz, cy, cx), dims=(0, 1, 2))
            links.append(solid & ~shifted & interior)
        self.links = links
        for key in ("rho_par", "rho_s1", "rho_s2", "ux_par", "ux_s1", "ux_s2"):
            self._acc[key] = torch.zeros(solid.shape, dtype=torch.float64)

    # -- hooks --------------------------------------------------------------
    def _observer(self, old, f, post, cv, solid=None, periodic_axes=(), **kw):
        if time.time() - self.t0 > self.budget_s:
            raise _TimeBudget()
        res = self._orig_observer(old, f, post, cv, solid=solid, periodic_axes=periodic_axes, **kw)
        if solid is None:
            raise RuntimeError("observer hook needs the solid mask")
        if self.roi is None:
            self._prepare(solid)
        rho, ux, uy, uz = macroscopic3d(old)
        fluid = self.fluid
        ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz)
        roi = self.roi
        roi_fluid = fluid[roi]
        self.ke_total.append(float((ke * fluid).sum()))
        self.ke_roi.append(float((ke[roi] * roi_fluid).sum()))
        self.rho_roi_mean.append(float((rho[roi] * roi_fluid).sum() / roi_fluid.sum()))
        self.ux_roi_mean.append(float((ux[roi] * roi_fluid).sum() / roi_fluid.sum()))
        self.rho_far_mean.append(float((rho * fluid).sum() / fluid.sum()))
        if self.store_full:
            self.rho_field.append(rho.detach().cpu().numpy().astype(np.float32, copy=True))
            self.ux_field.append(ux.detach().cpu().numpy().astype(np.float32, copy=True))
        else:
            self.rho_field.append(rho[roi].detach().cpu().numpy().astype(np.float32, copy=True))
            self.ux_field.append(ux[roi].detach().cpu().numpy().astype(np.float32, copy=True))
        par = 1.0 if (self.steps % 2 == 0) else -1.0
        self._acc["rho_par"] += par * rho
        self._acc["rho_s1"] += rho
        self._acc["rho_s2"] += rho * rho
        self._acc["ux_par"] += par * ux
        self._acc["ux_s1"] += ux
        self._acc["ux_s2"] += ux * ux
        # the Nyquist maps are normalised by an even sample count; keep the
        # last (possibly odd) sample apart so it can be removed exactly
        self._acc_last["rho_par"] = par * rho
        self._acc_last["ux_par"] = par * ux
        self.ct_cv.append(float(res.force_on_body[0]) / self.denominator)
        self.steps += 1
        return res

    def _bounce(self, f, solid):
        if self.links is None:
            self._prepare(solid)
        me_x = 0.0
        for i in range(19):
            cx = int(C[i][0])
            if cx == 0:
                continue
            me_x += cx * float((f[i] * self.links[i]).sum())
        self.ct_me.append(me_x / self.denominator)
        return self._orig_bounce(f, solid)

    def _wall(self, f, post, solid, *args, **kw):
        res = self._orig_wall(f, post, solid, *args, **kw)
        if isinstance(res, tuple) and len(res) >= 3:
            self.ct_fric.append(float(res[1]) / self.denominator)
            self.ct_bfl.append(float(res[2]) / self.denominator)
        return res

    def _limit(self, f, *args, **kw):
        out = self._orig_limit(f, *args, **kw)
        if isinstance(out, tuple) and len(out) == 2:
            self.limited.append(float(out[1].limited_fraction))
        return out


def _window(series: list[float], first: int, last: int) -> list[float]:
    return series[first:last]


def _region_stats(amp: np.ndarray, resid: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    a = amp[mask]
    r = resid[mask]
    if a.size == 0:
        return {"n_cells": 0}
    active = (np.abs(a) >= 3.0 * r) & (np.abs(a) > 0.0)
    return {
        "n_cells": int(a.size),
        "rms_nyquist_amplitude": float(np.sqrt(np.mean(a * a))),
        "rms_residual": float(np.sqrt(np.mean(r * r))),
        "max_nyquist_amplitude": float(np.max(np.abs(a))),
        "active_cell_fraction": float(np.mean(active)),
    }


def _sig(v: float, digits: int = 4) -> float:
    """Round to ``digits`` significant digits (keeps the JSON small)."""
    if v == 0.0 or not math.isfinite(v):
        return 0.0 if v == 0.0 else float(v)
    return float(f"{v:.{digits}g}")


def _block_map_report(
    arr: np.ndarray, fluid_m: np.ndarray, near_m: np.ndarray | None, block: int = 40
) -> dict[str, Any]:
    """Block-wise Nyquist amplitude maps: where and how fast the mode grows.

    ``arr`` has shape ``(T, nz, ny, nx)``.  For every block of ``block``
    steps the per-cell Nyquist amplitude ``A_k(x)`` is formed; the report
    carries the mode amplitude per block (RMS over fluid cells), a late
    log-linear growth rate, the axial (x) profile of the last block, the
    strongest cells of the last block, the coherence of the last two blocks
    and the share of the amplitude that sits in the near-wall cells, in the
    first / last two x-planes and in the rest of the fluid.
    """
    n = arr.shape[0] - (arr.shape[0] % 2)
    block = max(4, block - (block % 2))
    starts = list(range(0, n - block + 1, block))
    if len(starts) < 2:
        return {"note": "window too short for block maps", "block": block}
    maps = [p2.nyquist_map(arr[i : i + block]) for i in starts]
    rms = [float(np.sqrt(np.mean(m[fluid_m] ** 2))) for m in maps]
    last = maps[-1]
    a_abs = np.where(fluid_m, np.abs(last), 0.0)
    flat = np.argsort(a_abs.ravel())[::-1][:5]
    top = []
    for idx in flat:
        zz, yy, xx = np.unravel_index(int(idx), last.shape)
        top.append({"zyx": [int(zz), int(yy), int(xx)], "amplitude": _sig(float(a_abs[zz, yy, xx]))})
    nx = last.shape[2]
    axial = [
        _sig(float(np.sqrt(np.mean(last[:, :, i][fluid_m[:, :, i]] ** 2))))
        if np.any(fluid_m[:, :, i])
        else 0.0
        for i in range(nx)
    ]
    total = float(np.sum(a_abs))
    shares: dict[str, float] = {}
    if total > 0.0:
        if near_m is not None:
            shares["near_wall"] = float(np.sum(a_abs[near_m])) / total
            shares["far_field"] = float(np.sum(a_abs[fluid_m & ~near_m])) / total
        inlet = np.zeros_like(fluid_m)
        inlet[:, :, :2] = True
        outlet = np.zeros_like(fluid_m)
        outlet[:, :, -2:] = True
        shares["first_two_x_planes"] = float(np.sum(a_abs[inlet & fluid_m])) / total
        shares["last_two_x_planes"] = float(np.sum(a_abs[outlet & fluid_m])) / total
    a1 = maps[-2][fluid_m] - maps[-2][fluid_m].mean()
    a2 = maps[-1][fluid_m] - maps[-1][fluid_m].mean()
    denom = float(np.sqrt(np.sum(a1**2) * np.sum(a2**2)))
    late = rms[-4:] if len(rms) >= 4 else rms
    growth = p2.growth_rate(late) if all(v > 0.0 for v in late) else {"rate_per_block": None}
    return {
        "block": block,
        "n_blocks": len(maps),
        "mode_rms_per_block": [_sig(v) for v in rms],
        "mode_max_per_block": [_sig(float(np.max(np.where(fluid_m, np.abs(m), 0.0)))) for m in maps],
        "late_growth_rate_per_step": (
            growth["rate_per_block"] / block if growth.get("rate_per_block") is not None else None
        ),
        "late_growth_r2": growth.get("r2"),
        "last_block_top_cells": top,
        "last_block_axial_rms_profile": axial,
        "last_block_amplitude_share": {k: _sig(v) for k, v in shares.items()},
        "last_two_block_coherence": float(np.sum(a1 * a2) / denom) if denom > 0.0 else None,
        "last_block_parity": p2.parity_fraction(last),
    }


def analyse(rec: Recorder, flow_through_steps: float) -> dict[str, Any]:
    n = rec.steps
    block = max(20, 2 * ((n // 8) // 2))
    series: dict[str, list[float]] = {
        "ke_roi": rec.ke_roi,
        "ke_total": rec.ke_total,
        "rho_roi_mean": rec.rho_roi_mean,
        "rho_far_mean": rec.rho_far_mean,
        "ux_roi_mean": rec.ux_roi_mean,
        "ct_cv": rec.ct_cv,
        "ct_me": rec.ct_me,
        "ct_wall_total": [a + b for a, b in zip(rec.ct_fric, rec.ct_bfl)],
        "ct_fric": rec.ct_fric,
    }
    reports: dict[str, Any] = {}
    for name, s in series.items():
        if len(s) < 8:
            continue
        full = p2.series_report(s, block=block)
        half = n // 2
        late = p2.series_report(_window(s, half, n), block=block)
        reports[name] = {
            "full_window": full,
            "late_half": late,
            "n_samples": len(s),
        }

    # field-level diagnostics on the stored fields (full domain when the
    # grid is small enough, otherwise the region of interest)
    rho = np.stack(rec.rho_field) if rec.rho_field else np.zeros((0,))
    ux = np.stack(rec.ux_field) if rec.ux_field else np.zeros((0,))
    field: dict[str, Any] = {"region": "full_domain" if rec.store_full else "roi"}
    if rho.ndim == 4 and rho.shape[0] >= 8 and rec.field_fluid is not None:
        fluid_m = rec.field_fluid
        near_m = rec.field_near
        for name, arr in (("rho", rho), ("ux", ux)):
            flip = p2.sign_flip_rate(arr)
            coh = p2.nyquist_map_coherence(arr)
            amap = p2.nyquist_map(arr)
            par = p2.parity_fraction(amap)
            half = arr.shape[0] // 2
            late_flip = p2.sign_flip_rate(arr[half:])
            entry: dict[str, Any] = {
                "shape": list(arr.shape),
                "sign_flip": flip,
                "sign_flip_late_half": late_flip,
                "nyquist_map_coherence": coh,
                "parity": par,
                "rms_nyquist_amplitude_fluid": float(np.sqrt(np.mean(amap[fluid_m] ** 2))),
            }
            if near_m is not None and np.any(near_m):
                entry["rms_nyquist_amplitude_near_wall"] = float(
                    np.sqrt(np.mean(amap[near_m] ** 2))
                )
                entry["rms_nyquist_amplitude_far_field"] = float(
                    np.sqrt(np.mean(amap[fluid_m & ~near_m] ** 2))
                )
            entry["blocks"] = _block_map_report(arr, fluid_m, near_m)
            field[name] = entry

    # full-domain Nyquist maps (window must be even for the cancellation)
    n_even = n - (n % 2)
    full: dict[str, Any] = {}
    if n_even >= 8:
        fluid = rec.fluid.detach().cpu().numpy()
        near = rec.near.detach().cpu().numpy()
        far = fluid & ~near
        for key, s1, s2, par_key in (
            ("rho", "rho_s1", "rho_s2", "rho_par"),
            ("ux", "ux_s1", "ux_s2", "ux_par"),
        ):
            if n % 2 == 1:
                # odd sample count: drop the last sample so the parity weights
                # of the remaining n_even samples cancel exactly
                amp = ((rec._acc[par_key] - rec._acc_last[par_key]) / n_even).numpy()
            else:
                amp = (rec._acc[par_key] / n_even).numpy()
            mean = (rec._acc[s1] / n_even).numpy()
            var = (rec._acc[s2] / n_even).numpy() - mean**2
            resid = np.sqrt(np.maximum(var - amp**2, 0.0))
            a_f = np.where(fluid, np.abs(amp), 0.0)
            idx = np.unravel_index(int(np.argmax(a_f)), amp.shape)
            full[key] = {
                "mean_nyquist_amplitude_fluid": float(np.sum(amp[fluid]) / max(int(fluid.sum()), 1)),
                "near_wall": _region_stats(amp, resid, near),
                "far_field": _region_stats(amp, resid, far),
                "argmax_zyx": [int(v) for v in idx],
                "max_nyquist_amplitude_fluid": float(a_f[idx]),
                "parity": p2.parity_fraction(amp),
                "n_even_steps": int(n_even),
            }

    # stability gate on the KE of the ROI (two parts, late half and full)
    def gate_entry(rep: dict[str, Any]) -> dict[str, Any]:
        oe = rep["odd_even"]["odd_even_rel"]
        trips = rep["gate_trips"]
        return {
            "dke_odd_even_rel": oe,
            "nyquist_amp_rel": rep["nyquist"]["nyquist_amp_rel"],
            "nyquist_fraction": rep["nyquist"]["nyquist_fraction"],
            "gate_trips": trips,
            "label": rep["label"],
            "pass": bool(oe < p2.GATE_ODD_EVEN_REL and not trips),
        }

    gate: dict[str, Any] = {"flow_through_steps": flow_through_steps}
    if "ke_roi" in reports:
        gate["full_window"] = gate_entry(reports["ke_roi"]["full_window"])
        gate["late_half"] = gate_entry(reports["ke_roi"]["late_half"])
        gate["flow_throughs_completed"] = n / flow_through_steps
        gate["sustained_two_flow_throughs"] = bool(n >= 2.0 * flow_through_steps)
        gate["pass"] = bool(
            gate["full_window"]["pass"]
            and gate["late_half"]["pass"]
            and gate["sustained_two_flow_throughs"]
        )
    return {
        "series": reports,
        "roi_field": field,
        "full_domain_nyquist": full,
        "gate": gate,
        "block": block,
    }


def run_micro(
    *,
    name: str,
    L: float,
    re: float,
    ma: float,
    steps: int,
    kernel: str,
    nu_scale: float,
    ramp_steps: int,
    wall_mode: str,
    solid_handling: str,
    geometry: str,
    inlet_sponge: bool,
    threads: int,
    budget_s: float,
    roi_margin: int,
    max_roi_cells: int,
    out: str,
    purpose: str,
) -> dict[str, Any]:
    torch.set_num_threads(threads)
    nx, ny, nz = int(round(2 * L)), int(round(L)), int(round(L))
    u_lu = ma * CS
    s_ref = R.analytic_bare_hull_area(L)
    denominator = 0.5 * u_lu**2 * s_ref
    flow_through = nx / u_lu
    config = R.SuboffWallModelLesConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        hull_length=L,
        hull_type="BARE_HULL",
        mesh_source="gradient" if geometry == "channel" else "suboff",
        reynolds=re,
        resolved_reynolds=re / nu_scale,
        lattice_speed=u_lu,
        wall_law="reichardt",
        wall_mode=wall_mode,
        ramp_steps=ramp_steps,
        smagorinsky_cs=0.05,
        positivity_limiter=True,
        solid_handling=solid_handling,
        collision_kernel=kernel,
        sponge_width=8,
        sponge_strength=0.2,
        cv_margin=8,
        steps=steps,
        warmup_steps=0,
        report_interval=0,
        wall_diagnostic_interval=10**9,
        device="cpu",
        ct_reference=0.0,
        reference_source="none (micro-run diagnostic; no accuracy claim)",
    )
    config.validate()
    rec = Recorder(
        u_lu=u_lu,
        denominator=denominator,
        budget_s=budget_s,
        roi_margin=roi_margin,
        max_roi_cells=max_roi_cells,
        steps_planned=steps,
        inlet_sponge=inlet_sponge,
    )
    rec.install(geometry)
    rc = 0
    artifact: dict[str, Any] | None = None
    t0 = time.time()
    try:
        artifact = R.run_suboff_wallmodel_les(config)
    except _TimeBudget:
        rc = 3
    except Exception as exc:  # noqa: BLE001 - report the type, never the text
        rc = 4
        print(f"micro-run aborted: {exc.__class__.__name__}", flush=True)
    finally:
        wall_s = time.time() - t0
        rec.restore()

    analysis = analyse(rec, flow_through)
    cross: dict[str, Any] = {}
    if artifact is not None:
        ts = artifact.get("ct_time_series", [])
        runner_ct = [float(e["ct_cv"]) for e in ts]
        n_cmp = min(len(runner_ct), len(rec.ct_cv))
        if n_cmp:
            diff = max(abs(runner_ct[i] - rec.ct_cv[i]) for i in range(n_cmp))
            cross["max_abs_ct_cv_difference_hook_vs_runner"] = diff
        cross["runner_steps_completed"] = artifact["result"].get("steps_completed")
        cross["runner_finite"] = artifact["result"].get("finite")
        cross["maximum_positivity_limited_fraction"] = artifact["result"].get(
            "maximum_positivity_limited_fraction"
        )
    result = {
        "schema": "suboff-accuracy/sp1-micro/v1",
        "name": name,
        "purpose": purpose,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": {
            "re": re,
            "ma": ma,
            "lattice_speed": u_lu,
            "L": L,
            "grid": [nx, ny, nz],
            "cells_total": nx * ny * nz,
            "collision_nu": config.collision_nu,
            "wall_nu": config.wall_nu,
            "tau": config.tau,
            "tau_minus_half": config.tau - 0.5,
            "nu_scale": nu_scale,
            "steps_requested": steps,
            "warmup_steps": 0,
            "flow_through_steps": flow_through,
            "precision": "fp32",
            "collision_kernel": kernel,
            "wall_law": "reichardt",
            "wall_mode": wall_mode,
            "ramp_steps": ramp_steps,
            "smagorinsky_cs": 0.05,
            "solid_handling": solid_handling,
            "geometry": geometry,
            "inlet_sponge": inlet_sponge,
            "mesh_source": config.mesh_source,
            "threads": threads,
            "ct_normalization": "C_T = F / (0.5 rho u^2 S_analytic(L)); diagnostic only",
        },
        "run": {
            "steps_completed": rec.steps,
            "wall_s": wall_s,
            "s_per_step": wall_s / max(rec.steps, 1),
            "rc": rc,
            "rc_meaning": {0: "completed", 3: "stopped by wall-clock budget", 4: "exception"},
            "budget_s": budget_s,
        },
        "cross_check": cross,
        "max_positivity_limited_fraction_hook": max(rec.limited) if rec.limited else None,
        "analysis": analysis,
        "fine_envelopes": {
            "block": 20,
            **{
                key: [_sig(v) for v in p2.block_odd_even_envelope(series, 20)]
                for key, series in (
                    ("ct_cv", rec.ct_cv),
                    ("ct_me", rec.ct_me),
                    ("ke_roi", rec.ke_roi),
                )
                if len(series) >= 40
            },
        },
        "series": {
            "ke_roi": rec.ke_roi,
            "ct_cv": rec.ct_cv,
            "ct_me": rec.ct_me,
            "ct_wall_total": [a + b for a, b in zip(rec.ct_fric, rec.ct_bfl)],
            "rho_roi_mean": rec.rho_roi_mean,
        },
    }
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    brief = {
        "name": name,
        "steps": rec.steps,
        "wall_s": round(wall_s, 2),
        "rc": rc,
        "gate": analysis["gate"].get("pass"),
        "ke_roi_label": analysis["series"].get("ke_roi", {}).get("full_window", {}).get("label"),
        "ct_cv_label": analysis["series"].get("ct_cv", {}).get("full_window", {}).get("label"),
        "ct_cv_odd_even_rel": analysis["series"]
        .get("ct_cv", {})
        .get("full_window", {})
        .get("odd_even", {})
        .get("odd_even_rel"),
        "ke_roi_odd_even_rel": analysis["series"]
        .get("ke_roi", {})
        .get("full_window", {})
        .get("odd_even", {})
        .get("odd_even_rel"),
    }
    print(json.dumps(brief, ensure_ascii=False), flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--L", type=float, default=30.0)
    p.add_argument("--re", type=float, default=5.0e5)
    p.add_argument("--ma", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--kernel", default="bgk_smag")
    p.add_argument("--nu-scale", type=float, default=1.0)
    p.add_argument("--ramp-steps", type=int, default=300)
    p.add_argument("--wall-mode", default="wall_model_slip")
    p.add_argument(
        "--solid-handling", choices=("marine_bounce", "flatplate_where"), default="marine_bounce"
    )
    p.add_argument("--geometry", choices=("suboff", "channel"), default="suboff")
    p.add_argument("--inlet-sponge", action="store_true", help="add the x- face to the sponge")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--budget-s", type=float, default=100.0)
    p.add_argument("--roi-margin", type=int, default=6)
    p.add_argument("--max-roi-cells", type=int, default=12000)
    p.add_argument("--out", required=True)
    p.add_argument("--purpose", default="")
    a = p.parse_args()
    run_micro(
        name=a.name,
        L=a.L,
        re=a.re,
        ma=a.ma,
        steps=a.steps,
        kernel=a.kernel,
        nu_scale=a.nu_scale,
        ramp_steps=a.ramp_steps,
        wall_mode=a.wall_mode,
        solid_handling=a.solid_handling,
        geometry=a.geometry,
        inlet_sponge=a.inlet_sponge,
        threads=a.threads,
        budget_s=a.budget_s,
        roi_margin=a.roi_margin,
        max_roi_cells=a.max_roi_cells,
        out=a.out,
        purpose=a.purpose,
    )


if __name__ == "__main__":
    main()
