#!/usr/bin/env python3
"""Stationarity of the differentiable SUBOFF drag gradient w.r.t. the drag window.

The geometry sensitivities of the differentiable bare-hull chain
(:mod:`tensorlbm.suboff_ad`) are window means of the Ladd momentum-exchange force: the
drag coefficient of one rollout is averaged over the probes collected from ``probe_start``
onward.  A gradient computed over a window that still contains the startup transient is
not the gradient of the stationary drag an optimisation is meant to lower, so the choice
of *window start* is part of the evidence a sensitivity table rests on.

This script measures that dependence directly on the production differentiable GEMM
checkpoint chain (FP64, CPU, small ``L``):

* one rollout of ``n_steps`` steps, probes from step 0 (``checkpoint=True``);
* ``starts`` is a grid of fixed-length windows ``probes[start : start + length]``; every
  window has the same length, so the comparison is not confounded with window size;
* for every window the AD gradient of the window-mean drag coefficient is taken w.r.t.
  all :data:`tensorlbm.diff_voxelize.DIFF_PARAM_NAMES` geometry parameters over the one
  shared graph;
* every (parameter, window) gradient is cross-checked against a fourth-order central
  finite difference (Richardson extrapolation of the plain central difference at ``h``
  and ``h / 2``); each perturbed geometry is rebuilt from the multipliers and rolled
  forward without an autograd graph;
* the drift of each gradient relative to the last window, the earliest window start from
  which the gradient stays inside a relative band, and the Kendall rank agreement of the
  ``|gradient|`` ordering across windows are reported.

The work is split into stages so each command stays short::

    # AD gradients for every window
    python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py \
        --stage ad --steps 24 --window 6 --step 3 --out runs/ad.json
    # FD gradients (any subset of parameters; merges into an existing --out file)
    python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py \
        --stage fd --steps 24 --window 6 --step 3 \
        --params r_over_l,l_over_d_mult,l_over_d_mult_dummy --out runs/fd.json
    # summary (drift / stability / ranking / AD-vs-FD)
    python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py \
        --stage summary --ad runs/ad.json --fd runs/fd.json --out runs/results.json

``--stage all`` runs the three stages in one process (small problems only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tensorlbm.autograd_path import obstacle_force  # noqa: E402
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
)

SCHEMA = "theme-adapp-1230-1842-72-grad-window-stationarity/1"

#: absolute gradient floor below which a parameter is not ranked and its relative drift is
#: undefined (a vanishing gradient has no meaningful relative drift).
ZERO_FLOOR = 1e-9
#: maximum admissible relative AD-vs-FD disagreement for a gradient with |FD| > ZERO_FLOOR.
AD_FD_RTOL = 1e-6
#: relative band for the "gradient has stabilised" rule.
STABILITY_BAND = 0.05


def make_config(L: float, n_steps: int, dtype: str = "float64") -> SuboffAdConfig:
    """Production differentiable bare-hull configuration on the CPU."""
    return SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        dtype=dtype,
        solver="gemm",
        checkpoint=True,
        device="cpu",
    )


def window_starts(n_steps: int, length: int, step: int) -> list[int]:
    """Fixed-length window starts covering ``[0, n_steps)``."""
    if length < 1 or step < 1 or length > n_steps:
        raise ValueError(f"invalid window length {length} / step {step} for {n_steps} steps")
    return list(range(0, n_steps - length + 1, step))


def window_drag_loss(run, cfg: SuboffAdConfig, start: int, length: int) -> torch.Tensor:
    """Window-mean drag coefficient over ``probes[start : start + length]``.

    The same formula as :func:`tensorlbm.suboff_ad.suboff_drag_loss` restricted to a
    contiguous window of fixed length ``length``; ``start=0, length=len(probes)``
    reproduces :func:`suboff_drag_loss` bit for bit.
    """
    if start < 0 or length < 1 or start + length > len(run.probes):
        raise ValueError(
            f"window [{start}, {start + length}) outside {len(run.probes)} probes"
        )
    solid = 1.0 - run.weight
    fx = torch.stack(
        [obstacle_force(p, solid)[0] for p in run.probes[start : start + length]]
    ).mean()
    return cfg.drag_coefficient(fx, r_over_l=run.r_over_l)


def build_geometry(cfg: SuboffAdConfig, mults: dict | None = None) -> SuboffAdGeometry:
    return SuboffAdGeometry(
        cfg.grid, cfg.mults if mults is None else mults, device=cfg.device, dtype=cfg.dt
    )


def param_values(geom: SuboffAdGeometry) -> dict[str, float]:
    return {name: float(getattr(geom.params, name).detach()) for name in DIFF_PARAM_NAMES}


def ad_window_gradients(
    cfg: SuboffAdConfig, starts: list[int], length: int, mults: dict | None = None
) -> tuple[dict[int, dict[str, float]], dict[int, float]]:
    """AD gradient of the window-mean drag coefficient for every window start.

    One rollout is built (probes from step 0) and every window loss is differentiated
    over the same graph, so all windows see the identical forward trajectory.
    """
    geom = build_geometry(cfg, mults)
    run = suboff_bare_hull_rollout(geom, cfg)
    params = [getattr(geom.params, name) for name in DIFF_PARAM_NAMES]
    grads: dict[int, dict[str, float]] = {}
    losses: dict[int, float] = {}
    for start in starts:
        loss = window_drag_loss(run, cfg, start, length)
        row = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        grads[start] = {
            name: (0.0 if g is None else float(g)) for name, g in zip(DIFF_PARAM_NAMES, row)
        }
        losses[start] = float(loss)
    return grads, losses


def _forward_window_cd(
    cfg: SuboffAdConfig, mults: dict | None, starts: list[int], length: int
) -> dict[int, float]:
    """Forward-only window-mean drag coefficients for a (perturbed) geometry."""
    geom = build_geometry(cfg, mults)
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        return {start: float(window_drag_loss(run, cfg, start, length)) for start in starts}


def fd_window_gradients(
    cfg: SuboffAdConfig,
    starts: list[int],
    length: int,
    base_mults: dict | None = None,
    h: float = 5e-3,
    params: list[str] | None = None,
) -> dict[int, dict[str, dict[str, float]]]:
    """Finite-difference window gradients, fourth-order Richardson extrapolated.

    For each parameter the plain central difference is evaluated at ``h`` and ``h / 2``
    (relative perturbation of the multiplier) and combined as ``(4 D(h/2) - D(h)) / 3``.
    Returns ``{start: {name: {"plain_h", "plain_half", "richardson"}}}``.
    """
    names = list(DIFF_PARAM_NAMES) if params is None else list(params)
    unknown = [n for n in names if n not in DIFF_PARAM_NAMES]
    if unknown:
        raise ValueError(f"unknown parameter(s): {', '.join(unknown)}")
    values = param_values(build_geometry(cfg, base_mults))
    out: dict[int, dict[str, dict[str, float]]] = {start: {} for start in starts}
    for name in names:
        value = values[name]
        derivs: dict[float, dict[int, float]] = {}
        for delta in (h, h / 2.0):
            plus = dict(base_mults or {})
            plus[name] = value * (1.0 + delta)
            minus = dict(base_mults or {})
            minus[name] = value * (1.0 - delta)
            cd_plus = _forward_window_cd(cfg, plus, starts, length)
            cd_minus = _forward_window_cd(cfg, minus, starts, length)
            derivs[delta] = {
                start: (cd_plus[start] - cd_minus[start]) / (2.0 * delta * value)
                for start in starts
            }
        for start in starts:
            d_h = derivs[h][start]
            d_half = derivs[h / 2.0][start]
            out[start][name] = {
                "plain_h": d_h,
                "plain_half": d_half,
                "richardson": (4.0 * d_half - d_h) / 3.0,
            }
    return out


def kendall_tau(a: list[float], b: list[float]) -> float:
    """Kendall tau-a over two equal-length rankings (ties count as neither)."""
    n = len(a)
    if n < 2:
        return 1.0
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            if da == 0.0 or db == 0.0:
                continue
            if da * db > 0.0:
                concordant += 1
            else:
                discordant += 1
    pairs = n * (n - 1) // 2
    return (concordant - discordant) / pairs


def summarize(
    starts: list[int],
    length: int,
    ad: dict[str, dict[str, float]],
    fd: dict[str, dict[str, float]],
    losses: dict[str, float],
    *,
    params: list[str] | None = None,
    ad_fd_rtol: float = AD_FD_RTOL,
    zero_floor: float = ZERO_FLOOR,
    band: float = STABILITY_BAND,
) -> dict:
    """Assemble the AD-vs-FD check, drift, stability start and rank agreement.

    ``ad`` / ``fd`` are keyed by ``str(start)``; ``fd[start][name]`` is the Richardson
    value (the plain central-difference values travel alongside in the payload).
    """
    names = list(DIFF_PARAM_NAMES) if params is None else list(params)
    rows = []
    for start in starts:
        key = str(start)
        row = {
            "start": start,
            "length": length,
            "cd": losses[key],
            "ad": {},
            "fd": {},
            "abs_err": {},
            "rel_err": {},
            "pass_rtol": {},
        }
        for name in names:
            a = ad[key][name]
            f = fd[key][name]
            abs_err = abs(a - f)
            rel_err = abs_err / abs(f) if abs(f) > zero_floor else None
            row["ad"][name] = a
            row["fd"][name] = f
            row["abs_err"][name] = abs_err
            row["rel_err"][name] = rel_err
            row["pass_rtol"][name] = None if rel_err is None else bool(rel_err <= ad_fd_rtol)
        rows.append(row)

    last = str(starts[-1])
    drift: dict[str, dict] = {}
    first_within: dict[str, int | None] = {}
    stabilized: dict[str, bool] = {}
    step_change: dict[str, dict[str, float | None]] = {}
    for name in names:
        ref = ad[last][name]
        by_start = {}
        for start in starts:
            value = ad[str(start)][name]
            by_start[str(start)] = (
                abs(value - ref) / abs(ref) if abs(ref) > zero_floor else None
            )
        # relative change between adjacent windows: the per-step-window trend of the gradient
        changes: dict[str, float | None] = {}
        for previous, current in zip(starts[:-1], starts[1:]):
            g0, g1 = ad[str(previous)][name], ad[str(current)][name]
            changes[f"{previous}->{current}"] = (
                abs(g1 - g0) / abs(g0) if abs(g0) > zero_floor else None
            )
        drift[name] = {"ref_start": starts[-1], "ref_value": ref, "by_start": by_start}
        step_change[name] = changes
        if abs(ref) <= zero_floor:
            first_within[name] = None
            stabilized[name] = False
            continue
        first_within[name] = next(
            (s for s in starts if by_start[str(s)] is not None and by_start[str(s)] <= band),
            None,
        )
        # "stabilised inside the tested span" means the window *before* the reference is
        # already inside the band (otherwise the last window is trivially inside itself).
        prev_drift = by_start.get(str(starts[-2])) if len(starts) >= 2 else None
        stabilized[name] = bool(prev_drift is not None and prev_drift <= band)

    considered = [n for n in names if abs(ad[last][n]) > zero_floor]
    overall = None
    if considered and all(stabilized[n] for n in considered):
        overall = max(first_within[n] for n in considered if first_within[n] is not None)

    rankings: dict[str, list[str]] = {}
    taus: dict[str, float] = {}
    if len(considered) >= 2:
        ref_order = sorted(considered, key=lambda n: abs(ad[last][n]))
        ref_vals = [abs(ad[last][n]) for n in ref_order]
        for start in starts:
            key = str(start)
            rankings[key] = sorted(considered, key=lambda n: abs(ad[key][n]))
            taus[key] = kendall_tau(ref_vals, [abs(ad[key][n]) for n in ref_order])

    rel_values = [v for r in rows for v in r["rel_err"].values() if v is not None]
    return {
        "starts": starts,
        "window_length": length,
        "params": names,
        "zero_floor": zero_floor,
        "ad_fd_rtol": ad_fd_rtol,
        "stability_band": band,
        "rows": rows,
        "drift": drift,
        "adjacent_window_change": step_change,
        "first_within_band_start": first_within,
        "stabilized_within_span": stabilized,
        "earliest_all_stable_start": overall,
        "considered_params": considered,
        "ranking_abs_by_start": rankings,
        "kendall_tau_vs_last": taus,
        "ad_fd_max_abs_err": max(r["abs_err"][n] for r in rows for n in names),
        "ad_fd_max_rel_err": max(rel_values, default=None),
    }


def _config_payload(cfg: SuboffAdConfig, L: float, n_steps: int, length: int, step: int,
                    h: float) -> dict:
    grid = cfg.grid
    return {
        "L": L,
        "n_steps": n_steps,
        "window_length": length,
        "window_step": step,
        "dtype": cfg.dtype,
        "solver": cfg.solver,
        "checkpoint": cfg.checkpoint,
        "grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz},
        "u_in": cfg.u_in,
        "re": cfg.re,
        "tau": cfg.tau,
        "fd_h": h,
        "fd_order": 4,
    }


def _dump(path: str | None, payload: dict) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True)
    if path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=float, default=12.0)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--window", type=int, default=6)
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--h", type=float, default=5e-3)
    parser.add_argument("--stage", choices=("all", "ad", "fd", "summary"), default="summary")
    parser.add_argument("--params", type=str, default="all")
    parser.add_argument("--ad", type=str, default=None)
    parser.add_argument("--fd", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    params = None if args.params == "all" else [p.strip() for p in args.params.split(",") if p.strip()]
    starts = window_starts(args.steps, args.window, args.step)
    cfg = make_config(args.L, args.steps)

    if args.stage in ("all", "ad"):
        t0 = time.perf_counter()
        ad, losses = ad_window_gradients(cfg, starts, args.window)
        payload = {
            "schema": SCHEMA,
            "stage": "ad",
            "config": _config_payload(cfg, args.L, args.steps, args.window, args.step, args.h),
            "starts": starts,
            "ad": {str(k): v for k, v in ad.items()},
            "losses": {str(k): v for k, v in losses.items()},
            "timing": {"ad_s": time.perf_counter() - t0},
        }
        ad_path = args.out if args.stage == "ad" else str(Path(args.out or "runs/ad.json").with_name("ad.json"))
        _dump(ad_path, payload)
        args.ad = ad_path
        if args.stage == "ad":
            print(json.dumps({"stage": "ad", "out": ad_path, "starts": starts,
                              "timing": payload["timing"]}))
            return 0

    if args.stage in ("all", "fd"):
        t0 = time.perf_counter()
        fd_new = fd_window_gradients(cfg, starts, args.window, h=args.h, params=params)
        fd_path = args.out if args.stage == "fd" else str(Path(args.out or "runs/fd.json").with_name("fd.json"))
        merged: dict[str, dict[str, dict[str, float]]] = {}
        if args.stage == "fd" and fd_path and Path(fd_path).exists():
            previous = _load(fd_path)
            if previous.get("starts") != starts:
                raise SystemExit("existing fd partial has different starts")
            merged = previous.get("fd", {})
        for start, row in fd_new.items():
            merged.setdefault(str(start), {}).update(row)
        payload = {
            "schema": SCHEMA,
            "stage": "fd",
            "config": _config_payload(cfg, args.L, args.steps, args.window, args.step, args.h),
            "starts": starts,
            "params": sorted({name for row in merged.values() for name in row}),
            "fd": merged,
            "timing": {"fd_s": time.perf_counter() - t0},
        }
        _dump(fd_path, payload)
        args.fd = fd_path
        if args.stage == "fd":
            print(json.dumps({"stage": "fd", "out": fd_path, "params": payload["params"],
                              "timing": payload["timing"]}))
            return 0

    if args.stage in ("all", "summary"):
        if not args.ad or not args.fd:
            raise SystemExit("--stage summary requires --ad and --fd")
        ad_payload = _load(args.ad)
        fd_payload = _load(args.fd)
        if ad_payload["starts"] != fd_payload["starts"]:
            raise SystemExit("AD and FD partials have different window grids")
        names = [n for n in DIFF_PARAM_NAMES if n in fd_payload["params"]]
        fd_rich = {
            start: {name: fd_payload["fd"][start][name]["richardson"] for name in names}
            for start in fd_payload["fd"]
        }
        fd_plain = {
            start: {name: fd_payload["fd"][start][name]["plain_h"] for name in names}
            for start in fd_payload["fd"]
        }
        fd_half = {
            start: {name: fd_payload["fd"][start][name]["plain_half"] for name in names}
            for start in fd_payload["fd"]
        }
        summary = summarize(
            ad_payload["starts"], ad_payload["config"]["window_length"],
            ad_payload["ad"], fd_rich, ad_payload["losses"], params=names,
        )
        for row in summary["rows"]:
            key = str(row["start"])
            row["fd_plain_h"] = fd_plain[key]
            row["fd_plain_half"] = fd_half[key]
        payload = {
            "schema": SCHEMA,
            "stage": "summary",
            "config": ad_payload["config"],
            "fd_params": names,
            "timing": {**ad_payload.get("timing", {}), **fd_payload.get("timing", {})},
            **summary,
        }
        _dump(args.out, payload)
        max_rel = payload["ad_fd_max_rel_err"]
        ok = max_rel is not None and max_rel <= payload["ad_fd_rtol"]
        print(json.dumps({
            "stage": "summary",
            "out": args.out,
            "ad_fd_max_rel_err": max_rel,
            "ad_fd_max_abs_err": payload["ad_fd_max_abs_err"],
            "earliest_all_stable_start": payload["earliest_all_stable_start"],
            "kendall_tau_vs_last": payload["kendall_tau_vs_last"],
            "rtol_ok": ok,
        }, indent=2, sort_keys=True))
        return 0 if ok else 1

    raise SystemExit(f"unknown stage {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
