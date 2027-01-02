#!/usr/bin/env python3
"""X384: inlet velocity profile shape sensitivity at L=40/Re=1000 (T01 discriminating experiment).

Executes the registered hypothesis (lane X356, HYPOTHESES.jsonl 2027-01-01T20:06:12Z,
verbatim: "inlet velocity profile shape (uniform vs 1/7-power-law BL, delta=0.05L)
changes late-window C_T at L=40/Re=1000 by >1% (error source not covered by H1-H8)"),
claimed by task theme-suboff-0101-1942-98 (mission m38030) and never executed.
Prereg: prereg/X384.json (blackboard; prediction predates every run).

Chain (identical for both arms): L=40, Re=1000, u_in=0.06, D3Q19 BGK, soft geometry
epsilon=0.5, GEMM split form, fp64, init=rest, production copy outlet + free-slip
walls, analytic wetted-area normalisation S = 0.315764851 * L^2 (SP0 unified basis).

Arms:
  A (baseline): production uniform equilibrium inlet (InletSpec method="equilibrium").
  B (treatment): 1/7-power-law boundary-layer inlet
        u(y, z) = u_in * g(xi_y) * g(xi_z),  g(xi) = min(1, (xi/delta)^(1/7)),
        xi = distance (cells) to the nearest lateral wall, delta = 0.05*L cells,
        bulk-matched so the inlet cross-section mean equals u_in (isolates profile
        shape at fixed bulk speed; the bulk-speed alternative explanation is
        excluded by construction).

Steps: 10 FTT = 6667 (2 FTT warmup + 8 FTT sampling; FTT = L/u_in = 666.67 steps).
Predeclared gate: |C_T_B - C_T_A| / C_T_A > 1% -> inlet profile shape is a material
error source; <= 1% (both arms stationary per protocol-4 triad) -> falsified.

Usage:
    python tools/suboff_accuracy/x384_inlet_profile_L40.py --arm A --steps 6667 --out work/x384_armA.json
    python tools/suboff_accuracy/x384_inlet_profile_L40.py --arm B --steps 6667 --out work/x384_armB.json
    python tools/suboff_accuracy/x384_inlet_profile_L40.py --analyze --outA work/x384_armA.json --outB work/x384_armB.json --out work/x384_combined.json
    python tools/suboff_accuracy/x384_inlet_profile_L40.py --calibrate --steps 30
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from tensorlbm.autograd_path import OutletSpec, WallSpec, obstacle_force
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
)

# Frozen case constants (protocol-1 anchor chain at the low-Re diagnostic scale).
L_LATTICE = 40.0
RE = 1000.0
U_IN = 0.06
RHO0 = 1.0
EPSILON = 0.5
DELTA_FRAC = 0.05  # delta = 0.05 * L cells (registered hypothesis)
S_OVER_L2 = 0.315764851  # analytic bare-hull wetted area S = 0.315764851 * L^2 (SP0)
FTT_STEPS = L_LATTICE / U_IN  # 666.667 steps per flow-through time
WARMUP_FTT = 2
SAMPLE_FTT = 8
TOTAL_STEPS = int(round((WARMUP_FTT + SAMPLE_FTT) * FTT_STEPS))  # 6667
GATE_PCT = 1.0  # predeclared materiality gate


def build_config(steps: int, L: float = L_LATTICE) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=steps,
        re=RE,
        u_in=U_IN,
        rho0=RHO0,
        epsilon=EPSILON,
        probe_start=0,
        init="rest",
        solver="gemm",
        form="split",
        weight_mode="field",
        checkpoint=False,
        wall_method="free-slip",
        device="cpu",
        dtype="float64",
    )


def build_geometry(cfg: SuboffAdConfig) -> tuple[SuboffAdGeometry, torch.Tensor]:
    geom = SuboffAdGeometry(
        cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=torch.float64
    )
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=torch.float64, device="cpu")
    return geom, w


def build_profile_plane(nz: int, ny: int, delta: float) -> torch.Tensor:
    """Bulk-matched 1/7-power-law BL inlet plane f_eq(rho0, u(y,z), 0, 0), shape (19, nz, ny, 1).

    u(y, z) = u_in * g(xi_y) * g(xi_z) * (u_in / mean(u_raw)),
    g(xi) = min(1, (xi/delta)^(1/7)), xi = distance to nearest lateral wall.
    """
    dev = torch.device("cpu")
    dt = torch.float64
    y = torch.arange(ny, dtype=dt, device=dev)
    z = torch.arange(nz, dtype=dt, device=dev)
    xi_y = torch.minimum(y, ny - 1 - y).clamp(min=0.0)
    xi_z = torch.minimum(z, nz - 1 - z).clamp(min=0.0)
    g_y = torch.minimum(torch.ones_like(xi_y), (xi_y / delta) ** (1.0 / 7.0))
    g_z = torch.minimum(torch.ones_like(xi_z), (xi_z / delta) ** (1.0 / 7.0))
    u_raw = U_IN * g_y[None, :] * g_z[:, None]  # (nz, ny)
    u = u_raw * (U_IN / float(u_raw.mean()))  # bulk-matched
    rho = torch.full((nz, ny, 1), RHO0, dtype=dt, device=dev)
    ux = u.unsqueeze(-1)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    plane = equilibrium3d(rho, ux, uy, uz, dev)  # (19, nz, ny, 1)
    return plane


def profile_step(
    f: torch.Tensor,
    tau: float,
    mask: torch.Tensor | None,
    *,
    collide=None,
    return_probe: bool = False,
    inlet=None,
    outlet: OutletSpec | None = None,
    walls: WallSpec | None = None,
    outlet_prev: torch.Tensor | None = None,
    soft=None,
    weight: torch.Tensor | None = None,
    band="auto",
    form: str = "split",
    backward_precision: str = "float64",
    profile_plane: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """GEMM step with the x=0 plane replaced by the profile equilibrium.

    The standard step runs with inlet=None (periodic x=0); the wrapped plane is
    then overwritten out-of-place.  The x=0 plane is pure fluid (hull centred at
    cx=2L), so the probe (post-stream / pre-bounce-back) force contribution from
    that plane is zero and the overwrite is equivalent to an in-chain profile
    inlet for every observable used here.
    """
    out = differentiable_step_gemm(
        f,
        tau,
        mask,
        collide=collide,
        return_probe=return_probe,
        inlet=None,
        outlet=outlet,
        walls=walls,
        outlet_prev=outlet_prev,
        soft=soft,
        weight=weight,
        band=band,
        form=form,
        backward_precision=backward_precision,
    )
    if return_probe:
        f_new, probe = out
    else:
        f_new = out
    f_new = torch.cat([profile_plane, f_new[..., 1:]], dim=-1)
    if return_probe:
        return f_new, probe
    return f_new


def run_arm(arm: str, steps: int, out_path: str, L: float = L_LATTICE) -> dict:
    torch.set_num_threads(max(1, (os.cpu_count() or 1)))
    cfg = build_config(steps, L)
    geom, w = build_geometry(cfg)
    nz, ny, nx = cfg.grid.nz, cfg.grid.ny, cfg.grid.nx
    f0 = initial_field(w, cfg)
    inlet, outlet, walls = cfg.specs
    solid = 1.0 - w
    tau = float(cfg.tau)
    s_lat = S_OVER_L2 * L * L
    denom = 0.5 * RHO0 * U_IN**2 * s_lat

    profile_plane = None
    if arm == "B":
        profile_plane = build_profile_plane(nz, ny, DELTA_FRAC * L)

    # Forward-only force measurement: no autograd graph (the production rollout
    # keeps the graph for adjoint; keeping it here would grow memory ~2.5 GB per
    # step at L=40 and OOM the node).  Values are bit-identical to the graph path.
    ckpt = Path(f"work/x384_arm{arm}_ckpt.pt")
    start = 0
    forces: list[float] = []
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        f = st["f"]
        start = int(st["step"])
        forces = list(st["forces"])
        print(f"[{arm}] resuming from checkpoint step {start}", flush=True)
    else:
        f = f0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(start, steps):
            if arm == "A":
                f, probe = differentiable_step_gemm(
                    f,
                    tau,
                    None,
                    return_probe=True,
                    inlet=inlet,
                    outlet=outlet,
                    walls=walls,
                    weight=w,
                    form="split",
                    backward_precision="float64",
                )
            else:
                f, probe = profile_step(
                    f,
                    tau,
                    None,
                    return_probe=True,
                    outlet=outlet,
                    walls=walls,
                    weight=w,
                    form="split",
                    backward_precision="float64",
                    profile_plane=profile_plane,
                )
            forces.append(float(obstacle_force(probe, solid)[0]))
            if (i + 1) % 500 == 0:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"f": f, "step": i + 1, "forces": forces}, ckpt)
                el = time.perf_counter() - t0
                print(f"[{arm}] step {i + 1}/{steps} s/step={el / (i + 1):.4f}", flush=True)
    wall_s = time.perf_counter() - t0
    if ckpt.exists():
        ckpt.unlink()

    ct = [fx / denom for fx in forces]
    return {
        "arm": arm,
        "L": L,
        "Re": RE,
        "u_in": U_IN,
        "tau": tau,
        "grid": [nx, ny, nz],
        "steps": steps,
        "ftt_steps": FTT_STEPS,
        "warmup_steps": int(round(WARMUP_FTT * FTT_STEPS)),
        "dtype": "float64",
        "solver": "gemm-split",
        "wall_treatment": "soft sdf epsilon=0.5",
        "inlet": (
            "equilibrium uniform ux=0.06"
            if arm == "A"
            else f"1/7-power-law BL delta={DELTA_FRAC * L_LATTICE} cells, bulk-matched"
        ),
        "outlet": "copy",
        "walls": "free-slip",
        "ct_normalization": f"analytic S = {S_OVER_L2} * L^2 (SP0 unified basis)",
        "s_analytic_lattice2": s_lat,
        "forces_fx": forces,
        "ct_series": ct,
        "wall_s": wall_s,
        "s_per_step": wall_s / steps,
    }


def stationarity_triad(ct: list[float], warmup_steps: int, ftt_steps: float = FTT_STEPS) -> dict:
    """Protocol-4 stationarity triad on the sampling window (post-warmup).

    split-half <= 2%, linear trend (slope * window) <= 1%, CI95 over complete
    1-FTT blocks (>= 8 blocks) <= 1%.
    """
    window = ct[warmup_steps:]
    n = len(window)
    if n < 4:
        return {"stationary": False, "reason": "window_too_short"}
    arr = torch.tensor(window, dtype=torch.float64)
    mean = float(arr.mean())
    if abs(mean) < 1e-15:
        return {"stationary": False, "reason": "zero_mean"}
    mid = n // 2
    first = float(arr[:mid].mean())
    second = float(arr[mid:].mean())
    split_pct = abs(second - first) / abs(first) * 100.0
    x = torch.arange(n, dtype=torch.float64)
    xm = float(x.mean())
    ym = float(arr.mean())
    slope = float(((x - xm) * (arr - ym)).sum() / ((x - xm) ** 2).sum())
    trend_pct = abs(slope * n) / abs(mean) * 100.0
    block = int(ftt_steps)  # complete 1-FTT blocks
    n_blocks = n // block
    ci95_pct = None
    if n_blocks >= 8:
        bm = torch.tensor(
            [float(arr[i * block : (i + 1) * block].mean()) for i in range(n_blocks)],
            dtype=torch.float64,
        )
        ci95_pct = 1.96 * float(bm.std(unbiased=True)) / abs(mean) * 100.0
    ok = split_pct <= 2.0 and trend_pct <= 1.0 and ci95_pct is not None and ci95_pct <= 1.0
    return {
        "window_steps": n,
        "window_ftt": n / ftt_steps,
        "n_ftt_blocks": n_blocks,
        "split_pct": split_pct,
        "trend_pct": trend_pct,
        "ci95_pct": ci95_pct,
        "ct_mean": mean,
        "ct_std": float(arr.std(unbiased=True)),
        "stationary": bool(ok),
    }


def analyze(out_a: str, out_b: str, out: str) -> dict:
    a = json.load(open(out_a, encoding="utf-8"))
    b = json.load(open(out_b, encoding="utf-8"))
    warm = int(a["warmup_steps"])
    sta_a = stationarity_triad(a["ct_series"], warm, a["ftt_steps"])
    sta_b = stationarity_triad(b["ct_series"], warm, b["ftt_steps"])
    ct_a = sta_a.get("ct_mean")
    ct_b = sta_b.get("ct_mean")
    delta_pct = None
    verdict = None
    if ct_a is not None and ct_b is not None and abs(ct_a) > 1e-15:
        delta_pct = (ct_b - ct_a) / abs(ct_a) * 100.0
        if sta_a["stationary"] and sta_b["stationary"]:
            verdict = (
                "CONFIRMED: inlet profile shape is a material error source (|delta| > 1%)"
                if abs(delta_pct) > GATE_PCT
                else "FALSIFIED: inlet profile shape not material at this scale (|delta| <= 1%)"
            )
        else:
            verdict = "INCONCLUSIVE: at least one arm non-stationary (未定常); exploratory only"
    result = {
        "task_key": "theme-suboff-0102-1022-52",
        "lane": "X384",
        "hypothesis_source": "HYPOTHESES.jsonl lane=X356 2027-01-01T20:06:12Z (registered, never executed; claim m38030 undelivered)",
        "prereg": "prereg/X384.json (blackboard)",
        "gate_pct": GATE_PCT,
        "armA": {k: a[k] for k in ("arm", "inlet", "steps", "wall_s", "s_per_step")}
        | {
            "stationarity": sta_a,
            "C_T": ct_a,
        },
        "armB": {k: b[k] for k in ("arm", "inlet", "steps", "wall_s", "s_per_step")}
        | {
            "stationarity": sta_b,
            "C_T": ct_b,
        },
        "delta_C_T_pct": delta_pct,
        "verdict": verdict,
        "ct_normalization": a["ct_normalization"],
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: result[k] for k in ("delta_C_T_pct", "verdict")}, ensure_ascii=False))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("A", "B"))
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--outA", default=None)
    ap.add_argument("--outB", default=None)
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()

    if args.analyze:
        if not (args.outA and args.outB and args.out):
            raise SystemExit("--analyze needs --outA --outB --out")
        analyze(args.outA, args.outB, args.out)
        return
    if args.calibrate:
        res = run_arm("A", args.steps, None)
        print(
            json.dumps(
                {
                    "s_per_step": res["s_per_step"],
                    "wall_s": res["wall_s"],
                    "steps": args.steps,
                    "grid": res["grid"],
                }
            )
        )
        return
    if not args.arm:
        raise SystemExit("need --arm A|B or --analyze or --calibrate")
    out = args.out or f"work/x384_arm{args.arm}.json"
    res = run_arm(args.arm, args.steps, out)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(
        json.dumps(
            {
                "arm": args.arm,
                "steps": args.steps,
                "wall_s": res["wall_s"],
                "s_per_step": res["s_per_step"],
                "out": out,
            }
        )
    )


if __name__ == "__main__":
    main()
