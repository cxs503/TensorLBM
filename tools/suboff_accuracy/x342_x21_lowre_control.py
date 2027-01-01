#!/usr/bin/env python3
"""X342 — container completion of the X21 pre-registered low-Re control.

X21 (archived SUBOFF C_T implied-Reynolds / two-viscosity bookkeeping audit)
pre-registered a distinguishing experiment: run a case whose *declared*
Reynolds number is low (Re <= 1e4, no viscosity ladder, declared == actual)
and compare its total-force C_T against the ITTC-1957 friction line with the
frozen form factor (1+k)=1.075.  In the frozen corpus the low-Re control was
"not assessable" (only two 20-step smoke records), so X21's hypothesis was
left neither supported nor falsified.

This tool completes that frozen experiment at container scale:

  L=20, Re=1000 (declared == actual), u_in=0.06, D3Q19 BGK, hard-mask GEMM
  chain (equilibrium inlet + copy outlet + free-slip walls, init=rest, the
  zero-shared chain characterised by X331), nx=80 / ny=nz=42 (4L domain).

Frozen decision rule (from the X21 preregistration, not relaxed here):

  ratio = C_T / ((1+k) * C_F_ITTC(Re))
  C_F_ITTC(Re) = 0.075 / (log10(Re) - 2)^2

  ratio in [0.5, 2.0]  -> pipeline sound  -> X21 hypothesis supported
  ratio >= 5.0         -> pipeline suspect -> X21 hypothesis not supported
  2.0 < ratio < 5.0    -> inconclusive; pre-registered tie-break arm at
                          Re=1e4 (same chain, same step budget)

C_T normalisation: SP0-frozen analytic wetted area
S = 0.31576485088492634 * L^2 (lattice units), C_T = F_x / (0.5 rho u^2 S).
Stationarity: protocol section 4 three-piece on the sampling window
(hull flow-through FTT = L/u = 333 steps); "not stationary" is reported
honestly when any piece fails.

Usage (segmented, each call <= a couple of minutes of wall time):
    python3 tools/suboff_accuracy/x342_x21_lowre_control.py \
        --phase run --steps 700 --state /tmp/x342_m37865_re1000
    ... repeat until n_done == 4066 ...
    python3 tools/suboff_accuracy/x342_x21_lowre_control.py \
        --phase analyze --state /tmp/x342_m37865_re1000 \
        --out docs/suboff_accuracy/X342_x21_lowre_control.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, obstacle_force
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_cad import build_suboff_mask
from tensorlbm.suboff_fast_cpu import SuboffGrid

# --------------------------------------------------------------------------- #
# frozen configuration (X21 prereg + SP0/X331 shared constants)
# --------------------------------------------------------------------------- #
L = 20.0
R_OVER_L = 0.11668
U_IN = 0.06
RHO0 = 1.0
S_ANALYTIC_PER_L2 = 0.31576485088492634  # SP0-frozen analytic bare-hull area / L^2
FORM_FACTOR = 1.075  # frozen (1+k), protocol section 1
NX, NY, NZ = 80, 42, 42  # 4L domain, X329/X331 characterised
WARMUP_STEPS = 1333  # 1 domain flow-through (nx/u) >= 2 hull flow-throughs
SAMPLE_STEPS = 2733  # 8.2 hull flow-through blocks (hull FTT = L/u = 333)
TOTAL_STEPS = WARMUP_STEPS + SAMPLE_STEPS  # 4066
HULL_FTT = L / U_IN  # 333.33 steps


def ittc1957_cf(re: float) -> float:
    """ITTC-1957 friction line C_F = 0.075/(log10(Re)-2)^2 (diagnostic below
    its validity range, as declared in the X21 prereg)."""
    return 0.075 / (math.log10(re) - 2.0) ** 2


def analytic_wetted_area(l: float = L) -> float:
    return S_ANALYTIC_PER_L2 * l * l


def _init_rest_field(nz: int, ny: int, nx: int, mask: torch.Tensor,
                     u_in: float, rho0: float) -> torch.Tensor:
    """init=rest: solid interior at rest, w*feq(u_in) + (1-w)*feq(0) (X331)."""
    feq_in = equilibrium3d(torch.ones(1, dtype=torch.float64),
                           torch.full((1,), u_in), torch.zeros(1), torch.zeros(1),
                           device="cpu")
    feq_rest = equilibrium3d(torch.ones(1, dtype=torch.float64),
                             torch.zeros(1), torch.zeros(1), torch.zeros(1),
                             device="cpu")
    w = (~mask).to(torch.float64)
    return (w * feq_in + mask.to(torch.float64) * feq_rest).expand(19, nz, ny, nx).clone()


def _build(re: float):
    g = SuboffGrid(L=L, nz=NZ, ny=NY, nx=NX, cx=2.0 * L, cy=NY / 2.0, cz=NZ / 2.0)
    mask, _ = build_suboff_mask(nx=g.nx, ny=g.ny, nz=g.nz, cx=g.cx, cy=g.cy, cz=g.cz,
                                length=L, radius=R_OVER_L * L)
    s = mask.to(torch.float64)
    f0 = _init_rest_field(g.nz, g.ny, g.nx, mask, U_IN, RHO0)
    inlet = InletSpec(ux=U_IN, rho0=RHO0)
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    tau = 0.5 + 3.0 * U_IN * L / re
    return g, mask, s, f0, inlet, outlet, walls, tau


def _state_path(state_dir: str) -> Path:
    return Path(state_dir) / "x342_state.pt"


def phase_run(state_dir: str, steps: int, re: float) -> dict:
    sp = _state_path(state_dir)
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    tau = 0.5 + 3.0 * U_IN * L / re
    if sp.exists():
        st = torch.load(sp, weights_only=False)
        f, n_done, forces = st["f"], int(st["n_done"]), list(st["forces"])
        if abs(st["re"] - re) > 1e-12:
            raise SystemExit(f"state Re={st['re']} != requested Re={re}; use a fresh state dir")
        g, mask, s, _f0, inlet, outlet, walls, _tau = _build(re)
    else:
        g, mask, s, f0, inlet, outlet, walls, _tau = _build(re)
        f, n_done, forces = f0, 0, []
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(steps):
            f, probe = differentiable_step_gemm(
                f, tau, mask, return_probe=True,
                inlet=inlet, outlet=outlet, walls=walls,
                form="split", backward_precision="float64",
            )
            forces.append(float(obstacle_force(probe, s)[0]))
    n_done += steps
    wall_s = time.perf_counter() - t0
    torch.save({"f": f, "n_done": n_done, "forces": forces, "re": re}, sp)
    return {"n_done": n_done, "steps_this_call": steps, "wall_s": wall_s,
            "s_per_step": wall_s / steps, "re": re, "tau": tau,
            "total_steps": TOTAL_STEPS,
            "done": n_done >= TOTAL_STEPS}


def _block_ci95(tail: list[float], block: int) -> float:
    n = len(tail)
    if n < 8 * block:
        return float("inf")
    means = [sum(tail[i:i + block]) / block for i in range(0, n - n % block, block)]
    m = sum(means) / len(means)
    var = sum((x - m) ** 2 for x in means) / (len(means) - 1)
    se = math.sqrt(var / len(means))
    t = 2.0 if len(means) >= 30 else 2.262 if len(means) >= 10 else 2.306
    return 100.0 * t * se / max(abs(m), 1e-30)


def phase_analyze(state_dir: str, out: str) -> dict:
    st = torch.load(_state_path(state_dir), weights_only=False)
    forces, re = list(st["forces"]), float(st["re"])
    n_done = int(st["n_done"])
    if n_done < TOTAL_STEPS:
        raise SystemExit(f"only {n_done}/{TOTAL_STEPS} steps done; finish the run first")
    forces = forces[:TOTAL_STEPS]
    bad = [i for i, v in enumerate(forces) if not math.isfinite(v)]
    if bad:
        result = {
            "lane": "X342", "kind": "audit", "target": "X21",
            "run_id": f"x342_re{int(re)}",
            "C_T": None, "ratio_ct_over_line": None,
            "verdict": "diverged",
            "stationary": False, "stationary_label": f"diverged (NaN at step {bad[0]})",
            "divergence": {"first_nan_step": bad[0],
                            "last_finite_fx": forces[bad[0] - 1] if bad[0] > 0 else None,
                            "last_finite_step": bad[0] - 1 if bad[0] > 0 else None},
            "hardware": "container CPU (single process)", "batch": "container",
        }
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
        return result
    tail = forces[WARMUP_STEPS:]
    S = analytic_wetted_area()
    dyn_p = 0.5 * RHO0 * U_IN * U_IN * S
    ct = (sum(tail) / len(tail)) / dyn_p

    # protocol section 4 three-piece on the sampling window
    half = len(tail) // 2
    m1 = sum(tail[:half]) / half
    m2 = sum(tail[half:]) / (len(tail) - half)
    split_diff_pct = 100.0 * abs(m1 - m2) / max(abs(m1), abs(m2), 1e-30)
    xs = list(range(len(tail)))
    mx = sum(xs) / len(xs)
    my = sum(tail) / len(tail)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, tail))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den > 0 else 0.0
    trend_pct = 100.0 * abs(slope * len(tail)) / max(abs(my), 1e-30)
    block = int(round(HULL_FTT))
    n_blocks = len(tail) // block
    ci95_pct = _block_ci95(tail, block)
    stationary = bool(split_diff_pct <= 2.0 and trend_pct <= 1.0 and ci95_pct <= 1.0)

    cf = ittc1957_cf(re)
    line = FORM_FACTOR * cf
    ratio = ct / line
    if 0.5 <= ratio <= 2.0:
        verdict = "pipeline_sound_x21_supported"
    elif ratio >= 5.0:
        verdict = "pipeline_suspect_x21_not_supported"
    else:
        verdict = "inconclusive_trigger_tiebreak_re1e4"

    result = {
        "lane": "X342", "kind": "audit", "target": "X21",
        "run_id": f"x342_re{int(re)}",
        "config": {"L": L, "r_over_l": R_OVER_L, "u_in": U_IN, "rho0": RHO0,
                   "re_declared": re, "re_actual": re, "viscosity_ladder": False,
                   "collision": "D3Q19 BGK", "chain": "hard-mask GEMM (equilibrium inlet + copy outlet + free-slip walls, init=rest)",
                   "nx": NX, "ny": NY, "nz": NZ, "tau": 0.5 + 3.0 * U_IN * L / re,
                   "warmup_steps": WARMUP_STEPS, "sample_steps": SAMPLE_STEPS,
                   "hull_ftt_steps": HULL_FTT, "n_blocks": n_blocks},
        "ct_normalization": f"SP0-frozen analytic wetted area S={S} lu^2; C_T=F_x/(0.5*rho*u^2*S)",
        "wetted_area_lu2": S, "dynamic_pressure": dyn_p,
        "tail_mean_fx": sum(tail) / len(tail),
        "C_T": ct,
        "ittc1957_cf": cf, "form_factor": FORM_FACTOR, "line": line,
        "ratio_ct_over_line": ratio,
        "frozen_decision_rule": {"sound_band": [0.5, 2.0], "suspect": ">=5.0",
                                 "tiebreak": "2.0<ratio<5.0 -> Re=1e4 arm"},
        "verdict": verdict,
        "stationary": stationary,
        "stationary_label": "stationary" if stationary else "not stationary",
        "split_diff_pct": split_diff_pct, "trend_pct": trend_pct,
        "ci95_pct": ci95_pct,
        "first_fx": forces[0], "last_fx": forces[-1],
        "hardware": "container CPU (single process)", "batch": "container",
        "note": ("X21 frozen low-Re control completed at container scale; "
                 "declared Re == actual Re (no ladder); ITTC line used below its "
                 "validity range as a diagnostic, per the X21 prereg"),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["run", "analyze"], required=True)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.phase == "run":
        print(json.dumps(phase_run(args.state, args.steps, args.re)))
    else:
        r = phase_analyze(args.state, args.out)
        print(json.dumps({k: r[k] for k in ("C_T", "line", "ratio_ct_over_line",
                                            "verdict", "stationary_label",
                                            "split_diff_pct", "trend_pct", "ci95_pct")},
                         ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
