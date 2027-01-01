#!/usr/bin/env python3
"""T11 verification debt: oscillation-aware (period-2) re-derivation of the
L=60 soft-vs-hard C_D ratio produced by the merged T11 baseline case
(``benchmarks/theme-siteadapt-1231-0909-98_wall_model_baseline.py``).

Background
----------
The merged T11 case reports a soft/hard C_D ratio of ~1.94x (archived
``results.json``: ratio = 1.988892, naive tail-mean force over steps
[100:200]).  Its archived per-arm standard deviations are of the same
order as the means (soft std/mean ~ 1.0, hard std/mean ~ 1.2), i.e. the
force histories are strongly oscillatory.  Lane X330
(``docs/suboff_accuracy/X330_soft_hard_gap.md``) demonstrated that a hard
bounce-back arm can carry a *non-decaying period-2 force oscillation*, in
which case the naive tail-mean C_D is a phase-cancellation residual, not a
physical drag, and explicitly flagged the theme-board 1.94x at L=60 as
confounded pending re-derivation.

This tool re-runs the exact T11 setup (L=60 sphere, R=5, u_in=0.01,
tau=0.55, eps=0.5, probe_start=100, fp64, deterministic) for both arms at
200 steps (reproduction) and 400 steps (decay check), decomposes the force
history into even/odd step means (period-2 convention), and applies the
pre-registered decision rules (frozen before any run, see
``docs/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.md``):

1. reproduction gate: |naive_ratio_200 - 1.988892| <= 0.02
2. confounding: hard-arm amp/mean over [100:200] > 1%  ->  "confounded"
3. clean convention: even-step C_D ratio (oscillation-aware)
4. decay: amp([300:400]) <= 0.5 * amp([100:200])  ->  "decayed"

Usage
-----
    python3 tools/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.py \
        run --arm soft --steps 200 --out-dir <dir>
    python3 tools/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.py \
        run --arm hard --steps 200 --out-dir <dir>
    python3 tools/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.py \
        run --arm soft --steps 400 --out-dir <dir>
    python3 tools/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.py \
        run --arm hard --steps 400 --out-dir <dir>
    python3 tools/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.py \
        analyze --out-dir <dir> --results <path.json>

Each ``run`` invocation is one arm x one step count (container-friendly,
< 2 min each at L=60).  ``analyze`` reads the four force-history files,
computes all statistics, applies the pre-registered rules, and writes the
zero-hand-copied results JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.soft_geometry import SoftGeometry

# --- Exact T11 (m37401) setup ---
L = 60
R = 5.0
U_IN = 0.01
TAU = 0.55
EPS = 0.5
PROBE_START = 100
RHO = 1.0
AREA = math.pi * R ** 2

# Pre-registered constants (frozen before any run)
ARCHIVED_NAIVE_RATIO = 1.988892  # benchmarks/.../results.json::ratio
REPRO_TOL = 0.02
CONFOUND_THRESHOLD = 0.01  # amp/mean > 1% -> confounded
DECAY_FACTOR = 0.5  # amp drop >= 50% -> decayed
CONSIST_TOL = 1e-12  # 200-step vs 400-step shared window, relative


def _uniform_inflow_f0(u_in: float, n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    ones = torch.ones(n, n, n, dtype=dtype, device=device)
    zeros = torch.zeros_like(ones)
    return equilibrium3d(ones, u_in * ones, zeros, zeros)


def run_arm(arm: str, steps: int, out_dir: Path, l: int = L) -> Path:
    """Run one arm for ``steps`` steps, store the x-force history.

    ``l`` defaults to the T11 case size (60); smaller values are for
    container smoke tests only (the archived results use l=60).
    """
    device = torch.device("cpu")
    dtype = torch.float64
    cx = cy = cz = l // 2

    f = _uniform_inflow_f0(U_IN, l, dtype, device).clone()
    inlet = InletSpec(ux=U_IN, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
    outlet = OutletSpec(method="copy")

    if arm == "soft":
        geom = SoftGeometry(kind="sphere", center=(cx, cy, cz), size=(R,), epsilon=EPS)
        mask = None
    else:
        geom = None
        mask = sphere_mask(l, l, l, cx, cy, cz, R, device=device)

    history: list[float] = []
    for t in range(steps):
        if arm == "soft":
            f, probe = differentiable_step(
                f, TAU, inlet=inlet, outlet=outlet, walls=None, soft=geom, return_probe=True
            )
            solid_w = 1.0 - geom.fluid_weight(l, l, l, dtype=f.dtype, device=f.device)
            force = obstacle_force(probe, solid_w)
        else:
            f, probe = differentiable_step(
                f, TAU, inlet=inlet, outlet=outlet, walls=None, mask=mask, return_probe=True
            )
            force = obstacle_force(probe, mask)
        if t >= PROBE_START:
            history.append(force[0].item())

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm}_steps{steps}_force.json"
    payload = {
        "arm": arm,
        "steps": steps,
        "probe_start": PROBE_START,
        "config": {
            "L": l,
            "R": R,
            "u_in": U_IN,
            "tau": TAU,
            "eps": EPS,
            "rho": RHO,
            "area": AREA,
            "dtype": "float64",
        },
        "fx": history,
    }
    with open(out_path, "w") as fh:
        json.dump(payload, fh)
    print(f"[run] arm={arm} steps={steps} n_probes={len(history)} -> {out_path}")
    return out_path


def _cd(fx: float) -> float:
    """C_D = 2 F_x / (rho u_in^2 A), same convention as the T11 case."""
    return 2.0 * fx / (RHO * U_IN ** 2 * AREA)


def _window_stats(fx: list[float], lo: int, hi: int) -> dict:
    """Period-2 decomposition of force history indices [lo:hi).

    Index i corresponds to step t = probe_start + i; probe_start = 100 is
    even, so even steps == even indices.
    """
    seg = fx[lo:hi]
    even = [v for i, v in enumerate(seg) if (PROBE_START + i) % 2 == 0]
    odd = [v for i, v in enumerate(seg) if (PROBE_START + i) % 2 == 1]
    even_mean = sum(even) / len(even)
    odd_mean = sum(odd) / len(odd)
    naive_mean = sum(seg) / len(seg)
    amp = abs(even_mean - odd_mean) / 2.0
    if abs(naive_mean) > 1e-300:
        amp_over_mean = amp / abs(naive_mean)
    else:
        amp_over_mean = None  # phase-cancellation regime
    return {
        "n": len(seg),
        "n_even": len(even),
        "n_odd": len(odd),
        "naive_mean_fx": naive_mean,
        "even_mean_fx": even_mean,
        "odd_mean_fx": odd_mean,
        "amp": amp,
        "amp_over_mean": amp_over_mean,
        "cd_naive": _cd(naive_mean),
        "cd_even": _cd(even_mean),
        "cd_odd": _cd(odd_mean),
    }


def analyze(out_dir: Path, results_path: Path) -> dict:
    """Read the four force histories, compute stats, apply pre-registered rules."""
    arms = {}
    for arm in ("soft", "hard"):
        for steps in (200, 400):
            p = out_dir / f"{arm}_steps{steps}_force.json"
            if not p.exists():
                raise FileNotFoundError(f"missing force history: {p}")
            with open(p) as fh:
                arms[f"{arm}_{steps}"] = json.load(fh)

    out: dict = {
        "task_key": "theme-siteadapt-0101-1708-58",
        "purpose": (
            "oscillation-aware (period-2) re-derivation of the merged T11 "
            "L=60 soft/hard C_D ratio (archived naive ratio 1.988892)"
        ),
        "config": arms["soft_200"]["config"],
        "windows": {},
        "ratios": {},
        "verdict": {},
        # raw force histories (zero-hand-copied audit trail; tests recompute
        # every window statistic from these)
        "force_histories": {
            f"{arm}_{steps}": {
                "probe_start": arms[f"{arm}_{steps}"]["probe_start"],
                "fx": arms[f"{arm}_{steps}"]["fx"],
            }
            for arm in ("soft", "hard")
            for steps in (200, 400)
        },
    }

    # --- per-arm window statistics ---
    for arm in ("soft", "hard"):
        w200 = _window_stats(arms[f"{arm}_200"]["fx"], 0, 100)  # steps [100:200]
        w400a = _window_stats(arms[f"{arm}_400"]["fx"], 0, 100)  # steps [100:200]
        w400b = _window_stats(arms[f"{arm}_400"]["fx"], 200, 300)  # steps [300:400]
        out["windows"][f"{arm}_steps100_200_run200"] = w200
        out["windows"][f"{arm}_steps100_200_run400"] = w400a
        out["windows"][f"{arm}_steps300_400_run400"] = w400b

    # --- consistency: 200-step run vs 400-step run shared window ---
    cons = []
    for arm in ("soft", "hard"):
        a = arms[f"{arm}_200"]["fx"]
        b = arms[f"{arm}_400"]["fx"][:100]
        for x, y in zip(a, b):
            denom = max(abs(x), abs(y), 1e-300)
            cons.append(abs(x - y) / denom)
    out["consistency_200_vs_400"] = {
        "max_rel_diff": max(cons),
        "tol": CONSIST_TOL,
        "pass": max(cons) <= CONSIST_TOL,
    }

    # --- ratios ---
    s200 = out["windows"]["soft_steps100_200_run200"]
    h200 = out["windows"]["hard_steps100_200_run200"]
    s400 = out["windows"]["soft_steps300_400_run400"]
    h400 = out["windows"]["hard_steps300_400_run400"]
    out["ratios"] = {
        "naive_ratio_200": s200["cd_naive"] / h200["cd_naive"],
        "even_ratio_200": s200["cd_even"] / h200["cd_even"],
        "odd_ratio_200": s200["cd_odd"] / h200["cd_odd"],
        "naive_ratio_400w": s400["cd_naive"] / h400["cd_naive"],
        "even_ratio_400w": s400["cd_even"] / h400["cd_even"],
        "archived_naive_ratio": ARCHIVED_NAIVE_RATIO,
    }

    # --- pre-registered decision rules ---
    naive_ratio = out["ratios"]["naive_ratio_200"]
    out["verdict"]["reproduction_gate"] = {
        "rule": f"|naive_ratio_200 - {ARCHIVED_NAIVE_RATIO}| <= {REPRO_TOL}",
        "value": abs(naive_ratio - ARCHIVED_NAIVE_RATIO),
        "pass": abs(naive_ratio - ARCHIVED_NAIVE_RATIO) <= REPRO_TOL,
    }
    hard_amp_mean = h200["amp_over_mean"]
    out["verdict"]["confounding"] = {
        "rule": f"hard-arm amp/mean over [100:200] > {CONFOUND_THRESHOLD} -> confounded",
        "hard_amp_over_mean": hard_amp_mean,
        "soft_amp_over_mean": s200["amp_over_mean"],
        "label": "confounded" if (hard_amp_mean is not None and hard_amp_mean > CONFOUND_THRESHOLD) else "robust",
    }
    decay = {}
    for arm in ("soft", "hard"):
        a1 = out["windows"][f"{arm}_steps100_200_run400"]["amp"]
        a2 = out["windows"][f"{arm}_steps300_400_run400"]["amp"]
        decay[arm] = {
            "amp_100_200": a1,
            "amp_300_400": a2,
            "label": "decayed" if a2 <= DECAY_FACTOR * a1 else "persistent",
        }
    out["verdict"]["decay"] = decay
    out["verdict"]["clean_convention"] = {
        "note": "even-step C_D ratio is the oscillation-aware number",
        "even_ratio_200": out["ratios"]["even_ratio_200"],
        "even_ratio_400w": out["ratios"]["even_ratio_400w"],
        "naive_vs_even_dev_200": (
            out["ratios"]["naive_ratio_200"] / out["ratios"]["even_ratio_200"] - 1.0
            if out["ratios"]["even_ratio_200"]
            else None
        ),
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[analyze] -> {results_path}")
    print(f"  naive_ratio_200 = {naive_ratio:.6f} (archived {ARCHIVED_NAIVE_RATIO})")
    print(f"  even_ratio_200  = {out['ratios']['even_ratio_200']:.6f}")
    print(f"  confounding     = {out['verdict']['confounding']['label']} "
          f"(hard amp/mean = {hard_amp_mean})")
    for arm in ("soft", "hard"):
        d = decay[arm]
        print(f"  decay[{arm}]      = {d['label']} (amp {d['amp_100_200']:.6g} -> {d['amp_300_400']:.6g})")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run one arm x one step count")
    p_run.add_argument("--arm", choices=["soft", "hard"], required=True)
    p_run.add_argument("--steps", type=int, choices=[200, 400], required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--l", type=int, default=L,
                       help="domain size (default 60 = T11 case; smaller = smoke only)")

    p_an = sub.add_parser("analyze", help="compute stats + verdict from stored histories")
    p_an.add_argument("--out-dir", type=Path, required=True)
    p_an.add_argument("--results", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        run_arm(args.arm, args.steps, args.out_dir, l=args.l)
    else:
        analyze(args.out_dir, args.results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
