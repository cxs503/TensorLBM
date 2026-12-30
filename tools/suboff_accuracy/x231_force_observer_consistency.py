"""X231 — force-observer consistency: band-momentum (Ladd) vs control-volume.

The production SUBOFF soft-geometry fast path estimates the hull force with the
band-momentum (Ladd) momentum-exchange formula ``F = 2 sum_x s(x) sum_q c_q f_q(x)``
(``s = 1 - w``, ``gemm_step.band_momentum``).  The benchmark case
(``benchmarks/LBM-SUBOFF-BENCH/case.json``) declares its C_T from a
control-volume force observer instead.  This tool runs one trajectory with the
production soft geometry / initial field / boundary order / streaming and
records BOTH observers at every step, so the two can be compared on identical
physics.

Container micro-run: L=40, Re=1000, u_in=0.06, eps=0.5, rho0=1.0, D3Q19 GEMM
BGK, 100 steps (warm 20).  All runs are transient micro-probes and are marked
``not_stationary``; no experimental-anchor C_T claim is made.

Modes:
  --run        run one arm (prints the record)
  --assemble   run and write docs/suboff_accuracy/X231_force_observer_consistency.json
  --check      verify the saved JSON against a fresh recomputation (exit 0/1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm import gemm_step as gs  # noqa: E402
from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec  # noqa: E402
from tensorlbm.control_volume_force import (  # noqa: E402
    box_control_volume,
    observe_control_volume_force,
)
from tensorlbm.suboff_fast_cpu import (  # noqa: E402
    SuboffFastConfig,
    fluid_weight_slab,
)

ANALYTICAL_AREA_RATIO = 0.315764851302  # S / L^2 (X01 geometry-fidelity audit)
SCHEMA = "suboff-acc/x231-force-observer-consistency/v1"
L = 40
RE = 1000.0
U_IN = 0.06
EPS = 0.5
RHO0 = 1.0
STEPS = 100
WARM = 20
LOG_EVERY = 10
OUT = _HERE.parent.parent / "docs" / "suboff_accuracy" / "X231_force_observer_consistency.json"


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def flow_through_steps() -> float:
    """Flow-through time in lattice steps: L / u_in."""
    return L / U_IN


def _new_state(cfg: SuboffFastConfig) -> dict[str, Any]:
    """Single-process production-faithful state (soft geometry, initial field, boundaries)."""
    w_np, r_over_l = fluid_weight_slab(cfg.grid, cfg.mults, cfg.eps)
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    s = 1.0 - w
    plan = gs.band_plan(s)
    ker = gs.kernels(cfg.tau, dtype=torch.float32, device="cpu")
    nz, ny, nx = cfg.shape
    cells = nz * ny * nx
    feq_in = gs.equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0)
    first = torch.zeros(29, cells, dtype=torch.float32)
    second = torch.zeros_like(first)
    first[:19] = feq_in.reshape(19, 1)
    # control volume: box enclosing the hull soft band with margin >= 4 cells
    cx, cy, cz = cfg.grid.cx, cfg.grid.cy, cfg.grid.cz
    margin = max(4, int(round(0.08 * L)))
    x0 = int(math.floor(cx - L / 2.0)) - margin
    x1 = int(math.ceil(cx + L / 2.0)) + margin + 1
    cross_half = int(math.ceil(L / 17.14)) + margin + 1
    cy_i, cz_i = int(round(cy)), int(round(cz))
    y0 = cy_i - cross_half + 1
    y1 = cy_i + cross_half
    z0 = cz_i - cross_half + 1
    z1 = cz_i + cross_half
    cv = box_control_volume(
        (nz, ny, nx), x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1, device="cpu"
    )
    solid_band = (s > 0.0).to(torch.bool)  # the soft band is the body
    return {
        "cfg": cfg,
        "shape": cfg.shape,
        "w": w,
        "s": s,
        "r_over_l": r_over_l,
        "plan": plan,
        "ker": ker,
        "cur": first,
        "oth": second,
        "fpost": torch.empty(19, cells, dtype=torch.float32),
        "inlet": InletSpec(ux=cfg.u_in, rho0=cfg.rho0),
        "outlet": OutletSpec(method="copy"),
        "walls": WallSpec(method="free-slip"),
        "cv": cv,
        "solid_band": solid_band,
        "cv_bounds": {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "z0": z0, "z1": z1},
    }


def _step(state: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """One production-faithful step; returns (F_band, F_CV) as (3,) float32 tensors.

    ``F_band`` is the Ladd momentum-exchange force on the post-stream / post-BC
    state (the production estimator).  ``F_CV`` is the control-volume force over
    the complete step (``imported - change``), with the soft band as the body.
    """
    cfg: SuboffFastConfig = state["cfg"]
    ker = state["ker"]
    plan = state["plan"]
    cur, oth = state["cur"], state["oth"]
    f_old = cur[:19].view(19, *cfg.shape)
    f2 = cur[:19]
    rho_j = cur[19:23]
    k = cur[23:29]
    gs._mm_out(ker.P, f2, rho_j)
    rho = rho_j[0]
    for index, (a, b) in enumerate(gs.K_PAIRS):
        torch.mul(rho_j[1 + a], rho_j[1 + b], out=k[index])
        k[index].div_(rho)
    fpost = state["fpost"]
    gs._mm_out(ker.M, cur, fpost.view(19, -1))
    fp = fpost.view(19, *cfg.shape)
    f2_view = f2.view(19, *cfg.shape)
    if not plan.empty:
        gs.soft_mix_into(fp, f2_view, plan)
    f_post_collision = fp  # post-collision, pre-stream
    out = oth[:19].view(19, *cfg.shape)
    gs.stream_into(out, fp, mode="slice")
    gs.apply_boundaries_(
        out,
        inlet=state["inlet"],
        outlet=state["outlet"],
        walls=state["walls"],
        k=ker,
        close_z=(True, True),
    )
    if plan.empty:
        f_band = torch.zeros(3, dtype=torch.float32)
    else:
        momentum = gs.band_momentum(out, plan)
        f_band = 2.0 * torch.matmul(momentum, ker.c)
        gs.soft_bounce_into(out, out, plan, ker.opp)
    f_new = out  # post-stream / post-BC / post-bounce-back
    cv_res = observe_control_volume_force(
        f_old, f_new, f_post_collision, state["cv"], solid=state["solid_band"]
    )
    f_cv = cv_res.force_on_body
    state["cur"], state["oth"] = oth, cur
    return f_band, f_cv


def run_arm(tag: str, steps: int | None = None) -> dict:
    """Run one micro arm; returns the record (error key set if a worker failed)."""
    n_steps = STEPS if steps is None else steps
    cfg = SuboffFastConfig(
        L=L, P=1, steps=n_steps, warm=WARM, log_every=LOG_EVERY,
        u_in=U_IN, eps=EPS, re=RE, rho0=RHO0, tag=tag,
    )
    state = _new_state(cfg)
    t0 = time.perf_counter()
    f_band_hist = []
    f_cv_hist = []
    for _ in range(cfg.warm):
        _step(state)
    for _ in range(cfg.steps):
        fb, fc = _step(state)
        f_band_hist.append(float(fb[0]))
        f_cv_hist.append(float(fc[0]))
    wall_s = time.perf_counter() - t0
    f_band = np.asarray(f_band_hist, dtype=np.float64)
    f_cv = np.asarray(f_cv_hist, dtype=np.float64)
    n = len(f_band)
    tail = max(1, int(round(0.2 * n)))
    tail_band = f_band[-tail:]
    tail_cv = f_cv[-tail:]
    tail_rel = float(np.abs(tail_band.mean() - tail_cv.mean()) / max(1e-12, abs(tail_cv.mean())))
    half = n // 2
    first_band = f_band[:half].mean()
    second_band = f_band[half:].mean()
    first_cv = f_cv[:half].mean()
    second_cv = f_cv[half:].mean()
    decay_band = float(abs(second_band) / max(1e-12, abs(first_band)))
    decay_cv = float(abs(second_cv) / max(1e-12, abs(first_cv)))
    ftt = flow_through_steps()
    return {
        "tag": tag,
        "L": L,
        "re": RE,
        "u_in": U_IN,
        "eps": EPS,
        "rho0": RHO0,
        "steps": n_steps,
        "warm": WARM,
        "flow_through": ftt,
        "warmup_flow_through": WARM / ftt,
        "sample_flow_through": STEPS / ftt,
        "tail_samples": tail,
        "f_band_tail_mean": float(tail_band.mean()),
        "f_cv_tail_mean": float(tail_cv.mean()),
        "tail_rel_diff": tail_rel,
        "f_band_first_half_mean": float(first_band),
        "f_band_second_half_mean": float(second_band),
        "f_cv_first_half_mean": float(first_cv),
        "f_cv_second_half_mean": float(second_cv),
        "decay_band": decay_band,
        "decay_cv": decay_cv,
        "stationary": False,
        "note": "transient micro-probe; not stationary; no experimental-anchor C_T claim",
        "wall_s": wall_s,
        "cv_bounds": state["cv_bounds"],
        "schema": SCHEMA,
    }


def _check(saved: dict) -> int:
    """Recompute and compare against the saved record."""
    fresh = run_arm("check")
    keys = ["tail_rel_diff", "f_band_tail_mean", "f_cv_tail_mean", "decay_band", "decay_cv"]
    ok = True
    for key in keys:
        a = float(saved.get(key))
        b = float(fresh.get(key))
        rel = abs(a - b) / max(1e-12, abs(b))
        if rel > 1e-9:
            ok = False
            print(f"mismatch {key}: saved={a} fresh={b} rel={rel}")
    print("check", "OK" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="run one arm and print the record")
    ap.add_argument("--assemble", action="store_true", help="run and write the JSON evidence")
    ap.add_argument("--check", action="store_true", help="verify the saved JSON")
    ap.add_argument("--steps", type=int, default=None, help="override step count (default 100)")
    args = ap.parse_args(argv)
    if args.run:
        r = run_arm("run", steps=args.steps)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0
    if args.assemble:
        r = run_arm("assemble", steps=args.steps)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n")
        print("wrote", OUT)
        return 0
    if args.check:
        if not OUT.exists():
            print("no saved JSON at", OUT)
            return 1
        saved = json.loads(OUT.read_text())
        return _check(saved)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
