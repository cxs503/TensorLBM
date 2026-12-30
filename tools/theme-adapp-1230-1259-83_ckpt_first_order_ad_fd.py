"""First-order AD verification of the default checkpointed SUBOFF bare-hull path.

Crossed gap closed by this probe
--------------------------------
The production default is ``SuboffAdConfig.checkpoint=True`` (the time-for-memory
path).  The existing first-order full-geometry AD/FD evidence
(``theme-adapp-1230-1002-82``, L=20) was computed with ``checkpoint=False``, and
the existing checkpoint on/off bitwise evidence
(``theme-adapp-1230-0523-63``) only covers L=4/8, 2 steps, two parameters, and
the *second* derivative (HVP).  No evidence verifies the *first* derivative on
the *default* memory path at a realistic scale for *all four* bare-hull shape
parameters.

This probe closes that gap at L=12, 20 steps, FP64, CPU:

1. **Checkpoint bitwise**: for each solver in {gemm, eager}, the drag-loss
   gradient w.r.t. the four bare-hull parameters, the final state, and the probe
   history must be bit-identical between ``checkpoint=True`` and
   ``checkpoint=False`` (or, if not bit-identical, max relative difference
   <= 1e-12).
2. **AD vs central FD**: on the production default (gemm, checkpoint=True) and
   on (eager, checkpoint=True), the AD gradient of each of the four parameters
   must match a central finite difference (predeclared h=1e-4) with relative
   error <= 1e-5.

Every number is computed by this file; nothing is transcribed.  The base
parameter values are the mother-geometry defaults (``SuboffConfig()``).

Usage (from the repository root)::

    PYTHONPATH=src python3 tools/theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py \
        --smoke
    PYTHONPATH=src python3 tools/theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py \
        --out docs/theme-adapp-1230-1259-83
    PYTHONPATH=src python3 tools/theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py \
        --check docs/theme-adapp-1230-1259-83/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES, SuboffConfig
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

TASK_KEY = "theme-adapp-1230-1259-83"
SCHEMA = "suboff-ckpt-first-order-ad-fd/v1"

# Predeclared configuration (fixed before any result was inspected).
L = 12.0
STEPS = 20
RE = 1000.0
U_IN = 0.06
RHO0 = 1.0
EPSILON = 0.5
DTYPE = "float64"
SOLVERS = ("gemm", "eager")
CHECKPOINTS = (True, False)
# The four bare-hull shape parameters (appendage params do not enter the bare hull).
PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
# Predeclared central-difference step (parameters are O(1) multipliers, FP64).
FD_H = 1.0e-4
# Predeclared gates.
BITWISE_REL_TOL = 1.0e-12
AD_FD_RTOL = 1.0e-5
_TINY = 1.0e-300


def _config(solver: str, checkpoint: bool) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        re=RE,
        u_in=U_IN,
        rho0=RHO0,
        epsilon=EPSILON,
        solver=solver,
        form="split",
        weight_mode="sdf",
        checkpoint=checkpoint,
        device="cpu",
        dtype=DTYPE,
        init="rest",
    )


def _geometry(cfg: SuboffAdConfig, mults: dict | None) -> SuboffAdGeometry:
    return SuboffAdGeometry(
        cfg.grid,
        mults,
        epsilon=EPSILON,
        device="cpu",
        dtype=torch.float64,
    )


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float()
    b = b.detach().float()
    denom = torch.maximum(a.abs(), b.abs()).clamp_min(_TINY)
    return float(((a - b).abs() / denom).max())


def _ad_case(solver: str, checkpoint: bool) -> dict[str, Any]:
    """One differentiable rollout; returns loss, 4 gradients, state/probe hashes."""
    cfg = _config(solver, checkpoint)
    geom = _geometry(cfg, None)  # all params = mother defaults, requires_grad leaves
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=STEPS)
    loss = suboff_drag_loss(run, cfg)
    leaves = [getattr(geom.params, name) for name in PARAMS]
    grads = torch.autograd.grad(loss, leaves)
    return {
        "loss": float(loss.detach()),
        "gradients": {name: float(g.detach()) for name, g in zip(PARAMS, grads)},
        "state_sha256": _tensor_sha256(run.f),
        "probes_sha256": hashlib.sha256(
            b"".join(_tensor_sha256(p).encode("ascii") for p in run.probes)
        ).hexdigest(),
        "n_probes": len(run.probes),
    }


def _loss_at(solver: str, checkpoint: bool, param: str, value: float) -> float:
    """Forward-only objective with one parameter pinned to *value* (no AD)."""
    cfg = _config(solver, checkpoint)
    mults = {name: value for name in (param,)}
    geom = _geometry(cfg, mults)
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg, n_steps=STEPS)
        return float(suboff_drag_loss(run, cfg))


def _fd_case(solver: str, checkpoint: bool) -> dict[str, Any]:
    """Central finite-difference gradient for each of the four parameters."""
    cfg = _config(solver, checkpoint)
    base = SuboffConfig()
    out: dict[str, Any] = {}
    for name in PARAMS:
        b = float(getattr(base, name))
        lp = _loss_at(solver, checkpoint, name, b + FD_H)
        lm = _loss_at(solver, checkpoint, name, b - FD_H)
        out[name] = {
            "base": b,
            "loss_plus": lp,
            "loss_minus": lm,
            "fd": (lp - lm) / (2.0 * FD_H),
        }
    return out


def _bitwise_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare two AD cases (checkpoint on vs off) field by field."""
    grad_rel = {
        name: _max_rel(
            torch.tensor(a["gradients"][name]), torch.tensor(b["gradients"][name])
        )
        for name in PARAMS
    }
    loss_rel = _max_rel(torch.tensor(a["loss"]), torch.tensor(b["loss"]))
    return {
        "loss_bitwise": a["loss"] == b["loss"],
        "loss_rel": loss_rel,
        "state_bitwise": a["state_sha256"] == b["state_sha256"],
        "probes_bitwise": a["probes_sha256"] == b["probes_sha256"],
        "grad_bitwise": all(
            a["gradients"][n] == b["gradients"][n] for n in PARAMS
        ),
        "grad_max_rel": max(grad_rel.values()),
        "grad_rel": grad_rel,
    }


def _ad_fd_case(ad: dict[str, Any], fd: dict[str, Any]) -> dict[str, Any]:
    """Relative error of the AD gradient against the central FD reference."""
    rows: dict[str, Any] = {}
    worst = 0.0
    for name in PARAMS:
        g_ad = ad["gradients"][name]
        g_fd = fd[name]["fd"]
        rel = abs(g_ad - g_fd) / max(abs(g_fd), _TINY)
        worst = max(worst, rel)
        rows[name] = {
            "ad": g_ad,
            "fd": g_fd,
            "rel_err": rel,
            "pass": rel <= AD_FD_RTOL,
        }
    return {"params": rows, "worst_rel": worst, "pass": worst <= AD_FD_RTOL}


def run_experiment() -> dict[str, Any]:
    """Run all crossed cases and return a strict, self-describing evidence object."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        ad: dict[str, Any] = {}
        for solver in SOLVERS:
            for ckpt in CHECKPOINTS:
                key = f"{solver}_ckpt{int(ckpt)}"
                ad[key] = _ad_case(solver, ckpt)
        bitwise: dict[str, Any] = {}
        for solver in SOLVERS:
            on = ad[f"{solver}_ckpt1"]
            off = ad[f"{solver}_ckpt0"]
            pair = _bitwise_pair(on, off)
            pair["pass"] = (
                pair["state_bitwise"]
                and pair["probes_bitwise"]
                and (pair["grad_bitwise"] or pair["grad_max_rel"] <= BITWISE_REL_TOL)
            )
            bitwise[solver] = pair
        ad_fd: dict[str, Any] = {}
        for solver in SOLVERS:
            fd = _fd_case(solver, True)  # FD on the default (checkpointed) path
            case = _ad_fd_case(ad[f"{solver}_ckpt1"], fd)
            ad_fd[solver] = case
        all_pass = all(p["pass"] for p in bitwise.values()) and all(
            c["pass"] for c in ad_fd.values()
        )
        return {
            "schema": SCHEMA,
            "task_key": TASK_KEY,
            "config": {
                "L": L,
                "steps": STEPS,
                "re": RE,
                "u_in": U_IN,
                "rho0": RHO0,
                "epsilon": EPSILON,
                "dtype": DTYPE,
                "solvers": list(SOLVERS),
                "checkpoints": list(CHECKPOINTS),
                "params": list(PARAMS),
                "fd_h": FD_H,
                "bitwise_rel_tol": BITWISE_REL_TOL,
                "ad_fd_rtol": AD_FD_RTOL,
            },
            "base_params": {
                name: float(getattr(SuboffConfig(), name)) for name in PARAMS
            },
            "ad": ad,
            "bitwise": bitwise,
            "ad_fd": ad_fd,
            "all_pass": all_pass,
            "wall_s": time.time() - t0,
            "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "platform": platform.platform(),
            "torch": torch.__version__,
        }
    finally:
        torch.set_num_threads(old_threads)


def _recompute_gates(payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute every gate from the raw rows (fail-closed)."""
    cfg = payload["config"]
    bitwise = payload["bitwise"]
    ad_fd = payload["ad_fd"]
    problems: list[str] = []
    for solver in cfg["solvers"]:
        pair = bitwise[solver]
        if not (
            pair["state_bitwise"]
            and pair["probes_bitwise"]
            and (pair["grad_bitwise"] or pair["grad_max_rel"] <= cfg["bitwise_rel_tol"])
        ):
            problems.append(f"bitwise:{solver}")
        case = ad_fd[solver]
        for name in cfg["params"]:
            row = case["params"][name]
            rel = abs(row["ad"] - row["fd"]) / max(abs(row["fd"]), _TINY)
            if abs(rel - row["rel_err"]) > 1e-9 * max(1.0, rel):
                problems.append(f"ad_fd:{solver}:{name}:rel_err-mismatch")
            if rel > cfg["ad_fd_rtol"] and row["pass"]:
                problems.append(f"ad_fd:{solver}:{name}:pass-but-over-tol")
    all_pass = not problems
    if payload.get("all_pass") != all_pass:
        problems.append("all_pass-flag-mismatch")
    return {"all_pass": all_pass, "problems": problems}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="write results.json + report.md into this directory")
    ap.add_argument("--check", metavar="RESULTS_JSON", help="re-verify an archived results.json")
    ap.add_argument("--smoke", action="store_true", help="time a single AD rollout and exit")
    args = ap.parse_args(argv)

    if args.smoke:
        t0 = time.time()
        case = _ad_case("gemm", True)
        dt = time.time() - t0
        print(
            json.dumps(
                {
                    "smoke": "gemm_ckpt1",
                    "loss": case["loss"],
                    "gradients": case["gradients"],
                    "wall_s": dt,
                }
            )
        )
        return 0

    if args.check:
        payload = json.loads(Path(args.check).read_text(encoding="utf-8"))
        verdict = _recompute_gates(payload)
        print(json.dumps(verdict, indent=2))
        return 0 if verdict["all_pass"] else 1

    if not args.out:
        ap.error("one of --smoke / --check / --out is required")
    payload = run_experiment()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        f"# {TASK_KEY} — checkpointed default-path first-order AD/FD",
        "",
        f"- config: L={L}, steps={STEPS}, FP64, solvers={list(SOLVERS)}, "
        f"ckpt={list(CHECKPOINTS)}, params={list(PARAMS)}, h={FD_H}",
        f"- all_pass: **{payload['all_pass']}**",
        f"- wall_s: {payload['wall_s']:.1f}",
        "",
        "## Checkpoint bitwise (on vs off)",
        "",
        "| solver | state | probes | grad bitwise | grad max rel | pass |",
        "|---|---|---|---|---|---|",
    ]
    for solver in SOLVERS:
        p = payload["bitwise"][solver]
        lines.append(
            f"| {solver} | {p['state_bitwise']} | {p['probes_bitwise']} | "
            f"{p['grad_bitwise']} | {p['grad_max_rel']:.3e} | {p['pass']} |"
        )
    lines += ["", "## AD vs central FD (checkpoint=True)", ""]
    for solver in SOLVERS:
        lines.append(f"### {solver}")
        lines.append("")
        lines.append("| param | AD | FD | rel err | pass |")
        lines.append("|---|---|---|---|---|")
        for name in PARAMS:
            r = payload["ad_fd"][solver]["params"][name]
            lines.append(
                f"| {name} | {r['ad']:.6e} | {r['fd']:.6e} | {r['rel_err']:.3e} | {r['pass']} |"
            )
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"all_pass": payload["all_pass"], "wall_s": payload["wall_s"]}))
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
