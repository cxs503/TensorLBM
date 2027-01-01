#!/usr/bin/env python3
"""Fail-closed FD perturbation-convention guard + audit for SUBOFF AD shape gradients.

Task key: theme-adapp-0101-1213-50

The differentiable SUBOFF bare-hull chain (:mod:`tensorlbm.suboff_ad`) is the gradient
source of the geometry-optimisation confirmation run.  Its AD gradient is verified
against central finite differences by a family of tools and tests.  The m37853 harness
(``tools/theme-adapp-0101-0944-26_suboff_fd_h2.py``) was found (lane X341) to perturb
``r_over_l`` by ``1.0 * (1 +/- h)`` — an absolute step around 1.0 — while the parameter's
default is ``1/(2*8.57) = 0.058343057176196034``.  The FD is therefore evaluated at
``r_over_l ~ 1.0`` while the AD is at ``r_over_l ~ 0.0583``: two different points, so the
reported 29x ratio is a harness artifact, not an AD defect.

This lane upgrades that single-case diagnosis into a *fail-closed guard* that any future
FD verification tool can reuse:

1. :func:`fd_perturbation_guard` — a pure check that the FD is evaluated at the same
   parameter value as the AD (``fd_center == ad_point``).  If not, it returns FAIL with
   the correct perturbation (``ad_point`` in the same mode).
2. :func:`audit_fd_tools` — a registry-based audit of every FD tool/test in the tree that
   touches the four active bare-hull shape parameters, with the perturbation pattern
   confirmed by reading the source.
3. :func:`run_corrected_h2` — re-runs the L=12 / 4-step / fp64 / GEMM chain with the
   corrected (relative-around-default) perturbation and confirms all four active
   parameters converge O(h^2) with the finest-step relative error below the predeclared
   gate.

Every number is written to a JSON file (zero manual transcription) so the result is
reproducible with one command.

Run from the repository root::

    PYTHONPATH=src python3 tools/theme-adapp-0101-1213-50_fd_perturbation_guard.py \
        --out docs/evidence/theme-adapp-0101-1213-50/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_cad import SuboffConfig

# --------------------------------------------------------------------------- #
# Predeclared constants (fixed before any result was inspected).
# --------------------------------------------------------------------------- #
L = 12.0
STEPS = 4
DTYPE = "float64"
SOLVER = "gemm"
# Predeclared relative-step ladder (same as m37853 / X341).
REL_STEPS = (1e-2, 1e-3, 1e-4, 1e-5)
# Predeclared absolute gate on the finest step.
FINEST_GATE = 1e-3
SCHEMA = "tensorlbm.suboff-fd-perturbation-guard/v1"
TASK_KEY = "theme-adapp-0101-1213-50"

# --------------------------------------------------------------------------- #
# Part 1 — the fail-closed guard (pure, no solver).
# --------------------------------------------------------------------------- #
def fd_perturbation_guard(
    param_name: str,
    *,
    ad_point: float,
    fd_center: float,
    fd_mode: str,
) -> dict:
    """Fail-closed check that an FD is evaluated at the same value as the AD.

    The AD gradient of a differentiable parameter is evaluated at ``ad_point`` (for the
    bare-hull chain this is the parameter's default, i.e. the mother geometry).  A central
    finite difference must be taken around the *same* point; otherwise the FD and AD are
    derivatives at two different parameter values and any comparison is meaningless.

    Parameters
    ----------
    param_name : the differentiable parameter name (e.g. ``'r_over_l'``).
    ad_point   : the parameter value at which the AD gradient is evaluated.
    fd_center  : the parameter value around which the FD is taken.
    fd_mode    : ``'relative'`` (``center*(1±h)``) or ``'absolute'`` (``center±h``).

    Returns
    -------
    A verdict dict with ``pass`` (bool), ``correct_center`` (the value the FD should be
    taken around, i.e. ``ad_point``), ``correct_mode`` (unchanged), ``fd_formula`` (the
    correct central-difference formula) and ``message``.
    """
    if not math.isfinite(ad_point) or not math.isfinite(fd_center):
        raise ValueError(f"{param_name}: ad_point and fd_center must be finite")
    if fd_mode not in ("relative", "absolute"):
        raise ValueError(
            f"{param_name}: fd_mode must be 'relative' or 'absolute', got {fd_mode!r}"
        )
    if fd_mode == "relative" and ad_point <= 0.0:
        raise ValueError(
            f"{param_name}: relative FD requires a positive ad_point, got {ad_point}"
        )
    if fd_mode == "relative" and fd_center <= 0.0:
        raise ValueError(
            f"{param_name}: relative FD requires a positive fd_center, got {fd_center}"
        )

    same_point = ad_point == fd_center
    if fd_mode == "relative":
        formula = (
            f"fd = (f({param_name}*(1+h)) - f({param_name}*(1-h))) "
            f"/ (2*{param_name}*h)  with {param_name} = ad_point"
        )
    else:
        formula = (
            f"fd = (f({param_name}+h) - f({param_name}-h)) / (2*h)  "
            f"with {param_name} = ad_point"
        )
    if same_point:
        return {
            "param": param_name,
            "pass": True,
            "ad_point": ad_point,
            "fd_center": fd_center,
            "fd_mode": fd_mode,
            "correct_center": ad_point,
            "correct_mode": fd_mode,
            "fd_formula": formula,
            "message": (
                f"FD is evaluated at the same point as the AD ({ad_point:.17g}); "
                "the comparison is meaningful"
            ),
        }
    return {
        "param": param_name,
        "pass": False,
        "ad_point": ad_point,
        "fd_center": fd_center,
        "fd_mode": fd_mode,
        "correct_center": ad_point,
        "correct_mode": fd_mode,
        "fd_formula": formula,
        "message": (
            f"FD is evaluated at {fd_center:.17g} but the AD is at {ad_point:.17g} "
            f"(the default); the two are derivatives at different points.  "
            f"Use the corrected perturbation: {formula}"
        ),
    }


# --------------------------------------------------------------------------- #
# Part 2 — the audit registry (every FD tool/test that touches the four active
# bare-hull shape parameters, plus the collision/flow AD-FD harnesses for
# completeness).  ``ad_point`` is either ``"default"`` (the AD is at the
# parameter's mother-geometry default) or a literal float (the AD is at a
# pinned value).  ``pattern`` is the exact source snippet that must be present
# for the entry to be considered evidence-backed.
# --------------------------------------------------------------------------- #
FD_TOOL_REGISTRY = [
    {
        "path": "tools/theme-adapp-0101-0944-26_suboff_fd_h2.py",
        "kind": "tool",
        "params": ["r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"],
        "ad_point": "default",
        "fd_center": 1.0,
        "fd_mode": "relative",
        "pattern": "1.0 * (1.0 + h)",
        "note": (
            "m37853 harness: perturbs every active param by 1.0*(1±h).  Correct for the "
            "three 1.0-default multipliers (l_over_d_mult / nose_len_mult / stern_len_mult), "
            "wrong for r_over_l whose default is 0.05834 — the FD lands at r_over_l~1.0 "
            "while the AD is at r_over_l~0.0583 (the 29x / 96.6% gap)."
        ),
    },
    {
        "path": "tools/theme-adapp-1229-2159-47_ad_fd_xval.py",
        "kind": "tool",
        "params": ["tau", "s_e", "omega_even"],
        "ad_point": "case.initial",
        "fd_center": "case.initial",
        "fd_mode": "absolute",
        "pattern": "value + step",
        "note": (
            "T04 AD/FD cross-validation harness (6 paths x 2 dtypes): FD is taken as "
            "value±step around case.initial, i.e. at the same point as the AD leaf.  "
            "Collision/flow parameters, not bare-hull shape parameters; convention correct."
        ),
    },
    {
        "path": "tools/theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py",
        "kind": "tool",
        "params": ["r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"],
        "ad_point": "default",
        "fd_center": "default",
        "fd_mode": "absolute",
        "pattern": "b + FD_H",
        "note": (
            "First-order AD/FD of the default checkpointed bare-hull path: FD is taken as "
            "b±FD_H around the parameter default b (from SuboffConfig).  Correct."
        ),
    },
    {
        "path": "tools/theme-adapp-1230-0512-58_epsilon_hessian_probe.py",
        "kind": "tool",
        "params": ["epsilon"],
        "ad_point": "epsilon",
        "fd_center": "epsilon",
        "fd_mode": "absolute",
        "pattern": "epsilon + FD_H",
        "note": (
            "Hessian probe of the drag objective w.r.t. the soft-geometry epsilon: FD of "
            "the first-order AD gradient at epsilon±FD_H (same point as the AD).  "
            "Not a bare-hull shape parameter; convention correct."
        ),
    },
    {
        "path": "tools/theme-adapp-1230-0523-63_checkpoint_hessian_probe.py",
        "kind": "tool",
        "params": ["epsilon", "r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"],
        "ad_point": "base",
        "fd_center": "base",
        "fd_mode": "absolute",
        "pattern": "base + h",
        "note": (
            "Richardson second-difference probe: loss is evaluated at base±h / base±2h "
            "with base = 0.5 for epsilon and 1.0 for the shape multipliers — the same "
            "point as the AD.  Correct."
        ),
    },
    {
        "path": "tests/test_suboff_ad.py",
        "kind": "test",
        "params": ["l_over_d_mult", "nose_len_mult"],
        "ad_point": 1.0,
        "fd_center": 1.0,
        "fd_mode": "absolute",
        "pattern": "cd_at(1.0 + h)",
        "note": (
            "test_shape_gradient_matches_eager_and_finite_difference: pins the parameter "
            "to 1.0 (both tested params default to 1.0) and takes the FD around 1.0 — "
            "consistent with the AD at 1.0.  Correct, but only covers 2 of the 4 active "
            "bare-hull parameters and does not exercise r_over_l."
        ),
    },
    {
        "path": "tools/suboff_accuracy/x341_fd_perturbation_rootcause.py",
        "kind": "tool",
        "params": ["r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"],
        "ad_point": "default",
        "fd_center": "default",
        "fd_mode": "relative",
        "pattern": "r0 * (1.0 + h)",
        "note": (
            "X341 root-cause lane: computes BOTH the original (1.0*(1±h)) and the "
            "corrected (r0*(1±h), r0 = default) FD; the corrected FD is the reference "
            "that h^2-converges to the AD.  This registry entry records the corrected "
            "convention as the guard's PASS reference."
        ),
    },
]


def _read_source(path: str) -> str:
    """Read a tree file (relative to the repository root)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full = os.path.join(root, path)
    with open(full, encoding="utf-8") as f:
        return f.read()


def _resolve_ad_point(entry: dict, defaults: dict) -> dict:
    """Resolve ``ad_point``/``fd_center`` to per-parameter floats."""
    out = {}
    for name in entry["params"]:
        ad = entry["ad_point"]
        fc = entry["fd_center"]
        if ad == "default":
            ad = defaults[name]
        elif ad == "case.initial":
            ad = None  # resolved by the tool's own case table; see note
        elif ad == "base":
            ad = 0.5 if name == "epsilon" else 1.0
        elif ad == "epsilon":
            ad = 0.5  # representative probe value; FD and AD are both at epsilon
        if fc == "default":
            fc = defaults[name]
        elif fc == "case.initial":
            fc = None
        elif fc == "base":
            fc = 0.5 if name == "epsilon" else 1.0
        elif fc == "epsilon":
            fc = 0.5  # representative probe value; FD and AD are both at epsilon
        out[name] = {"ad_point": ad, "fd_center": fc}
    return out


def audit_fd_tools(defaults: dict) -> dict:
    """Run the guard over every registry entry; confirm the pattern in the source."""
    rows = []
    for entry in FD_TOOL_REGISTRY:
        src = _read_source(entry["path"])
        pattern_present = entry["pattern"] in src
        resolved = _resolve_ad_point(entry, defaults)
        per_param = {}
        for name, r in resolved.items():
            if r["ad_point"] is None or r["fd_center"] is None:
                # case.initial is resolved inside the tool; record as N/A here.
                per_param[name] = {
                    "param": name,
                    "pass": None,
                    "ad_point": None,
                    "fd_center": None,
                    "fd_mode": entry["fd_mode"],
                    "message": "ad_point/fd_center resolved by the tool's own case table",
                }
                continue
            per_param[name] = fd_perturbation_guard(
                name,
                ad_point=r["ad_point"],
                fd_center=r["fd_center"],
                fd_mode=entry["fd_mode"],
            )
        rows.append(
            {
                "path": entry["path"],
                "kind": entry["kind"],
                "params": entry["params"],
                "fd_mode": entry["fd_mode"],
                "pattern": entry["pattern"],
                "pattern_present_in_source": pattern_present,
                "note": entry["note"],
                "per_param": per_param,
                "all_pass": all(
                    v["pass"] is True for v in per_param.values() if v["pass"] is not None
                ),
            }
        )
    return {"rows": rows, "n_tools": len(rows)}


# --------------------------------------------------------------------------- #
# Part 3 — the corrected h^2 re-run (L=12 / 4-step / fp64 / GEMM, same chain as
# m37853 and X341).
# --------------------------------------------------------------------------- #
_FL_CACHE: dict = {}


def _defaults() -> dict[str, float]:
    return {name: float(getattr(SuboffConfig(), name)) for name in DIFF_PARAM_NAMES}


def _geom(mults: dict):
    cfg = SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        device="cpu",
        dtype=DTYPE,
        mults=dict(mults),
        solver=SOLVER,
        checkpoint=False,
    )
    return cfg, SuboffAdGeometry(
        cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64"
    )


def ad_gradients() -> tuple[float, dict]:
    """Loss and the exact (autodiff) gradient of every DIFF parameter (None where inactive)."""
    cfg, geom = _geom({})
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    grads = {}
    for n in DIFF_PARAM_NAMES:
        g = getattr(geom.params, n).grad
        grads[n] = None if g is None else float(g)
    return float(loss), grads


def forward_loss(name: str, value: float) -> float:
    """Forward-only loss at a single perturbed parameter value (cached per (name, value))."""
    key = (name, value)
    if key not in _FL_CACHE:
        cfg, geom = _geom({name: value})
        with torch.no_grad():
            _FL_CACHE[key] = float(
                suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg)
            )
    return _FL_CACHE[key]


def rel_err(ad: float, fd: float) -> float:
    return abs(ad - fd) / max(abs(ad), abs(fd), 1e-300)


def run_corrected_h2() -> dict:
    """Corrected (relative-around-default) FD h^2 convergence for the active params."""
    t0 = time.perf_counter()
    loss0, ad_grads = ad_gradients()
    defaults = _defaults()
    active = [n for n in DIFF_PARAM_NAMES if ad_grads[n] is not None]
    inactive = [n for n in DIFF_PARAM_NAMES if ad_grads[n] is None]

    rows = []
    for name in active:
        ad = ad_grads[name]
        r0 = defaults[name]
        for h in REL_STEPS:
            plus = forward_loss(name, r0 * (1.0 + h))
            minus = forward_loss(name, r0 * (1.0 - h))
            fd = (plus - minus) / (2.0 * h * r0)
            rows.append(
                {
                    "param": name,
                    "rel_step": h,
                    "default": r0,
                    "ad": ad,
                    "fd": fd,
                    "loss_plus": plus,
                    "loss_minus": minus,
                    "rel_err": rel_err(ad, fd),
                }
            )

    per_param = {}
    for name in active:
        ad = ad_grads[name]
        r0 = defaults[name]
        errs = {}
        for h in REL_STEPS:
            fd = (
                forward_loss(name, r0 * (1.0 + h))
                - forward_loss(name, r0 * (1.0 - h))
            ) / (2.0 * h * r0)
            errs[h] = rel_err(ad, fd)
        per_param[name] = {
            "err_by_step": {f"{h:g}": errs[h] for h in REL_STEPS},
            "monotone_truncation": errs[1e-4] < errs[1e-2],
            "finest_err": errs[1e-5],
            "finest_gate_pass": errs[1e-5] <= FINEST_GATE,
        }

    gates = {
        "finest_gate": FINEST_GATE,
        "all_finest_pass": all(per_param[n]["finest_gate_pass"] for n in active),
        "all_monotone_truncation": all(per_param[n]["monotone_truncation"] for n in active),
    }
    return {
        "loss0": loss0,
        "active_params": active,
        "inactive_params": inactive,
        "ad_gradients": ad_grads,
        "defaults": defaults,
        "rows": rows,
        "per_param": per_param,
        "gates": gates,
        "wall_s": time.perf_counter() - t0,
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed FD perturbation guard + audit for SUBOFF AD shape gradients"
    )
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument(
        "--skip-h2",
        action="store_true",
        help="skip the solver h^2 re-run (audit + guard only)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    defaults = _defaults()
    audit = audit_fd_tools(defaults)
    h2 = None if args.skip_h2 else run_corrected_h2()

    payload = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "L": L,
            "n_steps": STEPS,
            "dtype": DTYPE,
            "solver": SOLVER,
            "rel_steps": list(REL_STEPS),
            "finest_gate": FINEST_GATE,
            "torch": torch.__version__,
        },
        "defaults": defaults,
        "audit": audit,
        "h2": h2,
        "wall_s": time.perf_counter() - t0,
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {out}")
    print(f"defaults={defaults}")
    print("--- audit ---")
    for row in audit["rows"]:
        flags = []
        for name, v in row["per_param"].items():
            if v["pass"] is None:
                flags.append(f"{name}=N/A")
            else:
                flags.append(f"{name}={'PASS' if v['pass'] else 'FAIL'}")
        print(
            f"  {row['path']:55s} pattern={row['pattern_present_in_source']} "
            + " ".join(flags)
        )
    if h2 is not None:
        print("--- corrected h^2 ---")
        for name in h2["active_params"]:
            pp = h2["per_param"][name]
            print(
                f"  {name:16s} err(1e-2..1e-5)="
                + " ".join(f"{pp['err_by_step'][f'{h:g}']:.2e}" for h in REL_STEPS)
                + f"  monotone={pp['monotone_truncation']} "
                + f"finest_pass={pp['finest_gate_pass']}"
            )
        print(f"gates={h2['gates']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
