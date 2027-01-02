"""X366 zero-shared audit of the merged m37883 T09 AD/FD geometry-sensitivity claim.

Target claim (docs/evidence/ad_opt1/m37883_sensitivity.json, merged PR #4790):
  L=12 / Re=1000 / u_in=0.06 / epsilon=0.5 / fp64 / GEMM chain / rest init / 50 steps,
  7 hull parameters, AD vs FD relative error max 3.14e-06 (<=5% gate).

Independence (zero-shared):
  * This tool does NOT import the m37883 test module or its compute_fd_gradient.
  * The finite-difference gradient is re-implemented here with a detached-clone
    restore and is evaluated at TWO step sizes (eps=1e-3 primary, eps=1e-4 cross)
    so that a common AD/FD error would have to survive two independent FD estimates.
  * The AD gradient uses the production :mod:`tensorlbm.suboff_ad` backward (the code
    under test), exactly as the audited claim does.

Gates (pre-registered, see blackboard prereg/X366.json):
  G1  the 4 non-zero hull parameters (r_over_l, l_over_d_mult, nose_len_mult,
      stern_len_mult): |AD-FD|/|FD| <= 5% for BOTH eps, and FD(1e-3) vs FD(1e-4)
      agree within 5% (FD self-consistency).
  G2  the 3 zero-gradient parameters (sail_scale, fin_scale, sail_x_mult):
      AD gradient exactly 0.0 (|grad| <= 1e-12).
  G3  my AD gradient matches the m37883 claimed AD gradient per parameter
      (rel <= 1e-6) -> deterministic reproduction on current main.
  G4  the m37883 baseline cd_base is reproduced (rel <= 1e-9).

Staged execution (each --phase invocation stays under the 2-minute command cap):
  ad          baseline rollout + AD backward            (1 rollout)
  fd_p_nz     FD eps=1e-3 for the 4 non-zero params     (8 rollouts)
  fd_p_z      FD eps=1e-3 for the 3 zero params         (6 rollouts)
  fd_c_nz     FD eps=1e-4 for the 4 non-zero params     (8 rollouts)
  analyze     read state + claim, evaluate gates, write evidence, print verdict

Exit code of `analyze`: 0 = PASS, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

NONZERO_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
ZERO_PARAMS = ("sail_scale", "fin_scale", "sail_x_mult")
EPS_PRIMARY = 1e-3
EPS_CROSS = 1e-4
REL_GATE = 0.05
ZERO_TOL = 1e-12
REPRO_TOL = 1e-6
BASE_TOL = 1e-9


def build_cfg() -> SuboffAdConfig:
    # Identical configuration to the audited m37883 test.
    return SuboffAdConfig(
        L=12.0,
        n_steps=50,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        device="cpu",
        dtype="float64",
        solver="gemm",
        init="rest",
        weight_mode="sdf",
        checkpoint=False,
    )


def fd_gradient(geom: SuboffAdGeometry, cfg: SuboffAdConfig, name: str, eps: float) -> float:
    """Central-difference gradient of the drag loss w.r.t. one hull parameter.

    Independent re-implementation: a detached clone holds the original value and the
    leaf is restored from it, so the forward/backward perturbations are exact.
    """
    leaf = getattr(geom.params, name)
    orig = leaf.detach().clone()
    leaf.data = orig + eps
    loss_p = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg).item()
    leaf.data = orig - eps
    loss_m = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg).item()
    leaf.data = orig
    return (loss_p - loss_m) / (2.0 * eps)


def rel(a: float, b: float) -> float:
    denom = abs(b)
    if denom <= 1e-300:
        return abs(a - b)
    return abs(a - b) / denom


def load_state(path: str) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def phase_ad(state: dict, cfg: SuboffAdConfig) -> None:
    geom = SuboffAdGeometry(cfg.grid, mults={}, device="cpu", dtype=torch.float64)
    run_base = suboff_bare_hull_rollout(geom, cfg)
    loss_base = suboff_drag_loss(run_base, cfg)
    state["cd_base"] = float(loss_base.item())
    loss_base.backward()
    state["ad_grads"] = {
        name: (float(getattr(geom.params, name).grad) if getattr(geom.params, name).grad is not None else 0.0)
        for name in DIFF_PARAM_NAMES
    }
    print(json.dumps({"phase": "ad", "cd_base": state["cd_base"]}, ensure_ascii=False))


def phase_fd(state: dict, cfg: SuboffAdConfig, params, eps: float, key: str) -> None:
    geom = SuboffAdGeometry(cfg.grid, mults={}, device="cpu", dtype=torch.float64)
    out = state.setdefault(key, {})
    for name in params:
        out[name] = fd_gradient(geom, cfg, name, eps)
        print(json.dumps({"phase": key, "param": name, "value": out[name]}, ensure_ascii=False))


def phase_analyze(state: dict, claimed_path: str, out_path: str) -> int:
    with open(claimed_path, encoding="utf-8") as f:
        claimed = json.load(f)
    claimed_ad = claimed["ad_grads"]
    claimed_cd = float(claimed["cd_base"])

    ad = state["ad_grads"]
    cd_base = state["cd_base"]
    fd_p = state["fd_p_nz"]
    fd_pz = state.get("fd_p_z", {})
    fd_c = state["fd_c_nz"]

    # G1: non-zero params, AD vs FD (both eps) and FD self-consistency.
    g1, g1_ok = {}, True
    for name in NONZERO_PARAMS:
        e_p = rel(ad[name], fd_p[name])
        e_c = rel(ad[name], fd_c[name])
        e_fc = rel(fd_p[name], fd_c[name])
        ok = (e_p <= REL_GATE) and (e_c <= REL_GATE) and (e_fc <= REL_GATE)
        g1_ok = g1_ok and ok
        g1[name] = {
            "ad": ad[name], "fd_eps1e-3": fd_p[name], "fd_eps1e-4": fd_c[name],
            "rel_ad_vs_fd1e-3": e_p, "rel_ad_vs_fd1e-4": e_c,
            "rel_fd1e-3_vs_fd1e-4": e_fc, "pass": bool(ok),
        }

    # G2: zero-gradient params, AD gradient exactly 0 (FD primary as confirmation).
    g2, g2_ok = {}, True
    for name in ZERO_PARAMS:
        ok = abs(ad[name]) <= ZERO_TOL
        g2_ok = g2_ok and ok
        g2[name] = {
            "ad": ad[name], "abs": abs(ad[name]),
            "fd_eps1e-3": fd_pz.get(name), "pass": bool(ok),
        }

    # G3: my AD gradient vs the claimed AD gradient (deterministic reproduction).
    g3, g3_ok = {}, True
    for name in DIFF_PARAM_NAMES:
        e = rel(ad[name], float(claimed_ad[name]))
        ok = e <= REPRO_TOL
        g3_ok = g3_ok and ok
        g3[name] = {"mine": ad[name], "claimed": float(claimed_ad[name]), "rel": e, "pass": bool(ok)}

    # G4: baseline cd_base reproduction.
    g4_rel = rel(cd_base, claimed_cd)
    g4_ok = g4_rel <= BASE_TOL

    verdict = "PASS" if (g1_ok and g2_ok and g3_ok and g4_ok) else "FAIL"
    out = {
        "lane": "X366",
        "kind": "audit",
        "target": "m37883 (T09 AD/FD geometry sensitivity, merged PR #4790)",
        "config": {
            "L": 12.0, "n_steps": 50, "re": 1000.0, "u_in": 0.06, "rho0": 1.0,
            "epsilon": 0.5, "dtype": "float64", "solver": "gemm", "init": "rest",
            "weight_mode": "sdf", "checkpoint": False,
            "eps_primary": EPS_PRIMARY, "eps_cross": EPS_CROSS,
        },
        "cd_base_mine": cd_base,
        "cd_base_claimed": claimed_cd,
        "gates": {
            "G1_nonzero_ad_vs_fd": {"ok": bool(g1_ok), "detail": g1},
            "G2_zero_grad_exact": {"ok": bool(g2_ok), "detail": g2},
            "G3_ad_reproduction": {"ok": bool(g3_ok), "detail": g3},
            "G4_cd_base_reproduction": {"ok": bool(g4_ok), "rel": g4_rel},
        },
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": verdict, "cd_base_mine": cd_base,
                      "G1": g1_ok, "G2": g2_ok, "G3": g3_ok, "G4": g4_ok}, ensure_ascii=False))
    return 0 if verdict == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["ad", "fd_p_nz", "fd_p_z", "fd_c_nz", "analyze"])
    ap.add_argument("--state", default="docs/suboff_accuracy/X366_state.json")
    ap.add_argument("--claimed", default="docs/evidence/ad_opt1/m37883_sensitivity.json")
    ap.add_argument("--out", default="docs/suboff_accuracy/X366_m37883_adfd_audit.json")
    args = ap.parse_args()

    cfg = build_cfg()
    state = load_state(args.state)

    if args.phase == "ad":
        phase_ad(state, cfg)
    elif args.phase == "fd_p_nz":
        phase_fd(state, cfg, NONZERO_PARAMS, EPS_PRIMARY, "fd_p_nz")
    elif args.phase == "fd_p_z":
        phase_fd(state, cfg, ZERO_PARAMS, EPS_PRIMARY, "fd_p_z")
    elif args.phase == "fd_c_nz":
        phase_fd(state, cfg, NONZERO_PARAMS, EPS_CROSS, "fd_c_nz")
    elif args.phase == "analyze":
        rc = phase_analyze(state, args.claimed, args.out)
        save_state(args.state, state)
        return rc

    save_state(args.state, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
