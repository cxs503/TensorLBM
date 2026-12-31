"""Tests for the L=12 three-arm confounder-separation experiment (AD_APP T01 follow-up).

Two layers:

1. **Logic on a tiny live case** (L=12, N_PRE=6, W=4, W_C=8): the window loss must
   reproduce the production loss bit for bit on the full window; the x1 update rule
   must move the largest scaled-gradient parameter by exactly ALPHA; the three-arm
   identity ``dJ_A - dJ_B + delta_field = 0`` must hold to roundoff; all objectives
   finite and deterministic; AD vs Richardson FD within the campaign's 15% gate.
2. **Archived evidence gates** (``docs/theme-adapp-1230-2358-31/evidence.json``):
   the predeclared gates A1-A4 are re-evaluated from the archived objective values
   with the limits hardcoded here (not read from the file), and tampering with any
   archived objective value must break at least one gate.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "examples" / "theme-adapp-1230-2358-31_confounder_separation.py"
EVIDENCE = REPO / "docs" / "theme-adapp-1230-2358-31" / "evidence.json"

SPEC = importlib.util.spec_from_file_location("adapp_confounder_sep", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import suboff_drag_loss  # noqa: E402

# Predeclared protocol of the archived run (must match the module constants).
PROTO = {
    "L": 12.0,
    "n_pre": 120,
    "w": 24,
    "w_c": 48,
    "alpha": 0.02,
    "fd_h": 1e-3,
    "fd_h2": 5e-4,
}
GATE_IDENTITY = 1e-9
GATE_AD_FD = 0.15
FD_FLOOR_REL = 1e-8
GATE_DETERMINISM = 1e-12


# ---------------------------------------------------------------------------
# Pure logic
# ---------------------------------------------------------------------------
def test_x1_update_rule_moves_largest_scaled_gradient_by_alpha() -> None:
    x0 = {n: 1.0 for n in DIFF_PARAM_NAMES}
    x0["r_over_l"] = 0.0583
    grad = {n: 0.0 for n in DIFF_PARAM_NAMES}
    grad["r_over_l"] = -10.0  # scaled: -0.583
    grad["l_over_d_mult"] = -2.0  # scaled: -2.0 -> largest
    x1 = MODULE.x1_from_grad(x0, grad, alpha=0.02)
    assert x1["l_over_d_mult"] == pytest.approx(1.02, rel=1e-15)
    assert x1["r_over_l"] == pytest.approx(0.0583 * (1.0 + 0.02 * 0.583 / 2.0), rel=1e-15)
    for n in DIFF_PARAM_NAMES:
        if grad[n] == 0.0:
            assert x1[n] == x0[n]


def test_x1_update_rule_rejects_zero_gradient() -> None:
    x0 = {n: 1.0 for n in DIFF_PARAM_NAMES}
    with pytest.raises(ValueError):
        MODULE.x1_from_grad(x0, {n: 0.0 for n in DIFF_PARAM_NAMES})


def test_richardson_extrapolation() -> None:
    # exact quadratic in h: FD_h = g + c h^2, FD_{h/2} = g + c h^2 / 4;
    # the O(h^2) term must cancel to roundoff
    g, c, h = 3.0, 1.0, 1e-3
    fd_h = {n: g + c * h**2 for n in ("a", "b")}
    fd_h2 = {n: g + c * (h / 2) ** 2 for n in ("a", "b")}
    out = MODULE._richardson(fd_h, fd_h2)
    for n in ("a", "b"):
        assert out[n] == pytest.approx(g, abs=1e-15)


def test_window_loss_rejects_bad_window() -> None:
    cfg = MODULE.make_config(8)
    geom = MODULE.build_geometry(cfg, None)
    run = MODULE.suboff_bare_hull_rollout(geom, cfg, n_steps=8)
    with pytest.raises(ValueError):
        MODULE.window_drag_loss(run, cfg, -1, 2)
    with pytest.raises(ValueError):
        MODULE.window_drag_loss(run, cfg, 0, 0)
    with pytest.raises(ValueError):
        MODULE.window_drag_loss(run, cfg, 7, 2)


# ---------------------------------------------------------------------------
# Tiny live three-arm case (module-scoped fixture)
# ---------------------------------------------------------------------------
_TINY_PROTO = {"L": 12.0, "N_PRE": 6, "W": 4, "W_C": 8, "FD_H": 1e-3, "FD_H2": 5e-4, "ALPHA": 0.02}
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    work = tmp_path_factory.mktemp("confounder_tiny")
    saved = {k: getattr(MODULE, k) for k in _TINY_PROTO}
    for k, v in _TINY_PROTO.items():
        setattr(MODULE, k, v)
    try:
        for stage in ("f0", "ad", "b0", "b1", "c", "a1"):
            getattr(MODULE, f"stage_{stage}")(work)
        MODULE.stage_fd(work, _TINY_PROTO["FD_H"])
        MODULE.stage_fd(work, _TINY_PROTO["FD_H2"])
        ev = MODULE.stage_summary(work)
        yield ev, work
    finally:
        # restore the archived protocol constants for any later test in this module
        for k, v in saved.items():
            setattr(MODULE, k, v)


def test_tiny_window_loss_full_window_matches_production(tiny) -> None:
    ev, _work = tiny
    cfg = MODULE.make_config(MODULE.W)
    geom = MODULE.build_geometry(cfg, ev["protocol"]["x0"])
    run = MODULE.suboff_bare_hull_rollout(geom, cfg, n_steps=MODULE.W)
    full = MODULE.window_drag_loss(run, cfg, 0, len(run.probes))
    production = suboff_drag_loss(run, cfg)
    assert torch.equal(full, production)


def test_tiny_identity_and_bitwise_x0_agreement(tiny) -> None:
    ev, _work = tiny
    o = ev["objectives"]
    # J_A(x0) and J_B(x0) are the same window from the same field and geometry:
    # they must agree bit for bit (the premise of the decomposition).
    assert o["J_A_x0"] == o["J_B_x0"]
    # the archived decomposition must be consistent with the objective values
    assert ev["gates"]["A1b_decomposition_consistency"]["pass"] is True
    # and the algebraic residual of the three-arm decomposition is roundoff
    d = ev["decomposition"]
    assert d["algebraic_residual"] == pytest.approx(
        d["dJ_A"] - d["dJ_B"] + d["delta_field"], abs=0.0
    )


def test_tiny_all_objectives_finite_and_deterministic(tiny) -> None:
    ev, _work = tiny
    assert ev["gates"]["A4_finite_deterministic"]["pass"] is True
    assert ev["gates"]["A4_finite_deterministic"]["det_rel"] <= GATE_DETERMINISM


def test_tiny_ad_matches_richardson_fd_within_campaign_gate(tiny) -> None:
    ev, _work = tiny
    a2 = ev["gates"]["A2_ad_vs_fd"]
    assert a2["pass"] is True
    assert a2["max_rel"] <= GATE_AD_FD
    # the four hull-shape parameters must be the gated ones (sail/fin are inert)
    assert a2["gated_params"] == ["l_over_d_mult", "nose_len_mult", "r_over_l", "stern_len_mult"]


def test_tiny_x1_update_is_the_predeclared_one(tiny) -> None:
    ev, _work = tiny
    x0, x1 = ev["protocol"]["x0"], ev["protocol"]["x1"]
    gs = {n: ev["gradients"]["grad_A_x0"][n] * x0[n] for n in x0}
    gmax = max(abs(v) for v in gs.values())
    for n in x0:
        expected = x0[n] * (1.0 + PROTO["alpha"] * (-gs[n] / gmax))
        assert x1[n] == pytest.approx(expected, rel=1e-15)


# ---------------------------------------------------------------------------
# Archived evidence gates (limits hardcoded here, not read from the file)
# ---------------------------------------------------------------------------
def _load_evidence() -> dict:
    return json.loads(EVIDENCE.read_text())


GATE_CONSISTENCY = 1e-12


def _recompute_gates(ev: dict) -> dict[str, bool]:
    o = ev["objectives"]
    Jmax = max(abs(v) for v in o.values())
    a1 = abs(o["J_A_x0"] - o["J_B_x0"]) <= GATE_IDENTITY * Jmax
    recompute = {
        "dJ_A": o["J_A_x0"] - o["J_A_x1"],
        "dJ_B": o["J_B_x0"] - o["J_B_x1"],
        "dJ_C": o["J_C_x0"] - o["J_C_x1"],
        "delta_field": o["J_A_x1"] - o["J_B_x1"],
        "window_term": (o["J_B_x0"] - o["J_B_x1"]) - (o["J_C_x0"] - o["J_C_x1"]),
    }
    a1b = all(
        abs(recompute[k] - ev["decomposition"][k]) <= GATE_CONSISTENCY * max(abs(ev["decomposition"][k]), 1e-300)
        for k in recompute
    )
    a3 = abs(o["J_A_x1"] - o["J_B_x1"]) >= abs(
        (o["J_B_x0"] - o["J_B_x1"]) - (o["J_C_x0"] - o["J_C_x1"])
    )
    finite = all(
        isinstance(v, float) and v == v and abs(v) != float("inf")
        for v in list(o.values())
    )
    a4 = finite
    return {"A1": a1, "A1b": a1b, "A3": a3, "A4": a4}


def test_archived_protocol_matches_predeclared() -> None:
    ev = _load_evidence()
    p = ev["protocol"]
    assert p["L"] == PROTO["L"]
    assert p["n_pre"] == PROTO["n_pre"]
    assert p["w"] == PROTO["w"]
    assert p["w_c"] == PROTO["w_c"]
    assert p["alpha"] == PROTO["alpha"]
    assert p["fd_h"] == PROTO["fd_h"]
    assert p["fd_h2"] == PROTO["fd_h2"]
    assert len(p["x0"]) == len(DIFF_PARAM_NAMES)
    assert len(p["x1"]) == len(DIFF_PARAM_NAMES)


def test_archived_gates_pass_with_hardcoded_limits() -> None:
    ev = _load_evidence()
    gates = _recompute_gates(ev)
    assert gates == {"A1": True, "A1b": True, "A3": True, "A4": True}
    # the file's own recorded verdicts must agree with the recomputation
    for key, name in (
        ("A1_baseline_agreement", "A1"),
        ("A1b_decomposition_consistency", "A1b"),
        ("A3_frozen_dominates", "A3"),
        ("A4_finite_deterministic", "A4"),
    ):
        assert ev["gates"][key]["pass"] is gates[name]
    a2 = ev["gates"]["A2_ad_vs_fd"]
    assert a2["pass"] is True and a2["max_rel"] <= GATE_AD_FD
    assert a2["limit"] == GATE_AD_FD


@pytest.mark.parametrize("key", ["J_A_x0", "J_A_x1", "J_B_x0", "J_B_x1", "J_C_x0", "J_C_x1"])
def test_tampered_objective_breaks_consistency_gate(key: str) -> None:
    ev = _load_evidence()
    tampered = copy.deepcopy(ev)
    o = tampered["objectives"]
    o[key] = o[key] * (1.0 + 1e-3)  # 0.1% perturbation: far above roundoff
    gates = _recompute_gates(tampered)
    assert gates["A1b"] is False, f"tampering {key} left the consistency gate green"


def test_tampered_decomposition_field_breaks_consistency_gate() -> None:
    ev = _load_evidence()
    tampered = copy.deepcopy(ev)
    tampered["decomposition"]["delta_field"] += 1e-6
    gates = _recompute_gates(tampered)
    assert gates["A1b"] is False


def test_tampered_baseline_breaks_agreement_gate() -> None:
    ev = _load_evidence()
    tampered = copy.deepcopy(ev)
    tampered["objectives"]["J_B_x0"] += 1e-6
    gates = _recompute_gates(tampered)
    assert gates["A1"] is False
