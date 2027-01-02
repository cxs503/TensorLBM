"""X366 audit tests: verify the m37883 AD/FD audit evidence is self-consistent and
that the AD gradient / cd_base are still reproducible on the current tree.

Fast by design: the only live solver work is one baseline rollout (the `ad` phase),
so the whole module runs in well under the 2-minute command cap.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

EVIDENCE = os.path.join(REPO, "docs", "suboff_accuracy", "X366_m37883_adfd_audit.json")

EXPECTED_CONFIG = {
    "L": 12.0, "n_steps": 50, "re": 1000.0, "u_in": 0.06, "rho0": 1.0,
    "epsilon": 0.5, "dtype": "float64", "solver": "gemm", "init": "rest",
    "weight_mode": "sdf", "checkpoint": False,
}
NONZERO = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
ZERO = ("sail_scale", "fin_scale", "sail_x_mult")


def _load() -> dict:
    with open(EVIDENCE, encoding="utf-8") as f:
        return json.load(f)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if abs(b) > 1e-300 else abs(a - b)


def test_evidence_verdict_pass() -> None:
    d = _load()
    assert d["verdict"] == "PASS"
    for key in ("G1_nonzero_ad_vs_fd", "G2_zero_grad_exact", "G3_ad_reproduction", "G4_cd_base_reproduction"):
        assert d["gates"][key]["ok"] is True, key


def test_config_matches_audited_claim() -> None:
    cfg = _load()["config"]
    for k, v in EXPECTED_CONFIG.items():
        assert cfg[k] == v, (k, cfg[k], v)


def test_g1_self_consistent() -> None:
    """Recompute the G1 relative errors from the stored ad/fd values."""
    d = _load()
    for name in NONZERO:
        row = d["gates"]["G1_nonzero_ad_vs_fd"]["detail"][name]
        assert _rel(row["ad"], row["fd_eps1e-3"]) == pytest.approx(row["rel_ad_vs_fd1e-3"], rel=1e-9, abs=1e-15)
        assert _rel(row["ad"], row["fd_eps1e-4"]) == pytest.approx(row["rel_ad_vs_fd1e-4"], rel=1e-9, abs=1e-15)
        assert _rel(row["fd_eps1e-3"], row["fd_eps1e-4"]) == pytest.approx(row["rel_fd1e-3_vs_fd1e-4"], rel=1e-9, abs=1e-15)
        assert row["rel_ad_vs_fd1e-3"] <= 0.05
        assert row["rel_ad_vs_fd1e-4"] <= 0.05


def test_g2_zero_grad_exact() -> None:
    d = _load()
    for name in ZERO:
        row = d["gates"]["G2_zero_grad_exact"]["detail"][name]
        assert row["ad"] == 0.0
        assert row["fd_eps1e-3"] == 0.0


def test_live_ad_reproduction() -> None:
    """One fresh baseline rollout: cd_base and every AD gradient must match the evidence."""
    import torch

    from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    d = _load()
    cfg = SuboffAdConfig(
        L=12.0, n_steps=50, re=1000.0, u_in=0.06, rho0=1.0, epsilon=0.5,
        device="cpu", dtype="float64", solver="gemm", init="rest",
        weight_mode="sdf", checkpoint=False,
    )
    geom = SuboffAdGeometry(cfg.grid, mults={}, device="cpu", dtype=torch.float64)
    loss = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg)
    assert _rel(float(loss.item()), d["cd_base_mine"]) <= 1e-9
    loss.backward()
    for name in DIFF_PARAM_NAMES:
        g = getattr(geom.params, name)
        mine = float(g.grad) if g.grad is not None else 0.0
        assert _rel(mine, d["gates"]["G3_ad_reproduction"]["detail"][name]["mine"]) <= 1e-9, name


if __name__ == "__main__":
    sys.exit(pytest.main([os.path.abspath(__file__), "-v"]))
