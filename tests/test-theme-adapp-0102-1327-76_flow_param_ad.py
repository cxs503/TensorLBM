"""AD vs FD gradient gate for the flow parameter (Reynolds number) through the full SUBOFF AD chain.

Task: theme-adapp-0102-1327-76 (AD_APP T11 extension).

Small-scale (L=12, D3Q19, fp64, 20 steps, single process, CPU) check that the AD gradient of the
windowed drag objective w.r.t. the Reynolds number ``re`` is finite and non-zero, agrees with a
centred finite difference to ``<=1e-4`` relative error, and that the merged five-parameter
ranking table (four geometry multipliers + ``re``) is self-consistent.  Runs in-process on CPU in
about one minute.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_REPO, "src"))

_EXAMPLE = os.path.join(_REPO, "examples", "theme-adapp-0102-1327-76_flow_param_sensitivity.py")
_spec = importlib.util.spec_from_file_location("t11ext_flow_param", _EXAMPLE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
run_probe = _mod.run_probe

GATE_REL_ERR = 1e-4


@pytest.fixture(scope="module")
def res():
    return run_probe(L=12.0, n_steps=20, h_rel=1e-3, re0=1000.0)


def test_re_ad_gradient_finite_and_nonzero(res):
    v = res["verdict"]
    assert v["re_ad_finite"]
    assert v["re_ad_nonzero"]
    g = res["re_probe"]["ad_grad"]
    assert g == g and abs(g) < 1e300 and abs(g) > 0.0


def test_re_ad_matches_centred_fd(res):
    rel = res["re_probe"]["rel_err"]
    assert rel <= GATE_REL_ERR, f"AD/FD relative error {rel:.3e} exceeds gate {GATE_REL_ERR}"
    assert res["verdict"]["re_gate_ok"]


def test_all_params_ad_fd_consistent(res):
    assert res["verdict"]["all_ad_finite"]
    assert res["verdict"]["max_ad_fd_rel_err"] <= GATE_REL_ERR
    assert res["verdict"]["ad_fd_ok"]


def test_merged_ranking_table_self_consistent(res):
    rows = res["rows"]
    assert res["verdict"]["n_params"] == 5
    kinds = {r["param"]: r["kind"] for r in rows}
    assert kinds["re"] == "flow"
    assert sum(1 for k in kinds.values() if k == "geometry") == 4
    # ranks are a permutation of 1..5 and monotone in score
    assert sorted(r["rank"] for r in rows) == [1, 2, 3, 4, 5]
    by_rank = sorted(rows, key=lambda r: r["rank"])
    scores = [r["score"] for r in by_rank]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    # the ranking list agrees with the per-row ranks
    assert res["ranking"] == [r["param"] for r in by_rank]
