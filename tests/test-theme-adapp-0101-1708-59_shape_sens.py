"""AD vs FD gradient-sensitivity test for the SUBOFF shape-optimization geometry parameters.

Task: theme-adapp-0101-1708-59 (AD_APP T09).

Small-scale (L=12, D3Q19, fp64, 20 steps) check that the AD gradients of the
windowed drag objective w.r.t. the hull geometry multipliers are finite and
agree with central finite differences to <=1e-4 relative error, and that the
ranking table is self-consistent.  Runs in-process on CPU in ~1 minute.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_REPO, "src"))

_EXAMPLE = os.path.join(
    _REPO, "examples", "theme-adapp-0101-1708-59_shape_param_sensitivity.py"
)
_spec = importlib.util.spec_from_file_location("t09_shape_sens", _EXAMPLE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
run_sensitivity = _mod.run_sensitivity

PARAMS = ("r_over_l", "l_over_d_mult", "stern_len_mult")


@pytest.fixture(scope="module")
def res():
    return run_sensitivity(L=12.0, n_steps=20, params=PARAMS, h_rel=1e-3)


def test_ad_gradients_finite_and_ranking_consistent(res):
    rows = res["rows"]
    assert res["verdict"]["n_params"] >= 3
    assert res["verdict"]["all_ad_finite"]
    assert rows[0]["score"] > 0.0
    # rank 1 must carry the largest dimensionless score
    top = max(rows, key=lambda r: r["score"])
    assert top["rank"] == 1
    assert res["ranking"][0] == top["param"]


def test_ad_matches_central_fd(res):
    assert res["verdict"]["max_ad_fd_rel_err"] <= 1e-4
    for r in res["rows"]:
        assert r["rel_err"] <= 1e-4, r["param"]
