"""h-convergence gate for AD vs FD gradients of the differentiable SUBOFF drag chain.

Task: theme-adapp-0102-1448-78 (AD_APP T11-ext-hconv).

The merged T11-ext (m38226) verified AD vs centred-FD at a single ``h_rel = 1e-3``.
This test extends that to an **h-scan** (``h_rel = [1e-2, 1e-3, 1e-4]``): for each of the
five parameters (Reynolds number ``re`` + the four hull geometry multipliers) it asserts

1. every AD gradient is finite and non-zero;
2. the centred-FD gradient is h^2-convergent — the Richardson ratio
   ``|FD(1e-2) - FD(1e-3)| / |FD(1e-3) - FD(1e-4)|`` is ~100 (10x spacing, O(h^2)
   truncation error), gated at ``[50, 200]``;
3. the AD gradient matches the converged FD value at ``h_rel = 1e-3`` to
   ``<= 1e-4`` relative error (the same gate as m38226).

A single-point h check cannot distinguish "the AD gradient is correct" from "the FD
happens to agree at that one h"; the h-convergence (FD error scaling as h^2 and AD
matching the converged value) is the evidence that the AD gradient is usable for
SUBOFF geometry / flow-parameter optimisation.  Runs in-process on the CPU runner in
about two minutes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.environ.get("TENSORLBM_SRC", os.path.join(_REPO, "src")))

_EXAMPLE = os.path.join(_REPO, "examples", "theme-adapp-0102-1448-78_hconv_sensitivity.py")
_spec = importlib.util.spec_from_file_location("hconv_sens", _EXAMPLE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
run_probe = _mod.run_probe

GATE_REL_ERR = 1e-4
RICH_LOW, RICH_HIGH = 50.0, 200.0


@pytest.fixture(scope="module")
def res():
    return run_probe(L=12.0, n_steps=20, re0=1000.0)


def test_all_ad_gradients_finite_and_nonzero(res):
    v = res["verdict"]
    assert v["all_ad_finite"]
    for row in res["rows"]:
        g = row["ad_grad"]
        assert g == g and abs(g) < 1e300 and abs(g) > 0.0, (
            f"{row['param']} AD grad not finite/nonzero"
        )


def test_fd_h2_convergence(res):
    """Centred-FD truncation error scales as h^2: Richardson ratio ~100 for 10x spacing."""
    v = res["verdict"]
    assert v["h2_convergence_ok"]
    for row in res["rows"]:
        for r in row["richardson_ratios"]:
            assert RICH_LOW <= r <= RICH_HIGH, (
                f"{row['param']} Richardson ratio {r:.2f} outside [{RICH_LOW}, {RICH_HIGH}]"
            )


def test_ad_matches_converged_fd(res):
    """AD gradient matches the converged FD value at h_rel=1e-3 to <=1e-4 relative error."""
    v = res["verdict"]
    assert v["ad_fd_ok"]
    assert v["max_ad_fd_rel_err"] <= GATE_REL_ERR
    for row in res["rows"]:
        assert row["rel_err"] <= GATE_REL_ERR, (
            f"{row['param']} AD/FD rel_err {row['rel_err']:.3e} exceeds gate {GATE_REL_ERR}"
        )


def test_five_param_ranking_self_consistent(res):
    """The merged five-parameter ranking (4 geometry + re) is present and self-consistent."""
    assert res["verdict"]["n_params"] == 5
    params = {r["param"] for r in res["rows"]}
    assert params == {"re", "r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"}
    # ranking is by |ad_grad| * |base|, descending
    scores = [r["score"] for r in sorted(res["rows"], key=lambda r: r["rank"])]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


def test_evidence_json_matches_probe(res):
    """The committed evidence JSON reproduces the probe verdict (no hand-copied numbers)."""
    ev_path = os.path.join(_REPO, "docs", "evidence", "theme-adapp-0102-1448-78", "hconv.json")
    if not os.path.exists(ev_path):
        pytest.skip("evidence JSON not committed in this checkout")
    with open(ev_path) as fh:
        ev = json.load(fh)
    assert ev["verdict"]["ad_fd_ok"] == res["verdict"]["ad_fd_ok"]
    assert ev["verdict"]["h2_convergence_ok"] == res["verdict"]["h2_convergence_ok"]
    assert abs(ev["verdict"]["max_ad_fd_rel_err"] - res["verdict"]["max_ad_fd_rel_err"]) < 1e-12


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
