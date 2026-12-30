"""Pinned contracts of the SUBOFF fast-path vs production-chain 100-step drift verification.

The verification script ``tools/theme_siteadapt_1230_0927_87_drift_verify.py``
runs the fast CPU solver (``python -m tensorlbm.suboff_fast_cpu``, L=20/P=1) and
the production chain (``differentiable_step`` + ``obstacle_force``) for 100 steps
from the same uniform initial field, then writes a JSON evidence record.  These
tests pin:

* the pre-declared drift thresholds hold on the measured record
  (final state <= 1e-5, force history <= 1e-5, C_T history <= 1e-4);
* the evidence record is complete, finite and carries the case/geometry fields;
* the docstring claim ("~1e-6 after 100 steps") is reported verbatim with the
  measured values (no threshold is relaxed to make the claim pass);
* the slab fluid weight is bit-for-bit the full-grid weight (geometry gate).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "theme_siteadapt_1230_0927_87_drift_verify.py"
EVIDENCE = REPO / "docs" / "theme_siteadapt_1230_0927_87_drift_verify.json"

THRESHOLDS = {"final_state": 1e-5, "force_history": 1e-5, "c_t_history": 1e-4}


@pytest.fixture(scope="module")
def evidence():
    if not EVIDENCE.exists():
        r = subprocess.run(
            [sys.executable, str(SCRIPT)], cwd=str(REPO), capture_output=True, text=True, timeout=900
        )
        assert r.returncode == 0, r.stdout[-2000:] + "\n" + r.stderr[-2000:]
    return json.loads(EVIDENCE.read_text())


def test_schema_and_case(evidence):
    assert evidence["schema"] == "tensorlbm.siteadapt.1230-0927-87.drift_verify.v1"
    assert evidence["case"]["L"] == 20.0
    assert evidence["case"]["grid"] == [42, 42, 120]
    assert evidence["case"]["steps"] == 100
    assert evidence["case"]["P"] == 1
    assert evidence["case"]["init"] == "uniform"
    assert evidence["finite"] is True


def test_predeclared_thresholds_hold(evidence):
    for key, threshold in THRESHOLDS.items():
        assert evidence["metrics"][key] <= threshold, f"{key} {evidence['metrics'][key]} > {threshold}"
        assert evidence["passes"][key] is True


def test_all_pass_flag(evidence):
    assert evidence["all_pass"] is True
    assert all(evidence["passes"].values())


def test_metrics_are_finite_and_positive(evidence):
    for key, value in evidence["metrics"].items():
        assert np.isfinite(value)
        assert value > 0.0


def test_docstring_claim_reported_verbatim(evidence):
    claim = evidence["docstring_claim"]
    assert claim["stated"] == "~1e-6 after 100 steps, force ~1e-6 relative"
    # The measured values are reported; the strict 1e-6 check is not forced to pass.
    assert "measured_final_state" in claim and "measured_force" in claim
    assert claim["measured_final_state"] <= 1e-5  # within the pre-declared gate
    assert claim["measured_force"] <= 1e-5


def test_geometry_gate_slab_is_full_slice():
    """The slab fluid weight must be the full-grid slice (geometry gate)."""
    sys.path.insert(0, str(REPO / "src"))
    from tensorlbm.diff_voxelize import (
        _SUBOFF_L_FT,
        DIFF_PARAM_NAMES,
        DiffParams,
        suboff_component_sdfs,
    )
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid, fluid_weight_slab

    grid = SuboffGrid.big(20.0)
    w_slab, _ = fluid_weight_slab(grid, BASE_MULTS, 0.5)
    params = DiffParams.from_values(
        BASE_MULTS, requires_grad=False, device="cpu", dtype=torch.float32
    )
    phi = suboff_component_sdfs(
        grid=grid, params=params, smooth_k=0.01, device="cpu", dtype=torch.float32
    )["hull"]
    ratio = phi / (float(_SUBOFF_L_FT) / float(grid.length)) / 0.5
    w = torch.sigmoid(ratio)
    w_full = torch.where(
        ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)
    )
    assert np.array_equal(w_slab, w_full.numpy())
    assert 0.0 <= w_slab.min() and w_slab.max() <= 1.0
