"""Tests for the minimal documented differentiable-fast-path example (AD_APP / T12).

The example (:mod:`examples.theme_adapp_1229_2154_42_min_ad_example`) is the runnable
companion of ``docs/theme_adapp_1229_2154_42_ad_fastpath_guide.md``.  These tests pin its
contract:

1. the in-process record passes every predeclared gate (finite loss/gradient, AD vs centred
   FD relative error <= 1e-6 at both step sizes, nonzero-gradient negative control);
2. the solid mask actually changes the field relative to the plain periodic chain;
3. the probe has the input shape and is finite;
4. the CLI writes a parseable JSON record with the pinned schema and exits 0;
5. the record is deterministic across runs;
6. the ``tau > 0.5`` contract of ``differentiable_step_gemm`` is enforced.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.d3q19 import C
from tensorlbm.gemm_step import differentiable_step_gemm

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE = _REPO_ROOT / "examples" / "theme_adapp_1229_2154_42_min_ad_example.py"
SCHEMA = "tensorlbm.adapp.min-ad-example/v1"
GRADIENT_RTOL = 1.0e-6
NEGATIVE_CONTROL_MIN = 1.0e-12

EXPECTED_KEYS = {
    "schema",
    "grid",
    "steps",
    "tau",
    "u_x",
    "sphere_radius",
    "solid_cells",
    "dtype",
    "loss",
    "grad_ad",
    "fd",
    "gradient_nonzero",
    "all_pass",
    "initial_field_sha256",
    "final_field_sha256",
    "final_probe_sha256",
    "wall_s",
    "torch_version",
    "python_version",
}


def _load_example():
    spec = importlib.util.spec_from_file_location("min_ad_example", _EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def example():
    return _load_example()


@pytest.fixture(scope="module")
def record(example):
    return example.run_example()


def test_example_record_all_gates_pass(record):
    assert record["all_pass"] is True
    assert math.isfinite(record["loss"])
    assert math.isfinite(record["grad_ad"])
    assert record["grid"] == [10, 10, 10]
    assert record["steps"] == 20
    assert record["dtype"] == "float64"


def test_ad_fd_relative_error_within_1e6(record):
    assert len(record["fd"]) == 2
    for row in record["fd"]:
        assert row["relative_error"] <= GRADIENT_RTOL, row
        assert row["pass"] is True
        assert math.isfinite(row["grad_fd"])


def test_gradient_nonzero_negative_control(record):
    assert abs(record["grad_ad"]) > NEGATIVE_CONTROL_MIN


def test_mask_changes_field_vs_periodic(example):
    mask = example.solid_mask()
    tau = torch.tensor(example.TAU, dtype=torch.float64)
    with torch.no_grad():
        f_masked, _ = example.rollout(tau, mask, steps=4)
        f_plain, _ = example.rollout(tau, None, steps=4)
    delta = float((f_masked - f_plain).abs().max().item())
    assert delta > 0.0, "the solid mask must change the field"


def test_probe_shape_and_finiteness(example):
    mask = example.solid_mask()
    tau = torch.tensor(example.TAU, dtype=torch.float64)
    with torch.no_grad():
        f, probe = example.rollout(tau, mask, steps=2)
    assert probe.shape == f.shape == (19, 10, 10, 10)
    assert bool(torch.isfinite(probe).all())
    assert bool(torch.isfinite(f).all())


def test_cli_writes_json_and_exits_zero(tmp_path):
    out = tmp_path / "min_ad.json"
    proc = subprocess.run(
        [sys.executable, str(_EXAMPLE), "--output", str(out)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["schema"] == SCHEMA
    assert record["all_pass"] is True
    # stdout carries the same record
    stdout_record = json.loads(proc.stdout)
    assert stdout_record["loss"] == record["loss"]
    assert stdout_record["grad_ad"] == record["grad_ad"]


def test_record_schema_fields(record):
    assert set(record.keys()) == EXPECTED_KEYS
    for row in record["fd"]:
        assert set(row.keys()) == {"eps", "j_plus", "j_minus", "grad_fd", "relative_error", "pass"}


def test_determinism(example):
    r1 = example.run_example()
    r2 = example.run_example()
    assert r1["loss"] == r2["loss"]
    assert r1["grad_ad"] == r2["grad_ad"]
    assert r1["final_field_sha256"] == r2["final_field_sha256"]


def test_tau_contract_rejects_nonphysical(example):
    mask = example.solid_mask()
    f = example.initial_field()
    for bad_tau in (0.5, 0.4, float("nan")):
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, bad_tau, mask=mask)


def test_probe_objective_matches_manual_momentum(example):
    """The objective must equal the manual x-momentum of the final probe (zero hand-copy)."""
    mask = example.solid_mask()
    tau = torch.tensor(example.TAU, dtype=torch.float64)
    with torch.no_grad():
        _, probe = example.rollout(tau, mask)
        cx = C[:, 0].to(dtype=probe.dtype).view(19, 1, 1, 1)
        manual = float((probe * cx).sum().item())
    assert manual == pytest.approx(example.objective(tau, mask).item(), rel=0.0, abs=0.0)
