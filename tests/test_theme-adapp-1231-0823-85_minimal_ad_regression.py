"""Regression gate: the merged minimal differentiable fast-path example must keep
passing its pre-declared AD vs FD gradient criterion on the current main.

Background
----------
``examples/theme-adapp-1230-1924-00_minimal_ad.py`` (merged as the T12 minimal
runnable example + guide) cross-validates the automatic-differentiation gradient of
the SUBOFF bare-hull drag coefficient against a central finite difference with a
pre-declared relative-error threshold of ``1e-4``.  After that merge, main received
several GEMM/AD contract hardening changes; this test re-runs the example's
``run_case`` on the current tree so any future change that silently breaks the
forward numerics or the gradient path is caught by CI instead of drifting.

The threshold is the one pre-declared in the example (``--rel-err-max``, default
``1e-4``); it is not tuned here.

Runtime: one L=12 / 6-step float64 CPU case (3 rollouts), ~10-30 s.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXAMPLE_PATH = os.path.join(
    REPO_ROOT, "examples", "theme-adapp-1230-1924-00_minimal_ad.py"
)

# Pre-declared criterion (identical to the example's --rel-err-max default).
REL_ERR_MAX = 1e-4

# Evidence record schema: every key the example contract promises.
REQUIRED_KEYS = (
    "case",
    "L",
    "n_steps",
    "re",
    "u_in",
    "rho0",
    "dtype",
    "device",
    "solver",
    "form",
    "checkpoint",
    "grid",
    "tau",
    "param",
    "cd",
    "ad_grad",
    "fd_h",
    "cd_plus",
    "cd_minus",
    "fd_grad",
    "ad_fd_rel_err",
    "forward_s",
    "backward_s",
    "torch_version",
)


def _load_example_module():
    spec = importlib.util.spec_from_file_location(
        "theme_adapp_1230_1924_00_minimal_ad", EXAMPLE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def record():
    module = _load_example_module()
    return module.run_case()  # defaults: L=12, 6 steps, float64, cpu


def test_example_file_exists():
    assert os.path.isfile(EXAMPLE_PATH), "minimal AD example missing from examples/"


def test_schema_complete(record):
    missing = [k for k in REQUIRED_KEYS if k not in record]
    assert not missing, f"evidence record missing keys: {missing}"


def test_json_serializable(record):
    # The evidence contract is a JSON file; every value must round-trip.
    text = json.dumps(record)
    back = json.loads(text)
    assert back == record


def test_case_identity(record):
    assert record["case"] == "ad_fast_path_minimal"
    assert record["param"] == "l_over_d_mult"
    assert record["grid"] == [25, 25, 72]
    assert record["L"] == 12.0
    assert record["n_steps"] == 6
    assert record["dtype"] == "float64"
    assert record["device"] == "cpu"


def test_forward_values_finite(record):
    for key in ("cd", "ad_grad", "cd_plus", "cd_minus", "fd_grad", "ad_fd_rel_err"):
        value = record[key]
        assert isinstance(value, float), f"{key} is not a float: {type(value)}"
        assert math.isfinite(value), f"{key} is not finite: {value}"
    assert record["cd"] > 0.0, f"drag coefficient must be positive, got {record['cd']}"
    assert record["ad_grad"] != 0.0, "AD gradient must be non-zero for this parameter"


def test_ad_fd_criterion(record):
    rel_err = record["ad_fd_rel_err"]
    assert rel_err < REL_ERR_MAX, (
        f"AD vs FD relative error {rel_err:.3e} exceeds the pre-declared "
        f"threshold {REL_ERR_MAX:.1e} (ad_grad={record['ad_grad']!r}, "
        f"fd_grad={record['fd_grad']!r}); the differentiable fast-path gradient "
        "chain has drifted on the current main"
    )


def test_verdict_logic(record):
    expected = "PASS" if record["ad_fd_rel_err"] < REL_ERR_MAX else "FAIL"
    assert record["ad_fd_rel_err"] < REL_ERR_MAX, "verdict would be FAIL"
    assert expected == "PASS"


def test_wall_clock_positive(record):
    assert record["forward_s"] > 0.0
    assert record["backward_s"] > 0.0
