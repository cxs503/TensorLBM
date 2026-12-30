"""Regression and adversarial tests for the repaired collision AD/FD gate."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "tools" / "theme-adapp-1230-1453-37_audit.py"
_spec = importlib.util.spec_from_file_location("ad_fd_audit", AUDIT)
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


@pytest.fixture(scope="session")
def h():
    return A.load_harness()


@pytest.fixture(scope="session")
def canonical(h):
    return h.run_all(A.GRID)


@pytest.fixture(scope="session")
def legacy(h):
    return A.legacy_counterexamples(h)


def _case(results, path, dtype="float32"):
    return next(c for c in results["cases"] if c["path"] == path and c["dtype"] == dtype)


def test_canonical_bundle_validates(h, canonical):
    h.validate_results(canonical)
    assert canonical["all_gated_pass"] is True
    assert len(canonical["cases"]) == 10


@pytest.mark.parametrize("path", A.load_harness().PATHS)
def test_legacy_gate_accepts_50pct_tau_corruption(legacy, path):
    row = next(r for r in legacy if r["path"] == path)
    assert row["legacy_accepts_corruption"] is True
    assert row["legacy_max_accept_relative_error"] >= 0.5


@pytest.mark.parametrize("path", A.load_harness().PATHS)
def test_strict_gate_rejects_50pct_tau_corruption(legacy, path):
    row = next(r for r in legacy if r["path"] == path)
    assert row["strict_rejects_corruption"] is True


@pytest.mark.parametrize("path", A.load_harness().PATHS)
def test_fp32_ad_matches_fp64_reference(canonical, path):
    case = _case(canonical, path, "float32")
    assert case["grad_tau"]["ad_fd_max_rel"] <= 1e-3
    assert case["grad_f"]["ad_fd_max_rel"] <= 1e-3
    assert case["grad_tau"]["max_scaled_error"] <= 1.0
    assert case["grad_f"]["max_scaled_error"] <= 1.0


@pytest.mark.parametrize("path", A.load_harness().PATHS)
def test_fp32_fd_is_measurably_noisy(canonical, path):
    case = _case(canonical, path, "float32")
    assert case["grad_tau"]["fd_same_dtype_fd64_max_rel"] > 1e-2
    assert case["grad_tau"]["ad_fd_max_rel"] < case["grad_tau"]["fd_same_dtype_fd64_max_rel"]


@pytest.mark.parametrize("path", A.load_harness().PATHS)
def test_fp64_ad_matches_richardson_reference(canonical, path):
    case = _case(canonical, path, "float64")
    assert case["grad_tau"]["ad_fd_max_rel"] <= 1e-6
    assert case["grad_f"]["ad_fd_max_rel"] <= 1e-6
    assert case["grad_tau"]["inert"] is False


def test_aggregate_fails_closed_on_inert_tau(h, monkeypatch):
    def inert_case(path_id, dtype_name, grid):
        return {
            "path": path_id,
            "dtype": dtype_name,
            "grad_f": {"gated": True, "pass": True},
            "grad_tau": {"gated": True, "pass": True, "inert": True},
        }

    monkeypatch.setattr(h, "run_case", inert_case)
    results = h.run_all((1, 1, 1))
    assert results["all_gated_pass"] is False


def test_richardson_reduces_cubic_truncation(h):
    f = torch.ones(1, dtype=torch.float64)
    fn = lambda state, tau: tau**3 * state
    ref = h.fd_tau_reference(fn, f, f, 0.8, 1e-3)
    exact = 3.0 * 0.8**2
    assert abs(ref["richardson"] - exact) < abs(ref["centered"] - exact)
    assert ref["truncation_estimate"] >= 0.0


def test_scaled_metric_detects_localized_error(h):
    reference = torch.tensor([1e6, 1.0, 1.0], dtype=torch.float64)
    actual = reference.clone()
    actual[1] += 1e-4
    assert h.max_rel(actual, reference) < 1e-9
    assert h.max_scaled_error(actual, reference, atol=1e-12, rtol=1e-6) > 1.0


@pytest.mark.parametrize("name", A.MUTATION_NAMES)
def test_validator_rejects_semantic_mutations(h, canonical, name):
    altered = dict(A.mutation_cases(canonical))[name]
    with pytest.raises(ValueError):
        h.validate_results(altered)


def test_validator_accepts_reordered_canonical(h, canonical):
    reordered = copy.deepcopy(canonical)
    reordered["cases"] = list(reversed(reordered["cases"]))
    h.validate_results(reordered)


def test_validator_rejects_nonfinite_tree(h, canonical):
    altered = copy.deepcopy(canonical)
    _case(altered, "mrt_eager", "float64")["grad_tau"]["fd_roundoff"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        h.validate_results(altered)
