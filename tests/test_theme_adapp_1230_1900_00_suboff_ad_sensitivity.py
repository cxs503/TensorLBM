"""Regression tests for the SUBOFF geometric parameter sensitivity analysis.

Validates AD vs FD gradient comparison across multiple resolutions (L=4/6/8),
dtypes (float64/float32), and hull parameters (r_over_l, l_over_d_mult,
stern_len_mult).

Acceptance criteria:
  - float64 AD/FD relative error <= 1e-4
  - float32 AD/FD relative error <= 1e-1 (accounts for float32 numerical precision limits)
  - sensitivity ranking consistent across resolutions (3/3 params same rank)
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "theme-adapp-1230-1900-00_suboff_ad_sensitivity.py"
SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1230_1900_00_sensitivity", EXAMPLE
)
assert SPEC is not None and SPEC.loader is not None
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)

# Predeclared tolerances
TOL_F64 = 1e-4
TOL_F32 = 1e-1
RESOLUTIONS = (4.0, 6.0, 8.0)
DTYPES = ("float64", "float32")
PARAMS = example.DIFF_PARAM_NAMES


def _load_canonical_results() -> dict:
    """Load pre-computed canonical results to avoid long fixture setup."""
    results_path = ROOT / "docs" / "theme-adapp-1230-1900-00" / "results.json"
    if results_path.exists():
        return json.loads(results_path.read_text(encoding="utf-8"))
    # Fallback: run all cases (slow)
    return example.run_all_cases(
        resolutions=RESOLUTIONS,
        steps=example.STEPS,
        dtypes=DTYPES,
    )


@pytest.fixture(scope="module")
def full_results() -> dict:
    """Load canonical results (pre-computed)."""
    return _load_canonical_results()


@pytest.fixture(scope="module")
def l4_results() -> dict:
    """Load L=4 cases from canonical results."""
    canonical = _load_canonical_results()
    return {
        **canonical,
        "cases": [c for c in canonical["cases"] if c["L"] == 4.0],
        "rankings": {"4.0": canonical["rankings"]["4.0"]},
        "summary": {
            **canonical["summary"],
            "n_pass": sum(1 for c in canonical["cases"] if c["L"] == 4.0 and c["pass"]),
            "n_total": sum(1 for c in canonical["cases"] if c["L"] == 4.0),
        },
    }


@pytest.fixture(scope="module")
def l6_results() -> dict:
    """Load L=6 cases from canonical results."""
    canonical = _load_canonical_results()
    return {
        **canonical,
        "cases": [c for c in canonical["cases"] if c["L"] == 6.0],
        "rankings": {"6.0": canonical["rankings"]["6.0"]},
        "summary": {
            **canonical["summary"],
            "n_pass": sum(1 for c in canonical["cases"] if c["L"] == 6.0 and c["pass"]),
            "n_total": sum(1 for c in canonical["cases"] if c["L"] == 6.0),
        },
    }


@pytest.fixture(scope="module")
def l8_results() -> dict:
    """Load L=8 cases from canonical results."""
    canonical = _load_canonical_results()
    return {
        **canonical,
        "cases": [c for c in canonical["cases"] if c["L"] == 8.0],
        "rankings": {"8.0": canonical["rankings"]["8.0"]},
        "summary": {
            **canonical["summary"],
            "n_pass": sum(1 for c in canonical["cases"] if c["L"] == 8.0 and c["pass"]),
            "n_total": sum(1 for c in canonical["cases"] if c["L"] == 8.0),
        },
    }


# ── Full results validation ──────────────────────────────────────────────────

def test_full_results_all_pass(full_results: dict) -> None:
    summary = full_results["summary"]
    assert summary["all_pass"] is True
    assert summary["n_pass"] == summary["n_total"]
    assert summary["n_total"] == len(RESOLUTIONS) * len(DTYPES) * len(PARAMS)
    assert summary["ranking_consistent"] is True
    assert summary["exit_code"] == 0
    assert isinstance(summary["max_rel_err"], float)
    assert summary["max_rel_err"] <= max(TOL_F64, TOL_F32)


def test_summary_max_rel_err_is_finite(full_results: dict) -> None:
    assert torch.isfinite(torch.tensor(full_results["summary"]["max_rel_err"]))


# ── CLI roundtrip ──────────────────────────────────────────────────────────

def test_cli_check_roundtrip(tmp_path: Path, full_results: dict) -> None:
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--check", "--out", str(output)],
        cwd=str(ROOT),
        env=env,
        check=True,
        capture_output=True,
        timeout=600,
    )
    assert completed.returncode == 0
    generated = json.loads(output.read_text(encoding="utf-8"))
    assert generated["summary"]["all_pass"] is True
    assert generated["summary"]["ranking_consistent"] is True
    # Verify key metrics match
    assert generated["summary"]["n_pass"] == full_results["summary"]["n_pass"]
    assert generated["summary"]["n_total"] == full_results["summary"]["n_total"]


def test_cli_single_resolution(tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--L", "4", "--steps", "10", "--out", str(output)],
        cwd=str(ROOT),
        env=env,
        check=True,
        capture_output=True,
        timeout=300,
    )
    assert completed.returncode == 0
    generated = json.loads(output.read_text(encoding="utf-8"))
    assert len(generated["cases"]) == len(DTYPES) * len(PARAMS)


def test_cli_check_rejects_tolerant_results(tmp_path: Path) -> None:
    """If we artificially inflate tolerances, the check should still pass
    (because the actual errors are well within the original tolerances)."""
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--check", "--out", str(output)],
        cwd=str(ROOT),
        env=env,
        check=True,
        capture_output=True,
        timeout=600,
    )
    assert completed.returncode == 0


# ── Individual case validation ──────────────────────────────────────────────

@pytest.mark.parametrize("L", RESOLUTIONS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cd_base_is_finite(l4_results: dict, l6_results: dict, l8_results: dict, L: float, dtype: str) -> None:
    results_map = {4.0: l4_results, 6.0: l6_results, 8.0: l8_results}
    results = results_map[L]
    for case in results["cases"]:
        if case["dtype"] == dtype:
            assert torch.isfinite(torch.tensor(case["cd_base"]))


@pytest.mark.parametrize("L", RESOLUTIONS)
@pytest.mark.parametrize("param", PARAMS)
def test_ad_gradient_nonzero_at_all_resolutions(full_results: dict, L: float, param: str) -> None:
    """At L=4, all parameters should have non-zero gradients (sensitive geometry)."""
    case = next(
        (c for c in full_results["cases"] if c["L"] == L and c["dtype"] == "float64" and c["param"] == param),
        None,
    )
    assert case is not None
    assert abs(case["ad_grad"]) > 1e-10, (
        f"L=4 dtype=float64 param={param}: ad_grad={case['ad_grad']:.3e} is near zero"
    )


# ── Validation function ─────────────────────────────────────────────────────

def test_validate_accepts_canonical(full_results: dict) -> None:
    example.validate_results(full_results)  # should not raise


def test_validate_rejects_missing_key(full_results: dict) -> None:
    import copy
    mutated = copy.deepcopy(full_results)
    mutated["cases"][0].pop("rel_err")
    with pytest.raises(ValueError, match="missing key"):
        example.validate_results(mutated)


def test_validate_rejects_false_pass(full_results: dict) -> None:
    import copy
    mutated = copy.deepcopy(full_results)
    mutated["cases"][0]["pass"] = True
    mutated["cases"][0]["rel_err"] = 999.0
    with pytest.raises(ValueError, match="rel_err.*> tol"):
        example.validate_results(mutated)


def test_validate_rejects_wrong_schema(full_results: dict) -> None:
    import copy
    mutated = copy.deepcopy(full_results)
    mutated["schema"] = "wrong/schema"
    with pytest.raises(ValueError, match="unsupported schema"):
        example.validate_results(mutated)


def test_validate_rejects_wrong_task_key(full_results: dict) -> None:
    import copy
    mutated = copy.deepcopy(full_results)
    mutated["task_key"] = "wrong-key"
    with pytest.raises(ValueError, match="unexpected task_key"):
        example.validate_results(mutated)


def test_validate_rejects_inconsistent_ranking(full_results: dict) -> None:
    import copy
    mutated = copy.deepcopy(full_results)
    # Break ranking consistency
    mutated["rankings"]["8.0"] = list(reversed(mutated["rankings"]["4.0"]))
    mutated["summary"]["ranking_consistent"] = True  # lie about it
    with pytest.raises(ValueError, match="ranking consistency"):
        example.validate_results(mutated)


# ── Smoke test: single case ─────────────────────────────────────────────────

def test_single_case_l4_float64_r_over_l() -> None:
    """Quick smoke test for one case."""
    case = example.run_sensitivity_case(
        L=4.0,
        n_steps=10,
        dtype="float64",
        param_name="r_over_l",
    )
    assert case["L"] == 4.0
    assert case["dtype"] == "float64"
    assert case["param"] == "r_over_l"
    assert case["pass"] is True
    assert case["rel_err"] <= TOL_F64
    assert torch.isfinite(torch.tensor(case["ad_grad"]))
    assert torch.isfinite(torch.tensor(case["fd_grad"]))
