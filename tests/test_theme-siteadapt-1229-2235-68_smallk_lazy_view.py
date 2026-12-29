"""Regression tests for lazy value views at the small-K native boundary."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.kernels import small_k_gemm as sk

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme-siteadapt-1229-2235-68-smallk-lazy-view.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_2235_68", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)

_KERNEL_AVAILABLE = sk.library() is not None


def _case(dtype: torch.dtype, variant: str, seed: int = 17):
    a, x = BENCH._inputs(dtype, BENCH.SHAPES[1], seed, "contiguous")
    out_base = torch.full((a.shape[0], x.shape[1]), 0.125, dtype=dtype)
    a_view, x_view, out_view = BENCH._views(a, x, out_base, variant)
    return a, x, out_base, a_view, x_view, out_view


@pytest.mark.parametrize("dtype", BENCH.DTYPES)
@pytest.mark.parametrize("variant", ("neg_a", "neg_x", "neg_out"))
def test_single_lazy_view_fails_closed_before_library_access(
    dtype: torch.dtype, variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, x, out_base, a_view, x_view, out_view = _case(dtype, variant)
    before = (a.clone(), x.clone(), out_base.clone())

    def forbidden_library():
        raise AssertionError("lazy value view reached library discovery")

    monkeypatch.setattr(sk, "library", forbidden_library)
    assert sk.small_k_mm_out(a_view, x_view, out_view) is False
    assert all(torch.equal(current, old) for current, old in zip((a, x, out_base), before))


@pytest.mark.parametrize("dtype", BENCH.DTYPES)
@pytest.mark.parametrize("variant", ("neg_a_x", "neg_a_out", "neg_x_out", "neg_all"))
def test_combined_lazy_views_fail_closed_even_when_signs_cancel(
    dtype: torch.dtype, variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, x, out_base, a_view, x_view, out_view = _case(dtype, variant, seed=29)
    before = (a.clone(), x.clone(), out_base.clone())

    def forbidden_library():
        raise AssertionError("combined lazy value views reached library discovery")

    monkeypatch.setattr(sk, "library", forbidden_library)
    assert sk.small_k_mm_out(a_view, x_view, out_view) is False
    assert all(torch.equal(current, old) for current, old in zip((a, x, out_base), before))


@pytest.mark.parametrize("dtype", BENCH.DTYPES)
@pytest.mark.parametrize("variant", ("neg_a", "neg_x"))
def test_support_probe_rejects_lazy_inputs_without_library_access(
    dtype: torch.dtype, variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, a_view, x_view, _ = _case(dtype, variant)

    def forbidden_library():
        raise AssertionError("lazy input reached support-probe library discovery")

    monkeypatch.setattr(sk, "library", forbidden_library)
    assert sk._supported(a_view, x_view) is False
    assert sk.small_k_mm(a_view, x_view) is None


@pytest.mark.skipif(not _KERNEL_AVAILABLE, reason="small-K native library unavailable")
@pytest.mark.parametrize("dtype", BENCH.DTYPES)
@pytest.mark.parametrize("seed", BENCH.LEGAL_SEEDS)
@pytest.mark.parametrize("layout", BENCH.LAYOUTS)
def test_legal_controls_remain_bitwise_equal(
    dtype: torch.dtype, seed: int, layout: str
) -> None:
    a, x = BENCH._inputs(dtype, BENCH.LEGAL_SHAPE, seed, layout)
    out = torch.empty((a.shape[0], x.shape[1]), dtype=dtype)
    assert sk.small_k_mm_out(a, x, out) is True
    assert torch.equal(out, torch.mm(a, x))


@pytest.mark.parametrize("dtype", BENCH.DTYPES)
@pytest.mark.parametrize("variant", ("neg_a", "neg_x"))
def test_autograd_fallback_matches_torch(dtype: torch.dtype, variant: str) -> None:
    a, x = BENCH._inputs(dtype, BENCH.SHAPES[1], 41, "contiguous")
    a.requires_grad_()
    x.requires_grad_()
    a_view, x_view, _ = BENCH._views(a, x, torch.empty(0, dtype=dtype), variant)
    assert sk.small_k_mm(a_view, x_view) is None
    actual = sk.small_k_mm_autograd(a_view, x_view)
    reference = torch.mm(a_view, x_view)
    assert torch.equal(actual, reference)
    weight = torch.randn(
        actual.shape, dtype=dtype, generator=torch.Generator().manual_seed(43)
    )
    actual_grads = torch.autograd.grad(actual, (a, x), weight)
    reference_grads = torch.autograd.grad(reference, (a, x), weight)
    tolerance = 2e-6 if dtype == torch.float32 else 1e-12
    assert float((actual_grads[0] - reference_grads[0]).abs().max()) <= tolerance
    assert float((actual_grads[1] - reference_grads[1]).abs().max()) <= tolerance


def test_before_evidence_reproduces_single_view_corruption() -> None:
    report = json.loads((ROOT / "docs/theme-siteadapt-1229-2235-68/before.json").read_text())
    single = [
        row
        for row in report["invalid"]
        if row["variant"] in {"neg_a", "neg_x", "neg_out"}
    ]
    assert len(single) == 18
    assert all(row["launched"] for row in single)
    assert min(float(row["max_abs_error_if_launched"]) for row in single) > 1e-3
    assert report["summary"]["legal_bitwise_equal"] == 12


def test_after_evidence_passes_fixed_contract() -> None:
    report = json.loads((ROOT / "docs/theme-siteadapt-1229-2235-68/after.json").read_text())
    BENCH.validate_report(report)
    assert report["summary"]["invalid_fail_closed"] == 42
    assert report["summary"]["fallback_passed"] == 4


def test_check_cli_accepts_after_evidence() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "check",
            str(ROOT / "docs/theme-siteadapt-1229-2235-68/after.json"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["verdict"] == "PASS"
