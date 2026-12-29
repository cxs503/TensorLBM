"""Regression tests for the SUBOFF production common-GEMM route."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from tensorlbm import gemm_step as gs
from tensorlbm import suboff_fast_cpu
from tensorlbm.kernels import small_k_gemm

REPO = Path(__file__).resolve().parents[1]
ROUTE_SCRIPT = REPO / "tools" / "theme_siteadapt_1229_1722_25_suboff_gemm_route.py"


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((4, 19, 257), torch.float32),
        ((19, 29, 257), torch.float32),
        ((4, 19, 129), torch.float64),
        ((19, 29, 129), torch.float64),
    ],
)
def test_mm_out_default_torch_is_bitwise(monkeypatch, shape, dtype) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", "torch")
    r, k, n = shape
    torch.manual_seed(1000 * r + 10 * k + n)
    a = torch.randn(r, k, dtype=dtype)
    x = torch.randn(k, n, dtype=dtype)
    out = torch.full((r, n), float("nan"), dtype=dtype)
    returned = gs._mm_out(a, x, out)
    assert returned is out
    assert torch.equal(out, torch.mm(a, x))


@pytest.mark.parametrize("shape", [(4, 19, 257), (19, 29, 257)])
def test_mm_out_smallk_uses_direct_output(monkeypatch, shape) -> None:
    if small_k_gemm.build_info().get("available") is not True:
        pytest.skip("small-K kernel unavailable")
    monkeypatch.setenv("TENSORLBM_GEMM_MM", "smallk")
    r, k, n = shape
    torch.manual_seed(2000 + r + k + n)
    a = torch.randn(r, k, dtype=torch.float32)
    x = torch.randn(k, n, dtype=torch.float32)
    out = torch.empty(r, n, dtype=torch.float32)
    original = small_k_gemm.small_k_mm_out
    calls = []

    def counted(left, right, destination):
        calls.append((tuple(left.shape), tuple(right.shape)))
        return original(left, right, destination)

    monkeypatch.setattr(small_k_gemm, "small_k_mm_out", counted)
    returned = gs._mm_out(a, x, out)
    assert returned is out
    assert calls == [((r, k), (k, n))]
    torch.testing.assert_close(out, torch.mm(a, x), rtol=1e-6, atol=2e-6)


def test_mm_out_smallk_falls_back_for_unsupported_shape(monkeypatch) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", "smallk")
    torch.manual_seed(7)
    a = torch.randn(33, 19, dtype=torch.float32)
    x = torch.randn(19, 11, dtype=torch.float32)
    out = torch.empty(33, 11, dtype=torch.float32)
    assert gs._mm_out(a, x, out) is out
    assert torch.equal(out, torch.mm(a, x))


def test_mm_out_rejects_unknown_backend(monkeypatch) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", "not-a-backend")
    a = torch.ones(2, 3)
    x = torch.ones(3, 4)
    out = torch.empty(2, 4)
    with pytest.raises(ValueError, match="unknown TENSORLBM_GEMM_MM backend"):
        gs._mm_out(a, x, out)


def test_mm_out_rejects_bad_output_shape(monkeypatch) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", "torch")
    a = torch.ones(2, 3)
    x = torch.ones(3, 4)
    out = torch.empty(4, 2)
    with pytest.raises(RuntimeError):
        gs._mm_out(a, x, out)


def test_mm_out_non_default_mode_copies_result(monkeypatch) -> None:
    monkeypatch.setenv("TENSORLBM_GEMM_MM", "torch")
    torch.manual_seed(11)
    a = torch.randn(4, 19, dtype=torch.float64)
    x = torch.randn(19, 31, dtype=torch.float64)
    out = torch.empty(4, 31, dtype=torch.float64)
    assert gs._mm_out(a, x, out, mode="float32") is out
    assert torch.equal(out, torch.mm(a, x))


def test_production_worker_uses_common_dispatcher() -> None:
    source = inspect.getsource(suboff_fast_cpu._worker)
    assert source.count("gs._mm_out(") == 2
    assert "torch.mm(" not in source


def test_route_cli_default_and_smallk_match(tmp_path: Path) -> None:
    out = tmp_path / "route.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROUTE_SCRIPT),
            "--out",
            str(out),
            "--L",
            "20",
            "--steps",
            "5",
            "--warm",
            "1",
            "--threads",
            "2",
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["comparison"]["ct_max_rel_diff"] <= 1e-10
    assert record["comparison"]["field_sha256_equal"] is True
    assert [arm["summary"]["gemm_backend"] for arm in record["arms"]] == ["torch", "smallk"]


def test_production_invalid_backend_fails_closed() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["TENSORLBM_GEMM_MM"] = "not-a-backend"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tensorlbm.suboff_fast_cpu",
            "--L",
            "20",
            "--P",
            "1",
            "--threads",
            "2",
            "--pin",
            "none",
            "--steps",
            "1",
            "--log-every",
            "1",
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 1
    assert "unknown TENSORLBM_GEMM_MM backend" in proc.stdout


def test_route_evidence_schema_and_finite_fields() -> None:
    path = REPO / "docs" / "theme_siteadapt_1229_1722_25" / "result.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["schema"] == "theme-siteadapt-suboff-gemm-route/1"
    assert set(record["source_sha256"]) == {
        "src/tensorlbm/suboff_fast_cpu.py",
        "src/tensorlbm/gemm_step.py",
    }
    for arm in record["arms"]:
        assert arm["returncode"] == 0
        assert arm["field"]["finite"] is True
        ct = np.asarray(arm["ct"], dtype=np.float64)
        assert ct.shape == (20, 2)
        assert np.isfinite(ct).all()
