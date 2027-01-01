"""Unit tests for the generic torch wheel smoke suite (T13).

Run:
  PYTHONPATH=src:benchmarks python3 -m pytest \
      tests/test_theme_siteadapt_0101_1820_79_wheel_smoke.py -v
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "benchmarks" / "theme-siteadapt-0101-1820-79_wheel_smoke.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("wheel_smoke_t13", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ws():
    return _load_module()


def _fast_suite(ws, **kw):
    kw.setdefault("grid", 8)
    kw.setdefault("steps", 2)
    return ws.run_suite(**kw)


def test_schema_and_meta_fields(ws):
    result = _fast_suite(ws)
    assert result["schema"] == "tensorlbm.siteadapt.t13-wheel-smoke/1"
    for key in (
        "torch_version",
        "python",
        "machine",
        "node_class",
        "grid",
        "steps",
        "seed",
        "items",
        "n_pass",
        "n_fail",
        "n_skip",
        "overall",
    ):
        assert key in result, f"missing key {key}"
    assert result["node_class"] in ("fast", "slow", "unknown")


def test_item_count_and_status_vocabulary(ws):
    result = _fast_suite(ws)
    assert len(result["items"]) >= 12
    for item in result["items"]:
        assert item["status"] in ("pass", "fail", "skip")
        assert isinstance(item["detail"], str) and item["detail"]
        assert isinstance(item["elapsed_s"], float) and item["elapsed_s"] >= 0.0


def test_counts_consistent(ws):
    result = _fast_suite(ws)
    items = result["items"]
    assert result["n_pass"] + result["n_fail"] + result["n_skip"] == len(items)
    assert result["n_pass"] == sum(1 for it in items if it["status"] == "pass")
    assert result["n_fail"] == sum(1 for it in items if it["status"] == "fail")
    assert result["n_skip"] == sum(1 for it in items if it["status"] == "skip")
    assert result["overall"] == ("pass" if result["n_fail"] == 0 else "fail")


def test_clean_wheel_passes_core_items(ws):
    result = _fast_suite(ws)
    by_name = {it["name"]: it for it in result["items"]}
    # import + linalg + portable GEMM + step invariants must pass on a
    # working wheel; optional kernels may skip but must not fail.
    for name in (
        "import.tensorlbm",
        "import.solver3d",
        "import.linalg_safe",
        "linalg.inverse_f64_residual",
        "linalg.rank_f64",
        "gemm.portable_vs_torch",
        "step.bgk_mass_conservation",
        "step.bgk_bounded",
    ):
        assert by_name[name]["status"] == "pass", (
            name,
            by_name[name]["detail"],
        )
    for name in ("gemm.small_k_vs_torch", "gemm.sme_vs_torch"):
        assert by_name[name]["status"] in ("pass", "skip")


def test_fail_closed_on_injected_failure(ws, monkeypatch):
    def boom():
        return "pass", "should not be used"

    monkeypatch.setattr(ws, "_linalg_inverse_item", lambda: ("fail", "injected"))
    result = _fast_suite(ws)
    by_name = {it["name"]: it for it in result["items"]}
    assert by_name["linalg.inverse_f64_residual"]["status"] == "fail"
    assert result["overall"] == "fail"
    assert result["n_fail"] == 1


def test_exception_becomes_fail_not_crash(ws, monkeypatch):
    def raise_item():
        raise RuntimeError("boom")

    monkeypatch.setattr(ws, "_linalg_rank_item", raise_item)
    result = _fast_suite(ws)
    by_name = {it["name"]: it for it in result["items"]}
    assert by_name["linalg.rank_f64"]["status"] == "fail"
    assert "RuntimeError" in by_name["linalg.rank_f64"]["detail"]
    assert result["overall"] == "fail"


def test_skip_is_recorded_with_reason(ws, monkeypatch):
    import torch

    from tensorlbm.kernels import sme_f64_gemm as sme

    monkeypatch.setattr(sme, "available", lambda: False)
    monkeypatch.setattr(sme, "last_error", lambda: "injected-unavailable")
    result = _fast_suite(ws)
    by_name = {it["name"]: it for it in result["items"]}
    assert by_name["gemm.sme_vs_torch"]["status"] == "skip"
    assert "injected-unavailable" in by_name["gemm.sme_vs_torch"]["detail"]
    # a skip alone must not fail the suite
    assert result["n_fail"] == 0
    assert result["overall"] == "pass"


def test_node_class_rule(ws):
    slow = "MemTotal: 605179136 kB\n"  # ~577 GB -> slow batch
    fast = "MemTotal: 534773760 kB\n"  # ~510 GB -> fast batch
    small = "MemTotal: 16777216 kB\n"  # 16 GB -> unknown
    empty = "MemFree: 1 kB\n"
    assert ws.node_class(slow) == "slow"
    assert ws.node_class(fast) == "fast"
    assert ws.node_class(small) == "unknown"
    assert ws.node_class(empty) == "unknown"
    # thresholds are configurable, not hard-wired to one site
    mid = "MemTotal: 4194304 kB\n"  # 4 GB
    assert ws.node_class(mid, slow_gb=8.0, fast_gb=4.0) == "fast"
    assert ws.node_class(small, slow_gb=8.0, fast_gb=4.0) == "slow"


def test_cli_writes_json_and_exit_code(ws, tmp_path):
    out = tmp_path / "wheel_smoke.json"
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--grid", "8", "--steps", "2"],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert proc.returncode in (0, 1), proc.stderr[-500:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == ws.SCHEMA
    assert data["overall"] == ("pass" if proc.returncode == 0 else "fail")
    assert len(data["items"]) >= 12


def test_output_json_has_no_site_info(ws, tmp_path):
    out = tmp_path / "wheel_smoke.json"
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--grid", "8", "--steps", "2"],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    text = out.read_text(encoding="utf-8")
    lowered = text.lower()
    for token in (
        "/root/",
        "127.0.0.1",
        "192.168.",
        "10.255.",
    ):
        assert token not in lowered, f"forbidden token {token!r} in output json"
