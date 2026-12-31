"""Structural and numerical tests for the T14 fast-batch retest harness.

Run with:
  PYTHONPATH=src:tools:benchmarks pytest tests/test_theme-siteadapt-1231-1037-19_t14_hyb_retest.py -v
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "benchmarks" / "theme-siteadapt-1231-1037-19_t14_hyb_retest.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("t14_hyb_retest_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def t14():
    return _load_module()


def _gemm_item(i: int, n: int = 256, iters: int = 3) -> dict:
    return {
        "id": "gemm_test_%d" % i,
        "type": "gemm",
        "cls": "gemm",
        "params": {"n": n, "iters": iters, "dtype": "float64"},
    }


# --------------------------------------------------------------------------- ledger
def test_ledger_definitions_match_analyze_scale(t14):
    """Three-column ledger must implement the analyze_scale.py definitions exactly."""
    items = [
        {"wall_s": 10.0, "cpu_s": 18.0},
        {"wall_s": 5.0, "cpu_s": 9.0},
    ]
    domains, cores, window = 2, 4, 16.0
    led = t14.three_column_ledger(items, domains=domains, cores=cores, window_s=window)
    # utilisation = busy / (domains x cores x window)
    assert led["utilisation"] == pytest.approx(27.0 / (2 * 4 * 16.0), rel=1e-12)
    # effective efficiency = (T_serial / wall) / domains
    assert led["effective_efficiency"] == pytest.approx((15.0 / 16.0) / 2.0, rel=1e-12)
    # waste = domains x wall - T_serial
    assert led["waste_domain_s"] == pytest.approx(2 * 16.0 - 15.0, rel=1e-12)
    assert led["busy_domain_s"] == pytest.approx(27.0, rel=1e-12)
    assert led["t_serial_s"] == pytest.approx(15.0, rel=1e-12)


def test_ledger_single_domain_sequential(t14):
    """Single-domain sequential run: waste is the harness overhead (window - t_serial)."""
    items = [{"wall_s": 4.0, "cpu_s": 7.5}, {"wall_s": 6.0, "cpu_s": 11.0}]
    led = t14.three_column_ledger(items, domains=1, cores=2, window_s=11.0)
    assert led["utilisation"] == pytest.approx(18.5 / (1 * 2 * 11.0), rel=1e-12)
    assert led["effective_efficiency"] == pytest.approx(10.0 / 11.0, rel=1e-12)
    assert led["waste_domain_s"] == pytest.approx(1.0, rel=1e-12)


def test_ledger_rejects_invalid_inputs(t14):
    items = [{"wall_s": 1.0, "cpu_s": 1.0}]
    with pytest.raises(ValueError):
        t14.three_column_ledger(items, domains=0, cores=1, window_s=1.0)
    with pytest.raises(ValueError):
        t14.three_column_ledger(items, domains=1, cores=0, window_s=1.0)
    with pytest.raises(ValueError):
        t14.three_column_ledger(items, domains=1, cores=1, window_s=0.0)


# --------------------------------------------------------------------------- items
def test_gemm_item_finite(t14):
    out = t14.run_item(_gemm_item(0, n=128, iters=2))
    assert out["wall_s"] > 0 and math.isfinite(out["wall_s"])
    assert out["cpu_s"] > 0 and math.isfinite(out["cpu_s"])
    assert out["gflops"] is not None and math.isfinite(out["gflops"])


def test_suboff_item_finite(t14):
    out = t14.run_item(
        {
            "id": "suboff_test",
            "type": "suboff",
            "cls": "suboff",
            "params": {"L": 12.0, "P": 1, "steps": 20, "warm": 5, "re": 1000.0,
                       "u_in": 0.06, "eps": 0.5, "threads": 2, "pin": "none"},
        }
    )
    assert out["wall_s"] > 0 and math.isfinite(out["wall_s"])
    # busy time comes from the reaped worker (RUSAGE_CHILDREN), so it must be > 0
    assert out["cpu_s"] > 0 and math.isfinite(out["cpu_s"])
    assert out["ms_per_step"] is not None and math.isfinite(out["ms_per_step"])
    assert out["finite"] is True


# --------------------------------------------------------------------------- checkpoint
def test_checkpoint_resume_bit_identical(t14, tmp_path):
    """Resume after 2 of 4 items: resumed summaries are bit-identical to the
    checkpoint values; the final ledger is derived from all four summaries."""
    items = [_gemm_item(i) for i in range(4)]
    out_a = tmp_path / "partial"
    t14.run_retest(items[:2], out_a, threads=1, domains=1)
    partial = json.loads((out_a / "retest_result.json").read_text())
    first_two = [partial["item_summaries"][0], partial["item_summaries"][1]]

    out_b = tmp_path / "resumed"
    # seed the checkpoint with the first two completed items (simulates a kill)
    t14.save_checkpoint(out_b, items, {it["id"]: s for it, s in zip(items[:2], first_two)})
    result = t14.run_retest(items, out_b, threads=1, domains=1)

    assert result["resumed_from_checkpoint"] is True
    final = result["item_summaries"]
    assert len(final) == 4
    # resumed items are loaded from the checkpoint, not re-executed
    for a, b in zip(first_two, final[:2]):
        assert a == b, "resumed item summary must be bit-identical to the checkpoint"
    # ledger derived from all four summaries
    led = result["ledger"]
    assert led["t_serial_s"] == pytest.approx(sum(s["wall_s"] for s in final), rel=1e-12)
    assert led["busy_domain_s"] == pytest.approx(sum(s["cpu_s"] for s in final), rel=1e-12)
    for key in t14.LEDGER_KEYS:
        assert math.isfinite(led[key])


def test_checkpoint_item_list_mismatch_resets(t14, tmp_path):
    """A checkpoint from a different item list must not be reused."""
    items = [_gemm_item(i) for i in range(2)]
    other = [dict(_gemm_item(i, n=64), id="other_%d" % i) for i in range(2)]
    out = tmp_path / "mismatch"
    t14.save_checkpoint(out, other, {it["id"]: {"wall_s": 1.0, "cpu_s": 1.0} for it in other})
    result = t14.run_retest(items, out, threads=1, domains=1)
    assert result["resumed_from_checkpoint"] is False
    assert len(result["item_summaries"]) == 2


# --------------------------------------------------------------------------- structure
def test_no_node_pinning_in_source(t14):
    """The retest harness must not pin any node: no node-selection argument,
    no hostname/node-name lookup, and the submission form is bounded by affinity."""
    src = SCRIPT.read_text()
    assert "--node" not in src, "no node-selection argument allowed"
    for banned in ("socket.gethostname", "hostname()", "node_name", "NODE="):
        assert banned not in src, "node identity lookup not allowed: %s" % banned
    # cores are bounded by the job affinity (submission form <= whole-machine exclusive)
    assert "sched_getaffinity" in src


def test_output_schema_and_node_class(t14, tmp_path):
    """A fresh micro run must emit node_class and a finite three-column ledger."""
    items = [_gemm_item(0, n=128, iters=2), _gemm_item(1, n=128, iters=2)]
    out = tmp_path / "schema"
    result = t14.run_retest(items, out, threads=1, domains=1)
    assert result["node_class"] in ("fast", "slow")
    assert result["node_class_record"]["node_class"] == result["node_class"]
    # arch is recorded so the memory-only node_class label is self-describing
    assert isinstance(result["arch"], str) and len(result["arch"]) > 0
    for key in t14.LEDGER_KEYS:
        assert math.isfinite(result["ledger"][key])
    on_disk = json.loads((out / "retest_result.json").read_text())
    assert on_disk["schema"] == t14.SCHEMA
    assert on_disk["node_class"] == result["node_class"]
    assert on_disk["ledger"] == result["ledger"]
