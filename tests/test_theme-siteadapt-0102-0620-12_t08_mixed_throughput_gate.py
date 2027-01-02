"""T08 increment regression gate: bf16:fp64 throughput ratio band.

Pre-declared band [0.7, 2.5] (sanity band, not a performance promise).

Rationale: absolute GFLOPS floors (see ``tests/test_t08_perf_regression.py``)
drift with machine and thread count and cannot see a *relative* regression of
the bf16 (mixed-precision GEMM) path against the fp64 path. The ratio is
machine-independent; the GEMM path throughput is the denominator of the
SUBOFF production wall-time ledger, so a ratio regression means production
wall-time becomes unpredictable.

The gate asserts, from the comparison table produced by
``benchmarks/theme-siteadapt-0102-0620-12_t08_mixed_throughput_table.py``:
  1. the comparison object exists with all required fields;
  2. both arms ran successfully (status == "ok", no error/skipped);
  3. both throughputs are positive;
  4. the bf16:fp64 ratio lies inside the pre-declared band.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BENCH = (
    REPO / "benchmarks" / "theme-siteadapt-0102-0620-12_t08_mixed_throughput_table.py"
)
OUT = REPO / "artifacts" / "theme-siteadapt-0102-0620-12_t08_mixed_throughput.json"

# Pre-declared gate band (must stay in sync with RATIO_BAND in the benchmark).
RATIO_BAND = (0.7, 2.5)


@pytest.fixture(scope="module")
def table() -> dict:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(BENCH),
        "--steps",
        "20",
        "--grid",
        "16",
        "--output",
        str(OUT),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        pytest.fail(f"comparison-table benchmark failed: {result.stderr[-2000:]}")
    return json.loads(OUT.read_text(encoding="utf-8"))


def test_comparison_table_present(table: dict) -> None:
    c = table.get("comparison")
    assert c is not None, "comparison object missing from table"
    for key in (
        "fp64_gflops",
        "bf16_gflops",
        "fp64_steps_per_sec",
        "bf16_steps_per_sec",
        "bf16_over_fp64_ratio",
    ):
        assert key in c, f"comparison.{key} missing"


def test_both_arms_ok(table: dict) -> None:
    assert table["arms"]["fp64"]["status"] == "ok", (
        f"fp64 arm not ok: {table['arms']['fp64']}"
    )
    assert table["arms"]["bf16"]["status"] == "ok", (
        f"bf16 arm not ok: {table['arms']['bf16']}"
    )


def test_positive_throughputs(table: dict) -> None:
    c = table["comparison"]
    assert c["fp64_gflops"] > 0.0, f"fp64 throughput not positive: {c['fp64_gflops']}"
    assert c["bf16_gflops"] > 0.0, f"bf16 throughput not positive: {c['bf16_gflops']}"


def test_ratio_in_predeclared_band(table: dict) -> None:
    ratio = table["comparison"]["bf16_over_fp64_ratio"]
    assert ratio is not None, "ratio is None (an arm failed)"
    assert RATIO_BAND[0] <= ratio <= RATIO_BAND[1], (
        f"bf16:fp64 throughput ratio {ratio:.4f} outside pre-declared band "
        f"{RATIO_BAND} — relative regression of the mixed-precision GEMM path"
    )


def test_gate_band_consistent(table: dict) -> None:
    """The table must carry the same pre-declared band the gate asserts."""
    band = tuple(table["gate"]["ratio_band"])
    assert band == RATIO_BAND, f"band drift: table {band} vs gate {RATIO_BAND}"
