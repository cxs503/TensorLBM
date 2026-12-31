"""T08 verification debt: pin the original micro-benchmark FLOP constant.

``benchmarks/t08_perf_regression_micro.py`` (merged as the CI-friendly T08
micro) shipped the historical per-cell FLOP constant ``1834 * 2 = 3668``
while the corrected benchmark
``benchmarks/theme-siteadapt-1231-0441-13_t08_corrected_micro.py`` (merged
with its independent verification script) uses ``1261`` FLOP/cell for the
packed-form D3Q19 BGK collision (P is 4x19, M is 19x29, not 29x29; the
historical value also double-counted the FMA factor).  The historical
constant overestimates throughput by ``3668 / 1261 ~= 2.91x``.

This test machine-pins the two files against each other so the constant
cannot drift again:

1. import-level parity: ``FLOP_PER_CELL`` (original) ==
   ``FLOP_PER_CELL_PACKED`` (corrected) == 1261;
2. a real container run of the original micro reports
   ``flop_per_cell == 1261`` and a positive, finite throughput that is
   exactly reproducible from the same reported elapsed time;
3. from the *same* reported elapsed time, the old-style (3668 FLOP/cell)
   throughput is exactly ``3668 / 1261`` times the reported one, i.e. the
   reported number is the corrected-accounting number, not the historical
   one;
4. a real container run of the corrected benchmark reports the same
   ``flop_per_cell == 1261`` (cross-file parity through execution, not just
   import).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = REPO_ROOT / "benchmarks" / "t08_perf_regression_micro.py"
CORRECTED = (
    REPO_ROOT / "benchmarks" / "theme-siteadapt-1231-0441-13_t08_corrected_micro.py"
)

# Historical (wrong) per-cell FLOP count: 1834 * 2, from the 29 x 29
# moment-matrix assumption plus a double-counted FMA factor.  Kept here only
# to quantify the overestimate.
HISTORICAL_FLOP_PER_CELL = 1834 * 2
CORRECTED_FLOP_PER_CELL = 1261


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def original():
    return _load("t08_perf_regression_micro_under_test", ORIGINAL)


@pytest.fixture(scope="module")
def corrected():
    return _load("t08_corrected_micro_under_test", CORRECTED)


def test_constant_parity_between_original_and_corrected(original, corrected):
    assert original.FLOP_PER_CELL == CORRECTED_FLOP_PER_CELL
    assert corrected.FLOP_PER_CELL_PACKED == CORRECTED_FLOP_PER_CELL
    assert original.FLOP_PER_CELL == corrected.FLOP_PER_CELL_PACKED


def test_original_run_reports_corrected_accounting(original):
    # Small container-scale run: 8^3 cells, 20 steps (micro smoke, not a
    # performance measurement).
    result = original.run_benchmark(steps=20, grid_size=8, device="cpu")
    assert result["flop_per_cell"] == CORRECTED_FLOP_PER_CELL
    assert result["grid_size"] == 8
    assert result["steps"] == 20
    assert result["elapsed_s"] > 0.0
    assert math.isfinite(result["throughput_gflops"])
    assert result["throughput_gflops"] > 0.0
    # The reported throughput must be the corrected-accounting number:
    # recompute from the same reported elapsed time.
    n_cells = result["grid_size"] ** 3
    expected = (
        n_cells * CORRECTED_FLOP_PER_CELL * result["steps"] / result["elapsed_s"] / 1e9
    )
    assert math.isclose(
        result["throughput_gflops"], expected, rel_tol=1e-12, abs_tol=0.0
    )


def test_old_style_throughput_is_exactly_2_91x_higher(original):
    result = original.run_benchmark(steps=20, grid_size=8, device="cpu")
    n_cells = result["grid_size"] ** 3
    old_style = (
        n_cells * HISTORICAL_FLOP_PER_CELL * result["steps"] / result["elapsed_s"] / 1e9
    )
    ratio = old_style / result["throughput_gflops"]
    expected_ratio = HISTORICAL_FLOP_PER_CELL / CORRECTED_FLOP_PER_CELL
    assert math.isclose(ratio, expected_ratio, rel_tol=1e-12)
    # The historical constant overestimates by ~2.91x; guard the magnitude so
    # a future "fix" cannot silently re-introduce any other wrong constant.
    assert 2.5 < expected_ratio < 3.5


def test_corrected_run_reports_same_constant(corrected):
    # Cross-file parity through execution: the corrected benchmark must
    # report the same per-cell FLOP constant from a real container run.
    result = corrected.run_benchmark(steps=20, grid_size=8, device="cpu")
    assert result["flop_per_cell"] == CORRECTED_FLOP_PER_CELL
    assert result["theoretical"] is True
    assert result["steps_per_sec"] > 0.0
    assert math.isfinite(result["theoretical_throughput_gflops"])
