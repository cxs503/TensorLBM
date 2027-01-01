"""Contract tests for the single-process SUBOFF AD CPU peak-RSS ledger.

Task: theme-adapp-0101-0140-07 (AD_APP T07 extension).

The production SUBOFF geometry-optimization path (``tensorlbm.suboff_ad``)
gains a *measured* peak-memory ledger on CPU: each arm (``checkpoint=False``
/ ``checkpoint=True``) plus a null baseline run in a fresh child process and
report ``VmHWM`` (peak RSS), wall time, drag loss and the geometry-parameter
gradient.  The ledger records the peak-RSS and wall ratios verbatim — the
measured direction (checkpoint uses *more* peak RSS on this path) is a
finding, not a pass/fail gate, so no ratio threshold is asserted here.
The asserted invariants are gradient/loss equivalence (fp64, ≤1e-12) and the
ledger schema.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "benchmarks" / "theme-adapp-0101-0140-07_suboff_ad_peak_memory.py"
LEDGER = REPO / "docs" / "theme-adapp-0101-0140-07" / "results.json"

spec = importlib.util.spec_from_file_location("suboff_ad_peak_memory", BENCHMARK)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

pytestmark = pytest.mark.unit


def _finite_positive(value: float | int) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def test_ledger_file_exists_and_schema() -> None:
    """The committed ledger (L=16, 48 steps) parses and carries the full schema."""
    assert LEDGER.is_file(), f"ledger missing: {LEDGER}"
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    assert ledger["schema"] == benchmark.SCHEMA
    cfg = ledger["config"]
    assert cfg["L"] == 16.0 and cfg["steps"] == 48 and cfg["dtype"] == "float64"
    arms = ledger["arms"]
    for name in ("baseline", "plain", "checkpoint"):
        arm = arms[name]
        assert _finite_positive(arm["vmhwm_kb"])
        if name != "baseline":
            assert _finite_positive(arm["wall_s"])
            assert math.isfinite(arm["loss"]) and math.isfinite(arm["grad"])
    checks = ledger["checks"]
    for key in (
        "loss_relative_error",
        "gradient_relative_error",
        "gradient_equivalent",
        "peak_rss_ratio_ckpt_over_plain",
        "wall_ratio_ckpt_over_plain",
    ):
        assert key in checks
    assert checks["gradient_equivalent"] is True
    assert checks["gradient_relative_error"] <= benchmark.GRADIENT_RTOL
    assert checks["loss_relative_error"] <= benchmark.GRADIENT_RTOL
    # the ratios are recorded verbatim (no threshold gate on the direction)
    assert _finite_positive(checks["peak_rss_ratio_ckpt_over_plain"])
    assert _finite_positive(checks["wall_ratio_ckpt_over_plain"])


def test_fresh_run_gradient_equivalence_and_ledger_fields() -> None:
    """A fresh small-case run (L=12, 24 steps) reproduces bit-identical
    loss/gradient across the checkpoint arms and yields a well-formed ledger."""
    ledger = benchmark.build_ledger(12.0, 24)
    checks = ledger["checks"]
    assert checks["gradient_relative_error"] <= benchmark.GRADIENT_RTOL
    assert checks["loss_relative_error"] <= benchmark.GRADIENT_RTOL
    assert checks["gradient_equivalent"] is True
    plain = ledger["arms"]["plain"]
    checkpoint = ledger["arms"]["checkpoint"]
    # bit-identical values (fp64, same arithmetic order)
    assert plain["loss"] == checkpoint["loss"]
    assert plain["grad"] == checkpoint["grad"]
    for arm in ledger["arms"].values():
        assert _finite_positive(arm["vmhwm_kb"])
    assert _finite_positive(checks["peak_rss_ratio_ckpt_over_plain"])
    assert _finite_positive(checks["wall_ratio_ckpt_over_plain"])


def test_committed_ledger_finding_is_recorded() -> None:
    """The committed L=16/48-step ledger records the measured direction:
    on this single-process CPU path checkpoint=True uses *more* peak RSS
    (ratio > 1) and *more* wall time (ratio > 1).  This is the finding the
    ledger exists to document; asserting it keeps the record honest."""
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    checks = ledger["checks"]
    assert checks["peak_rss_ratio_ckpt_over_plain"] > 1.0
    assert checks["wall_ratio_ckpt_over_plain"] > 1.0
    # and the gradient/loss remain bit-identical across the arms
    assert checks["gradient_relative_error"] == 0.0
    assert checks["loss_relative_error"] == 0.0
