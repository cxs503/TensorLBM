"""Fail-closed regression gate for the T08 GEMM micro-benchmark baseline.

Background (defect fixed by this task): ``benchmarks/baseline.json`` shipped with
placeholder throughput values (round numbers that do not reflect real hardware
scaling, e.g. FP64_128x128x128 = 20.0 GFLOPS versus a measured ~2.0).  A
regression table that compares real runs against placeholder data is meaningless
and violates the no-mock evidence rule.  This task replaces the placeholder with
real measured values (see the sibling provenance file) and adds this gate so a
future GEMM dispatch regression is caught in CI.

Design (fail-closed):

* the gate compares a *measured* result set against the committed baseline using a
  predeclared tolerance (40%); a label whose throughput drops by more than the
  tolerance is a REGRESSION and the gate fails;
* the tolerance is about 2.5x the worst observed run-to-run coefficient of
  variation (16%), so a clean run on the same hardware class passes while a real
  GEMM dispatch regression (typically a 2-10x slowdown) is caught;
* the gate is fail-closed on malformed input: a missing baseline, a missing label,
  or a non-finite throughput aborts with a clear error rather than passing silently;
* a mutation test injects a 50% throughput drop and asserts the gate catches it.

The gate uses its own comparison logic (not ``lbm_micro_gemm_bench.compare_with_baseline``,
whose 5% threshold is tuned for the synthetic unit-test case and is far tighter than
real hardware noise).  It never modifies the benchmark or its existing tests.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "benchmarks", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lbm_micro_gemm_bench as bench  # noqa: E402

BASELINE = ROOT / "benchmarks" / "baseline.json"
PROVENANCE = (
    ROOT / "benchmarks" / "theme-siteadapt-1230-1745-01_baseline_provenance.json"
)

# Predeclared gate tolerance (percent).  See the provenance file for the rationale.
TOLERANCE_PCT = 40.0

# The placeholder values that shipped with the original micro-benchmark commit.
_PLACEHOLDER_VALUES = {10.0, 20.0, 30.0, 15.0, 25.0, 12.0, 22.0}


def _load_baseline() -> dict[str, float]:
    data = json.loads(BASELINE.read_text())
    return {row["label"]: float(row["throughput_gflops"]) for row in data}


def gate(results: list[dict], baseline: dict[str, float], tolerance_pct: float = TOLERANCE_PCT) -> dict:
    """Compare a measured result set against a baseline; fail-closed on any problem.

    Returns ``{"regressions": [...], "ok": bool}``.  Raises ``ValueError`` on
    malformed input (missing label, non-finite throughput, non-positive baseline)
    so a broken comparison can never pass silently.
    """
    if not baseline:
        raise ValueError("baseline is empty")
    regressions = []
    for r in results:
        label = r["label"]
        current = float(r["throughput_gflops"])
        if label not in baseline:
            raise ValueError(f"result label {label!r} is missing from the baseline")
        base = baseline[label]
        if not math.isfinite(current) or current <= 0.0:
            raise ValueError(f"non-finite or non-positive throughput for {label!r}: {current!r}")
        if not math.isfinite(base) or base <= 0.0:
            raise ValueError(f"non-finite or non-positive baseline for {label!r}: {base!r}")
        pct = (current - base) / base * 100.0
        if pct < -tolerance_pct:
            regressions.append({"label": label, "pct_change": round(pct, 2), "current": current, "baseline": base})
    return {"regressions": regressions, "ok": not regressions}


class TestBaselineIsReal:
    def test_baseline_has_seven_positive_finite_entries(self):
        base = _load_baseline()
        assert len(base) == 7
        for label, value in base.items():
            assert math.isfinite(value) and value > 0.0, label

    def test_baseline_is_not_the_placeholder_set(self):
        base = _load_baseline()
        values = set(round(v, 1) for v in base.values())
        # None of the committed values may be one of the original placeholder numbers.
        assert values.isdisjoint(_PLACEHOLDER_VALUES), (
            f"baseline still contains placeholder values: {sorted(values & _PLACEHOLDER_VALUES)}"
        )

    def test_provenance_file_present_and_consistent(self):
        assert PROVENANCE.exists(), "provenance file is missing"
        prov = json.loads(PROVENANCE.read_text())
        assert prov["baseline_file"] == "benchmarks/baseline.json"
        assert prov["gate_tolerance_percent"] == TOLERANCE_PCT
        base = _load_baseline()
        # Every provenance CV entry must correspond to a real baseline label.
        for label in prov["observed_run_to_run_cv_percent"]:
            assert label in base, f"provenance label {label!r} not in baseline"


class TestGateLogic:
    def test_clean_result_within_tolerance_passes(self):
        base = _load_baseline()
        results = [{"label": l, "throughput_gflops": v} for l, v in base.items()]
        out = gate(results, base)
        assert out["ok"] is True
        assert out["regressions"] == []

    def test_injected_50_percent_drop_is_caught(self):
        base = _load_baseline()
        # Mutate: every label drops by 50% (well beyond the 40% tolerance).
        results = [{"label": l, "throughput_gflops": v * 0.5} for l, v in base.items()]
        out = gate(results, base)
        assert out["ok"] is False
        assert len(out["regressions"]) == len(base)
        for reg in out["regressions"]:
            assert reg["pct_change"] == pytest.approx(-50.0, abs=0.5)

    def test_small_drop_within_tolerance_passes(self):
        base = _load_baseline()
        # A 20% drop is within the 40% tolerance (noise), so it must NOT be flagged.
        results = [{"label": l, "throughput_gflops": v * 0.8} for l, v in base.items()]
        out = gate(results, base)
        assert out["ok"] is True

    def test_missing_label_fails_closed(self):
        base = _load_baseline()
        results = [{"label": "NOT_IN_BASELINE", "throughput_gflops": 1.0}]
        with pytest.raises(ValueError):
            gate(results, base)

    def test_non_finite_throughput_fails_closed(self):
        base = _load_baseline()
        label = next(iter(base))
        results = [{"label": label, "throughput_gflops": float("nan")}]
        with pytest.raises(ValueError):
            gate(results, base)

    def test_empty_baseline_fails_closed(self):
        with pytest.raises(ValueError):
            gate([{"label": "x", "throughput_gflops": 1.0}], {})


class TestLiveGate:
    """Run the real benchmark and gate it against the committed baseline.

    This is the CI regression gate: it measures real GEMM throughput on the current
    hardware and fails if any label regresses beyond the predeclared tolerance.
    """

    def test_measured_throughput_does_not_regress(self):
        base = _load_baseline()
        results = bench.run_benchmarks()
        assert len(results) == len(base)
        out = gate(results, base)
        assert out["ok"] is True, (
            "GEMM throughput regression beyond "
            f"{TOLERANCE_PCT}%: {json.dumps(out['regressions'])}"
        )
