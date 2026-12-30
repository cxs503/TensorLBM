"""Fail-closed witness gate for the T08 witness-hardened GEMM microbenchmark.

Background (the debt this closes): the active T08 microbenchmark
(``benchmarks/lbm_micro_gemm_bench.py``) times 100 iterations of
``torch.matmul(A, B)`` with the *same* ``A``/``B`` and discards the output.
That timing is vulnerable to the stop-write / cache false-performance trap
that has been fixed three times in this repository: a no-op GEMM (one that
returns a cached constant or zero regardless of its inputs) still reports a
high throughput, because nothing checks that the output was produced from the
inputs.  The committed ``benchmarks/baseline.json`` was measured with that
unwitnessed method.

This gate:

* **proves the defect** -- monkeypatches ``torch.matmul`` to a no-op constant
  and to a stop-write zero and asserts the *old* ``benchmark_gemm`` accepts
  both (reports a positive throughput, no witness field) while the *new*
  ``witnessed_gemm`` rejects both (``witness_ok`` is False);
* **proves the fix** -- a control (the real ``torch.matmul``) passes the new
  witness;
* **gates the witnessed baseline** -- a fresh witnessed run is compared against
  the committed witnessed baseline with the predeclared 40% tolerance
  (fail-closed on a missing label, a non-finite throughput, a non-positive
  baseline, or an empty baseline);
* **mutation test** -- injects a 50% throughput drop and asserts the gate
  catches it.

The gate never modifies the active benchmark, the committed baselines, or any
existing test.  It only adds this file.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "benchmarks", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lbm_micro_gemm_bench as old_bench  # noqa: E402

_WITNESS_BENCH = (
    ROOT / "benchmarks" / "theme-siteadapt-1230-1858-78_t08_witness_micro.py"
)
_spec = importlib.util.spec_from_file_location("t08_witness_micro", _WITNESS_BENCH)
witness_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(witness_bench)

BASELINE = (
    ROOT / "benchmarks" / "theme-siteadapt-1230-1858-78_t08_witness_baseline.json"
)
PROVENANCE = (
    ROOT
    / "benchmarks"
    / "theme-siteadapt-1230-1858-78_t08_witness_provenance.json"
)

# Predeclared gate tolerance (percent), identical to the pre-existing T08
# baseline-gate tolerance.
TOLERANCE_PCT = 40.0
N_LABELS = 7


def _load_baseline() -> dict[str, float]:
    data = json.loads(BASELINE.read_text())
    return {row["label"]: float(row["throughput_gflops"]) for row in data}


def gate(
    results: list[dict],
    baseline: dict[str, float],
    tolerance_pct: float = TOLERANCE_PCT,
) -> dict:
    """Compare a measured result set against the witnessed baseline; fail-closed.

    Returns ``{"regressions": [...], "ok": bool}``.  Raises ``ValueError`` on
    malformed input (missing label, non-finite throughput, non-positive
    baseline, empty baseline) so a broken comparison can never pass silently.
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
            raise ValueError(
                f"non-finite or non-positive throughput for {label!r}: {current!r}"
            )
        if not math.isfinite(base) or base <= 0.0:
            raise ValueError(
                f"non-finite or non-positive baseline for {label!r}: {base!r}"
            )
        pct = (current - base) / base * 100.0
        if pct < -tolerance_pct:
            regressions.append(
                {
                    "label": label,
                    "pct_change": round(pct, 2),
                    "current": current,
                    "baseline": base,
                }
            )
    return {"regressions": regressions, "ok": not regressions}


class TestBaselineIsReal:
    def test_baseline_has_seven_positive_finite_entries(self):
        base = _load_baseline()
        assert len(base) == N_LABELS
        for label, value in base.items():
            assert math.isfinite(value) and value > 0.0, label

    def test_provenance_present_and_consistent(self):
        assert PROVENANCE.exists(), "provenance file is missing"
        prov = json.loads(PROVENANCE.read_text())
        assert (
            prov["baseline_file"]
            == "benchmarks/theme-siteadapt-1230-1858-78_t08_witness_baseline.json"
        )
        assert prov["gate_tolerance_percent"] == TOLERANCE_PCT
        base = _load_baseline()
        for label in prov["observed_run_to_run_cv_percent"]:
            assert label in base, f"provenance label {label!r} not in baseline"
        # Every provenance CV must be finite and non-negative.
        for label, cv in prov["observed_run_to_run_cv_percent"].items():
            assert math.isfinite(cv) and cv >= 0.0, label


class TestDefectProof:
    """The old unwitnessed timing accepts no-op / stop-write false performance;
    the new witnessed timing rejects it."""

    _REAL_MATMUL = staticmethod(torch.matmul)

    @staticmethod
    def _old_accepts(fake) -> bool:
        """The old benchmark 'accepts' a fault if it reports a positive
        throughput with no witness field (the false-acceptance signature)."""
        real = torch.matmul
        torch.matmul = fake
        try:
            row = old_bench.benchmark_gemm(64, 64, 64, torch.float64, "probe")
        finally:
            torch.matmul = real
        return (
            row["throughput_gflops"] > 0.0
            and "witness_ok" not in row
        )

    @staticmethod
    def _new_rejects(fake) -> bool:
        real = torch.matmul
        torch.matmul = fake
        try:
            row = witness_bench.witnessed_gemm(
                64, 64, 64, torch.float64, "probe",
                target_s=0.05, min_iterations=10, max_iterations=50,
            )
        finally:
            torch.matmul = real
        return (not row["witness_ok"]) and row["witness_norm_ok"] is False

    def test_no_op_constant_old_accepts_new_rejects(self):
        const = torch.ones(64, 64, dtype=torch.float64)
        assert self._old_accepts(lambda A, B: const)
        assert self._new_rejects(lambda A, B: const)

    def test_stop_write_zero_old_accepts_new_rejects(self):
        zero = torch.zeros(64, 64, dtype=torch.float64)
        assert self._old_accepts(lambda A, B: zero)
        assert self._new_rejects(lambda A, B: zero)

    def test_control_real_matmul_passes_new_witness(self):
        row = witness_bench.witnessed_gemm(
            64, 64, 64, torch.float64, "control",
            target_s=0.05, min_iterations=10, max_iterations=50,
        )
        assert row["witness_ok"] is True
        assert row["witness_norm_ok"] is True


class TestGateLogic:
    def test_clean_result_within_tolerance_passes(self):
        base = _load_baseline()
        results = [{"label": l, "throughput_gflops": v} for l, v in base.items()]
        out = gate(results, base)
        assert out["ok"] is True
        assert out["regressions"] == []

    def test_injected_50_percent_drop_is_caught(self):
        base = _load_baseline()
        results = [
            {"label": l, "throughput_gflops": v * 0.5} for l, v in base.items()
        ]
        out = gate(results, base)
        assert out["ok"] is False
        assert len(out["regressions"]) == len(base)
        for reg in out["regressions"]:
            assert reg["pct_change"] == pytest.approx(-50.0, abs=0.5)

    def test_small_drop_within_tolerance_passes(self):
        base = _load_baseline()
        results = [
            {"label": l, "throughput_gflops": v * 0.8} for l, v in base.items()
        ]
        out = gate(results, base)
        assert out["ok"] is True

    def test_missing_label_fails_closed(self):
        base = _load_baseline()
        with pytest.raises(ValueError):
            gate([{"label": "NOT_IN_BASELINE", "throughput_gflops": 1.0}], base)

    def test_non_finite_throughput_fails_closed(self):
        base = _load_baseline()
        label = next(iter(base))
        with pytest.raises(ValueError):
            gate([{"label": label, "throughput_gflops": float("nan")}], base)

    def test_empty_baseline_fails_closed(self):
        with pytest.raises(ValueError):
            gate([{"label": "x", "throughput_gflops": 1.0}], {})


class TestLiveGate:
    """Run the real witnessed benchmark and gate it against the committed
    witnessed baseline.  This is the CI regression gate: it measures real
    witnessed GEMM throughput on the current hardware and fails if any label
    regresses beyond the predeclared tolerance or if the witness fails."""

    def test_measured_witnessed_throughput_does_not_regress(self):
        base = _load_baseline()
        rows = witness_bench.run_benchmarks(
            seed=witness_bench.DEFAULT_SEED, target_s=0.2, runs=1
        )
        assert len(rows) == len(base)
        # The witness must hold on every measured row.
        for row in rows:
            assert row["witness_ok"] is True, (
                f"witness failed on {row['label']}: "
                f"timed_norm={row['timed_norm']} ref_norm={row['ref_norm']}"
            )
        out = gate(rows, base)
        assert out["ok"] is True, (
            "witnessed GEMM throughput regression beyond "
            f"{TOLERANCE_PCT}%: {json.dumps(out['regressions'])}"
        )
