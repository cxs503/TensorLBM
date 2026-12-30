"""T08 GEMM baseline reproducibility gate (verification debt, m36940).

Background (the debt this closes): ``benchmarks/baseline.json`` was de-mocked in
m36890 (the committed values are real measurements, see the sibling provenance
file).  The provenance declares the baseline as the *arithmetic mean of 4 runs*,
and the observed run-to-run coefficient of variation reaches 16%
(FP64_256x256x256).  The pre-existing ``TestLiveGate`` in
``tests/test_theme-siteadapt-1230-1745-01_t08_baseline_gate.py`` gates a *single*
run, which is noisier than the method that produced the baseline.  A single run
passing the gate is not the same statement as "the baseline is reproducible on
this instruction-set family".

This gate re-measures with the provenance method (4 runs, arithmetic mean per
label) and gates the *mean* against the committed baseline with the predeclared
40% tolerance.  It is fail-closed: a missing label, a non-finite throughput, a
non-positive baseline, or an empty baseline raises ``ValueError`` instead of
passing silently.  A mutation test injects a 50% drop and asserts the gate
catches it.

The gate never modifies the benchmark, the committed baseline, or any existing
test.  It only adds this file and the sibling evidence JSON
(``benchmarks/theme-siteadapt-1230-1811-50_t08_repro_evidence.json``), which is a
static snapshot of one 4-run re-measurement.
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
EVIDENCE = (
    ROOT
    / "benchmarks"
    / "theme-siteadapt-1230-1811-50_t08_repro_evidence.json"
)

# Predeclared gate tolerance (percent), identical to the m36890 gate.
TOLERANCE_PCT = 40.0
# The provenance method: 4 runs, arithmetic mean per label.
N_RUNS = 4


def _load_baseline() -> dict[str, float]:
    data = json.loads(BASELINE.read_text())
    return {row["label"]: float(row["throughput_gflops"]) for row in data}


def gate_mean(
    means: dict[str, float],
    baseline: dict[str, float],
    tolerance_pct: float = TOLERANCE_PCT,
) -> dict:
    """Gate per-label *mean* throughput against a baseline; fail-closed.

    ``means`` maps label -> mean throughput over the re-measurement runs.  A
    label is a REGRESSION only if its mean drops by more than ``tolerance_pct``
    below the committed baseline; improvements are not flagged.  Raises
    ``ValueError`` on malformed input (missing label, non-finite or
    non-positive throughput, non-finite or non-positive baseline, empty
    baseline) so a broken comparison can never pass silently.
    """
    if not baseline:
        raise ValueError("baseline is empty")
    if not means:
        raise ValueError("measured means are empty")
    regressions = []
    for label, current in means.items():
        if label not in baseline:
            raise ValueError(f"result label {label!r} is missing from the baseline")
        base = baseline[label]
        current = float(current)
        if not math.isfinite(current) or current <= 0.0:
            raise ValueError(
                f"non-finite or non-positive mean throughput for {label!r}: {current!r}"
            )
        if not math.isfinite(base) or base <= 0.0:
            raise ValueError(f"non-finite or non-positive baseline for {label!r}: {base!r}")
        pct = (current - base) / base * 100.0
        if pct < -tolerance_pct:
            regressions.append(
                {
                    "label": label,
                    "pct_change": round(pct, 2),
                    "mean": current,
                    "baseline": base,
                }
            )
    return {"regressions": regressions, "ok": not regressions}


def _remeasure(n_runs: int = N_RUNS) -> dict[str, float]:
    """Run the micro benchmark ``n_runs`` times; return per-label arithmetic means."""
    per_run: list[dict[str, float]] = []
    for _ in range(n_runs):
        results = bench.run_benchmarks()
        per_run.append({r["label"]: float(r["throughput_gflops"]) for r in results})
    labels = list(per_run[0].keys())
    means: dict[str, float] = {}
    for label in labels:
        vals = [run[label] for run in per_run]
        means[label] = sum(vals) / len(vals)
    return means


class TestEvidenceSnapshot:
    """The committed evidence JSON is a well-formed 4-run snapshot that passed."""

    def test_evidence_present_and_well_formed(self):
        assert EVIDENCE.exists(), "evidence JSON is missing"
        ev = json.loads(EVIDENCE.read_text())
        assert ev["task_key"] == "theme-siteadapt-1230-1811-50"
        assert ev["method"]["runs"] == N_RUNS
        assert ev["method"]["gate_tolerance_percent"] == TOLERANCE_PCT
        labels = ev["labels"]
        assert len(labels) == 7
        base = _load_baseline()
        for entry in labels:
            label = entry["label"]
            assert label in base, f"evidence label {label!r} not in baseline"
            runs = entry["runs_gflops"]
            assert len(runs) == N_RUNS, f"{label}: expected {N_RUNS} runs"
            for v in runs:
                assert math.isfinite(v) and v > 0.0, f"{label}: bad run value {v!r}"
            # The recorded mean must equal the arithmetic mean of the recorded runs.
            assert entry["mean_gflops"] == pytest.approx(sum(runs) / N_RUNS, abs=1e-3)
            # The recorded baseline must equal the committed baseline.
            assert entry["baseline_gflops"] == pytest.approx(base[label], rel=1e-9)
            # The recorded pct must be consistent with mean vs baseline.
            expected_pct = (entry["mean_gflops"] - base[label]) / base[label] * 100.0
            assert entry["pct_change"] == pytest.approx(expected_pct, abs=0.05)

    def test_evidence_verdict_is_pass_and_consistent(self):
        ev = json.loads(EVIDENCE.read_text())
        verdict = ev["verdict"]
        assert verdict["labels_total"] == 7
        assert verdict["labels_within_gate"] == 7
        assert verdict["gate_pass"] is True
        # Every recorded label must be within the gate.
        for entry in ev["labels"]:
            assert entry["within_gate"] is True
            assert entry["pct_change"] >= -TOLERANCE_PCT


class TestGateLogic:
    """Deterministic fail-closed behaviour of the mean gate (no benchmark run)."""

    def test_clean_mean_within_tolerance_passes(self):
        base = _load_baseline()
        means = dict(base)
        out = gate_mean(means, base)
        assert out["ok"] is True
        assert out["regressions"] == []

    def test_injected_50_percent_drop_is_caught(self):
        base = _load_baseline()
        means = {label: value * 0.5 for label, value in base.items()}
        out = gate_mean(means, base)
        assert out["ok"] is False
        assert len(out["regressions"]) == len(base)
        for reg in out["regressions"]:
            assert reg["pct_change"] == pytest.approx(-50.0, abs=0.5)

    def test_improvement_is_not_flagged(self):
        base = _load_baseline()
        means = {label: value * 1.5 for label, value in base.items()}
        out = gate_mean(means, base)
        assert out["ok"] is True
        assert out["regressions"] == []

    def test_drop_within_tolerance_passes(self):
        base = _load_baseline()
        means = {label: value * 0.8 for label, value in base.items()}
        out = gate_mean(means, base)
        assert out["ok"] is True

    def test_missing_label_fails_closed(self):
        base = _load_baseline()
        with pytest.raises(ValueError):
            gate_mean({"NOT_IN_BASELINE": 1.0}, base)

    def test_non_finite_mean_fails_closed(self):
        base = _load_baseline()
        label = next(iter(base))
        with pytest.raises(ValueError):
            gate_mean({label: float("nan")}, base)

    def test_non_positive_mean_fails_closed(self):
        base = _load_baseline()
        label = next(iter(base))
        with pytest.raises(ValueError):
            gate_mean({label: 0.0}, base)

    def test_empty_baseline_fails_closed(self):
        with pytest.raises(ValueError):
            gate_mean({"x": 1.0}, {})

    def test_empty_means_fails_closed(self):
        base = _load_baseline()
        with pytest.raises(ValueError):
            gate_mean({}, base)


class TestLiveReproducibilityGate:
    """Re-measure with the provenance method (4 runs, mean) and gate the mean.

    This is the CI reproducibility gate: it measures real GEMM throughput on the
    current hardware with the same method that produced the committed baseline,
    and fails if any label's *mean* regresses beyond the predeclared tolerance.
    """

    def test_mean_of_4_runs_does_not_regress(self):
        base = _load_baseline()
        means = _remeasure(N_RUNS)
        assert set(means.keys()) == set(base.keys())
        out = gate_mean(means, base)
        assert out["ok"] is True, (
            "GEMM throughput regression beyond "
            f"{TOLERANCE_PCT}% on the mean of {N_RUNS} runs: "
            f"{json.dumps(out['regressions'])}"
        )
