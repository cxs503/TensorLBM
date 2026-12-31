#!/usr/bin/env python3
"""Audit tests for the merged 3-scope VJP wrapper benchmark.

These tests pin the findings of the independent audit implemented in
``tools/theme-adapp-1231-1434-94_vjp_bench_audit.py`` against the merged
benchmark (``examples/theme-adapp-1230-1509-39_vjp_bench.py``) and its gate
(``tests/test_theme-adapp-1230-1509-39_vjp_bench.py``).

They are deliberately written against *properties* rather than against the
exact numbers of one machine: every assertion below is either static, exact
(gradient equality, autocast divergence) or a pure-logic property of the
merged gate.  Wall-clock ratios are never asserted here; they live in the
archived result JSON, which is re-derived from its own raw blocks.

If a future change repairs the audited defects (the gate threshold, the
protocol, the autocast semantics of the ``minimal`` scope), these tests are
expected to fail and must be updated together with the audit report.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "tools" / "theme-adapp-1231-1434-94_vjp_bench_audit.py"
RESULTS_PATH = ROOT / "docs" / "theme-adapp-1231-1434-94" / "results.json"
RESULTS_DEFAULT_THREADS = (
    ROOT / "docs" / "theme-adapp-1231-1434-94" / "results_threads_default.json"
)


def _load_audit():
    spec = importlib.util.spec_from_file_location("vjp_bench_audit", AUDIT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit = _load_audit()


@pytest.fixture(scope="module")
def bench():
    return audit.load_bench()


@pytest.fixture(scope="module")
def tensors():
    return audit.make_tensors()


@pytest.fixture(scope="module")
def scopes(bench):
    return audit.scope_table(bench)


# --------------------------------------------------------------------------- #
# 1. Static contract of the audited benchmark
# --------------------------------------------------------------------------- #

class TestBenchmarkContract:
    def test_benchmark_does_not_time_the_shipped_library(self, bench):
        """The benchmark times three local stand-ins, not the library wrapper."""
        static = audit.static_checks(bench)
        assert static["bench_imports_library"] is False
        assert static["bench_scope2_is_local_reimplementation"] is True

    def test_protocol_does_not_match_its_documentation(self, bench):
        """The module docstring promises a rotating order; the code has none."""
        static = audit.static_checks(bench)
        assert static["bench_docstring_claims_rotating_order"] is True
        assert static["run_benchmark_uses_random_order"] is False
        assert static["run_benchmark_has_warmup"] is False
        assert static["run_benchmark_has_repetitions"] is False
        assert static["bench_imports_statistics_but_unused"] is True

    def test_library_and_bench_scopes_differ_structurally(self, bench):
        """The shipped wrapper precomputes the cast in forward; the audited
        scopes recast the constant matrix inside every backward call."""
        static = audit.static_checks(bench)
        assert static["library_forward_precomputes_transpose"] is True
        assert static["bench_scopes_recast_left_matrix_in_backward"] >= 2


# --------------------------------------------------------------------------- #
# 2. The merged performance gate
# --------------------------------------------------------------------------- #

class TestMergedGate:
    def test_gate_threshold_is_not_the_preregistered_claim(self, bench):
        static = audit.static_checks(bench)
        assert static["gate_states_relaxed_from_claim"] is True
        assert static["gate_asserted_threshold"] < audit.CLAIM_RATIO

    def test_gate_docstring_contradicts_the_assertion(self, bench):
        static = audit.static_checks(bench)
        assert static["gate_threshold_matches_docstring"] is False
        assert len(static["gate_docstring_ratios"]) >= 3

    def test_gate_accepts_no_speedup_and_small_regressions(self, bench):
        static = audit.static_checks(bench)
        threshold = static["gate_asserted_threshold"]
        assert static["gate_accepts_no_speedup"] is True
        assert static["gate_accepts_regression_up_to_pct"] > 0.0
        # Pure logic: a scope that is 4 % slower than its baseline still passes.
        assert audit.gate_pass_rates([0.96], threshold) == 1.0
        # ... while a scope that is clearly faster than the claim passes too,
        # so the gate cannot distinguish "no effect" from "claimed effect".
        assert audit.gate_pass_rates([audit.CLAIM_RATIO], threshold) == 1.0


# --------------------------------------------------------------------------- #
# 3. Numerical contract of the audited scopes
# --------------------------------------------------------------------------- #

class TestGradientContract:
    def test_four_scopes_agree_on_the_state_gradient(self, scopes, tensors):
        a, x, probe = tensors
        equiv, _ref = audit.gradient_equivalence(scopes, a, x, probe)
        assert equiv["all_within_tolerance"] is True
        for name, row in equiv["scopes"].items():
            assert row["max_rel_diff"] <= audit.EQUIV_TOL, name
            assert row["bitwise_equal"] is True, name

    def test_minimal_scope_degrades_inside_an_autocast_region(self, scopes,
                                                             tensors):
        """The ``minimal`` scope drops the autocast guard, so its state VJP is
        silently evaluated in the autocast dtype instead of FP32."""
        a, x, probe = tensors
        _equiv, ref = audit.gradient_equivalence(scopes, a, x, probe)
        probe_out = audit.autocast_probe(scopes, a, x, probe, ref)
        assert probe_out["autocast_enabled_inside_region"] is True
        assert probe_out["divergent_scopes"] == ["minimal"]
        minimal = probe_out["scopes"]["minimal"]
        assert minimal["max_rel_diff_vs_no_autocast"] > 1e-3
        for name in ("legacy", "optimized", "library"):
            row = probe_out["scopes"][name]
            assert row["max_rel_diff_vs_no_autocast"] <= audit.AUTOCAST_TOL
            assert row["forward_dtype"] == "torch.float64"


# --------------------------------------------------------------------------- #
# 3b. Dispatch condition and shape robustness of the audited scopes
# --------------------------------------------------------------------------- #

class TestDispatchAndShapes:
    def test_standin_dispatch_condition_differs_from_library(self):
        """The stand-ins test ``a.shape[1] <= 4``; the shipped wrapper tests
        ``a_t.shape[1] <= 4``, i.e. the number of rows of ``a``."""
        moment_like = (4, 29)
        narrow = (19, 4)
        assert audit.dispatch_branch("library", moment_like) == "linear"
        assert audit.dispatch_branch("legacy", moment_like) == "mm"
        assert audit.dispatch_branch("optimized", moment_like) == "mm"
        assert audit.dispatch_branch("library", narrow) == "mm"
        assert audit.dispatch_branch("legacy", narrow) == "linear"
        assert audit.dispatch_branch("optimized", narrow) == "linear"
        assert audit.dispatch_branch("minimal", narrow) == "mm"

    def test_standins_fail_on_a_narrow_left_matrix(self, bench):
        """A legal constant left matrix with four columns makes the audited
        stand-ins raise in the backward pass; the shipped wrapper does not."""
        scopes = audit.scope_table(bench)
        a, x, probe = audit.shape_case_tensors((19, 4), 64)
        out = audit.functional_probe(scopes, a, x, probe)
        assert out["scopes"]["legacy"]["ok"] is False
        assert out["scopes"]["optimized"]["ok"] is False
        assert out["scopes"]["legacy"]["error_type"] == "RuntimeError"
        assert out["scopes"]["minimal"]["ok"] is True
        assert out["scopes"]["library"]["ok"] is True
        assert out["scopes"]["library"]["bitwise_equal_to_reference"] is True

    def test_moment_like_shape_keeps_gradients_bitwise_equal(self, bench):
        scopes = audit.scope_table(bench)
        a, x, probe = audit.shape_case_tensors((4, 29), 64)
        out = audit.functional_probe(scopes, a, x, probe)
        assert all(row["ok"] for row in out["scopes"].values())
        assert all(row["bitwise_equal_to_reference"]
                   for row in out["scopes"].values())


# --------------------------------------------------------------------------- #
# 4. The audit's own decision rule and harness
# --------------------------------------------------------------------------- #

class TestAuditHarness:
    def test_decision_rule_boundaries(self):
        assert audit.claim_verdict_from_ci(1.2, 1.4) == "supported"
        assert audit.claim_verdict_from_ci(1.0, 1.05) == "refuted"
        assert audit.claim_verdict_from_ci(1.05, 1.15) == "inconclusive"
        assert audit.claim_verdict_from_ci(1.1, 1.2) == "supported"
        assert audit.claim_verdict_from_ci(1.0, 1.1) == "inconclusive"

    def test_end_to_end_run_is_self_consistent(self):
        result = audit.run_audit(blocks=3, inner=5, warmup=10, repeat=2,
                                 n_boot=200, threads=1)
        for key in ("static_checks", "gradient_equivalence", "autocast_probe",
                    "timing", "merged_protocol_repeat", "gate_audit",
                    "claim_verdict", "audited_artifacts", "design", "env"):
            assert key in result
        blocks = result["timing"]["blocks"]
        ratios = [b["optimized"]["backward_us"] / b["minimal"]["backward_us"]
                  for b in blocks]
        reported = result["timing"]["minimal_vs_optimized_backward"]
        assert reported["median"] == pytest.approx(statistics.median(ratios),
                                                   rel=1e-12)
        lo, hi = reported["median_ci95"]
        assert result["claim_verdict"]["verdict"] == audit.claim_verdict_from_ci(
            lo, hi
        )
        assert result["gradient_equivalence"]["all_within_tolerance"] is True


# --------------------------------------------------------------------------- #
# 5. Archived evidence must be re-derivable from its own raw blocks
# --------------------------------------------------------------------------- #

def _check_archived(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    blocks = data["timing"]["blocks"]
    ratios = [b["optimized"]["backward_us"] / b["minimal"]["backward_us"]
              for b in blocks]
    reported = data["timing"]["minimal_vs_optimized_backward"]
    assert reported["median"] == pytest.approx(statistics.median(ratios),
                                               rel=1e-12)
    assert reported["n_blocks"] == len(blocks)
    for name, row in data["timing"]["per_scope_median_backward_us"].items():
        vals = [b[name]["backward_us"] for b in blocks]
        assert row["median_us"] == pytest.approx(statistics.median(vals),
                                                 rel=1e-12)
    lo, hi = reported["median_ci95"]
    assert data["claim_verdict"]["verdict"] == audit.claim_verdict_from_ci(lo, hi)
    assert data["autocast_probe"]["divergent_scopes"] == ["minimal"]

    sweep = {c["name"]: c for c in data["shape_sweep"]}
    assert set(sweep) == {c["name"] for c in audit.SHAPE_CASES}
    narrow = sweep["narrow_19x4"]
    failed = [n for n, v in narrow["functional"]["scopes"].items() if not v["ok"]]
    assert failed == ["legacy", "optimized"]
    assert narrow["dispatch_branch"]["library"] == "mm"
    assert narrow["dispatch_branch"]["legacy"] == "linear"
    moment = sweep["moment_like_4x29"]
    assert moment["dispatch_branch"]["library"] == "linear"
    assert moment["dispatch_branch"]["legacy"] == "mm"
    big = sweep["audited_19x29_n4096"]
    claim_big = big["claim_ratio_optimized_over_minimal"]
    big_ratios = [b["optimized"]["backward_us"] / b["minimal"]["backward_us"]
                  for b in big["raw_blocks"]]
    assert claim_big["median"] == pytest.approx(statistics.median(big_ratios),
                                                rel=1e-12)
    for name, row in big["backward_median_us"].items():
        vals = [b[name]["backward_us"] for b in big["raw_blocks"]]
        assert row["median_us"] == pytest.approx(statistics.median(vals),
                                                 rel=1e-12)
    return data


class TestArchivedEvidence:
    def test_primary_results_are_reproducible_from_raw_blocks(self):
        if not RESULTS_PATH.exists():
            pytest.skip("archived audit result not present")
        data = _check_archived(RESULTS_PATH)
        assert data["claim_verdict"]["verdict"] == "refuted"
        assert data["gate_audit"]["asserted_threshold"] < audit.CLAIM_RATIO

    def test_default_thread_results_are_reproducible_from_raw_blocks(self):
        if not RESULTS_DEFAULT_THREADS.exists():
            pytest.skip("archived audit result not present")
        data = _check_archived(RESULTS_DEFAULT_THREADS)
        assert data["claim_verdict"]["verdict"] == "refuted"
