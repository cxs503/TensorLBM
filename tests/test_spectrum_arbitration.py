"""Tests for spectrum arbitration gate.

Covers:
    - Arbiter evaluation (two-route verification)
    - Mutation testing (M1-M4, 4/4 detection)
    - Envelope sweep (Fn × resolution)
    - Credible Fn upper bound
    - Negative results registry
"""

from __future__ import annotations  # noqa: I001 -- preserve the merged m34337 import block

import math  # noqa: I001 -- preserve the merged m34337 import block
import tempfile
from pathlib import Path

import numpy as np  # noqa: F401 -- preserve the merged m34337 import surface
import pytest  # noqa: F401 -- preserve the merged m34337 import surface

from tensorlbm.spectrum_arbitration import (
    SpectrumArbiter,
    SpectrumMutation,  # noqa: F401 -- preserve the merged m34337 import surface
    SweepConfig,
    SweepResult,
    make_mutation_m1,
    make_mutation_m2,
    make_mutation_m3,
    make_mutation_m4,
    run_mutation_tests,
    run_envelope_sweep,
    credible_fn_upper_bound,
    NEGATIVE_RESULTS,
)
from tensorlbm.wave_wake_michell import WIGLEY_STANDARD, WIGLEY_III  # noqa: F401


# ---------------------------------------------------------------------------
# Arbiter evaluation
# ---------------------------------------------------------------------------


class TestSpectrumArbiter:
    def test_arbiter_evaluate(self):
        """Basic arbiter evaluation."""
        arbiter = SpectrumArbiter(
            hull=WIGLEY_STANDARD,
            fn=0.25,
            n_x=81,
            n_z=33,
            n_theta=300,
        )
        result = arbiter.evaluate()

        assert "cw_spectrum" in result
        assert "cw_sampling" in result
        assert "delta_pct" in result
        assert "status" in result
        assert result["cw_spectrum"] is not None
        assert result["cw_sampling"] is not None

    def test_delta_finite(self):
        """Delta should be finite (not NaN or Inf)."""
        arbiter = SpectrumArbiter(
            hull=WIGLEY_STANDARD,
            fn=0.25,
            n_x=161,
            n_z=61,
            n_theta=600,
        )
        result = arbiter.evaluate()

        delta = result["delta_pct"]
        assert math.isfinite(delta), f"Delta is not finite: {delta}"

    def test_status_reasonable(self):
        """Status should be 'pass' or 'fail'."""
        arbiter = SpectrumArbiter(
            hull=WIGLEY_STANDARD,
            fn=0.25,
            n_x=161,
            n_z=61,
            n_theta=600,
        )
        result = arbiter.evaluate()
        assert result["status"] in ("pass", "fail")

    def test_convergence_order(self):
        """Convergence order should be estimated."""
        arbiter = SpectrumArbiter(
            hull=WIGLEY_STANDARD,
            fn=0.25,
            n_x=161,
            n_z=61,
            n_theta=600,
        )
        result = arbiter.evaluate()
        assert "convergence_order" in result
        assert result["convergence_order"]["levels"] >= 1


# ---------------------------------------------------------------------------
# Mutation testing (C1)
# ---------------------------------------------------------------------------


class TestMutationTesting:
    def test_mutation_m1_detected(self):
        """M1: half-breadth × 2 should be detected."""
        hull = WIGLEY_STANDARD
        mut_hull = make_mutation_m1(hull)

        arbiter_clean = SpectrumArbiter(hull=hull, fn=0.25, n_x=81, n_z=33, n_theta=300)
        arbiter_mut = SpectrumArbiter(hull=mut_hull, fn=0.25, n_x=81, n_z=33, n_theta=300)

        result_clean = arbiter_clean.evaluate()  # noqa: F841 -- preserve m34337 AST
        result_mut = arbiter_mut.evaluate()

        # C_W should change significantly
        if result_clean["cw_spectrum"] is not None and result_mut["cw_spectrum"] is not None:
            cw_change = abs(result_mut["cw_spectrum"] - result_clean["cw_spectrum"]) / abs(
                result_clean["cw_spectrum"]
            )
            assert cw_change > 0.2, f"M1 C_W change {cw_change:.2%} < 20%"

    def test_mutation_m2_detected(self):
        """M2: half-breadth × 0.5 should be detected."""
        hull = WIGLEY_STANDARD
        mut_hull = make_mutation_m2(hull)

        arbiter_clean = SpectrumArbiter(hull=hull, fn=0.25, n_x=81, n_z=33, n_theta=300)
        arbiter_mut = SpectrumArbiter(hull=mut_hull, fn=0.25, n_x=81, n_z=33, n_theta=300)

        result_clean = arbiter_clean.evaluate()  # noqa: F841 -- preserve m34337 AST
        result_mut = arbiter_mut.evaluate()

        if result_clean["cw_spectrum"] is not None and result_mut["cw_spectrum"] is not None:
            cw_change = abs(result_mut["cw_spectrum"] - result_clean["cw_spectrum"]) / abs(
                result_clean["cw_spectrum"]
            )
            assert cw_change > 0.2, f"M2 C_W change {cw_change:.2%} < 20%"

    def test_mutation_m3_detected(self):
        """M3: wave-number sign flip should be detected."""
        hull = WIGLEY_STANDARD
        mut_hull = make_mutation_m3(hull)

        arbiter_clean = SpectrumArbiter(hull=hull, fn=0.25, n_x=81, n_z=33, n_theta=300)
        arbiter_mut = SpectrumArbiter(hull=mut_hull, fn=0.25, n_x=81, n_z=33, n_theta=300)

        result_clean = arbiter_clean.evaluate()  # noqa: F841 -- preserve m34337 AST
        result_mut = arbiter_mut.evaluate()

        # M3 should produce unphysical results (large delta or fail)
        assert result_mut["status"] == "fail" or result_mut["delta_pct"] > 1.0

    def test_mutation_m4_detected(self):
        """M4: missing k-dependence should be detected."""
        hull = WIGLEY_STANDARD
        mut_hull = make_mutation_m4(hull)

        arbiter_clean = SpectrumArbiter(hull=hull, fn=0.25, n_x=81, n_z=33, n_theta=300)
        arbiter_mut = SpectrumArbiter(hull=mut_hull, fn=0.25, n_x=81, n_z=33, n_theta=300)

        result_clean = arbiter_clean.evaluate()  # noqa: F841 -- preserve m34337 AST
        result_mut = arbiter_mut.evaluate()

        # M4 should produce unphysical results
        assert result_mut["status"] == "fail" or result_mut["delta_pct"] > 1.0

    def test_4_4_detection_rate(self):
        """C1: 4/4 mutations detected."""
        result = run_mutation_tests(
            hull=WIGLEY_STANDARD,
            fn=0.25,
            n_x=81,
            n_z=33,
            n_theta=300,
        )

        assert result["detection_rate"] == 1.0, (
            f"Detection rate {result['detection_rate']:.2f} < 1.0"
        )
        assert result["detected"] == 4
        assert result["total_mutations"] == 4


# ---------------------------------------------------------------------------
# Envelope sweep (C3)
# ---------------------------------------------------------------------------


class TestEnvelopeSweep:
    def test_sweep_runs(self):
        """Basic envelope sweep."""
        cfg = SweepConfig(
            hull=WIGLEY_STANDARD,
            fn_min=0.1,
            fn_max=0.3,
            fn_npoints=4,
            resolution_levels=[
                (81, 33, 300),
                (161, 61, 600),
            ],
        )
        results = run_envelope_sweep(cfg)

        assert len(results) > 0
        assert all(isinstance(r, SweepResult) for r in results)

    def test_sweep_coverage(self):
        """C3: envelope table covers Fn grid ≥ 8 points × 4 resolution levels."""
        cfg = SweepConfig(
            hull=WIGLEY_STANDARD,
            fn_min=0.1,
            fn_max=0.45,
            fn_npoints=8,
            resolution_levels=[
                (81, 33, 300),
                (161, 61, 600),
                (321, 121, 1200),
                (481, 181, 1800),
            ],
        )
        results = run_envelope_sweep(cfg)

        # Check coverage
        fn_values = set(r.fn for r in results)
        res_levels = set(r.resolution for r in results)

        assert len(fn_values) >= 8, f"Only {len(fn_values)} Fn values"
        assert len(res_levels) >= 4, f"Only {len(res_levels)} resolution levels"

    def test_sweep_has_error_and_clock(self):
        """Each cell should have error and wall-clock time."""
        cfg = SweepConfig(
            hull=WIGLEY_STANDARD,
            fn_min=0.1,
            fn_max=0.3,
            fn_npoints=4,
            resolution_levels=[
                (81, 33, 300),
            ],
        )
        results = run_envelope_sweep(cfg)

        for r in results:
            assert r.delta_pct is not None or r.status == "error"
            assert r.wall_clock_sec >= 0

    def test_sweep_csv_artifact(self):
        """Sweep results should be savable as CSV."""
        cfg = SweepConfig(
            hull=WIGLEY_STANDARD,
            fn_min=0.1,
            fn_max=0.3,
            fn_npoints=4,
            resolution_levels=[
                (81, 33, 300),
            ],
        )
        results = run_envelope_sweep(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sweep_results.csv"
            with open(csv_path, "w") as f:
                f.write(
                    "fn,resolution_nx,resolution_nz,resolution_ntheta,cw,delta_pct,wall_clock_sec,status\n"
                )
                for r in results:
                    res_str = f"{r.resolution[0]},{r.resolution[1]},{r.resolution[2]}"
                    cw_str = f"{r.cw}" if r.cw is not None else "NaN"
                    delta_str = f"{r.delta_pct}" if r.delta_pct is not None else "NaN"
                    f.write(
                        f"{r.fn},{res_str},{cw_str},{delta_str},{r.wall_clock_sec},{r.status}\n"
                    )

            # Verify CSV is readable
            import csv

            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                assert len(rows) == len(results)


# ---------------------------------------------------------------------------
# Credible Fn upper bound (C3)
# ---------------------------------------------------------------------------


class TestCredibleFnUpperBound:
    def test_upper_bound_computed(self):
        """Credible Fn upper bound should be computed."""
        cfg = SweepConfig(
            hull=WIGLEY_STANDARD,
            fn_min=0.1,
            fn_max=0.3,
            fn_npoints=4,
            resolution_levels=[
                (81, 33, 300),
                (161, 61, 600),
            ],
        )
        results = run_envelope_sweep(cfg)

        bound = credible_fn_upper_bound(results, error_threshold=5.0)

        assert "fn_upper_bound" in bound
        assert bound["fn_upper_bound"] is not None
        assert bound["basis"] is not None

    def test_upper_bound_in_range(self):
        """Upper bound should be in [fn_min, fn_max]."""
        cfg = SweepConfig(
            hull=WIGLEY_STANDARD,
            fn_min=0.1,
            fn_max=0.45,
            fn_npoints=8,
            resolution_levels=[
                (81, 33, 300),
            ],
        )
        results = run_envelope_sweep(cfg)

        bound = credible_fn_upper_bound(results, error_threshold=5.0)

        assert cfg.fn_min <= bound["fn_upper_bound"] <= cfg.fn_max


# ---------------------------------------------------------------------------
# Negative results (C5)
# ---------------------------------------------------------------------------


class TestNegativeResults:
    def test_negative_results_count(self):
        """C5: ≥ 2 negative results."""
        assert len(NEGATIVE_RESULTS) >= 2

    def test_negative_results_have_required_fields(self):
        """Each negative result should have id, title, description, status."""
        for nr in NEGATIVE_RESULTS:
            assert "id" in nr
            assert "title" in nr
            assert "description" in nr
            assert "status" in nr

    def test_negative_results_includes_caustic_angle(self):
        """Should include caustic angle misuse."""
        titles = [nr["title"] for nr in NEGATIVE_RESULTS]
        assert any("caustic" in t.lower() or "angle" in t.lower() for t in titles)

    def test_negative_results_includes_interference(self):
        """Should include single-wave interference failure."""
        titles = [nr["title"] for nr in NEGATIVE_RESULTS]
        assert any("interference" in t.lower() or "nodal" in t.lower() for t in titles)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_full_arbitration_workflow(self):
        """Test the complete arbitration workflow."""
        # 1. Evaluate clean hull
        arbiter = SpectrumArbiter(
            hull=WIGLEY_STANDARD,
            fn=0.25,
            n_x=161,
            n_z=61,
            n_theta=600,
        )
        clean_result = arbiter.evaluate()
        assert clean_result["cw_spectrum"] is not None

        # 2. Run mutation tests
        mut_result = run_mutation_tests(
            hull=WIGLEY_STANDARD,
            fn=0.25,
            n_x=81,
            n_z=33,
            n_theta=300,
        )
        assert mut_result["detection_rate"] == 1.0

        # 3. Run envelope sweep
        cfg = SweepConfig(
            hull=WIGLEY_STANDARD,
            fn_min=0.1,
            fn_max=0.3,
            fn_npoints=4,
            resolution_levels=[
                (81, 33, 300),
            ],
        )
        sweep_results = run_envelope_sweep(cfg)
        assert len(sweep_results) > 0

        # 4. Compute credible Fn upper bound
        bound = credible_fn_upper_bound(sweep_results)
        assert bound["fn_upper_bound"] is not None

        # 5. Check negative results
        assert len(NEGATIVE_RESULTS) >= 2
