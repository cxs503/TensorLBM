"""Acceptance tests for the FP64 eager-vs-GEMM multi-step equivalence case."""

from __future__ import annotations

import copy
import math

import pytest

from benchmarks.theme_siteadapt_1229_1559_62_gemm_consistency import (
    THRESHOLD,
    _difference,
    run_case,
)


@pytest.fixture(scope="module")
def evidence():
    return run_case(threads=1)


@pytest.mark.parametrize("form", ["split", "packed"])
def test_cd_history_matches_eager(evidence, form):
    comparison = evidence["comparisons_vs_eager"][form]
    assert comparison["checks"]["cd"] is True
    assert comparison["cd"]["max_rel"] <= THRESHOLD


@pytest.mark.parametrize("form", ["split", "packed"])
def test_kinetic_energy_history_matches_eager(evidence, form):
    comparison = evidence["comparisons_vs_eager"][form]
    assert comparison["checks"]["kinetic_energy"] is True
    assert comparison["kinetic_energy"]["max_rel"] <= THRESHOLD


@pytest.mark.parametrize("form", ["split", "packed"])
def test_final_population_state_matches_eager(evidence, form):
    comparison = evidence["comparisons_vs_eager"][form]
    assert comparison["checks"]["final_state"] is True
    assert comparison["final_state"]["max_rel"] <= THRESHOLD


def test_histories_are_complete_finite_and_nonzero(evidence):
    steps = evidence["case"]["steps"]
    for form in ("eager", "split", "packed"):
        cd = evidence["paths"][form]["cd"]
        energy = evidence["paths"][form]["kinetic_energy"]
        assert len(cd) == len(energy) == steps
        assert all(math.isfinite(value) and value != 0.0 for value in cd)
        assert all(math.isfinite(value) and value > 0.0 for value in energy)


def test_top_level_gate_passes_only_when_all_metric_checks_pass(evidence):
    assert evidence["all_pass"] is True
    assert all(row["pass"] for row in evidence["comparisons_vs_eager"].values())


def test_difference_metric_detects_injected_error(evidence):
    reference = evidence["paths"]["eager"]["cd"]
    perturbed = copy.deepcopy(reference)
    perturbed[len(perturbed) // 2] += 1.0e-6 * max(abs(perturbed[len(perturbed) // 2]), 1.0)
    difference = _difference(reference, perturbed)
    assert difference["max_rel"] > THRESHOLD
    assert difference["argmax_rel_step_1based"] == len(perturbed) // 2 + 1
