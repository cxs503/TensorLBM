"""pytest contract tests for X243 (segmented-run Ct evaluator provenance gate).

Run:  PYTHONPATH=$PWD/src python3 -m pytest -q \
          tools/suboff_accuracy/x243_test_segmented_run_contract_audit.py
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(REPO, "src")
for path in (SRC, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

import x243_segmented_run_contract_audit as x243  # noqa: E402
from tensorlbm.suboff_campaign_artifact import (  # noqa: E402
    build_suboff_campaign_audit_artifact,
)
from tensorlbm.suboff_segmented_run import evaluate_suboff_segmented_run  # noqa: E402

CASES = {case["name"]: case for case in x243.compile_cases()}
CONTROLS = [name for name, case in CASES.items() if case["kind"] == "control"]
MUTATIONS = [name for name, case in CASES.items() if case["kind"] == "mutation"]


def _build(name: str, tmp_path) -> tuple[dict, "os.PathLike[str]"]:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    manifest = CASES[name]["build"](root)
    return manifest, root


# --------------------------------------------------------------------------- #
# controls: the strict gate must not reject a provenance-consistent campaign
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", CONTROLS)
def test_controls_accepted_by_all_three_implementations(name, tmp_path) -> None:
    manifest, root = _build(name, tmp_path)
    legacy = evaluate_suboff_segmented_run(manifest, root=root)
    artifact = build_suboff_campaign_audit_artifact(manifest, root=root)
    strict = x243.strict_evaluate_suboff_segmented_run(manifest, root=root)
    assert legacy.accepted and strict["accepted"]
    assert artifact["ct"]["status"] == "computed"
    assert artifact["ct"]["ct_total"] == pytest.approx(x243.VALID_CT_TOTAL, abs=1e-12)
    assert strict["ct_total"] == pytest.approx(x243.VALID_CT_TOTAL, abs=1e-12)
    assert legacy.ct_total == pytest.approx(x243.VALID_CT_TOTAL, abs=1e-12)


@pytest.mark.parametrize("name", CONTROLS)
def test_controls_keep_friction_pressure_split(name, tmp_path) -> None:
    manifest, root = _build(name, tmp_path)
    strict = x243.strict_evaluate_suboff_segmented_run(manifest, root=root)
    assert strict["ct_friction"] == pytest.approx(x243.VALID_CT_FRICTION, abs=1e-12)
    assert strict["ct_pressure"] == pytest.approx(x243.VALID_CT_PRESSURE, abs=1e-12)
    assert strict["drag_samples"] == 120


def test_strict_ct_is_checkpoint_derived(tmp_path) -> None:
    manifest, root = _build("control_valid_1rank_2seg", tmp_path)
    strict = x243.strict_evaluate_suboff_segmented_run(manifest, root=root)
    assert strict["checkpoint_derived"] is True
    assert strict["boundaries"] == [80, 200]
    # the manifest block sum happens to equal the delta; the gate must recompute from deltas
    assert manifest["blocks"][0]["friction_sum"] == 120.0
    assert strict["ct_friction"] == pytest.approx(120.0 / 120 / 2.0, abs=1e-12)


def test_strict_accepts_delta_within_roundoff_tolerance(tmp_path) -> None:
    root = tmp_path / "tol_ok"
    root.mkdir()
    x243.write_checkpoint(root, "step-080", 80, accum=x243.GATE_ACCUM)
    x243.write_checkpoint(root, "step-200", 200, accum=x243.FULL_ACCUM)
    blocks = x243._base_blocks()
    blocks[0]["friction_sum"] = 120.0 + 1.0e-13
    manifest = x243.build_manifest(segments=x243._base_segments(), blocks=blocks)
    strict = x243.strict_evaluate_suboff_segmented_run(manifest, root=root)
    assert strict["ct_total"] == pytest.approx(x243.VALID_CT_TOTAL, rel=1e-12)


def test_strict_rejects_delta_beyond_tolerance(tmp_path) -> None:
    root = tmp_path / "tol_bad"
    root.mkdir()
    x243.write_checkpoint(root, "step-080", 80, accum=x243.GATE_ACCUM)
    x243.write_checkpoint(root, "step-200", 200, accum=x243.FULL_ACCUM)
    blocks = x243._base_blocks()
    blocks[0]["friction_sum"] = 120.0 + 1.0e-6
    manifest = x243.build_manifest(segments=x243._base_segments(), blocks=blocks)
    with pytest.raises(ValueError, match="friction_sum delta mismatch"):
        x243.strict_evaluate_suboff_segmented_run(manifest, root=root)


# --------------------------------------------------------------------------- #
# mutations: the legacy evaluator accepted all of them; the strict gate rejects
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", MUTATIONS)
def test_legacy_evaluator_false_accepts_every_predeclared_mutation(name, tmp_path) -> None:
    manifest, root = _build(name, tmp_path)
    result = evaluate_suboff_segmented_run(manifest, root=root)
    assert result.accepted is True
    assert result.ct_total > 0.0


@pytest.mark.parametrize("name", MUTATIONS)
def test_strict_gate_rejects_every_predeclared_mutation(name, tmp_path) -> None:
    manifest, root = _build(name, tmp_path)
    with pytest.raises(ValueError):
        x243.strict_evaluate_suboff_segmented_run(manifest, root=root)


@pytest.mark.parametrize(
    "name, fragment",
    [
        ("mut_block_friction_sum_tampered", "friction_sum delta mismatch"),
        ("mut_block_pressure_sum_tampered", "pressure_sum delta mismatch"),
        ("mut_checkpoint_sample_counter_mismatch", "drag_samples delta mismatch"),
        ("mut_block_range_interior_to_boundary", "span exactly between adjacent checkpoint boundaries"),
        ("mut_rank_accumulator_divergence", "rank friction_sum accumulator mismatch"),
        ("mut_target_mass_boundary_drift", "target_mass checkpoint-boundary continuation mismatch"),
        ("mut_mass_cadence_boundary_drift", "mass_cadence checkpoint-boundary continuation mismatch"),
        ("mut_populations_nan", "non-finite"),
        ("mut_populations_inf", "non-finite"),
        ("mut_denominator_bool_coercion", "must be a real number"),
        ("mut_denominator_string_coercion", "must be a real number"),
        ("mut_block_friction_sum_string_coercion", "must be a real number"),
        ("mut_block_drag_samples_float_coercion", "must be an integer"),
        ("mut_segment_end_step_float_coercion", "must be an integer"),
        ("mut_checkpoint_step_float_coercion", "must be an integer"),
    ],
)
def test_strict_rejection_reason_per_mutation(name, fragment, tmp_path) -> None:
    manifest, root = _build(name, tmp_path)
    with pytest.raises(ValueError, match=fragment):
        x243.strict_evaluate_suboff_segmented_run(manifest, root=root)


def test_legacy_ct_bias_of_tampered_block_sums(tmp_path) -> None:
    manifest, root = _build("mut_block_friction_sum_tampered", tmp_path)
    legacy = evaluate_suboff_segmented_run(manifest, root=root)
    assert legacy.ct_total == pytest.approx(1.0, abs=1e-12)
    bias = (legacy.ct_total - x243.VALID_CT_TOTAL) / x243.VALID_CT_TOTAL
    assert bias == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_legacy_ct_bias_of_boolean_denominator(tmp_path) -> None:
    manifest, root = _build("mut_denominator_bool_coercion", tmp_path)
    legacy = evaluate_suboff_segmented_run(manifest, root=root)
    # denominator True is coerced to 1.0 instead of the declared 2.0: Ct doubles
    assert legacy.ct_total == pytest.approx(2.0 * x243.VALID_CT_TOTAL, abs=1e-12)


def test_unbound_ct_is_rejected_even_when_in_tree_artifact_accepts_type_coercion(tmp_path) -> None:
    manifest, root = _build("mut_denominator_string_coercion", tmp_path)
    artifact = build_suboff_campaign_audit_artifact(manifest, root=root)
    assert artifact["ct"]["status"] == "computed"
    with pytest.raises(ValueError, match="must be a real number"):
        x243.strict_evaluate_suboff_segmented_run(manifest, root=root)


def test_artifact_rejects_provenance_mutations_that_legacy_accepts() -> None:
    result = x243.run_campaign()
    rejected_by_artifact = set(result["artifact_rejects"])
    legacy_false = set(result["legacy_false_accept_names"])
    # the in-tree artefact auditor already enforces provenance on 9 of the 15 mutations
    assert len(rejected_by_artifact) == 9
    assert rejected_by_artifact <= legacy_false


def test_campaign_summary_contract() -> None:
    result = x243.run_campaign()
    assert result["pass"] is True
    assert result["controls"] == 3
    assert result["mutations"] == 15
    assert result["legacy_false_accept_count"] == 15
    assert result["strict_reject_count"] == 15
    assert result["strict_accept_control_count"] == 3
    assert result["prediction_matched"] is True
    assert result["strict_contract_holds"] is True


def test_block_spanning_an_intermediate_boundary_is_rejected(tmp_path) -> None:
    root = tmp_path / "span"
    root.mkdir()
    x243.write_checkpoint(root, "step-080", 80, accum=x243.GATE_ACCUM)
    x243.write_checkpoint(root, "step-140", 140, accum=x243.MID_ACCUM)
    x243.write_checkpoint(root, "step-200", 200, accum=x243.FULL_ACCUM)
    segments = [
        {"start_step": 0, "end_step": 80, "checkpoint": "step-080"},
        {"start_step": 80, "end_step": 140, "checkpoint": "step-140"},
        {"start_step": 140, "end_step": 200, "checkpoint": "step-200"},
    ]
    manifest = x243.build_manifest(segments=segments, blocks=x243._base_blocks())
    # the legacy evaluator accepts a single block that swallows an internal checkpoint
    assert evaluate_suboff_segmented_run(manifest, root=root).accepted is True
    with pytest.raises(ValueError, match="adjacent checkpoint boundaries"):
        x243.strict_evaluate_suboff_segmented_run(manifest, root=root)


def test_non_floating_populations_rejected(tmp_path) -> None:
    root = tmp_path / "dtype"
    root.mkdir()
    x243.write_checkpoint(root, "step-080", 80, accum=x243.GATE_ACCUM)

    def as_int(pops: torch.Tensor) -> torch.Tensor:
        return pops.to(torch.int64)

    x243.write_checkpoint(root, "step-200", 200, accum=x243.FULL_ACCUM, pop_fn=as_int)
    manifest = x243.build_manifest(segments=x243._base_segments(), blocks=x243._base_blocks())
    with pytest.raises(ValueError, match="must be floating point"):
        x243.strict_evaluate_suboff_segmented_run(manifest, root=root)


def test_decreasing_sample_accumulator_rejected(tmp_path) -> None:
    root = tmp_path / "mono"
    root.mkdir()
    x243.write_checkpoint(root, "step-080", 80, accum=x243.FULL_ACCUM)
    x243.write_checkpoint(root, "step-200", 200, accum=x243.GATE_ACCUM)
    manifest = x243.build_manifest(segments=x243._base_segments(), blocks=x243._base_blocks())
    with pytest.raises(ValueError, match="non-decreasing"):
        x243.strict_evaluate_suboff_segmented_run(manifest, root=root)


def test_strict_type_helpers_reject_bool_and_string() -> None:
    for bad in (True, False, "1", 1.0, None):
        with pytest.raises(ValueError):
            x243.strict_int(bad, "field")
    for bad in (True, False, "1.0", None, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            x243.strict_real(bad, "field")
    assert x243.strict_int(3, "field") == 3
    assert x243.strict_real(2, "field") == 2.0
