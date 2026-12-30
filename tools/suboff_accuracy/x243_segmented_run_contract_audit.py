"""X243 — provenance contract audit of the segmented SUBOFF Ct evaluator.

``tensorlbm.suboff_segmented_run.evaluate_suboff_segmented_run`` is the reporting evaluator of
``suboff-d3q27-segmented-run-v1`` manifests.  It validates the manifest structure (gap-free
segment chain, per-rank checkpoint metadata, post-gate blocks) and returns a Ct, but it never
binds the manifest's Ct block sums to the cumulative accumulators stored in the checkpoints
(``friction_sum``, ``pressure_sum``, ``drag_samples``, ``target_mass``, ``mass_cadence``), never
compares accumulators across ranks, never checks that a block sits exactly between adjacent
checkpoint boundaries, never checks that the stored populations are finite, and coerces booleans
and numeric strings into floats/ints.  The sibling module
``tensorlbm.suboff_campaign_artifact.build_suboff_campaign_audit_artifact`` (same manifest
schema) does bind block sums to checkpoint deltas — two consumers of one schema disagree, and
the lax one is the one that hands out a Ct.

This module holds

* the predeclared control / mutation campaign (synthetic q=27 checkpoint fixtures, tiny grid,
  no solver and no remote job),
* ``strict_evaluate_suboff_segmented_run``: the reference gate (legacy structural contract plus
  provenance, rank-invariance, boundary alignment, tensor-finiteness and type strictness, with
  the Ct recomputed from checkpoint deltas rather than from the manifest),
* a one-shot ``--check`` harness that classifies all three implementations (legacy evaluator,
  in-tree campaign audit artifact, strict gate) on the same fixtures and writes a JSON record.

Run:  PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x243_segmented_run_contract_audit.py \
          --check --out docs/suboff_accuracy/X243_segmented_run_contract_audit.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import torch  # noqa: E402

from tensorlbm.suboff_campaign_artifact import (  # noqa: E402
    build_suboff_campaign_audit_artifact,
)
from tensorlbm.suboff_segmented_run import evaluate_suboff_segmented_run  # noqa: E402

MANIFEST_SCHEMA = "suboff-d3q27-segmented-run-v1"
CHECKPOINT_FORMAT = "suboff-d3q27-cumulant-xslab-v1"
FLOAT_ABS_TOL = 1.0e-12
FLOAT_REL_TOL = 1.0e-12
VALID_CT_TOTAL = 0.75
VALID_CT_FRICTION = 0.5
VALID_CT_PRESSURE = 0.25

ZERO_ACCUM = {
    "target_mass": 1.0,
    "mass_cadence": 10,
    "friction_sum": 0.0,
    "pressure_sum": 0.0,
    "drag_samples": 0,
}
GATE_ACCUM = {
    "target_mass": 1.0,
    "mass_cadence": 10,
    "friction_sum": 0.0,
    "pressure_sum": 0.0,
    "drag_samples": 0,
}
FULL_ACCUM = {
    "target_mass": 1.0,
    "mass_cadence": 10,
    "friction_sum": 120.0,
    "pressure_sum": 60.0,
    "drag_samples": 120,
}
MID_ACCUM = {
    "target_mass": 1.0,
    "mass_cadence": 10,
    "friction_sum": 60.0,
    "pressure_sum": 30.0,
    "drag_samples": 60,
}


# --------------------------------------------------------------------------- #
# synthetic checkpoint fixtures (no solver, tiny grid)
# --------------------------------------------------------------------------- #
def checkpoint_metadata(rank: int = 0, *, world_size: int = 1, nx_local: int = 6) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "nx": nx_local * world_size,
        "ny": 2,
        "nz": 2,
        "hull_length": 4.356,
        "re": 1.1647e7,
        "u_in": 0.06,
        "y_val": 0.5,
        "world_size": world_size,
        "rank": rank,
        "nx_local": nx_local,
        "q": 27,
    }


def write_checkpoint(
    root: Path,
    name: str,
    step: Any,
    *,
    world_size: int = 1,
    accum: Mapping[str, Any] | None = None,
    per_rank_accum: list[Mapping[str, Any]] | None = None,
    pop_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> str:
    """Write one boundary directory with one checkpoint file per rank."""
    directory = Path(root) / name
    directory.mkdir(parents=True, exist_ok=True)
    for rank in range(world_size):
        metadata = checkpoint_metadata(rank, world_size=world_size)
        values = dict(accum if per_rank_accum is None else per_rank_accum[rank])
        populations = torch.ones((metadata["q"], metadata["nz"], metadata["ny"], metadata["nx_local"]))
        if pop_fn is not None:
            populations = pop_fn(populations)
        torch.save(
            {
                "metadata": metadata,
                "step": step,
                "owned_populations": populations,
                **values,
            },
            directory / f"rank{rank:04d}.pt",
        )
    return name


def build_manifest(
    *,
    segments: list[dict[str, Any]],
    blocks: list[dict[str, Any]],
    world_size: int = 1,
    denominator: Any = 2.0,
    transient: int = 60,
    warmup: int = 80,
    required_transient: int = 60,
) -> dict[str, Any]:
    return {
        "schema": MANIFEST_SCHEMA,
        "checkpoint_metadata": checkpoint_metadata(0, world_size=world_size),
        "expected_ranks": list(range(world_size)),
        "far_field": {
            "required_transient_steps": required_transient,
            "transient_steps_satisfy_outlet_convection": True,
        },
        "transient_steps": transient,
        "warmup_steps": warmup,
        "dynamic_pressure_wetted_area": denominator,
        "segments": segments,
        "blocks": blocks,
    }


def _base_segments() -> list[dict[str, Any]]:
    return [
        {"start_step": 0, "end_step": 80, "checkpoint": "step-080"},
        {"start_step": 80, "end_step": 200, "checkpoint": "step-200"},
    ]


def _base_blocks() -> list[dict[str, Any]]:
    return [
        {
            "first_sample_step": 81,
            "last_sample_step": 200,
            "friction_sum": 120.0,
            "pressure_sum": 60.0,
            "drag_samples": 120,
        }
    ]


def compile_cases() -> list[dict[str, Any]]:
    """The predeclared controls and mutation classes.

    Each case exposes ``name``, ``kind`` (control|mutation), ``severity``, ``defect_class``,
    ``build(root)`` which writes the checkpoint fixtures, and ``manifest(root)`` which returns
    the manifest to evaluate.
    """

    def control_1rank(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks())

    def control_2rank(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, world_size=2, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, world_size=2, accum=FULL_ACCUM)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks(), world_size=2)

    def control_3seg(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-140", 140, accum=MID_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        segments = [
            {"start_step": 0, "end_step": 80, "checkpoint": "step-080"},
            {"start_step": 80, "end_step": 140, "checkpoint": "step-140"},
            {"start_step": 140, "end_step": 200, "checkpoint": "step-200"},
        ]
        blocks = [
            {
                "first_sample_step": 81,
                "last_sample_step": 140,
                "friction_sum": 60.0,
                "pressure_sum": 30.0,
                "drag_samples": 60,
            },
            {
                "first_sample_step": 141,
                "last_sample_step": 200,
                "friction_sum": 60.0,
                "pressure_sum": 30.0,
                "drag_samples": 60,
            },
        ]
        return build_manifest(segments=segments, blocks=blocks)

    def mut_block_friction(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        blocks = _base_blocks()
        blocks[0]["friction_sum"] = 180.0
        return build_manifest(segments=_base_segments(), blocks=blocks)

    def mut_block_pressure(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        blocks = _base_blocks()
        blocks[0]["pressure_sum"] = 120.0
        return build_manifest(segments=_base_segments(), blocks=blocks)

    def mut_sample_counter(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        accum = dict(FULL_ACCUM)
        accum["drag_samples"] = 500
        write_checkpoint(root, "step-200", 200, accum=accum)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks())

    def mut_block_interior(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        blocks = [
            {
                "first_sample_step": 81,
                "last_sample_step": 160,
                "friction_sum": 80.0,
                "pressure_sum": 40.0,
                "drag_samples": 80,
            }
        ]
        return build_manifest(segments=_base_segments(), blocks=blocks)

    def mut_rank_divergence(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, world_size=2, accum=GATE_ACCUM)
        rank1 = dict(FULL_ACCUM)
        rank1["friction_sum"] = 130.0
        write_checkpoint(root, "step-200", 200, world_size=2, per_rank_accum=[FULL_ACCUM, rank1])
        return build_manifest(segments=_base_segments(), blocks=_base_blocks(), world_size=2)

    def mut_target_mass(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        accum = dict(FULL_ACCUM)
        accum["target_mass"] = 1.1
        write_checkpoint(root, "step-200", 200, accum=accum)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks())

    def mut_mass_cadence(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        accum = dict(FULL_ACCUM)
        accum["mass_cadence"] = 20
        write_checkpoint(root, "step-200", 200, accum=accum)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks())

    def mut_populations_nan(root: Path) -> dict[str, Any]:
        def poison(pops: torch.Tensor) -> torch.Tensor:
            pops[0, 0, 0, 0] = float("nan")
            return pops

        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM, pop_fn=poison)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks())

    def mut_populations_inf(root: Path) -> dict[str, Any]:
        def poison(pops: torch.Tensor) -> torch.Tensor:
            pops[0, 0, 0, 0] = float("inf")
            return pops

        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM, pop_fn=poison)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks())

    def mut_denominator_bool(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks(), denominator=True)

    def mut_denominator_string(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        return build_manifest(
            segments=_base_segments(), blocks=_base_blocks(), denominator="2.0"
        )

    def mut_block_friction_string(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        blocks = _base_blocks()
        blocks[0]["friction_sum"] = "120.0"
        return build_manifest(segments=_base_segments(), blocks=blocks)

    def mut_block_samples_float(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        blocks = _base_blocks()
        blocks[0]["drag_samples"] = 120.0
        return build_manifest(segments=_base_segments(), blocks=blocks)

    def mut_segment_end_float(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200, accum=FULL_ACCUM)
        segments = _base_segments()
        segments[1]["end_step"] = 200.0
        return build_manifest(segments=segments, blocks=_base_blocks())

    def mut_checkpoint_step_float(root: Path) -> dict[str, Any]:
        write_checkpoint(root, "step-080", 80, accum=GATE_ACCUM)
        write_checkpoint(root, "step-200", 200.0, accum=FULL_ACCUM)
        return build_manifest(segments=_base_segments(), blocks=_base_blocks())

    return [
        {"name": "control_valid_1rank_2seg", "kind": "control", "severity": "control",
         "defect_class": "valid", "build": control_1rank},
        {"name": "control_valid_2rank_2seg", "kind": "control", "severity": "control",
         "defect_class": "valid", "build": control_2rank},
        {"name": "control_valid_1rank_3seg_2blocks", "kind": "control", "severity": "control",
         "defect_class": "valid", "build": control_3seg},
        {"name": "mut_block_friction_sum_tampered", "kind": "mutation", "severity": "high",
         "defect_class": "provenance_block_vs_checkpoint", "build": mut_block_friction},
        {"name": "mut_block_pressure_sum_tampered", "kind": "mutation", "severity": "high",
         "defect_class": "provenance_block_vs_checkpoint", "build": mut_block_pressure},
        {"name": "mut_checkpoint_sample_counter_mismatch", "kind": "mutation", "severity": "high",
         "defect_class": "provenance_sample_counter", "build": mut_sample_counter},
        {"name": "mut_block_range_interior_to_boundary", "kind": "mutation", "severity": "high",
         "defect_class": "provenance_block_alignment", "build": mut_block_interior},
        {"name": "mut_rank_accumulator_divergence", "kind": "mutation", "severity": "high",
         "defect_class": "rank_invariance", "build": mut_rank_divergence},
        {"name": "mut_target_mass_boundary_drift", "kind": "mutation", "severity": "medium",
         "defect_class": "continuation_state", "build": mut_target_mass},
        {"name": "mut_mass_cadence_boundary_drift", "kind": "mutation", "severity": "medium",
         "defect_class": "continuation_state", "build": mut_mass_cadence},
        {"name": "mut_populations_nan", "kind": "mutation", "severity": "high",
         "defect_class": "state_finiteness", "build": mut_populations_nan},
        {"name": "mut_populations_inf", "kind": "mutation", "severity": "high",
         "defect_class": "state_finiteness", "build": mut_populations_inf},
        {"name": "mut_denominator_bool_coercion", "kind": "mutation", "severity": "medium",
         "defect_class": "type_coercion", "build": mut_denominator_bool},
        {"name": "mut_denominator_string_coercion", "kind": "mutation", "severity": "low",
         "defect_class": "type_coercion", "build": mut_denominator_string},
        {"name": "mut_block_friction_sum_string_coercion", "kind": "mutation", "severity": "low",
         "defect_class": "type_coercion", "build": mut_block_friction_string},
        {"name": "mut_block_drag_samples_float_coercion", "kind": "mutation", "severity": "low",
         "defect_class": "type_coercion", "build": mut_block_samples_float},
        {"name": "mut_segment_end_step_float_coercion", "kind": "mutation", "severity": "low",
         "defect_class": "type_coercion", "build": mut_segment_end_float},
        {"name": "mut_checkpoint_step_float_coercion", "kind": "mutation", "severity": "low",
         "defect_class": "type_coercion", "build": mut_checkpoint_step_float},
    ]


# --------------------------------------------------------------------------- #
# strict reference gate
# --------------------------------------------------------------------------- #
def _close(left: Any, right: Any) -> bool:
    return abs(float(left) - float(right)) <= FLOAT_ABS_TOL + FLOAT_REL_TOL * max(
        abs(float(left)), abs(float(right))
    )


def strict_int(value: object, label: str, *, minimum: int = 0) -> int:
    """Reject bool, float (even integral) and string values for integer fields."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer (got {type(value).__name__})")
    if value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def strict_real(value: object, label: str) -> float:
    """Reject bool, string and non-finite values for real fields."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number (got {type(value).__name__})")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def strict_positive_real(value: object, label: str) -> float:
    result = strict_real(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return result


def _safe_directory(root: Path, reference: object) -> Path:
    if not isinstance(reference, str) or not reference:
        raise ValueError("segment checkpoint must be a non-empty relative path")
    candidate = Path(reference)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("segment checkpoint must be a safe relative path")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved_root not in resolved.parents and resolved != resolved_root:
        raise ValueError("segment checkpoint escapes manifest root")
    if not resolved.is_dir():
        raise ValueError(f"missing checkpoint directory: {reference}")
    return resolved


def _load_accumulators(
    directory: Path, *, rank: int, expected_step: int, campaign_metadata: Mapping[str, Any]
) -> dict[str, Any]:
    path = directory / f"rank{rank:04d}.pt"
    if not path.is_file():
        raise ValueError(f"missing checkpoint rank file: {path.name}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"unreadable checkpoint: {path.name}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"checkpoint {path.name} must be a mapping")
    expected_metadata = dict(campaign_metadata)
    expected_metadata["rank"] = rank
    if payload.get("metadata") != expected_metadata:
        raise ValueError(f"checkpoint metadata mismatch: {path.name}")
    step = strict_int(payload.get("step"), f"checkpoint {path.name} step")
    if step != strict_int(expected_step, "expected step"):
        raise ValueError(f"checkpoint step mismatch: {path.name}")
    populations = payload.get("owned_populations")
    if not isinstance(populations, torch.Tensor):
        raise ValueError(f"checkpoint populations missing: {path.name}")
    if not populations.is_floating_point():
        raise ValueError(f"checkpoint populations must be floating point: {path.name}")
    if not bool(torch.isfinite(populations).all()):
        raise ValueError(f"checkpoint populations contain non-finite values: {path.name}")
    return {
        "target_mass": strict_real(payload.get("target_mass"), f"checkpoint {path.name} target_mass"),
        "mass_cadence": strict_int(
            payload.get("mass_cadence"), f"checkpoint {path.name} mass_cadence", minimum=1
        ),
        "friction_sum": strict_real(
            payload.get("friction_sum"), f"checkpoint {path.name} friction_sum"
        ),
        "pressure_sum": strict_real(
            payload.get("pressure_sum"), f"checkpoint {path.name} pressure_sum"
        ),
        "drag_samples": strict_int(
            payload.get("drag_samples"), f"checkpoint {path.name} drag_samples"
        ),
    }


def strict_evaluate_suboff_segmented_run(
    manifest: Mapping[str, Any], *, root: str | Path
) -> dict[str, Any]:
    """Reference gate: legacy structural contract plus provenance and type binding."""
    root_path = Path(root)
    # the legacy evaluator already enforces schema, gap-free chain, per-rank metadata,
    # gate semantics and block ordering; the strict gate is a superset of it.
    legacy = evaluate_suboff_segmented_run(manifest, root=root_path)

    data = manifest
    if not isinstance(data, Mapping):
        raise ValueError("manifest must be a mapping")
    transient = strict_int(data.get("transient_steps"), "transient_steps")
    warmup = strict_int(data.get("warmup_steps"), "warmup_steps")
    gate = max(transient, warmup)
    far_field = data.get("far_field")
    if not isinstance(far_field, Mapping):
        raise ValueError("far_field must be a mapping")
    strict_int(far_field.get("required_transient_steps"), "far_field.required_transient_steps")
    if far_field.get("transient_steps_satisfy_outlet_convection") is not True:
        raise ValueError("outlet convection requirement is not satisfied")
    denominator = strict_positive_real(
        data.get("dynamic_pressure_wetted_area"), "dynamic_pressure_wetted_area"
    )

    campaign_metadata = data.get("checkpoint_metadata")
    if not isinstance(campaign_metadata, Mapping):
        raise ValueError("checkpoint_metadata must be a mapping")
    world_size = strict_int(campaign_metadata.get("world_size"), "world_size", minimum=1)
    expected_ranks_raw = data.get("expected_ranks")
    if not isinstance(expected_ranks_raw, list):
        raise ValueError("manifest requires expected_ranks")
    expected_ranks = tuple(
        strict_int(rank, f"expected_ranks[{index}]") for index, rank in enumerate(expected_ranks_raw)
    )
    if expected_ranks != tuple(range(world_size)):
        raise ValueError("expected_ranks must exactly cover world_size ranks")

    segments = data.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("manifest requires at least one segment")
    boundaries: list[tuple[int, dict[str, Any]]] = []
    previous_end = 0
    for index, segment in enumerate(segments):
        if not isinstance(segment, Mapping):
            raise ValueError(f"segment {index} must be a mapping")
        start = strict_int(segment.get("start_step"), f"segment {index} start_step")
        end = strict_int(segment.get("end_step"), f"segment {index} end_step", minimum=1)
        if start != previous_end or end <= start:
            raise ValueError("segment step ranges must be continuous, ordered, and non-empty")
        directory = _safe_directory(root_path, segment.get("checkpoint"))
        accumulators = [
            _load_accumulators(
                directory, rank=rank, expected_step=end, campaign_metadata=campaign_metadata
            )
            for rank in expected_ranks
        ]
        canonical = accumulators[0]
        for rank_index in range(1, len(accumulators)):
            other = accumulators[rank_index]
            if other["drag_samples"] != canonical["drag_samples"]:
                raise ValueError("rank drag_samples accumulator mismatch")
            if other["mass_cadence"] != canonical["mass_cadence"]:
                raise ValueError("rank mass_cadence continuation mismatch")
            if not _close(other["friction_sum"], canonical["friction_sum"]):
                raise ValueError("rank friction_sum accumulator mismatch")
            if not _close(other["pressure_sum"], canonical["pressure_sum"]):
                raise ValueError("rank pressure_sum accumulator mismatch")
            if not _close(other["target_mass"], canonical["target_mass"]):
                raise ValueError("rank target_mass continuation mismatch")
        if boundaries:
            previous = boundaries[-1][1]
            if not _close(canonical["target_mass"], previous["target_mass"]):
                raise ValueError("target_mass checkpoint-boundary continuation mismatch")
            if canonical["mass_cadence"] != previous["mass_cadence"]:
                raise ValueError("mass_cadence checkpoint-boundary continuation mismatch")
            if canonical["drag_samples"] < previous["drag_samples"]:
                raise ValueError("drag_samples accumulator must be non-decreasing")
        boundaries.append((end, canonical))
        previous_end = end

    blocks = data.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Ct requires at least one post-warmup block")
    used: set[tuple[int, int]] = set()
    previous_block_last = gate
    audited: list[dict[str, float | int]] = []
    for index, block in enumerate(blocks):
        if not isinstance(block, Mapping):
            raise ValueError(f"block {index} must be a mapping")
        first = strict_int(block.get("first_sample_step"), f"block {index} first_sample_step", minimum=1)
        last = strict_int(block.get("last_sample_step"), f"block {index} last_sample_step", minimum=1)
        count = strict_int(block.get("drag_samples"), f"block {index} drag_samples", minimum=1)
        friction = strict_real(block.get("friction_sum"), f"block {index} friction_sum")
        pressure = strict_real(block.get("pressure_sum"), f"block {index} pressure_sum")
        if last < first:
            raise ValueError(f"block {index} last_sample_step precedes first_sample_step")
        if first <= gate:
            raise ValueError(
                "Ct block starts before warmup/transient gate; only wholly post-warmup blocks are allowed"
            )
        if first <= previous_block_last:
            raise ValueError("Ct blocks must be ordered and non-overlapping")
        if count != last - first + 1:
            raise ValueError("Ct block drag_samples must equal its inclusive sample range")
        match = next(
            (
                (i - 1, i)
                for i in range(1, len(boundaries))
                if first == boundaries[i - 1][0] + 1 and last == boundaries[i][0]
            ),
            None,
        )
        if match is None:
            raise ValueError(
                f"block {index} must span exactly between adjacent checkpoint boundaries"
            )
        before_index, after_index = match
        key = (boundaries[before_index][0], boundaries[after_index][0])
        if key in used:
            raise ValueError("Ct blocks must not reuse a checkpoint boundary pair")
        used.add(key)
        before = boundaries[before_index][1]
        after = boundaries[after_index][1]
        expected_samples = after["drag_samples"] - before["drag_samples"]
        if expected_samples != count:
            raise ValueError("drag_samples delta mismatch against checkpoint accumulator")
        expected_friction = after["friction_sum"] - before["friction_sum"]
        expected_pressure = after["pressure_sum"] - before["pressure_sum"]
        if not _close(friction, expected_friction):
            raise ValueError("friction_sum delta mismatch against checkpoint accumulator")
        if not _close(pressure, expected_pressure):
            raise ValueError("pressure_sum delta mismatch against checkpoint accumulator")
        audited.append(
            {
                "first_sample_step": first,
                "last_sample_step": last,
                "drag_samples": expected_samples,
                "friction_sum": expected_friction,
                "pressure_sum": expected_pressure,
            }
        )
        previous_block_last = last

    total_samples = sum(int(block["drag_samples"]) for block in audited)
    friction_total = sum(float(block["friction_sum"]) for block in audited)
    pressure_total = sum(float(block["pressure_sum"]) for block in audited)
    ct_friction = friction_total / total_samples / denominator
    ct_pressure = pressure_total / total_samples / denominator
    ct_total = ct_friction + ct_pressure
    if not all(math.isfinite(v) for v in (ct_friction, ct_pressure, ct_total)):
        raise ValueError("Ct must be finite")
    return {
        "accepted": True,
        "completed_step": legacy.completed_step,
        "included_blocks": len(audited),
        "drag_samples": total_samples,
        "ct_friction": ct_friction,
        "ct_pressure": ct_pressure,
        "ct_total": ct_total,
        "denominator": denominator,
        "boundaries": [step for step, _ in boundaries],
        "checkpoint_derived": True,
    }


# --------------------------------------------------------------------------- #
# campaign harness
# --------------------------------------------------------------------------- #
def _classify(fn: Callable[..., Any], manifest: Mapping[str, Any], root: Path) -> dict[str, Any]:
    try:
        result = fn(manifest, root=root)
    except Exception as exc:  # noqa: BLE001 - every rejection mode is recorded
        return {
            "accepted": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "ct_total": None,
            "ct_friction": None,
            "ct_pressure": None,
        }
    if isinstance(result, Mapping):
        if result.get("accepted") is False:
            return {"accepted": False, "error_type": None, "error": "accepted=false", "ct_total": None,
                    "ct_friction": None, "ct_pressure": None}
        ct = result.get("ct") if isinstance(result.get("ct"), Mapping) else result
        if isinstance(ct, Mapping) and ct.get("status") == "withheld":
            return {"accepted": True, "error_type": None, "error": None, "ct_total": None,
                    "ct_friction": None, "ct_pressure": None}
        return {
            "accepted": True,
            "error_type": None,
            "error": None,
            "ct_total": ct.get("ct_total") if isinstance(ct, Mapping) else None,
            "ct_friction": ct.get("ct_friction") if isinstance(ct, Mapping) else None,
            "ct_pressure": ct.get("ct_pressure") if isinstance(ct, Mapping) else None,
        }
    return {
        "accepted": True,
        "error_type": None,
        "error": None,
        "ct_total": float(result.ct_total),
        "ct_friction": float(result.ct_friction),
        "ct_pressure": float(result.ct_pressure),
    }


def run_campaign(workdir: str | Path | None = None) -> dict[str, Any]:
    """Classify the three implementations on every predeclared control and mutation."""
    cases = compile_cases()
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        tmp_path = Path(tmp)
        for case in cases:
            root = tmp_path / case["name"]
            root.mkdir(parents=True, exist_ok=True)
            manifest = case["build"](root)
            legacy = _classify(evaluate_suboff_segmented_run, manifest, root)
            artifact = _classify(build_suboff_campaign_audit_artifact, manifest, root)
            strict = _classify(strict_evaluate_suboff_segmented_run, manifest, root)
            records.append(
                {
                    "name": case["name"],
                    "kind": case["kind"],
                    "severity": case["severity"],
                    "defect_class": case["defect_class"],
                    "legacy": legacy,
                    "artifact": artifact,
                    "strict": strict,
                }
            )
    controls = [r for r in records if r["kind"] == "control"]
    mutations = [r for r in records if r["kind"] == "mutation"]
    legacy_false_accepts = [r["name"] for r in mutations if r["legacy"]["accepted"]]
    strict_rejects = [r["name"] for r in mutations if not r["strict"]["accepted"]]
    strict_accepts_controls = [r["name"] for r in controls if r["strict"]["accepted"]]
    artifact_rejects = [r["name"] for r in mutations if not r["artifact"]["accepted"]]

    def _ct_ok(record: dict[str, Any]) -> bool:
        for key in ("legacy", "artifact", "strict"):
            value = record[key]["ct_total"]
            if value is None or not _close(value, VALID_CT_TOTAL):
                return False
        return True

    controls_ok = all(
        r["legacy"]["accepted"] and r["artifact"]["accepted"] and r["strict"]["accepted"] and _ct_ok(r)
        for r in controls
    )
    summary = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "controls": len(controls),
        "mutations": len(mutations),
        "legacy_false_accept_count": len(legacy_false_accepts),
        "legacy_false_accept_names": legacy_false_accepts,
        "strict_reject_count": len(strict_rejects),
        "strict_accept_control_count": len(strict_accepts_controls),
        "artifact_reject_count": len(artifact_rejects),
        "artifact_rejects": artifact_rejects,
        "controls_ok": controls_ok,
        "expected_valid_ct_total": VALID_CT_TOTAL,
        "prereg_predicted_legacy_false_accepts": len(mutations),
        "prediction_matched": len(legacy_false_accepts) == len(mutations),
        "strict_contract_holds": len(strict_rejects) == len(mutations)
        and len(strict_accepts_controls) == len(controls)
        and controls_ok,
        "records": records,
    }
    summary["pass"] = bool(summary["strict_contract_holds"])
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the campaign and report pass/fail")
    parser.add_argument("--out", default=None, help="write the JSON record to this path")
    args = parser.parse_args(argv)

    result = run_campaign()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    brief = {
        "pass": result["pass"],
        "controls": result["controls"],
        "mutations": result["mutations"],
        "legacy_false_accept_count": result["legacy_false_accept_count"],
        "strict_reject_count": result["strict_reject_count"],
        "artifact_reject_count": result["artifact_reject_count"],
        "prediction_matched": result["prediction_matched"],
    }
    print(json.dumps(brief, ensure_ascii=False))
    if args.check:
        return 0 if result["pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
