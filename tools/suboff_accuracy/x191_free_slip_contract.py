#!/usr/bin/env python3
"""X191: strict specular free-slip contract for the X120 boundary probe.

This is an additive repair of the evidence contract identified as X133-F6.
It does not modify the production boundary or the X120 implementation.  The
production operator and the X120 wrapper are compared with an independently
constructed D3Q19 mirror map on direction-dependent non-equilibrium states.

The legacy X120 contract checks only total mass.  A masked reverse population
permutation therefore receives ``contract_pass=true`` even though it is not a
specular reflection.  X191 binds the mirror map, per-population output,
unmasked invariance, momentum invariants, source identities, and negative
controls to the checked-in evidence.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x191_free_slip_contract.py --run
    PYTHONPATH=src python3 tools/suboff_accuracy/x191_free_slip_contract.py --check
    PYTHONPATH=src python3 tools/suboff_accuracy/x191_free_slip_contract.py --self-test

No SUBOFF solver step, resistance coefficient, remote job, or GPU is used.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tensorlbm.boundary.boundaries3d import free_slip_cells_3d  # noqa: E402
from tensorlbm.external_open_boundary import non_equilibrium_far_field_bc_3d  # noqa: E402

SCHEMA = "suboff-accuracy/x191-free-slip-contract/v1"
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
EVIDENCE_JSON = DOC_DIR / "X191_free_slip_contract.json"
EVIDENCE_MD = DOC_DIR / "X191_free_slip_contract.md"
PREREG_JSON = DOC_DIR / "X191_prereg.json"
TARGET_X120 = "tools/suboff_accuracy/x120_boundary_variants.py"
TARGET_X133 = "tools/suboff_accuracy/x133_x120_adversarial_audit.py"
PRODUCTION_BC = "src/tensorlbm/boundary/boundaries3d.py"
FARFIELD_BC = "src/tensorlbm/external_open_boundary.py"
SOURCE_PATHS = (TARGET_X120, TARGET_X133, PRODUCTION_BC, FARFIELD_BC)

# Independent D3Q19 stencil declaration.  It is intentionally not imported
# from the production lattice module: the mirror map is the reference under
# test, not a second call to the same table.
D3Q19_C = (
    (0, 0, 0),
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
    (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
    (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
    (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1),
)
D3Q19_OPPOSITE = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
AXES = (0, 1, 2)
DTYPES = (torch.float32, torch.float64)
MASK_KINDS = ("empty", "single_cell", "axis_faces", "checkerboard")
SHAPE = (19, 6, 7, 8)
SEED = 1912026
U_IN = 0.06
REL_TOL = 1.0e-12
ABS_TOL = 1.0e-15
FLOAT32_INVARIANT_TOL = 1.0e-6
FLOAT64_INVARIANT_TOL = 1.0e-12
MUTATION_NAMES = (
    "mirror_map_swapped",
    "mirror_involution_false",
    "operator_max_abs_nonzero",
    "operator_exact_flag_false",
    "unmasked_delta_nonzero",
    "mass_invariant_large",
    "tangential_invariant_large",
    "normal_invariant_large",
    "wrapper_max_abs_nonzero",
    "wrapper_face_inactive",
    "legacy_contract_denied",
    "strict_wrong_operator_accepted",
    "wrong_operator_mass_delta_nonzero",
    "source_hash_zeroed",
    "prereg_hash_zeroed",
    "solver_steps_overclaim",
)


class ContractError(ValueError):
    """Raised when evidence violates the X191 strict contract."""


def _fail(message: str) -> None:
    raise ContractError(message)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _load_x120():
    path = REPO_ROOT / TARGET_X120
    spec = importlib.util.spec_from_file_location("x191_target_x120", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the X120 target module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mirror_indices(axis: int) -> tuple[int, ...]:
    if type(axis) is not int or axis not in AXES:
        raise ValueError("axis must be 0, 1, or 2")
    result = []
    for velocity in D3Q19_C:
        target = list(velocity)
        target[axis] *= -1
        result.append(D3Q19_C.index(tuple(target)))
    return tuple(result)


def mirror_record(axis: int) -> dict[str, Any]:
    mapping = _mirror_indices(axis)
    mismatched = 0
    for source, target in zip(D3Q19_C, (D3Q19_C[index] for index in mapping), strict=True):
        expected = list(source)
        expected[axis] *= -1
        mismatched += int(tuple(expected) != target)
    involution = all(mapping[mapping[index]] == index for index in range(19))
    bijective = len(set(mapping)) == 19
    return {
        "axis": axis,
        "mapping": list(mapping),
        "directions": 19,
        "mismatched_directions": mismatched,
        "involution": involution,
        "bijective": bijective,
        "mapping_sha256": _canonical_sha256(list(mapping)),
    }


def _validate_tensor_and_mask(f: torch.Tensor, mask: torch.Tensor, axis: int) -> None:
    if f.ndim != 4 or f.shape[0] != 19:
        raise ValueError("f must have shape (19,nz,ny,nx)")
    if mask.shape != f.shape[1:] or mask.dtype != torch.bool:
        raise ValueError("mask must be boolean with shape (nz,ny,nx)")
    if axis not in AXES:
        raise ValueError("axis must be 0, 1, or 2")
    if not f.is_floating_point():
        raise TypeError("f must have a floating dtype")
    if not bool(torch.isfinite(f).all()):
        raise ValueError("f must be finite")


def exact_free_slip(f: torch.Tensor, mask: torch.Tensor, axis: int) -> torch.Tensor:
    """Independent specular permutation: flip only the wall-normal velocity."""
    _validate_tensor_and_mask(f, mask, axis)
    mirror = torch.tensor(_mirror_indices(axis), dtype=torch.int64, device=f.device)
    return torch.where(mask.unsqueeze(0), f[mirror], f)


def _make_mask(kind: str, axis: int) -> torch.Tensor:
    if kind not in MASK_KINDS:
        raise ValueError("unknown mask kind")
    mask = torch.zeros(SHAPE[1:], dtype=torch.bool)
    if kind == "single_cell":
        mask[2, 3, 4] = True
    elif kind == "axis_faces":
        spatial_axis = 2 - axis
        if spatial_axis == 0:
            mask[0, :, :] = True
            mask[-1, :, :] = True
        elif spatial_axis == 1:
            mask[:, 0, :] = True
            mask[:, -1, :] = True
        else:
            mask[:, :, 0] = True
            mask[:, :, -1] = True
    elif kind == "checkerboard":
        zz, yy, xx = torch.meshgrid(
            torch.arange(SHAPE[1]), torch.arange(SHAPE[2]), torch.arange(SHAPE[3]), indexing="ij"
        )
        mask = (zz + 2 * yy + 3 * xx) % 5 == 0
    return mask


def direction_dependent_state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Seeded non-equilibrium state with direction-dependent populations."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    base = torch.rand(SHAPE, generator=generator, dtype=torch.float64) + 0.05
    z = torch.arange(SHAPE[1], dtype=torch.float64)[:, None, None]
    y = torch.arange(SHAPE[2], dtype=torch.float64)[None, :, None]
    x = torch.arange(SHAPE[3], dtype=torch.float64)[None, None, :]
    for direction in range(19):
        phase = (direction + 1) * (0.31 * x + 0.17 * y - 0.23 * z)
        base[direction] += 1.0e-3 * torch.sin(phase + 0.07 * direction)
    return base.to(dtype=dtype)


def _wall_moments(f: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    selected = f[:, mask].to(torch.float64)
    if selected.shape[1] == 0:
        return torch.zeros(4, dtype=torch.float64), torch.zeros((0, 4), dtype=torch.float64)
    c = torch.tensor(D3Q19_C, dtype=torch.float64)
    mass = selected.sum(dim=0)
    momentum = (selected.unsqueeze(1) * c.unsqueeze(2)).sum(dim=0).transpose(0, 1)
    return mass, momentum


def _max_relative(left: torch.Tensor, right: torch.Tensor, floor: float = 1.0e-30) -> float:
    if left.numel() == 0:
        return 0.0
    return float(((left - right).abs() / torch.maximum(left.abs(), torch.tensor(floor))).max())


def operator_case(axis: int, dtype: torch.dtype, mask_kind: str) -> dict[str, Any]:
    state = direction_dependent_state(dtype)
    mask = _make_mask(mask_kind, axis)
    production = free_slip_cells_3d(state, mask, axis=axis)
    reference = exact_free_slip(state, mask, axis=axis)
    delta = production - reference
    unmasked_delta = torch.where(mask.unsqueeze(0), torch.zeros_like(delta), delta)
    mass_before, momentum_before = _wall_moments(state, mask)
    mass_after, momentum_after = _wall_moments(production, mask)
    tangential = [component for component in range(3) if component != axis]
    mass_error = _max_relative(mass_after, mass_before)
    normal_error = _max_relative(momentum_after[:, axis], -momentum_before[:, axis])
    tangential_errors = [
        _max_relative(momentum_after[:, component], momentum_before[:, component])
        for component in tangential
    ]
    tolerance = FLOAT32_INVARIANT_TOL if dtype == torch.float32 else FLOAT64_INVARIANT_TOL
    return {
        "case_id": f"axis{axis}_{str(dtype).split('.')[-1]}_{mask_kind}",
        "axis": axis,
        "dtype": str(dtype).split(".")[-1],
        "mask_kind": mask_kind,
        "mask_cells": int(mask.sum()),
        "input_sha256": _tensor_sha256(state),
        "production_sha256": _tensor_sha256(production),
        "reference_sha256": _tensor_sha256(reference),
        "max_abs_difference": float(delta.abs().max()),
        "exact_equal": bool(torch.equal(production, reference)),
        "changed_populations": int(torch.count_nonzero(production - state)),
        "unmasked_max_abs_difference": float(unmasked_delta.abs().max()),
        "mass_invariant_rel_error": mass_error,
        "normal_momentum_flip_rel_error": normal_error,
        "tangential_momentum_rel_errors": tangential_errors,
        "invariant_tolerance": tolerance,
        "invariants_within_tolerance": bool(
            max([mass_error, normal_error, *tangential_errors]) <= tolerance
        ),
    }


def operator_matrix() -> dict[str, Any]:
    mirrors = [mirror_record(axis) for axis in AXES]
    cases = [operator_case(axis, dtype, kind) for axis in AXES for dtype in DTYPES for kind in MASK_KINDS]
    return {
        "mirror_maps": mirrors,
        "cases": cases,
        "n_cases": len(cases),
        "n_exact": sum(case["exact_equal"] for case in cases),
        "n_invariants_within_tolerance": sum(case["invariants_within_tolerance"] for case in cases),
        "max_abs_difference": max(case["max_abs_difference"] for case in cases),
        "max_unmasked_difference": max(case["unmasked_max_abs_difference"] for case in cases),
        "max_invariant_rel_error": max(
            max(
                [case["mass_invariant_rel_error"], case["normal_momentum_flip_rel_error"]]
                + case["tangential_momentum_rel_errors"]
            )
            for case in cases
        ),
    }


def _face_slice(face: str) -> tuple[slice | int, slice | int, slice | int]:
    return {
        "x-": (slice(None), slice(None), 0),
        "x+": (slice(None), slice(None), -1),
        "y-": (slice(None), 0, slice(None)),
        "y+": (slice(None), -1, slice(None)),
        "z-": (0, slice(None), slice(None)),
        "z+": (-1, slice(None), slice(None)),
    }[face]


def _face_mask(face: str, shape: tuple[int, int, int] = SHAPE[1:]) -> torch.Tensor:
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[_face_slice(face)] = True
    return mask


def _independent_x120_free_slip(state: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    out = non_equilibrium_far_field_bc_3d(state, u_in=U_IN, faces=("x-", "x+"))
    rows = []
    for axis, face in ((1, "y-"), (1, "y+"), (2, "z-"), (2, "z+")):
        before = out
        out = exact_free_slip(out, _face_mask(face, tuple(state.shape[1:])), axis)
        delta = out - before
        rows.append({
            "face": face,
            "axis": axis,
            "changed_populations": int(torch.count_nonzero(delta)),
            "max_abs_difference": float(delta.abs().max()),
            "nontrivial": bool(torch.count_nonzero(delta) > 0),
        })
    return out, rows


def wrapper_probe() -> dict[str, Any]:
    x120 = _load_x120()
    state = direction_dependent_state(torch.float64)
    reference, faces = _independent_x120_free_slip(state)
    production_wrapper = x120.apply_boundary_variant(state, "free_slip_sides", U_IN)
    delta = production_wrapper - reference
    x_only = non_equilibrium_far_field_bc_3d(state, u_in=U_IN, faces=("x-", "x+"))
    legacy_state = x120._synthetic_state()
    legacy_x_only = non_equilibrium_far_field_bc_3d(legacy_state, u_in=U_IN, faces=("x-", "x+"))
    legacy_reference, _ = _independent_x120_free_slip(legacy_state)
    return {
        "seed": SEED,
        "shape": list(SHAPE),
        "dtype": "float64",
        "input_sha256": _tensor_sha256(state),
        "production_wrapper_sha256": _tensor_sha256(production_wrapper),
        "independent_reference_sha256": _tensor_sha256(reference),
        "max_abs_difference": float(delta.abs().max()),
        "exact_equal": bool(torch.equal(production_wrapper, reference)),
        "faces": faces,
        "n_nontrivial_faces": sum(row["nontrivial"] for row in faces),
        "x_only_sha256": _tensor_sha256(x_only),
        "legacy_direction_independent_changed_populations": int(
            torch.count_nonzero(legacy_reference - legacy_x_only)
        ),
    }


def _wrong_operator(f: torch.Tensor, mask: torch.Tensor, axis: int, kind: str) -> torch.Tensor:
    del axis
    if kind == "reverse":
        reverse = torch.arange(18, -1, -1, device=f.device)
        return torch.where(mask.unsqueeze(0), f[reverse], f)
    if kind == "noop":
        return f
    if kind == "bounce_back":
        opposite = torch.tensor(D3Q19_OPPOSITE, dtype=torch.int64, device=f.device)
        return torch.where(mask.unsqueeze(0), f[opposite], f)
    raise ValueError("unknown wrong operator")


def _apply_wrong_to_wrapper(state: torch.Tensor, kind: str) -> torch.Tensor:
    out = non_equilibrium_far_field_bc_3d(state, u_in=U_IN, faces=("x-", "x+"))
    for axis, face in ((1, "y-"), (1, "y+"), (2, "z-"), (2, "z+")):
        out = _wrong_operator(out, _face_mask(face), axis, kind)
    return out


def wrong_operator_controls() -> dict[str, Any]:
    x120 = _load_x120()
    state = direction_dependent_state(torch.float64)
    reference, _ = _independent_x120_free_slip(state)
    original = x120.free_slip_cells_3d

    def reverse(f: torch.Tensor, mask: torch.Tensor, axis: int = 0) -> torch.Tensor:
        return _wrong_operator(f, mask, axis, "reverse")

    x120.free_slip_cells_3d = reverse
    try:
        legacy_probe = x120.synthetic_probe()
    finally:
        x120.free_slip_cells_3d = original
    legacy_row = next(row for row in legacy_probe["rows"] if row["variant"] == "free_slip_sides")

    rows = []
    for kind in ("reverse", "noop", "bounce_back"):
        out = _apply_wrong_to_wrapper(state, kind)
        delta = out - reference
        mass_delta = float(out.sum() - reference.sum())
        rows.append({
            "operator": kind,
            "output_sha256": _tensor_sha256(out),
            "reference_sha256": _tensor_sha256(reference),
            "max_abs_difference_vs_specular": float(delta.abs().max()),
            "changed_populations_vs_specular": int(torch.count_nonzero(delta)),
            "mass_delta_vs_specular": mass_delta,
            "legacy_mass_only_accepts": bool(abs(mass_delta) <= 1.0e-12),
            "strict_specular_accepts": bool(torch.equal(out, reference)),
        })
    return {
        "legacy_x120_contract_pass_for_reverse": bool(legacy_row["contract_pass"]),
        "legacy_x120_reported_active_for_reverse": bool(legacy_row["active"]),
        "legacy_x120_mass_delta_for_reverse": float(legacy_row["mass_delta"]),
        "rows": rows,
        "n_legacy_mass_only_accepts": sum(row["legacy_mass_only_accepts"] for row in rows),
        "n_strict_specular_accepts": sum(row["strict_specular_accepts"] for row in rows),
    }


def source_hashes() -> dict[str, str]:
    return {path: _sha256_file(REPO_ROOT / path) for path in SOURCE_PATHS}


def core_payload(created_at: str | None = None) -> dict[str, Any]:
    matrix = operator_matrix()
    wrapper = wrapper_probe()
    wrong = wrong_operator_controls()
    return {
        "schema": SCHEMA,
        "created_at": created_at or _utc_now(),
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "C_T": None,
            "C_T_ref": None,
            "rel_err": None,
            "stationarity": "not_applicable_contract_audit",
        },
        "prereg": {
            "path": "docs/suboff_accuracy/X191_prereg.json",
            "sha256": _sha256_file(PREREG_JSON),
        },
        "sources": source_hashes(),
        "mirror_maps": matrix["mirror_maps"],
        "operator_matrix": matrix,
        "wrapper_probe": wrapper,
        "wrong_operator_controls": wrong,
        "adjudication": {
            "legacy_mass_only_false_accept_confirmed": bool(
                wrong["legacy_x120_contract_pass_for_reverse"]
                and wrong["n_legacy_mass_only_accepts"] == 3
            ),
            "strict_gate_rejects_all_wrong_operators": bool(wrong["n_strict_specular_accepts"] == 0),
            "production_operator_matches_independent_reference": bool(
                matrix["n_exact"] == 24 and matrix["max_abs_difference"] == 0.0
            ),
            "production_wrapper_matches_independent_reference": bool(
                wrapper["exact_equal"] and wrapper["n_nontrivial_faces"] == 4
            ),
            "label": "LEGACY_FALSE_ACCEPT_CONFIRMED_STRICT_CONTRACT_REPAIRED",
        },
    }


def _typed_equal(actual: Any, expected: Any, name: str = "root") -> float:
    maximum = 0.0
    if type(expected) is dict:
        if type(actual) is not dict or set(actual) != set(expected):
            _fail(f"{name}: key set mismatch")
        for key in expected:
            maximum = max(maximum, _typed_equal(actual[key], expected[key], f"{name}.{key}"))
        return maximum
    if type(expected) is list:
        if type(actual) is not list or len(actual) != len(expected):
            _fail(f"{name}: list length mismatch")
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            maximum = max(maximum, _typed_equal(got, want, f"{name}[{index}]"))
        return maximum
    if type(expected) is bool:
        if type(actual) is not bool or actual is not expected:
            _fail(f"{name}: boolean mismatch")
        return 0.0
    if type(expected) is int:
        if type(actual) is not int or actual != expected:
            _fail(f"{name}: integer mismatch")
        return 0.0
    if type(expected) is float:
        if type(actual) is not float or not math.isfinite(actual):
            _fail(f"{name}: expected finite float")
        if not math.isclose(float(actual), expected, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            _fail(f"{name}: float mismatch")
        return abs(float(actual) - expected)
    if type(actual) is not type(expected) or actual != expected:
        _fail(f"{name}: value/type mismatch")
    return 0.0


def _set_path(payload: dict[str, Any], path: str, value: Any) -> None:
    head, separator, tail = path.partition(".")
    target: Any = payload[head]
    if not separator:
        payload[head] = value
        return
    if isinstance(target, dict) and tail in target:
        target[tail] = value
        return
    parts = tail.split(".")
    for part in parts[:-1]:
        target = target[int(part)] if isinstance(target, list) else target[part]
    last = parts[-1]
    if isinstance(target, list):
        target[int(last)] = value
    else:
        target[last] = value


def _mutation_specs() -> tuple[tuple[str, str, Any], ...]:
    return (
        ("mirror_map_swapped", "mirror_maps.0.mapping.0", 1),
        ("mirror_involution_false", "mirror_maps.0.involution", False),
        ("operator_max_abs_nonzero", "operator_matrix.cases.0.max_abs_difference", 1.0),
        ("operator_exact_flag_false", "operator_matrix.cases.0.exact_equal", False),
        ("unmasked_delta_nonzero", "operator_matrix.cases.0.unmasked_max_abs_difference", 1.0),
        ("mass_invariant_large", "operator_matrix.cases.0.mass_invariant_rel_error", 1.0),
        ("tangential_invariant_large", "operator_matrix.cases.0.tangential_momentum_rel_errors.0", 1.0),
        ("normal_invariant_large", "operator_matrix.cases.0.normal_momentum_flip_rel_error", 1.0),
        ("wrapper_max_abs_nonzero", "wrapper_probe.max_abs_difference", 1.0),
        ("wrapper_face_inactive", "wrapper_probe.faces.0.changed_populations", 0),
        ("legacy_contract_denied", "wrong_operator_controls.legacy_x120_contract_pass_for_reverse", False),
        ("strict_wrong_operator_accepted", "wrong_operator_controls.rows.0.strict_specular_accepts", True),
        ("wrong_operator_mass_delta_nonzero", "wrong_operator_controls.rows.0.mass_delta_vs_specular", 1.0),
        ("source_hash_zeroed", "sources." + TARGET_X120, "0" * 64),
        ("prereg_hash_zeroed", "prereg.sha256", "0" * 64),
        ("solver_steps_overclaim", "scope.solver_steps", 1),
    )


def validate_core(payload: dict[str, Any]) -> float:
    """Recompute every numerical and provenance field from source."""
    if type(payload) is not dict:
        _fail("payload must be an object")
    expected = core_payload(str(payload.get("created_at", "")))
    allowed_extra = {"mutation_campaign", "legal_controls", "canonical_sha256"}
    if not set(payload) <= set(expected) | allowed_extra:
        _fail("root: unexpected key")
    actual = {key: payload[key] for key in expected}
    return _typed_equal(actual, expected)


def mutation_campaign() -> list[dict[str, Any]]:
    canonical = core_payload("2026-12-30T00:00:00+00:00")
    rows = []
    for name, path, value in _mutation_specs():
        mutated = copy.deepcopy(canonical)
        _set_path(mutated, path, value)
        try:
            validate_core(mutated)
        except ContractError as exc:
            accepted = False
            error = str(exc)
        else:
            accepted = True
            error = None
        rows.append({"id": name, "path": path, "strict_accepted": accepted, "error": error})
    return rows


def legal_controls() -> list[dict[str, Any]]:
    canonical = core_payload("2026-12-30T00:00:00+00:00")

    def reverse_dict_order(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: reverse_dict_order(value[key]) for key in reversed(list(value))}
        if isinstance(value, list):
            return [reverse_dict_order(item) for item in value]
        return value

    controls = {
        "canonical": canonical,
        "deep_copy": copy.deepcopy(canonical),
        "json_roundtrip": json.loads(json.dumps(canonical, allow_nan=False)),
        "reversed_dict_order": reverse_dict_order(canonical),
    }
    rows = []
    for name, value in controls.items():
        try:
            validate_core(value)
        except ContractError as exc:
            accepted = False
            error = str(exc)
        else:
            accepted = True
            error = None
        rows.append({"id": name, "strict_accepted": accepted, "error": error})
    return rows


def build_payload(created_at: str | None = None) -> dict[str, Any]:
    payload = core_payload(created_at)
    payload["mutation_campaign"] = mutation_campaign()
    payload["legal_controls"] = legal_controls()
    payload["canonical_sha256"] = _canonical_sha256(payload)
    return payload


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    maximum = validate_core(payload)
    expected_mutations = mutation_campaign()
    expected_controls = legal_controls()
    maximum = max(maximum, _typed_equal(payload["mutation_campaign"], expected_mutations, "mutation_campaign"))
    maximum = max(maximum, _typed_equal(payload["legal_controls"], expected_controls, "legal_controls"))
    canonical = copy.deepcopy(payload)
    canonical.pop("canonical_sha256", None)
    if payload.get("canonical_sha256") != _canonical_sha256(canonical):
        _fail("canonical_sha256 mismatch")
    n_rejected = sum(not row["strict_accepted"] for row in payload["mutation_campaign"])
    n_controls = sum(row["strict_accepted"] for row in payload["legal_controls"])
    if n_rejected != len(MUTATION_NAMES) or n_controls != 4:
        _fail("mutation/control adjudication mismatch")
    return {
        "max_recomputation_difference": maximum,
        "mutations_rejected": n_rejected,
        "mutations_total": len(MUTATION_NAMES),
        "legal_controls_accepted": n_controls,
        "legal_controls_total": 4,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    matrix = payload["operator_matrix"]
    wrapper = payload["wrapper_probe"]
    wrong = payload["wrong_operator_controls"]
    lines = [
        "# X191 — strict specular free-slip evidence contract",
        "",
        "## Scope and reference qualification",
        "",
        "- Additive repair of the X133-F6 evidence-contract defect; no existing file is modified.",
        "- Reference: independent D3Q19 mirror map defined by flipping only the wall-normal velocity component.",
        "- Production references: `free_slip_cells_3d` and the X120 `free_slip_sides` wrapper.",
        "- No SUBOFF solver step, C_T, stationarity assessment, remote job, or GPU is used.",
        "- The experimental resistance anchor is not applicable to this algebraic contract audit.",
        "",
        "## Results",
        "",
        f"- Mirror directions exact: **{sum(row['mismatched_directions'] == 0 for row in matrix['mirror_maps'])}/3 axes, 19/19 directions each**.",
        f"- Production operator cases exactly equal to the independent reference: **{matrix['n_exact']}/{matrix['n_cases']}**.",
        f"- Maximum production/reference population difference: **{matrix['max_abs_difference']:.3e}**.",
        f"- Maximum unmasked-cell difference: **{matrix['max_unmasked_difference']:.3e}**.",
        f"- Maximum invariant relative error: **{matrix['max_invariant_rel_error']:.3e}**.",
        f"- Direction-dependent X120 wrapper: **{wrapper['n_nontrivial_faces']}/4** lateral faces nontrivial; max difference **{wrapper['max_abs_difference']:.3e}**.",
        f"- Legacy X120 direction-independent probe: exact specular operator changes **{wrapper['legacy_direction_independent_changed_populations']}** populations relative to the x-only reference.",
        f"- Legacy mass-only contract accepts the reverse permutation: **{wrong['legacy_x120_contract_pass_for_reverse']}**.",
        f"- Legacy mass-only predicate accepts wrong operators: **{wrong['n_legacy_mass_only_accepts']}/3**; strict specular gate accepts **{wrong['n_strict_specular_accepts']}/3**.",
        "",
        "### Wrong-operator controls",
        "",
        "| operator | mass delta vs specular | max abs difference | legacy mass-only | strict specular |",
        "|---|---:|---:|:---:|:---:|",
    ]
    for row in wrong["rows"]:
        lines.append(
            f"| {row['operator']} | {row['mass_delta_vs_specular']:.3e} | "
            f"{row['max_abs_difference_vs_specular']:.3e} | {row['legacy_mass_only_accepts']} | "
            f"{row['strict_specular_accepts']} |"
        )
    lines += [
        "",
        "## Evidence-gate replay",
        "",
        f"- Predeclared single-concept mutations rejected: **{sum(not row['strict_accepted'] for row in payload['mutation_campaign'])}/{len(payload['mutation_campaign'])}**.",
        f"- Semantics-preserving controls accepted: **{sum(row['strict_accepted'] for row in payload['legal_controls'])}/{len(payload['legal_controls'])}**.",
        "",
        "## Interpretation limits",
        "",
        "This repair establishes the correctness of the free-slip operator contract and the admissibility of its synthetic evidence. It does not establish a physical far-field boundary sensitivity bound, a stationary C_T, or main-anchor experimental accuracy. Independent review remains required.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x191_free_slip_contract.py --run",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x191_free_slip_contract.py --check",
        "PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x191_test_free_slip_contract.py",
        "```",
        "",
        "Status: pending independent review.",
        "",
    ]
    return "\n".join(lines)


def _write_outputs(payload: dict[str, Any]) -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    EVIDENCE_MD.write_text(render_markdown(payload), encoding="utf-8")


def _strict_json_load(path: Path) -> Any:
    def no_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                _fail(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        _fail(f"non-standard JSON numeric constant: {value}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicate, parse_constant=reject_constant)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="regenerate deterministic numerical evidence")
    mode.add_argument("--check", action="store_true", help="strictly validate checked-in evidence")
    mode.add_argument("--self-test", action="store_true", help="run operator and wrong-control probes only")
    args = parser.parse_args(argv)
    if args.run:
        payload = build_payload()
        _write_outputs(payload)
        print(json.dumps({"mode": "run", "evidence": str(EVIDENCE_JSON.relative_to(REPO_ROOT)), "canonical_sha256": payload["canonical_sha256"]}))
        return 0
    if args.self_test:
        matrix = operator_matrix()
        wrong = wrong_operator_controls()
        print(json.dumps({
            "mode": "self-test",
            "operator_exact": matrix["n_exact"],
            "operator_cases": matrix["n_cases"],
            "legacy_accepts": wrong["n_legacy_mass_only_accepts"],
            "strict_accepts_wrong": wrong["n_strict_specular_accepts"],
        }))
        return 0
    payload = _strict_json_load(EVIDENCE_JSON)
    result = validate_payload(payload)
    print(json.dumps({"mode": "check", "strict_accepted": True, **result}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
