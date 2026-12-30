#!/usr/bin/env python3
"""X194: adversarial audit of the X191 free-slip evidence gate.

The target gate recomputes the algebraic operator evidence, but it accepts a
self-consistent prereg hash without parsing the prereg and echoes the evidence
``created_at`` value.  This audit reproduces those false accepts and adds a
strict semantic/temporal gate.  It does not modify the target or production
boundary implementation.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x194_x191_prereg_audit.py --run
    PYTHONPATH=src python3 tools/suboff_accuracy/x194_x191_prereg_audit.py --check
    PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x194_test_x191_prereg_audit.py

No SUBOFF solver step, resistance coefficient, remote job, or GPU is used.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import sys
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x191_free_slip_contract as target  # noqa: E402
from tensorlbm.boundary.boundaries3d import free_slip_cells_3d  # noqa: E402

SCHEMA = "suboff-accuracy/x194-x191-prereg-audit/v1"
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
TARGET_EVIDENCE = DOC_DIR / "X191_free_slip_contract.json"
TARGET_PREREG = DOC_DIR / "X191_prereg.json"
TARGET_TOOL = REPO_ROOT / "tools" / "suboff_accuracy" / "x191_free_slip_contract.py"
AUDIT_JSON = DOC_DIR / "X194_x191_prereg_audit.json"
AUDIT_MD = DOC_DIR / "X194_x191_prereg_audit.md"
AUDIT_PREREG = DOC_DIR / "X194_prereg.json"

# Declared separately from the target module.  The ordering is the conventional
# D3Q19 ordering used by the production tensor layout.
STENCIL = (
    (0, 0, 0),
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
    (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
    (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
    (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1),
)
AXES = (0, 1, 2)
DTYPES = (torch.float32, torch.float64)
MASK_KINDS = ("empty", "single_cell", "axis_faces", "checkerboard")
SHAPE = (19, 4, 5, 6)
PREREG_KEYS = {
    "lane", "kind", "target", "hypothesis", "predicted_sign",
    "predicted_magnitude", "distinguishing_experiment",
    "falsification_condition", "planned_runs", "created_at", "scope",
}
MUTATION_NAMES = (
    "prereg_lane_changed",
    "prereg_kind_changed",
    "prereg_target_changed",
    "prereg_hypothesis_empty",
    "prereg_predicted_sign_empty",
    "prereg_predicted_magnitude_empty",
    "prereg_distinguishing_experiment_empty",
    "prereg_falsification_empty",
    "prereg_planned_runs_empty",
    "prereg_created_at_invalid",
    "evidence_created_at_invalid",
    "evidence_created_at_backdated",
)


class ContractError(ValueError):
    """Raised when audit evidence violates the X194 strict contract."""


def _fail(message: str) -> None:
    raise ContractError(message)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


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

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=no_duplicate,
        parse_constant=reject_constant,
    )


def _parse_utc(value: Any, name: str) -> dt.datetime:
    if type(value) is not str or not value:
        _fail(f"{name}: expected a non-empty UTC ISO timestamp")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ContractError(f"{name}: invalid ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        _fail(f"{name}: timestamp must be explicitly UTC")
    return parsed


def validate_prereg(prereg: Any, evidence_created_at: Any) -> dict[str, Any]:
    """Validate the frozen X191 prereg semantics and temporal ordering."""
    if type(prereg) is not dict:
        _fail("prereg: expected an object")
    if set(prereg) != PREREG_KEYS:
        _fail("prereg: key set mismatch")
    if prereg["lane"] != "X191":
        _fail("prereg.lane: expected X191")
    if prereg["kind"] != "audit":
        _fail("prereg.kind: expected audit")
    if prereg["target"] != "X133-F6 / X120 free-slip evidence contract":
        _fail("prereg.target: unexpected audit target")
    for key in ("hypothesis", "predicted_sign", "distinguishing_experiment", "scope"):
        if type(prereg[key]) is not str or not prereg[key].strip():
            _fail(f"prereg.{key}: expected non-empty text")
    if type(prereg["predicted_magnitude"]) is not dict or not prereg["predicted_magnitude"]:
        _fail("prereg.predicted_magnitude: expected a non-empty object")
    for key in ("falsification_condition", "planned_runs"):
        value = prereg[key]
        if type(value) is not list or not value:
            _fail(f"prereg.{key}: expected a non-empty list")
        if any(type(item) is not str or not item.strip() for item in value):
            _fail(f"prereg.{key}: entries must be non-empty text")
    prereg_time = _parse_utc(prereg["created_at"], "prereg.created_at")
    evidence_time = _parse_utc(evidence_created_at, "evidence.created_at")
    if evidence_time < prereg_time:
        _fail("evidence.created_at: precedes prereg.created_at")
    return {
        "prereg_created_at": prereg["created_at"],
        "evidence_created_at": evidence_created_at,
        "ordering_ok": True,
    }


@contextmanager
def _target_prereg(path: Path) -> Iterator[None]:
    original = target.PREREG_JSON
    target.PREREG_JSON = path
    try:
        yield
    finally:
        target.PREREG_JSON = original


@contextmanager
def _cached_target_components() -> Iterator[None]:
    """Memoize deterministic target subroutines without changing gate logic."""
    names = ("operator_matrix", "wrapper_probe", "wrong_operator_controls", "source_hashes")
    originals = {name: getattr(target, name) for name in names}
    for name, function in originals.items():
        setattr(target, name, lru_cache(maxsize=1)(function))
    try:
        yield
    finally:
        for name, function in originals.items():
            setattr(target, name, function)


def _target_accepts(payload: dict[str, Any], prereg_path: Path) -> tuple[bool, str | None]:
    try:
        with _target_prereg(prereg_path):
            target.validate_payload(payload)
    except Exception as exc:  # target failures are evidence, not audit crashes
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _strict_semantic_validate(
    payload: dict[str, Any], prereg_path: Path, target_accepted: bool, target_error: str | None
) -> dict[str, Any]:
    if not target_accepted:
        raise ContractError(f"target gate rejected evidence: {target_error}")
    prereg = _strict_json_load(prereg_path)
    ordering = validate_prereg(prereg, payload.get("created_at"))
    if payload.get("prereg", {}).get("sha256") != _sha256_file(prereg_path):
        _fail("prereg.sha256: does not match prereg file")
    return {"target_accepted": True, **ordering}


def strict_validate(payload: dict[str, Any], prereg_path: Path = TARGET_PREREG) -> dict[str, Any]:
    """Layer semantic/temporal checks over the target numerical replay."""
    accepted, error = _target_accepts(payload, prereg_path)
    return _strict_semantic_validate(payload, prereg_path, accepted, error)


def _mirror_indices(axis: int) -> tuple[int, ...]:
    if type(axis) is not int or axis not in AXES:
        raise ValueError("axis must be 0, 1, or 2")
    mapping = []
    for velocity in STENCIL:
        reflected = list(velocity)
        reflected[axis] *= -1
        mapping.append(STENCIL.index(tuple(reflected)))
    return tuple(mapping)


def _mask(kind: str, axis: int) -> torch.Tensor:
    mask = torch.zeros(SHAPE[1:], dtype=torch.bool)
    if kind == "single_cell":
        mask[1, 2, 3] = True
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
        mask = (zz + yy + 2 * xx) % 4 == 0
    return mask


def _state(dtype: torch.dtype) -> torch.Tensor:
    base = torch.arange(torch.tensor(SHAPE).prod().item(), dtype=torch.float64)
    base = (base % 37 + 1).reshape(SHAPE) / 29.0
    z = torch.arange(SHAPE[1], dtype=torch.float64)[:, None, None]
    y = torch.arange(SHAPE[2], dtype=torch.float64)[None, :, None]
    x = torch.arange(SHAPE[3], dtype=torch.float64)[None, None, :]
    for direction in range(19):
        base[direction] += 0.01 * torch.sin((direction + 1) * (0.3 * x + 0.2 * y - 0.1 * z))
    return base.to(dtype=dtype)


def independent_mirror_replay() -> dict[str, Any]:
    """Replay 24 production cases against a separately declared mirror map."""
    rows = []
    for axis in AXES:
        mirror = torch.tensor(_mirror_indices(axis), dtype=torch.int64)
        for dtype in DTYPES:
            state = _state(dtype)
            for kind in MASK_KINDS:
                mask = _mask(kind, axis)
                reference = torch.where(mask.unsqueeze(0), state[mirror], state)
                production = free_slip_cells_3d(state, mask, axis=axis)
                delta = production - reference
                rows.append({
                    "case_id": f"axis{axis}_{str(dtype).split('.')[-1]}_{kind}",
                    "axis": axis,
                    "dtype": str(dtype).split(".")[-1],
                    "mask_kind": kind,
                    "mask_cells": int(mask.sum()),
                    "max_abs_difference": float(delta.abs().max()),
                    "exact_equal": bool(torch.equal(production, reference)),
                    "input_sha256": _tensor_sha256(state),
                    "production_sha256": _tensor_sha256(production),
                    "reference_sha256": _tensor_sha256(reference),
                })
    return {
        "reference": "separately declared D3Q19 stencil; flip only the wall-normal component",
        "shape": list(SHAPE),
        "cases": rows,
        "n_cases": len(rows),
        "n_exact": sum(row["exact_equal"] for row in rows),
        "max_abs_difference": max(row["max_abs_difference"] for row in rows),
    }


def _mutation_specs() -> tuple[tuple[str, str, str, Any], ...]:
    return (
        ("prereg_lane_changed", "prereg", "lane", "X999"),
        ("prereg_kind_changed", "prereg", "kind", "hypothesis"),
        ("prereg_target_changed", "prereg", "target", "wrong target"),
        ("prereg_hypothesis_empty", "prereg", "hypothesis", ""),
        ("prereg_predicted_sign_empty", "prereg", "predicted_sign", ""),
        ("prereg_predicted_magnitude_empty", "prereg", "predicted_magnitude", {}),
        ("prereg_distinguishing_experiment_empty", "prereg", "distinguishing_experiment", ""),
        ("prereg_falsification_empty", "prereg", "falsification_condition", []),
        ("prereg_planned_runs_empty", "prereg", "planned_runs", []),
        ("prereg_created_at_invalid", "prereg", "created_at", "not-a-date"),
        ("evidence_created_at_invalid", "evidence", "created_at", "not-a-date"),
        ("evidence_created_at_backdated", "evidence", "created_at", "2020-01-01T00:00:00+00:00"),
    )


def _refresh_hashes(payload: dict[str, Any], prereg_path: Path) -> None:
    payload["prereg"]["sha256"] = _sha256_file(prereg_path)
    canonical = copy.deepcopy(payload)
    canonical.pop("canonical_sha256", None)
    payload["canonical_sha256"] = _canonical_sha256(canonical)


def _mutation_campaign() -> list[dict[str, Any]]:
    canonical_payload = _strict_json_load(TARGET_EVIDENCE)
    canonical_prereg = _strict_json_load(TARGET_PREREG)
    rows = []
    for name, location, key, value in _mutation_specs():
        payload = copy.deepcopy(canonical_payload)
        prereg = copy.deepcopy(canonical_prereg)
        with tempfile.TemporaryDirectory(prefix="x194_") as temporary:
            prereg_path = TARGET_PREREG
            if location == "prereg":
                prereg[key] = value
                prereg_path = Path(temporary) / "prereg.json"
                prereg_path.write_text(
                    json.dumps(prereg, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            else:
                payload[key] = value
            _refresh_hashes(payload, prereg_path)
            target_accepted, target_error = _target_accepts(payload, prereg_path)
            try:
                _strict_semantic_validate(payload, prereg_path, target_accepted, target_error)
            except Exception as exc:
                strict_accepted = False
                strict_error = f"{type(exc).__name__}: {exc}"
            else:
                strict_accepted = True
                strict_error = None
            rows.append({
                "id": name,
                "location": location,
                "field": key,
                "target_accepted": target_accepted,
                "target_error": target_error,
                "strict_accepted": strict_accepted,
                "strict_error": strict_error,
            })
    return rows


def _reverse_dict_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_dict_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_dict_order(item) for item in value]
    return value


def _legal_controls() -> list[dict[str, Any]]:
    canonical = _strict_json_load(TARGET_EVIDENCE)
    controls = {
        "canonical": canonical,
        "deep_copy": copy.deepcopy(canonical),
        "json_roundtrip": json.loads(json.dumps(canonical, allow_nan=False)),
        "reversed_dict_order": _reverse_dict_order(canonical),
    }
    rows = []
    for name, payload in controls.items():
        target_accepted, target_error = _target_accepts(payload, TARGET_PREREG)
        try:
            _strict_semantic_validate(payload, TARGET_PREREG, target_accepted, target_error)
        except Exception as exc:
            strict_accepted = False
            strict_error = f"{type(exc).__name__}: {exc}"
        else:
            strict_accepted = True
            strict_error = None
        rows.append({
            "id": name,
            "target_accepted": target_accepted,
            "target_error": target_error,
            "strict_accepted": strict_accepted,
            "strict_error": strict_error,
        })
    return rows


def core_payload(created_at: str | None = None) -> dict[str, Any]:
    with _cached_target_components():
        mutations = _mutation_campaign()
        controls = _legal_controls()
    replay = independent_mirror_replay()
    return {
        "schema": SCHEMA,
        "created_at": created_at or dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "C_T": None,
            "C_T_ref": None,
            "rel_err": None,
            "stationarity": "not_applicable_evidence_audit",
        },
        "target": {
            "evidence_path": "docs/suboff_accuracy/X191_free_slip_contract.json",
            "evidence_sha256": _sha256_file(TARGET_EVIDENCE),
            "prereg_path": "docs/suboff_accuracy/X191_prereg.json",
            "prereg_sha256": _sha256_file(TARGET_PREREG),
            "tool_path": "tools/suboff_accuracy/x191_free_slip_contract.py",
            "tool_sha256": _sha256_file(TARGET_TOOL),
        },
        "method": {
            "target_gate": "X191 validate_payload",
            "memoized_target_components": [
                "operator_matrix", "wrapper_probe", "wrong_operator_controls", "source_hashes"
            ],
            "cache_rationale": "deterministic subroutines are computed once per audit build; target validation logic is unchanged",
            "strict_additions": [
                "strict prereg JSON and required semantic fields",
                "explicit UTC ISO timestamps",
                "evidence created_at not before prereg created_at",
                "prereg file hash binding",
            ],
        },
        "independent_mirror_replay": replay,
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutations_total": len(mutations),
            "target_false_accepts": sum(row["target_accepted"] for row in mutations),
            "strict_false_accepts": sum(row["strict_accepted"] for row in mutations),
            "legal_controls_total": len(controls),
            "legal_controls_accepted": sum(row["strict_accepted"] for row in controls),
            "independent_cases": replay["n_cases"],
            "independent_exact": replay["n_exact"],
            "independent_max_abs_difference": replay["max_abs_difference"],
        },
        "findings": [
            {
                "id": "X194-F1",
                "severity": "HIGH",
                "scope": "evidence provenance",
                "finding": "X191 accepts self-consistent prereg hashes without validating prereg semantics.",
                "evidence": "9/9 prereg content mutations accepted by the target gate.",
            },
            {
                "id": "X194-F2",
                "severity": "HIGH",
                "scope": "blind-prediction ordering",
                "finding": "X191 accepts invalid or backdated evidence timestamps and invalid prereg timestamps.",
                "evidence": "3/3 timestamp mutations accepted by the target gate.",
            },
            {
                "id": "X194-F3",
                "severity": "INFO",
                "scope": "operator algebra",
                "finding": "The production free-slip operator still matches the independent mirror map.",
                "evidence": "24/24 independent cases exact; max_abs_difference=0.0.",
            },
        ],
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
        if not math.isclose(actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-15):
            _fail(f"{name}: float mismatch")
        return abs(actual - expected)
    if type(actual) is not type(expected) or actual != expected:
        _fail(f"{name}: value/type mismatch")
    return 0.0


def build_payload(created_at: str | None = None) -> dict[str, Any]:
    payload = core_payload(created_at)
    payload["canonical_sha256"] = _canonical_sha256(payload)
    return payload


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if type(payload) is not dict:
        _fail("payload must be an object")
    if "created_at" not in payload:
        _fail("created_at: missing required field")
    expected = core_payload(payload["created_at"])
    allowed_extra = {"canonical_sha256"}
    if not set(payload) <= set(expected) | allowed_extra:
        _fail("root: unexpected key")
    actual = {key: payload[key] for key in expected}
    maximum = _typed_equal(actual, expected)
    canonical = copy.deepcopy(payload)
    canonical.pop("canonical_sha256", None)
    if payload.get("canonical_sha256") != _canonical_sha256(canonical):
        _fail("canonical_sha256 mismatch")
    summary = payload["summary"]
    if summary["target_false_accepts"] != 12 or summary["strict_false_accepts"] != 0:
        _fail("summary: mutation adjudication mismatch")
    if summary["legal_controls_accepted"] != 4 or summary["independent_exact"] != 24:
        _fail("summary: control/replay adjudication mismatch")
    return {
        "max_recomputation_difference": maximum,
        "target_false_accepts": summary["target_false_accepts"],
        "strict_false_accepts": summary["strict_false_accepts"],
        "legal_controls_accepted": summary["legal_controls_accepted"],
        "independent_exact": summary["independent_exact"],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X194 — adversarial audit of the X191 free-slip evidence gate",
        "",
        "## Scope and reference qualification",
        "",
        "- Target: X191 strict specular free-slip evidence contract and its frozen prereg.",
        "- Independent reference: separately declared D3Q19 stencil with wall-normal reflection only.",
        "- No SUBOFF solver step, C_T, stationarity assessment, remote job, or GPU is used.",
        "- The experimental resistance anchor is not applicable to this evidence-contract audit.",
        "",
        "## Findings",
        "",
        f"- **HIGH X194-F1** — X191 accepts self-consistent prereg hashes without parsing prereg semantics: **{summary['target_false_accepts'] - 3}/9** prereg-content mutations falsely accepted.",
        f"- **HIGH X194-F2** — X191 accepts invalid/backdated timestamps: **3/3** timestamp mutations falsely accepted.",
        f"- **INFO X194-F3** — production operator algebra remains consistent: **{summary['independent_exact']}/{summary['independent_cases']}** independent cases exact, max abs difference **{summary['independent_max_abs_difference']:.3e}**.",
        "",
        "## Mutation campaign",
        "",
        "| mutation | X191 accepted | X194 accepted | X194 rejection |",
        "|---|---:|:---:|---|",
    ]
    for row in payload["mutation_campaign"]:
        lines.append(
            f"| {row['id']} | {row['target_accepted']} | {row['strict_accepted']} | {row['strict_error'] or '-'} |"
        )
    lines += [
        "",
        "## Controls and independent replay",
        "",
        f"- Semantics-preserving controls accepted by X194: **{summary['legal_controls_accepted']}/{summary['legal_controls_total']}**.",
        f"- Independent mirror replay: **{summary['independent_exact']}/{summary['independent_cases']}** exact; max abs difference **{summary['independent_max_abs_difference']:.3e}**.",
        "",
        "## Disposition and limits",
        "",
        "Request changes to X191 before its prereg hash or timestamps are treated as trusted audit evidence. X194 rejects all 12 predeclared mutations while preserving the canonical payload and four legal controls. The numerical operator itself is not falsified. The strict gate layers semantic/temporal checks over X191's numerical replay; deterministic target subroutines are memoized without changing validation logic. The independent replay covers the 24 production mirror-operator cases, not every X120 wrapper path. The temporal check validates declared ISO ordering, not an external wall-clock execution record. Independent review remains required.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x194_x191_prereg_audit.py --run",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x194_x191_prereg_audit.py --check",
        "PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x194_test_x191_prereg_audit.py",
        "```",
        "",
        "Status: pending independent review.",
        "",
    ]
    return "\n".join(lines)


def _write_outputs(payload: dict[str, Any]) -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    AUDIT_MD.write_text(render_markdown(payload), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="regenerate deterministic audit evidence")
    mode.add_argument("--check", action="store_true", help="strictly validate checked-in audit evidence")
    mode.add_argument("--self-test", action="store_true", help="run the independent mirror replay only")
    args = parser.parse_args(argv)
    if args.run:
        payload = build_payload()
        _write_outputs(payload)
        print(json.dumps({"mode": "run", "evidence": str(AUDIT_JSON.relative_to(REPO_ROOT)), "canonical_sha256": payload["canonical_sha256"]}))
        return 0
    if args.self_test:
        replay = independent_mirror_replay()
        print(json.dumps({"mode": "self-test", "cases": replay["n_cases"], "exact": replay["n_exact"], "max_abs_difference": replay["max_abs_difference"]}))
        return 0
    payload = _strict_json_load(AUDIT_JSON)
    result = validate_payload(payload)
    print(json.dumps({"mode": "check", "strict_accepted": True, **result}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
